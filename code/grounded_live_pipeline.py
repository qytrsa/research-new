"""Current-call CPU speech -> causal memory -> actual offline-TTS RTP reply.

Closed, externally fixed first-earlier-utterance intent. This is not natural
spoken-question understanding or open-ended LLM answering. Six policies share
one actual frontend; only the predeclared primary policy is physically voiced.
"""
import argparse,asyncio,json,os,subprocess,time,wave
from pathlib import Path
from .grounded_followup_data import rows,save,sha,write_rows
from .grounded_call_replay import ASSETS,RUNTIME,api,capture_one,validate_captured_signal
from .grounded_cpu_acquire import guard_cpu
from .grounded_memory_policies import calibrate_eer
from .grounded_audio_analysis import METHODS,make_policy

ROOT=Path(__file__).resolve().parents[2]
POWERSHELL='C:/Windows/System32/WindowsPowerShell/v1.0/powershell.exe'

class AsrWorker:
    def __init__(self,destination,stderr_path):
        self.destination=Path(destination);self.stderr=Path(stderr_path).open('wb')
        environment={**os.environ,'CUDA_VISIBLE_DEVICES':'-1','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','PYTHONIOENCODING':'utf-8','OMP_NUM_THREADS':'4','MKL_NUM_THREADS':'4'}
        binary=ROOT/'neurips_20261111/.venv-local/Scripts/python.exe'
        self.process=subprocess.Popen([str(binary),'-m','neurips_20261111.code.grounded_live_asr_worker','--destination',str(self.destination)],
            cwd=ROOT,env=environment,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.stderr,text=True,encoding='utf-8',bufsize=1,
            creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            line=self.process.stdout.readline()
            if not line or json.loads(line)!={'ready':True,'device':'cpu'}:raise RuntimeError('CPU ASR worker not ready; inspect retained stderr')
        except BaseException:
            if self.process.poll() is None:self.process.terminate();self.process.wait(timeout=10)
            self.stderr.close();raise
    def one(self,request):
        self.process.stdin.write(json.dumps(request,ensure_ascii=False)+'\n');self.process.stdin.flush()
        line=self.process.stdout.readline()
        if not line:raise RuntimeError('ASR worker ended; inspect retained actual outputs before any retry')
        result=json.loads(line)
        if result['turn_id']!=request['turn_id'] or result['device']!='cpu':raise ValueError('Foreign/nonCPU ASR result')
        return result
    def close(self):
        try:
            if self.process.poll() is None:
                try:self.process.stdin.write('{"action":"stop"}\n');self.process.stdin.flush()
                except (BrokenPipeError,OSError):pass
                try:self.process.wait(timeout=20)
                except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=10)
        finally:
            self.process.stdin.close();self.process.stdout.close();self.stderr.close()

def synthesize(text,turn_id,directory):
    request=directory/(turn_id+'.json');output=directory/(turn_id+'.wav')
    save(request,{'text':text})
    command=[POWERSHELL,'-NoProfile','-NonInteractive','-File',str(ROOT/'staging/synthesize_grounded_reply.ps1'),'-InputJson',str(request),'-OutputWave',str(output)]
    result=subprocess.run(command,cwd=ROOT,capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW,timeout=120)
    (directory/(turn_id+'.stdout.log')).write_bytes(result.stdout);(directory/(turn_id+'.stderr.log')).write_bytes(result.stderr)
    if result.returncode:raise RuntimeError('Offline TTS failed; no reply claimed')
    metadata=json.loads(result.stdout.decode('utf-8-sig'))
    with wave.open(str(output),'rb') as w:
        if (w.getframerate(),w.getnchannels(),w.getsampwidth())!=(8000,1,2):raise ValueError('TTS must be actual8k mono PCM16')
        pcm=w.readframes(w.getnframes())
    return output,pcm,metadata

class ReplyDeliveryFailure(RuntimeError):
    def __init__(self,reason,diagnostic):
        super().__init__(reason);self.diagnostic=diagnostic

async def play_spoken_reply(call,fsuuid,reply_path,reply_pcm,diagnostic_directory=None):
    if not Path(reply_path).resolve().is_relative_to(ASSETS.resolve()):raise PermissionError('Only task-generated reply audio may be played')
    first_packet=len(call.rtp_packets);broadcast_ns=time.perf_counter_ns()
    began=time.monotonic();validation=None
    diagnostic={'reply_verified':False,'client_packet_begin_index':first_packet,'broadcast_requested_clock_ns':broadcast_ns,
                'reply_reference_samples':len(reply_pcm)//2,'reply_timeout_seconds':max(60,len(reply_pcm)/16000*5),
                'clock_scope':'RTP reception, not device playback/audibility','reply_injection':'actual_FreeSWITCH_uuid_displace_write_stream_no_mux'}
    # Echo-loop broadcast attempts v2/v3 never produced a matching client reply.
    # Use the documented write-stream displacement API, without mixing, so the
    # source echo cannot mask the actual response. It still must pass the same
    # full client waveform gate; API acknowledgement alone never counts.
    call.followup_reply_phase=True
    try:
        try:sent=await asyncio.to_thread(api,'uuid_displace '+fsuuid+' start '+Path(reply_path).as_posix()+' 0')
        except (TimeoutError,ConnectionError,EOFError,ValueError) as exc:
            diagnostic['reason']='control_operation_uncertain';diagnostic['error_type']=type(exc).__name__
            raise ReplyDeliveryFailure('Actual reply control failed; no command retry',diagnostic) from exc
        diagnostic['api_result']=sent
        if not sent.startswith('+OK'):
            diagnostic['reason']='control_rejected'
            raise ReplyDeliveryFailure('FreeSWITCH rejected actual spoken response playback',diagnostic)
        started=time.monotonic()
        while time.monotonic()-started<diagnostic['reply_timeout_seconds']:
            received=b''.join(p[3] for p in call.rtp_packets[first_packet:])
            if len(received)>=len(reply_pcm):
                try:validation=await asyncio.to_thread(validate_captured_signal,reply_pcm,received)
                except ValueError:validation=None
                if validation is not None:break
            await asyncio.sleep(.1)
        if validation is None:
            diagnostic['reason']='full_client_reply_waveform_gate_failed'
            raise ReplyDeliveryFailure('Actual spoken memory reply did not pass client RTP waveform validation',diagnostic)
        diagnostic.update({'reply_verified':True,'reply_match_observed_clock_ns':time.perf_counter_ns(),**validation})
        return diagnostic
    finally:
        call.followup_reply_phase=False
        diagnostic.update({'client_reply_packets_observed':len(call.rtp_packets)-first_packet,'reply_attempt_elapsed_seconds':time.monotonic()-began})
        if diagnostic_directory is not None:
            directory=Path(diagnostic_directory);save(directory/'reply_attempt.json',diagnostic)
            with wave.open(str(directory/'client_post_reply_request.wav'),'wb') as w:
                w.setparams((1,2,8000,0,'NONE','not compressed'));w.writeframes(b''.join(p[3] for p in call.rtp_packets[first_packet:]))

class LivePipeline:
    def __init__(self,prepared,destination):
        guard_cpu();self.prepared=Path(prepared);self.destination=Path(destination)
        self.ecapa=self.destination/'ecapa';self.ecapa.mkdir();(self.ecapa/'resampled_16k').mkdir()
        self.asr=self.destination/'asr';self.vector_rows=[];self.asr_rows=[];self.live_predictions=[]
        self.development_identities=json.loads((self.prepared/'live_development_identities.json').read_text(encoding='utf-8'))
        if self.development_identities['test_identities_included'] or len(self.development_identities['identities'])!=32:raise ValueError('Development-only identity calibration required')
        self.reply_directory=ASSETS/('spoken_replies_'+self.destination.name)
        if self.reply_directory.exists():raise FileExistsError('Preserve earlier spoken replies')
        self.reply_directory.mkdir()
        from .revision_open_acquire_cpu import build,encode
        self.model,self.torch,self.ecapa_backend=build(self.ecapa);self.encode=encode
        self.worker=AsrWorker(self.asr,self.destination/'asr_worker.stderr.log')
        self.current_stream=None;self.policies={};self.prefix=[];self.threshold=None

    def calibrate_before_test(self):
        dev=[r for r in self.vector_rows if r['role']=='development'];ids={r['turn_id']:r for r in self.development_identities['identities']}
        if len(dev)!=32 or {r['turn_id'] for r in dev}!=set(ids):raise ValueError('All32 actual development calls must precede test calibration')
        c=calibrate_eer([r['embedding'] for r in dev],[ids[r['turn_id']]['global_person_id'] for r in dev],[r['stream_id'] for r in dev])
        c.update({'frozen_before_first_test_query':True,'development_calls_completed':32,'test_calls_completed':0,'test_labels_used':False,
                  'development_completion_means_captured_cpu_processed_cases_not_necessarily_verified_replies':True,
                  'gated_update_margin':.091,'top_m':5,'generated_at_unix':time.time()})
        self.threshold=c['threshold'];save(self.destination/'live_calibration_before_test.json',c)

    async def handle(self,call,row,capture,call_directory):
        import soundfile as sf
        from scipy.signal import resample_poly
        waveform,rate=sf.read(capture['recording'],dtype='float32')
        if rate!=8000 or waveform.ndim!=1:raise ValueError('Actual caller-leg audio required')
        path=self.ecapa/'resampled_16k'/(row['turn_id']+'.wav');sf.write(path,resample_poly(waveform,2,1),16000,subtype='PCM_16')
        base={k:row[k] for k in ['turn_id','stream_id','role','stream_position']}
        base.update({'captured_audio_sha256':capture['recording_sha256'],'resampled_audio_sha256':sha(path)})
        request={**base,'resampled_path':str(path.resolve())}
        began=time.perf_counter()
        async def embedding():
            start=time.perf_counter();vector=await asyncio.to_thread(self.encode,self.model,self.torch,path)
            return {**base,'embedding':vector,'origin':'actual_live_cpu_ecapa_on_current_freeswitch_capture','device':'cpu','seconds':time.perf_counter()-start}
        vector,transcript=await asyncio.gather(embedding(),asyncio.to_thread(self.worker.one,request))
        save(self.ecapa/(row['turn_id']+'.json'),vector);self.vector_rows.append(vector);self.asr_rows.append(transcript)
        if row['role']=='test' and self.threshold is None:raise PermissionError('Freeze development threshold before the first test call')
        if row['stream_id']!=self.current_stream:
            self.current_stream=row['stream_id'];self.prefix=[]
            self.policies=({'development_fixed_065':make_policy('fixed_hard_065',.65)} if row['role']=='development'
                           else {m:make_policy(m,self.threshold) for m in METHODS})
        queries={m:p.query(vector['embedding']) for m,p in self.policies.items()}
        for m,p in self.policies.items():
            q=queries[m]
            if q['record_id'] is not None and q['record_id'] not in self.prefix:raise ValueError('Live query selected current/future/nonprefix record')
            ingest=p.ingest({'turn_id':row['turn_id'],'embedding':vector['embedding'],'asr_text':transcript['asr_text']})
            prediction={**{k:row[k] for k in ['turn_id','stream_id','role']},'method':m,'order_seed':20261114,
                        'prefix_ids':list(self.prefix),'prefix_record_count':len(self.prefix),'query':q,'ingest':ingest,
                        'query_before_ingest':True,'threshold_used':.65 if row['role']=='development' else self.threshold,
                        'input_contains_gold_person_or_transcript':False}
            self.live_predictions.append(prediction)
            with (self.destination/'live_policy_predictions.jsonl').open('a',encoding='utf-8') as out:out.write(json.dumps(prediction,ensure_ascii=False)+'\n')
        self.prefix.append(row['turn_id'])
        primary='development_fixed_065' if row['role']=='development' else 'continuous_record_earliest'
        response=queries[primary]
        if response['record_id'] is None:reply='Insufficient evidence.';kind='absence_refusal'
        elif not response['answer_text']:reply='Unable to transcribe the earlier recording.';kind='transcription_failure'
        else:reply=response['answer_text'];kind='actual_stored_asr_caption'
        reply_path,reply_pcm,tts=await asyncio.to_thread(synthesize,reply,row['turn_id'],self.reply_directory)
        try:validation=await play_spoken_reply(call,capture['freeswitch_uuid'],reply_path,reply_pcm,call_directory)
        except ReplyDeliveryFailure as exc:validation=exc.diagnostic
        result={'primary_method':primary,'selected_earlier_record_id':response['record_id'],'actual_reply_text':reply,'reply_kind':kind,
                'asr_caption_before_fallback':response['answer_text'],'actual_cpu_frontend_complete':True,'tts':tts,
                'reply_wave_path':str(reply_path.resolve()),'reply_wave_sha256':sha(reply_path),'client_rtp_reply_waveform_validation':validation,
                'reply_verified':validation['reply_verified'],
                'pipeline_seconds':time.perf_counter()-began,'clock_scope':'instrumented processing/RTP reception, not user-heard latency',
                'test_methods_shadowed':6 if row['role']=='test' else 1,'physical_reply_policies':1,'gpu_used':False}
        save(Path(call_directory)/'live_response.json',result);return result

    def finish(self,capture_manifest):
        if len(self.vector_rows)!=80 or len(self.asr_rows)!=80:raise ValueError('All80 actual live CPU frontend results required')
        write_rows(self.ecapa/'embeddings.jsonl',self.vector_rows);write_rows(self.asr/'transcripts.jsonl',self.asr_rows)
        for directory in [self.ecapa,self.asr]:save(directory/'complete.json',{'complete':True,'clips':80,'device':'cpu','gpu_used':False,
             'current_call_capture_processed_before_spoken_reply_attempt':True,'all_policies_share_same_actual_inputs':True,
             'captured_manifest_sha256':sha(capture_manifest)})

async def run(prepared,destination):
    prepared=Path(prepared);destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier actual live attempts')
    protocol=json.loads((prepared/'live_protocol.json').read_text(encoding='utf-8'))
    if not protocol['frozen_before_research_calls'] or protocol['source_clips']!=80:raise ValueError('Frozen live80 protocol required')
    acquisition=json.loads((prepared/'AUDIO_ACQUIRED.json').read_text(encoding='utf-8'));inputs=rows(prepared/'inputs.jsonl')
    if not acquisition['complete'] or len(inputs)!=80:raise ValueError('All80 verified publisher source clips required')
    destination.mkdir(parents=True);callroot=ASSETS/('actual_calls_'+destination.name)
    if callroot.exists():raise FileExistsError('Preserve previous actual call traces')
    callroot.mkdir();save(destination/'server.json',{'version':api('version'),'public_config':json.loads((RUNTIME/'public_config.json').read_text())})
    pipeline=LivePipeline(prepared,destination);captures=[];attempts=[];started=time.monotonic()
    try:
        for i,row in enumerate(inputs):
            if row['role']!=('development' if i<32 else 'test'):raise ValueError('All32 development calls must precede held-out calls')
            if sha(Path(row['audio_path']))!=acquisition['audio_sha256'][row['turn_id']]:raise ValueError('Frozen source changed')
            # Retry only pre-neural transport failures, never a partly executed
            # model request or failed response. Every invocation is retained.
            for attempt in range(1,4):
                folder=callroot/row['turn_id']/('attempt_'+format(attempt,'02d'))
                try:
                    result=await capture_one(row,folder,pipeline.handle)
                except (TimeoutError,ConnectionError,EOFError,RuntimeError) as exc:
                    diagnostic=json.loads((folder/'transport_diagnostic.json').read_text(encoding='utf-8'))
                    entry={'turn_id':row['turn_id'],'attempt':attempt,'source_and_cpu_case_complete':False,
                           'stage':diagnostic['stage_reached'],'error_type':type(exc).__name__,'directory':str(folder)}
                    attempts.append(entry);write_rows(destination/'transport_attempts.jsonl',attempts)
                    if diagnostic['stage_reached']=='live_pipeline' or attempt==3:raise
                    continue
                attempts.append({'turn_id':row['turn_id'],'attempt':attempt,'source_and_cpu_case_complete':True,
                     'reply_verified':result['live_response']['reply_verified'],'directory':str(folder)})
                result['source_transport_attempts_for_case']=attempt
                write_rows(destination/'transport_attempts.jsonl',attempts);break
            captures.append(result)
            if len(captures)==32:pipeline.calibrate_before_test()
            save(destination/'progress.json',{'complete':False,'actual_live_calls_completed':len(captures),'planned':80,'last_turn_id':row['turn_id'],
                  'reply_verified_calls':sum(c['live_response']['reply_verified'] for c in captures),'reply_failed_cases':sum(not c['live_response']['reply_verified'] for c in captures),
                  'elapsed_seconds':time.monotonic()-started,'gpu_used':False})
            print(json.dumps({'actual_captured_cpu_cases_processed':i+1,'planned':80,'role':row['role'],
                  'verified_replies':sum(c['live_response']['reply_verified'] for c in captures),'failed_replies':sum(not c['live_response']['reply_verified'] for c in captures)}),flush=True)
        manifest=destination/'manifest.json';save(manifest,{'complete':True,'actual_answered_captured_calls':80,'captures':captures,
              'actual_current_capture_cpu_processing_complete':True,'all_client_replies_verified':all(c['live_response']['reply_verified'] for c in captures),
              'verified_client_replies':sum(c['live_response']['reply_verified'] for c in captures),'transport_invocations':len(attempts),
              'first_invocation_source_valid_cases':sum(c['source_transport_attempts_for_case']==1 for c in captures),
              'first_invocation_verified_replies':sum(c['source_transport_attempts_for_case']==1 and c['live_response']['reply_verified'] for c in captures),
              'source_contract_sha256':sha(prepared/'contract.json'),
              'no_external_calls':True,'gpu_jobs':0,'scope':'fixed-intent actual SIP/RTP CPU memory replay and offline-TTS reply; not natural personal question answering'})
        pipeline.finish(manifest)
        save(destination/'complete.json',{'complete':True,'actual_live_calls':80,'development':32,'test':48,'actual_frontend_clips':80,
             'primary_actual_reply_policy':'continuous_record_earliest','test_methods_as_causal_shadows':6,'physical_reply_policies':1,
             'all_replies_verified':all(c['live_response']['reply_verified'] for c in captures),'verified_replies':sum(c['live_response']['reply_verified'] for c in captures),
             'failed_replies':sum(not c['live_response']['reply_verified'] for c in captures),'transport_invocations':len(attempts),
             'first_invocation_source_valid_cases':sum(c['source_transport_attempts_for_case']==1 for c in captures),
             'first_invocation_verified_replies':sum(c['source_transport_attempts_for_case']==1 and c['live_response']['reply_verified'] for c in captures),
             'elapsed_seconds':time.monotonic()-started,'source_clips_not_natural_memory_questions':True,'new_paid_gpu_api_cny':0,'no_3080':True})
        save(destination/'progress.json',{'complete':True,'actual_live_calls_completed':80,'planned':80,
             'reply_verified_calls':sum(c['live_response']['reply_verified'] for c in captures),'reply_failed_cases':sum(not c['live_response']['reply_verified'] for c in captures),'gpu_used':False})
    except Exception as exc:
        save(destination/'failure.json',{'complete':False,'completed_calls':len(captures),'error_type':type(exc).__name__,
             'raw_outputs_retained':True,'no_automatic_retry':True})
        raise
    finally:pipeline.worker.close()

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);a=p.parse_args();asyncio.run(run(a.prepared,a.destination))

if __name__=='__main__':main()
