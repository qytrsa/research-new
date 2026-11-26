"""Actual CPU frontend on the same captured audio for every routing policy."""
import argparse,importlib.metadata,json,os,time
from pathlib import Path
from .grounded_followup_data import rows,save,sha,write_rows

def captured_inputs(prepared,capture):
    prepared=Path(prepared);capture=Path(capture)
    manifest=json.loads((capture/'manifest.json').read_text(encoding='utf-8'));inputs=rows(prepared/'inputs.jsonl')
    if not manifest['complete'] or manifest['actual_answered_captured_calls']!=80:raise ValueError('All actual80 caller-leg captures required')
    by={r['turn_id']:r for r in manifest['captures']}
    if len(by)!=80 or {r['turn_id'] for r in inputs}!=set(by):raise ValueError('Capture/input population mismatch')
    for r in inputs:
        c=by[r['turn_id']];path=Path(c['recording'])
        if sha(path)!=c['recording_sha256'] or c['rtp_remote_ip']!='127.0.0.1' or not c['server_channel_call_id_match']:raise ValueError('Capture provenance mismatch')
    return [{**r,'captured_path':by[r['turn_id']]['recording'],'captured_sha256':by[r['turn_id']]['recording_sha256']} for r in inputs]

def guard_cpu():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='-1' or os.environ.get('HF_HUB_OFFLINE')!='1':raise PermissionError('Explicit CPU/offline model guards required')

def acquire_ecapa(prepared,capture,destination):
    guard_cpu();destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier actual ECAPA extraction')
    inputs=captured_inputs(prepared,capture);destination.mkdir(parents=True)
    from .revision_open_acquire_cpu import build,encode
    model,torch,backend=build(destination)
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly
    audio=destination/'resampled_16k';audio.mkdir();out=[];started=time.monotonic()
    for i,r in enumerate(inputs):
        wave,rate=sf.read(r['captured_path'],dtype='float32')
        if rate!=8000 or wave.ndim!=1:raise ValueError('Actual narrowband mono capture required')
        wave=resample_poly(wave,2,1);path=audio/(r['turn_id']+'.wav');sf.write(path,wave,16000,subtype='PCM_16')
        began=time.perf_counter();embedding=encode(model,torch,path)
        result={'turn_id':r['turn_id'],'stream_id':r['stream_id'],'role':r['role'],'stream_position':r['stream_position'],
                'embedding':embedding,'captured_audio_sha256':r['captured_sha256'],'resampled_audio_sha256':sha(path),
                'origin':'actual_cpu_ecapa_on_real_freeswitch_recording','device':'cpu','seconds':time.perf_counter()-began}
        save(destination/(r['turn_id']+'.json'),result);out.append(result)
        if (i+1)%4==0:print(json.dumps({'actual_captured_ecapa':i+1,'planned':80}),flush=True)
    write_rows(destination/'embeddings.jsonl',out)
    save(destination/'complete.json',{'complete':True,'clips':len(out),'device':'cpu','gpu_used':False,'seconds':time.monotonic()-started,
         'all_policies_share_same_actual_embeddings':True,'captured_manifest_sha256':sha(Path(capture)/'manifest.json')})

def acquire_asr(prepared,capture,destination):
    guard_cpu();destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier actual Whisper extraction')
    inputs=captured_inputs(prepared,capture);destination.mkdir(parents=True)
    from faster_whisper import WhisperModel
    path=Path('models/whisper-small').resolve()
    model=WhisperModel(str(path),device='cpu',compute_type='int8',cpu_threads=2,num_workers=1,local_files_only=True)
    if model.model.device!='cpu':raise PermissionError('Actual CTranslate2 model is not CPU')
    backend={'device':model.model.device,'compute_type':model.model.compute_type,'cpu_threads':2,
             'weights_sha256':sha(path/'model.bin'),'packages':{p:importlib.metadata.version(p) for p in ['faster-whisper','ctranslate2','av']},
             'transcribe_options':{'language':'en','beam_size':5,'temperature':0,'condition_on_previous_text':False,'vad_filter':False},
             'no_oracle_transcript_prompt':True,'offline':True}
    save(destination/'backend.json',backend);out=[];started=time.monotonic()
    for i,r in enumerate(inputs):
        began=time.perf_counter()
        segments,info=model.transcribe(r['captured_path'],language='en',beam_size=5,temperature=0,condition_on_previous_text=False,vad_filter=False)
        segments=[{'start':s.start,'end':s.end,'text':s.text,'avg_logprob':s.avg_logprob,'no_speech_prob':s.no_speech_prob} for s in segments]
        result={'turn_id':r['turn_id'],'stream_id':r['stream_id'],'role':r['role'],'stream_position':r['stream_position'],
                'asr_text':' '.join(s['text'].strip() for s in segments).strip(),'segments':segments,'captured_audio_sha256':r['captured_sha256'],
                'origin':'actual_cpu_whisper_on_real_freeswitch_recording','device':'cpu','seconds':time.perf_counter()-began}
        save(destination/(r['turn_id']+'.json'),result);out.append(result)
        if (i+1)%4==0:print(json.dumps({'actual_captured_asr':i+1,'planned':80}),flush=True)
    write_rows(destination/'transcripts.jsonl',out)
    save(destination/'complete.json',{'complete':True,'clips':len(out),'device':'cpu','gpu_used':False,'seconds':time.monotonic()-started,
         'all_policies_share_same_actual_transcripts':True,'captured_manifest_sha256':sha(Path(capture)/'manifest.json')})

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['ecapa','asr']);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--capture',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    (acquire_ecapa if a.kind=='ecapa' else acquire_asr)(a.prepared,a.capture,a.destination)

if __name__=='__main__':main()
