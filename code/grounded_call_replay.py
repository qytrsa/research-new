"""Isolated localhost FreeSWITCH SIP/RTP capture, with no external dial route."""
import argparse,asyncio,json,math,secrets,socket,struct,time,wave,os,threading,atexit
from pathlib import Path
from xml.sax.saxutils import escape
from .grounded_followup_data import rows,save,sha
from speechlab.sip_client import SIPCall,QueueDatagram
from speechlab.audio import encode_mulaw,decode_mulaw

ASSETS=Path(os.environ.get('SPEECHMEMORY_ASSETS', 'assets/SpeechMemoryEvidence20261114'))
RUNTIME=ASSETS/'freeswitch_v1'
SIP_PORT=15060
ESL_PORT=18021

def prepare_runtime():
    if RUNTIME.exists():raise FileExistsError('Preserve existing isolated FreeSWITCH runtime')
    for name in ['conf','run','db','log','recordings','storage','cache','temp','scripts','certs']:(RUNTIME/name).mkdir(parents=True,exist_ok=True)
    password=secrets.token_hex(24)
    record=(RUNTIME/'recordings').as_posix()+'/${uuid}.wav'
    modules=''.join('<load module="'+m+'"/>' for m in ['mod_console','mod_commands','mod_dptools','mod_sndfile','mod_dialplan_xml','mod_event_socket','mod_sofia'])
    xml=f'''<?xml version="1.0"?>
<document type="freeswitch/xml">
<section name="configuration">
 <configuration name="modules.conf"><modules>{modules}</modules></configuration>
 <configuration name="switch.conf"><settings><param name="max-sessions" value="4"/><param name="sessions-per-second" value="4"/><param name="rtp-start-port" value="22000"/><param name="rtp-end-port" value="22100"/><param name="loglevel" value="warning"/></settings></configuration>
 <configuration name="console.conf"><mappings><map name="all" value="warning"/></mappings></configuration>
 <configuration name="event_socket.conf"><settings><param name="listen-ip" value="127.0.0.1"/><param name="listen-port" value="{ESL_PORT}"/><param name="password" value="{password}"/></settings></configuration>
 <configuration name="sofia.conf"><profiles><profile name="grounded"><gateways/><settings>
  <param name="sip-ip" value="127.0.0.1"/><param name="rtp-ip" value="127.0.0.1"/><param name="sip-port" value="{SIP_PORT}"/>
  <param name="context" value="grounded"/><param name="dialplan" value="XML"/><param name="auth-calls" value="false"/><param name="disable-register" value="true"/>
  <param name="manage-presence" value="false"/><param name="inbound-codec-prefs" value="PCMU"/><param name="outbound-codec-prefs" value="PCMU"/>
  <param name="rtp-timer-name" value="soft"/><param name="rtp-timeout-sec" value="60"/>
 </settings></profile></profiles></configuration>
</section>
<section name="dialplan"><context name="grounded"><extension name="local-research-only"><condition field="destination_number" expression="^9199$">
 <action application="set" data="rtp_timer_name=none"/><action application="answer"/><action application="set" data="RECORD_READ_ONLY=true"/><action application="set" data="RECORD_STEREO=false"/>
 <action application="record_session" data="{escape(record)}"/><action application="echo"/>
</condition></extension></context></section>
<section name="directory"/>
</document>
'''
    (RUNTIME/'conf/freeswitch.xml').write_text(xml,encoding='utf-8')
    # Ephemeral task-only local secret. Never print or include in research bundle.
    save(RUNTIME/'private_control.json',{'password':password,'host':'127.0.0.1','port':ESL_PORT})
    save(RUNTIME/'public_config.json',{'sip_bind':'127.0.0.1','sip_port':SIP_PORT,'esl_bind':'127.0.0.1','esl_port':ESL_PORT,
         'external_gateways':0,'only_extension':'9199','record_direction':'read/caller-only','codec':'PCMU/8000',
         'runtime':str(RUNTIME),'per_call_rtp_timer_name':'none','original_user_runtime_modified':False})
    print(json.dumps({'isolated_runtime_prepared':True,'sip_port':SIP_PORT,'esl_port':ESL_PORT}),flush=True)

def esl_frame(stream):
    headers={}
    while True:
        line=stream.readline()
        if not line:raise EOFError('Local ESL closed')
        if line in (b'\n',b'\r\n'):break
        key,_,value=line.decode().partition(':');headers[key.strip()]=value.strip()
    n=int(headers.get('Content-Length',0))
    if not 0<=n<=4_000_000:raise ValueError('Unexpected local ESL length')
    body=stream.read(n) if n else b''
    if len(body)!=n:raise EOFError('Local ESL body truncated')
    return headers,body

class RawESL:
    """Length-framed socket reader with retained bytes across TCP receives."""
    def __init__(self,timeout=60):
        self.socket=socket.create_connection(('127.0.0.1',ESL_PORT),timeout=timeout);self.pending=b''
    def read(self):
        while b'\n\n' not in self.pending:
            data=self.socket.recv(8192)
            if not data:raise EOFError('Task ESL closed before header')
            self.pending+=data
            if len(self.pending)>4_000_000:raise ValueError('Task ESL header too large')
        raw,self.pending=self.pending.split(b'\n\n',1)
        headers={}
        for line in raw.split(b'\n'):
            k,_,v=line.decode().partition(':');headers[k.strip()]=v.strip()
        n=int(headers.get('Content-Length',0))
        if not 0<=n<=4_000_000:raise ValueError('Unexpected local ESL length')
        while len(self.pending)<n:
            data=self.socket.recv(8192)
            if not data:raise EOFError('Task ESL closed before body')
            self.pending+=data
        body,self.pending=self.pending[:n],self.pending[n:]
        return headers,body
    def send(self,data):self.socket.sendall(data)
    def close(self):self.socket.close()

_CONTROL_LINK=None
_CONTROL_LOCK=threading.Lock()

def close_task_control():
    global _CONTROL_LINK
    if _CONTROL_LINK is not None:_CONTROL_LINK.close();_CONTROL_LINK=None

atexit.register(close_task_control)

def api(command):
    global _CONTROL_LINK
    # Limited to this task's private endpoint and known commands.
    if '\n' in command or '\r' in command:raise ValueError('Invalid local control command')
    if not (command in ['version','show channels as json','fsctl shutdown asap'] or command.startswith(('uuid_getvar ','uuid_record ','uuid_broadcast ','uuid_displace '))):
        raise ValueError('Out-of-scope local control command')
    control=json.loads((RUNTIME/'private_control.json').read_text())
    def trace(stage):
        log=os.environ.get('SPEECHMEMORY_TASK_ESL_TRACE')
        if log:
            with Path(log).open('a',encoding='utf-8') as out:
                out.write(json.dumps({'command':command,'stage':stage,'unix':time.time()})+'\n')
    with _CONTROL_LOCK:
        try:
            if _CONTROL_LINK is None:
                trace('connect');_CONTROL_LINK=RawESL()
                trace('read_auth_request');headers,_=_CONTROL_LINK.read()
                if headers.get('Content-Type')!='auth/request':raise ValueError('Not isolated ESL auth request')
                _CONTROL_LINK.send(('auth '+control['password']+'\n\n').encode());trace('read_auth_reply');headers,_=_CONTROL_LINK.read()
                if headers.get('Reply-Text')!='+OK accepted':raise ValueError('Task-local ESL auth failed')
            _CONTROL_LINK.send(('api '+command+'\n\n').encode());trace('read_api_reply');headers,body=_CONTROL_LINK.read();trace('complete')
            if headers.get('Content-Type')!='api/response':raise ValueError('Unexpected control response')
            return body.decode('utf-8',errors='replace').strip()
        except BaseException:
            close_task_control()
            raise  # No command replay/retry on a partly executed operation.

class LocalDatagram(QueueDatagram):
    def __init__(self):super().__init__();self.errors=[]
    def error_received(self,error):self.errors.append({'type':type(error).__name__,'errno':getattr(error,'errno',None),'clock_ns':time.perf_counter_ns()})

class AnswerSubscription:
    """Match the actual answered channel without the observed blocking SQL listing."""
    def __init__(self):
        self.link=RawESL()
        try:
            control=json.loads((RUNTIME/'private_control.json').read_text())
            h,_=self.link.read()
            if h.get('Content-Type')!='auth/request':raise ValueError('Not task ESL')
            self.link.send(('auth '+control['password']+'\n\n').encode());h,_=self.link.read()
            if h.get('Reply-Text')!='+OK accepted':raise ValueError('Task event auth failed')
            self.link.send(b'event json CHANNEL_ANSWER\n\n');h,_=self.link.read()
            if not h.get('Reply-Text','').startswith('+OK'):raise ValueError('Task event subscription failed')
        except BaseException:self.close();raise
    def answered(self,call_id):
        h,b=self.link.read()
        if h.get('Content-Type')!='text/event-json':raise ValueError('Expected actual answered event')
        event=json.loads(b)
        if event.get('Event-Name')!='CHANNEL_ANSWER' or event.get('variable_sip_call_id')!=call_id:
            raise ValueError('Answered event does not match task SIP Call-ID')
        return {'uuid':event['Unique-ID'],'sip_call_id':event['variable_sip_call_id'],'event_name':event['Event-Name']}
    def close(self):
        self.link.close()

class LocalCpuSIPCall(SIPCall):
    async def open(self):
        # Explicit new CPU/loopback authorization; the old A100-only entrypoint
        # stays unchanged. No monkeypatch of its resource gate is performed.
        if self.config.get('server')!='127.0.0.1' or self.config.get('port')!=SIP_PORT:raise PermissionError('Only isolated localhost SIP allowed')
        loop=asyncio.get_running_loop();bind='127.0.0.1'
        self.sip_transport,self.sip=await loop.create_datagram_endpoint(LocalDatagram,local_addr=(bind,0))
        self.rtp_transport,self.rtp=await loop.create_datagram_endpoint(LocalDatagram,local_addr=(bind,0))
        self.sip_port=self.sip_transport.get_extra_info('sockname')[1];self.rtp_port=self.rtp_transport.get_extra_info('sockname')[1]
        self.address=(bind,SIP_PORT);self.advertised=bind;self.domain=bind;self.uri='sip:9199@'+bind
        self.from_header='<sip:grounded_probe@'+bind+'>;tag='+self.tag
    def send_frame(self,pcm,captured_ns=None):
        seq=self.seq;timestamp=self.timestamp
        super().send_frame(pcm,captured_ns)
        self.input_frames[-1].update({'after_sendto_ns':time.perf_counter_ns(),'udp_write_buffer_bytes':self.rtp_transport.get_write_buffer_size(),'rtp_sequence':seq,'rtp_timestamp':timestamp})
    async def close(self,output):
        self.local_close_error=None
        try:
            if hasattr(self,'sip_watch'):
                self.sip_watch.cancel()
                try:await self.sip_watch
                except asyncio.CancelledError:pass
            if self.remote_to and not self.bye_seen.is_set():
                try:await self.transaction('BYE')
                except Exception as exc:self.local_close_error=type(exc).__name__
            await asyncio.sleep(.1)
        finally:
            # Final local cleanup is unconditional; no duplicate BYE retry.
            self.bye_seen.set()
            await super().close(output)

def to_pcm8k(source,destination):
    # Real source downsampling; no learned preprocessing and no label input.
    import numpy as np
    from scipy.signal import resample_poly
    with wave.open(str(source),'rb') as w:
        if w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getframerate()!=16000:raise ValueError('Frozen16k mono PCM source required')
        pcm=w.readframes(w.getnframes())
    samples=np.frombuffer(pcm,dtype='<i2').astype(np.float64)
    out=np.clip(np.rint(resample_poly(samples,1,2)),-32768,32767).astype('<i2').tobytes()
    with wave.open(str(destination),'wb') as w:w.setparams((1,2,8000,0,'NONE','not compressed'));w.writeframes(out)

def validate_captured_signal(source_pcm,captured_pcm):
    """Check full source-window availability and actual PCMU waveform recovery."""
    import numpy as np
    from speechlab.audio import encode_mulaw,decode_mulaw
    reference=np.frombuffer(decode_mulaw(encode_mulaw(source_pcm)),dtype='<i2').astype(np.float64)
    captured=np.frombuffer(captured_pcm,dtype='<i2').astype(np.float64)
    if not len(reference) or len(captured)<len(reference):raise ValueError('Captured waveform too short for complete source content')
    power=float(reference@reference)
    if power<=0:raise ValueError('Source has no signal to validate')
    nfft=1<<(len(reference)+len(captured)-2).bit_length()
    correlation=np.fft.irfft(np.fft.rfft(captured,nfft)*np.conj(np.fft.rfft(reference,nfft)),nfft)
    lag=int(np.argmax(correlation[:len(captured)-len(reference)+1]))
    window=captured[lag:lag+len(reference)];received_power=float(window@window)
    cosine=float(window@reference)/(power*received_power)**.5 if received_power>0 else 0.
    if cosine<.95:raise ValueError('Expected transmitted waveform was not recovered with >=.95 correlation')
    return {'complete_source_window_available':True,'source_content_frames':len(reference),'captured_frames':len(captured),
            'source_window_lag_frames':lag,'pcm_waveform_cosine':cosine,'required_waveform_cosine':.95,
            'window_rms_gain':(received_power/power)**.5,'expected_signal':'actual source after client PCMU encode/decode, without artificial silence padding'}

async def finalized_recording(path):
    # Observed v1 failure: BYE acknowledgement precedes WAV header finalization.
    # Wait for FreeSWITCH's real final header; never repair/invent that header.
    for _ in range(100):
        if path.exists():
            raw=path.read_bytes()
            if len(raw)>=44 and raw[:4]==b'RIFF' and struct.unpack_from('<I',raw,4)[0]+8==len(raw):
                try:
                    with wave.open(__import__('io').BytesIO(raw),'rb') as w:
                        info={'sample_rate':w.getframerate(),'channels':w.getnchannels(),'frames':w.getnframes(),'sample_width':w.getsampwidth()}
                        received=w.readframes(w.getnframes())
                    if info['frames']>0 and len(received)==info['frames']*info['channels']*info['sample_width']:return raw,info,received
                except (wave.Error,EOFError):pass
        await asyncio.sleep(.1)
    raise RuntimeError('FreeSWITCH did not finalize the actual recording header')

async def finish_capture(result,pcm,destination):
    captured=RUNTIME/'recordings'/(result['freeswitch_uuid']+'.wav')
    raw,info,received=await finalized_recording(captured)
    target=Path(destination)/'server_captured.wav';target.write_bytes(raw)
    if info['sample_rate']!=8000 or info['channels']!=1 or info['sample_width']!=2:raise ValueError('Bad actual server recording')
    if result['echo_rtp_packets_received']<max(1,int(len(pcm)/320*.95)):raise ValueError('Insufficient actual echoed RTP duration')
    signal=validate_captured_signal(pcm,received)
    result.update({'complete':True,'recording':str(target.resolve()),'recording_info':info,'recording_sha256':sha(target),'waveform_validation':signal})
    return result

async def capture_one(row,destination,live_handler=None):
    destination=Path(destination);destination.mkdir(parents=True)
    outbound=destination/'client_source_8k.wav';to_pcm8k(row['audio_path'],outbound)
    call=LocalCpuSIPCall({'server':'127.0.0.1','port':SIP_PORT,'username':'grounded_probe','password_env':'SPEECHMEMORY_FOLLOWUP_NO_PASSWORD'},row['turn_id'])
    started=time.monotonic();wall_started=time.time();fsuuid=None;result=None;stage='open';source_begin=None;source_end=None;drain_started=None;effective_rtp_timer=None;subscription=None
    try:
        await asyncio.to_thread(api,'version')  # Authenticate reusable control before any INVITE.
        subscription=await asyncio.to_thread(AnswerSubscription)
        await call.open();await call.invite()
        if call.media_address[0]!='127.0.0.1':raise PermissionError('Nonloopback SDP media address')
        stage='media_readiness';ready_started=time.monotonic()
        while len(call.rtp_packets)<3:
            if time.monotonic()-ready_started>60:raise TimeoutError('Local RTP media did not become ready')
            call.send_frame(b'\0'*320);await asyncio.sleep(.02)
        # The diagnostic with an active silent RTP stream completed ESL auth/API,
        # whereas v3/v4 attempted control before sending any media and timed out.
        # Keep the established media alive during control; stop before the source.
        async def control_silence():
            while True:call.send_frame(b'\0'*320);await asyncio.sleep(.02)
        priming=asyncio.create_task(control_silence());stage='channel_control'
        try:
            channel=await asyncio.to_thread(subscription.answered,call.call_id)
            fsuuid=channel['uuid'];subscription.close();subscription=None
            sipid=await asyncio.to_thread(api,'uuid_getvar '+fsuuid+' sip_call_id')
            if sipid!=call.call_id:raise ValueError('SIP Call-ID does not match isolated channel UUID')
            effective_rtp_timer=await asyncio.to_thread(api,'uuid_getvar '+fsuuid+' rtp_use_timer_name')
        finally:
            priming.cancel()
            try:await priming
            except asyncio.CancelledError:pass
        with wave.open(str(outbound),'rb') as w:pcm=w.readframes(w.getnframes())
        padded=b'\0'*4800+pcm+b'\0'*4800  # .3s each end, at8k PCM16.
        stage='source_send';source_begin=len(call.input_frames);began=time.perf_counter();sent=0
        for position in range(0,len(padded),320):
            frame=padded[position:position+320].ljust(320,b'\0');call.send_frame(frame);sent+=1
            await asyncio.sleep(max(0,began+sent*.02-time.perf_counter()))
        # Actual v1/v2 artifacts showed byte-exact but truncated source prefixes:
        # fixed .2s hangup discarded queued media. Wait for actual full echoed
        # content, not wall-clock packet pacing or the existence of a WAV file.
        source_end=len(call.input_frames);stage='source_echo_drain'
        expected_echo=decode_mulaw(encode_mulaw(pcm));drain_started=time.monotonic();echo_offset=-1
        while True:
            echoed=b''.join(packet[3] for packet in call.rtp_packets)
            echo_offset=echoed.find(expected_echo)
            if echo_offset>=0 and echo_offset%2==0:break
            if time.monotonic()-drain_started>max(60,len(pcm)/16000*5):raise TimeoutError('Full actual source audio did not drain through RTP echo')
            # Do not grow the very UDP queue being drained. Existing source
            # padding and the server's60s inactivity timeout suffice here.
            await asyncio.sleep(.02)
        result={'turn_id':row['turn_id'],'sip_call_id':call.call_id,'freeswitch_uuid':fsuuid,'codec':'PCMU/8000',
                'call_started_at_unix':wall_started,
                'effective_rtp_use_timer_name':effective_rtp_timer,
                'uuid_source':'actual_CHANNEL_ANSWER_event_matched_to_SIP_Call_ID',
                'sip_server':'127.0.0.1:'+str(SIP_PORT),'rtp_remote_ip':call.media_address[0],
                'frames_sent':sent,'echo_rtp_packets_received':len(call.rtp_packets),'transport':'actual_local_sip_rtp_freeswitch_caller_leg_recording',
                'full_source_echo_byte_exact':True,'source_echo_offset_frames':echo_offset//2,'post_source_drain_seconds':time.monotonic()-drain_started,
                'udp_write_buffer_bytes_at_source_drain':call.rtp_transport.get_write_buffer_size(),'udp_error_events':call.rtp.errors,
                'server_channel_call_id_match':True,'elapsed_before_hangup_seconds':time.monotonic()-started,
                'audible_client_latency_measured':False,'external_calls':0,'source_sha256':sha(Path(row['audio_path']))}
        if live_handler is not None:
            stage='source_capture_finalization'
            path=(RUNTIME/'recordings'/(fsuuid+'.wav')).as_posix()
            stopped=await asyncio.to_thread(api,'uuid_record '+fsuuid+' stop '+path)
            if stopped.startswith('-ERR'):raise RuntimeError('Cannot stop isolated caller-leg recording')
            result=await finish_capture(result,pcm,destination)
            async def silence():
                fast_start=None;fast_sent=0
                while True:
                    if getattr(call,'followup_reply_phase',False):
                        if fast_start is None:fast_start=time.perf_counter();fast_sent=0
                        call.send_frame(b'\0'*320);fast_sent+=1
                        await asyncio.sleep(max(0,fast_start+fast_sent*.02-time.perf_counter()))
                        continue
                    fast_start=None
                    observed=len(call.rtp_packets);call.send_frame(b'\0'*320)
                    # Reply-v2 submitted1417 frames but received702. Do not
                    # continually enlarge that observed media backlog while
                    # CPU work/control proceeds. Await incoming RTP progress
                    # or a one-second deadline; this is not a packet ACK.
                    # Submission still remains <=50Hz when media flows.
                    began=time.monotonic()
                    await asyncio.sleep(.02)
                    while len(call.rtp_packets)<=observed and time.monotonic()-began<1:
                        await asyncio.sleep(.02)
            keepalive=asyncio.create_task(silence());began_pipeline=time.perf_counter()
            stage='live_pipeline'
            try:result['live_response']=await live_handler(call,row,result,destination)
            finally:
                keepalive.cancel()
                try:await keepalive
                except asyncio.CancelledError:pass
            result['live_pipeline_and_reply_seconds']=time.perf_counter()-began_pipeline
            result['total_rtp_packets_received']=len(call.rtp_packets)
            result['actual_reply_verified']=result['live_response'].get('reply_verified',False)
        stage='live_pipeline' if live_handler is not None else 'source_complete'
    finally:
        if subscription is not None:subscription.close()
        try:
            if hasattr(call,'sip_transport'):await call.close(destination/'client_trace')
        finally:
            save(destination/'transport_diagnostic.json',{'stage_reached':stage,'turn_id':row['turn_id'],'sip_call_id':call.call_id,'freeswitch_uuid':fsuuid,
                 'effective_rtp_use_timer_name':effective_rtp_timer,'control_socket_timeout_seconds':60,'rtp_readiness_timeout_seconds':60,
                 'padded_source_frame_begin':source_begin,'padded_source_frame_end':source_end,'all_client_frames_enqueued':len(call.input_frames),
                 'udp_errors':getattr(getattr(call,'rtp',None),'errors',[]),'echo_packets_received':len(call.rtp_packets),
                 'elapsed_seconds':time.monotonic()-started,'drain_elapsed_seconds':None if drain_started is None else time.monotonic()-drain_started,
                 'local_close_error_type':getattr(call,'local_close_error',None)})
    if live_handler is None:result=await finish_capture(result,pcm,destination)
    save(destination/'capture.json',result)
    return result

async def capture(prepared,destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier actual call attempts')
    inputs=rows(Path(prepared)/'inputs.jsonl')
    source=json.loads((Path(prepared)/'AUDIO_ACQUIRED.json').read_text())
    if not source['complete'] or len(inputs)!=80:raise ValueError('Complete frozen80 source clips required')
    destination.mkdir(parents=True);save(destination/'server.json',{'version':api('version'),'public_config':json.loads((RUNTIME/'public_config.json').read_text())})
    captures=[]
    for i,row in enumerate(inputs):
        if sha(Path(row['audio_path']))!=source['audio_sha256'][row['turn_id']]:raise ValueError('Frozen source audio drift')
        try:out=await capture_one(row,destination/row['turn_id'])
        except Exception as exc:
            save(destination/'failure.json',{'complete':False,'turn_id':row['turn_id'],'error_type':type(exc).__name__,'completed_calls':len(captures),'not_counted_as_success':True})
            raise
        captures.append(out);print(json.dumps({'actual_loopback_calls_completed':i+1,'planned':80}),flush=True)
    save(destination/'manifest.json',{'complete':True,'actual_answered_captured_calls':len(captures),'captures':captures,
         'source_contract_sha256':sha(Path(prepared)/'contract.json'),'no_external_calls':True,'model_calls':0,'gpu_jobs':0,
         'scope':'controlled replay of AMI human speech with fixed memory intent, not natural personal telephone conversations'})

def sanity(destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier transport sanity')
    destination.mkdir(parents=True);source=destination/'tone16k.wav'
    pcm=b''.join(struct.pack('<h',int(5000*math.sin(2*math.pi*440*i/16000))) for i in range(16000))
    with wave.open(str(source),'wb') as w:w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(pcm)
    result=asyncio.run(capture_one({'turn_id':'software_sanity_tone','audio_path':str(source)},destination/'call'))
    save(destination/'sanity.json',{'complete':True,'software_only_not_research_call':True,'capture':result})
    print(json.dumps({'actual_transport_sanity_passed':True,'not_a_research_call':True}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','sanity','capture','status','stop']);p.add_argument('--prepared',type=Path);p.add_argument('--destination',type=Path);a=p.parse_args()
    if a.action=='prepare':prepare_runtime()
    elif a.action=='sanity':sanity(a.destination)
    elif a.action=='capture':asyncio.run(capture(a.prepared,a.destination))
    elif a.action=='status':print(api('version'))
    elif a.action=='stop':print(api('fsctl shutdown asap'))

if __name__=='__main__':main()
