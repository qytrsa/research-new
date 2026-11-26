"""20 ms endpointing, barge-in cancellation and stale-output suppression."""
import asyncio,json,time,threading
from collections import deque
from pathlib import Path
from .audio import rms,write_pcm_wav
from .streaming import sentences
from .records import write_rows


class PCMFramer:
    def __init__(self,frame_bytes=320):self.frame_bytes=frame_bytes;self.pending=b''
    def feed(self,data):
        self.pending+=data;frames=[]
        while len(self.pending)>=self.frame_bytes:
            frames.append(self.pending[:self.frame_bytes]);self.pending=self.pending[self.frame_bytes:]
        return frames


class VoiceSession:
    def __init__(self,websocket,pipeline,asr,llm,tts,identity,output,entity_patterns=None,vad_threshold=450.,endpoint_frames=13):
        self.ws=websocket;self.pipeline=pipeline;self.asr=asr;self.llm=llm;self.tts=tts;self.identity=identity;self.output=Path(output);self.output.mkdir(parents=True,exist_ok=True)
        self.patterns=entity_patterns or {};self.threshold=vad_threshold;self.endpoint_frames=endpoint_frames
        self.framer=PCMFramer();self.prefix=deque(maxlen=10);self.buffer=[];self.active=False;self.voiced=0;self.silent=0;self.epoch=0;self.playing=False;self.task=None;self.send_lock=asyncio.Lock();self.asr_lock=threading.Lock();self.history=[];self.events=[];self.turn_number=0;self.last_speech_ns=None
    def event(self,kind,**fields):
        self.events.append({'event':kind,'monotonic_ns':time.monotonic_ns(),'trial_id':self.identity['trial_id'],'epoch':self.epoch,**fields})
        write_rows(self.output/'events.jsonl',self.events)
    async def interrupt(self):
        async with self.send_lock:
            self.epoch+=1
            await self.ws.send(json.dumps({'type':'killAudio'}));await self.ws.send(json.dumps({'type':'clearMarks'}))
            self.playing=False
        if self.task and not self.task.done():self.task.cancel()
        self.event('barge_in_requested_not_yet_proven_recovered')
    def on_control(self,event):
        name=event.get("data",{}).get("name") if isinstance(event.get("data"),dict) else event.get("name")
        if event.get("type")=="mark" and name=="reply-"+str(self.epoch):
            self.playing=False;self.event("reply_drained",marker=name)

    async def feed(self,data):
        for frame in self.framer.feed(data):
            self.prefix.append(frame);speech=rms(frame)>=self.threshold
            self.voiced=self.voiced+1 if speech else 0
            if speech:self.last_speech_ns=time.monotonic_ns()
            if not self.active and self.voiced>=3:
                if self.playing or (self.task and not self.task.done()):await self.interrupt()
                self.active=True;self.buffer=list(self.prefix);self.silent=0;self.event('user_speech_start')
            elif self.active:self.buffer.append(frame)
            if self.active:
                self.silent=0 if speech else self.silent+1
                if self.silent>=self.endpoint_frames:
                    audio=b''.join(self.buffer);self.active=False;self.buffer=[];self.prefix.clear();self.epoch+=1;epoch=self.epoch;self.turn_number+=1
                    self.event('server_endpoint',last_speech_ns=self.last_speech_ns)
                    self.task=asyncio.create_task(self.reply(audio,epoch,self.turn_number))
    async def send_pcm(self,pcm,epoch):
        async with self.send_lock:
            if epoch!=self.epoch:return False
            await self.ws.send(pcm);self.playing=True
            return True
    def recognize(self,path):
        with self.asr_lock:return self.asr.transcribe(path)
    async def reply(self,audio,epoch,turn):
        from scripts.replay_ablations import extract_entities
        from .records import write_json
        wav=self.output/('turn_'+str(turn)+'_user.wav');write_pcm_wav(wav,audio)
        started=time.perf_counter();sent_pcm=bytearray();result={'trial_id':self.identity['trial_id'],'call_uuid':self.identity['call_uuid'],'turn':turn,'audible_first_packet_ms':None,'barge_in_recovered':None,'status':'started'}
        try:
            transcript=await asyncio.to_thread(self.recognize,wav)
            if epoch!=self.epoch:return
            entities=extract_entities(transcript['text'],self.patterns)
            catalogue=set(getattr(self.pipeline.corrector,'entities',[]))
            from .asr_confidence import least_confident_entity
            observation=least_confident_entity(list(entities.values()),transcript,catalogue)
            uncertain=observation['entity']
            scope=self.identity['memory_scope'];call_uuid=self.identity['call_uuid']
            # Write actual observed text with current UUID, then exclude this UUID from cross-call retrieval.
            if self.identity['configuration']!='A0':self.pipeline.memory.put(scope,call_uuid+':'+str(turn),transcript['text'],call_uuid,entities)
            prepared=await self.pipeline.prepare(transcript['text'],scope,self.identity['configuration'],uncertain,observation['confidence'],call_uuid,transcript.get('asr_hypotheses'),audio_path=str(wav))
            evidence=prepared.pop('evidence');prepared['model_calls']['answer']=1;reply_parts=[];first_token=None;first_pcm=None
            async def tokens():
                nonlocal first_token
                async for chunk in self.llm.text(prepared['query'],evidence,self.history[-6:]):
                    if first_token is None:first_token=(time.perf_counter()-started)*1000
                    reply_parts.append(chunk);yield chunk
            outgoing=PCMFramer()
            async def emit(frame):
                nonlocal first_pcm
                if not await self.send_pcm(frame,epoch):return False
                sent_pcm.extend(frame)
                if first_pcm is None:first_pcm=(time.perf_counter()-started)*1000;self.event('first_server_audio_send',turn=turn)
                await asyncio.sleep(.02);return True
            async for sentence in sentences(tokens()):
                async for chunk in self.tts.pcm(sentence):
                    for frame in outgoing.feed(chunk):
                        if not await emit(frame):return
            if outgoing.pending:
                if not await emit(outgoing.pending+b'\0'*(320-len(outgoing.pending))):return
            if epoch==self.epoch:
                reply=''.join(reply_parts)
                if not reply.strip() or first_pcm is None:raise ValueError('No reply text or TTS audio produced')
                async with self.send_lock:await self.ws.send(json.dumps({'type':'mark','data':{'name':'reply-'+str(epoch)}}))
                self.history.extend([{'role':'user','text':transcript['text']},{'role':'assistant','text':reply}])
                result.update({'status':'completed','entity_confidence_source':observation['source'],'asr':transcript,'reply_text':reply,'prepared':prepared,'evidence':[{'id':d.id,'origin_call_uuid':d.origin_call_uuid,'caller_key':d.caller_key,'entities':d.entities or {},'source':d.source} for d,_ in evidence],
                               'server_request_to_first_content_ms':first_token,'server_request_to_first_audio_send_ms':first_pcm,'timing_scope':'server_endpoint_only_not_client_audibility'})
        except asyncio.CancelledError:result['status']='cancelled';raise
        except Exception as exc:result.update(status='failed',error=type(exc).__name__+': '+str(exc));self.event('turn_error',error_type=type(exc).__name__)
        finally:
            if result['status']=='started':result['status']='cancelled_stale'
            if sent_pcm:write_pcm_wav(self.output/('turn_'+str(turn)+'_reply.wav'),sent_pcm)
            write_json(self.output/('turn_'+str(turn)+'.json'),result)
    async def close(self):
        if self.task and not self.task.done():self.task.cancel()
        if self.task:
            try:await self.task
            except asyncio.CancelledError:pass
