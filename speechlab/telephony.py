"""FreeSWITCH outbound ESL half-duplex controller (not an RTP/media server).

Requires shared local storage for FreeSWITCH record/playback. Not live-tested.
"""
import argparse
import asyncio
import json
import re
import time
from pathlib import Path
from urllib.parse import unquote
from .core import EntityCorrector,Memory,Pipeline,load_documents
from .backends import HttpTTS,OpenAIResponder,WhisperASR


def parse_headers(data):
    headers={}
    for line in data.decode('utf-8',errors='replace').replace('\r\n','\n').split('\n'):
        if ': ' in line:
            key,value=line.split(': ',1);headers[key]=unquote(value)
    return headers


async def read_frame(reader):
    lines=[]
    while True:
        line=await reader.readline()
        if not line:raise EOFError('ESL socket closed')
        if line in (b'\n',b'\r\n'):break
        lines.append(line)
    headers=parse_headers(b''.join(lines));length=int(headers.get('Content-Length','0'))
    if length<0 or length>4_000_000:raise ValueError('Invalid ESL frame size')
    body=await reader.readexactly(length) if length else b''
    return headers,body


class OutboundSession:
    def __init__(self,reader,writer):self.reader,self.writer=reader,writer
    async def send(self,command):
        if '\x00' in command:raise ValueError('NUL in ESL command')
        self.writer.write((command+'\n\n').encode());await self.writer.drain()
    async def execute(self,app,arg=''):
        if '\n' in arg or '\r' in arg:raise ValueError('Newline in ESL argument')
        await self.send('sendmsg\ncall-command: execute\nexecute-app-name: '+app+'\nexecute-app-arg: '+arg+'\nevent-lock: true')
        while True:
            headers,body=await asyncio.wait_for(read_frame(self.reader),timeout=120)
            if headers.get('Reply-Text','').startswith('-ERR'):raise RuntimeError(headers['Reply-Text'])
            event=parse_headers(body) if headers.get('Content-Type')=='text/event-plain' else headers
            name=event.get('Event-Name','')
            if name in {'CHANNEL_HANGUP','CHANNEL_HANGUP_COMPLETE'}:raise EOFError('Caller hung up')
            if name=='CHANNEL_EXECUTE_COMPLETE' and event.get('Application')==app:return event


async def serve(args):
    policy=Path(__file__).resolve().parents[1]/'.aris'/'resource_policy.json'
    if not policy.exists() or json.loads(policy.read_text()).get('gpu_execution')!='released_by_user':
        raise SystemExit('Qwen/ASR use is paused by user; no ESL listener or inference started.')
    # Caller map is controlled enrollment, not authentication from SIP From.
    callers=json.loads(Path(args.caller_map).read_text(encoding='utf-8'))
    records=Path(args.recordings).resolve();records.mkdir(parents=True,exist_ok=True)
    asr=WhisperASR(args.asr_model,args.asr_device)
    tts=HttpTTS(args.tts_url)
    memory=Memory(args.memory)
    entities=json.loads(Path(args.entities).read_text(encoding='utf-8')) if args.entities else []
    if args.config=='A3' and not entities:raise ValueError('A3 requires entity catalogue; lexical baseline only until LoRA is evaluated')
    pipeline=Pipeline(load_documents(args.documents),memory,OpenAIResponder(args.qwen_url,args.qwen_model),EntityCorrector(entities) if entities else None)
    async def handle(reader,writer):
        session=OutboundSession(reader,writer)
        try:
            await session.send('connect')
            headers,body=await asyncio.wait_for(read_frame(reader),20)
            info=parse_headers(body) if body else headers
            caller=info.get('Caller-Caller-ID-Number')
            participant=callers.get(caller)
            if not participant:raise ValueError('Caller not enrolled in controlled experiment')
            key=args.run_id+':'+args.config+':'+participant
            uuid=info.get('Unique-ID','')
            if not re.fullmatch('[a-zA-Z0-9-]+',uuid):raise ValueError('Invalid call UUID')
            await session.send('myevents')
            # Consume explicit myevents acknowledgement before app dispatch.
            headers,_=await asyncio.wait_for(read_frame(reader),20)
            if headers.get('Reply-Text','').startswith('-ERR'):raise RuntimeError('myevents rejected')
            await session.execute('answer')
            for turn in range(args.max_turns):
                wav=records/(uuid+'-'+str(turn)+'-input.wav')
                await session.execute('record',str(wav)+' 15 200 2')
                t=time.perf_counter()
                transcript=await asyncio.to_thread(asr.transcribe,wav)
                # Real write-back is explicit elsewhere; never save unverified model guesses as memory.
                entity_tokens=re.findall(r'\b[A-Za-z][A-Za-z0-9-]*[0-9][A-Za-z0-9-]*\b',transcript['text'])
                observed=next((e for e in entity_tokens if e not in entities),None)
                result=await pipeline.run(transcript['text'],key,args.config,observed,.4 if observed else 1.)
                result['entity_confidence_source']='catalogue_membership_heuristic_not_ASR_posterior'
                output=records/(uuid+'-'+str(turn)+'-reply.wav')
                tts_timing=await asyncio.to_thread(tts.synthesize,result['answer']['text'],output)
                result.update({'call_uuid':uuid,'participant':participant,'memory_scope':key,'turn':turn,'asr':transcript,
                    'tts_timing':tts_timing,'transport':'ESL_record_playback_half_duplex',
                    'record_complete_to_reply_ready_ms':(time.perf_counter()-t)*1000,
                    'audible_first_packet_ms':None,'barge_in_recovered':None})
                Path(args.log).parent.mkdir(parents=True,exist_ok=True)
                with Path(args.log).open('a',encoding='utf-8') as f:f.write(json.dumps(result,ensure_ascii=False)+'\n')
                await session.execute('playback',str(output))
                memory.put(key,uuid+':'+str(turn),json.dumps({'source':'observed_asr_unverified','text':transcript['text']},ensure_ascii=False))
            await session.execute('hangup')
        except (EOFError,ConnectionError):pass
        except Exception as exc:
            # No raw caller-id, credential, or transcript in console errors.
            print('ESL session failed:',type(exc).__name__,flush=True)
        finally:
            writer.close();await writer.wait_closed()
    server=await asyncio.start_server(handle,args.host,args.port)
    async with server:await server.serve_forever()


def main():
    p=argparse.ArgumentParser();p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8084);p.add_argument('--documents',required=True);p.add_argument('--caller-map',required=True);p.add_argument('--qwen-url',required=True);p.add_argument('--qwen-model',required=True);p.add_argument('--tts-url',required=True);p.add_argument('--asr-model',default='small');p.add_argument('--asr-device',default='cpu');p.add_argument('--run-id',required=True,help='Independent replicate scope, shared by two calls in the same arm');p.add_argument('--entities',help='JSON list of catalogue entities for lexical A3 baseline');p.add_argument('--memory',default='data/live_memory.sqlite');p.add_argument('--recordings',required=True);p.add_argument('--config',choices=['A0','A1','A2','A3'],default='A2');p.add_argument('--max-turns',type=int,default=6);p.add_argument('--log',default='results/live_turns.jsonl');args=p.parse_args();asyncio.run(serve(args))


if __name__=='__main__':main()
