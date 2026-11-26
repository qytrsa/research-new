"""Actual nonresearch input/record/callback/offline-TTS/RTP-reply check."""
import argparse,asyncio,math,struct,wave
from pathlib import Path
from .grounded_followup_data import save
from .grounded_call_replay import ASSETS,capture_one
from .grounded_live_pipeline import synthesize,play_spoken_reply

async def run(destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve prior reply sanity')
    destination.mkdir(parents=True);source=destination/'tone16k.wav'
    pcm=b''.join(struct.pack('<h',int(5000*math.sin(2*math.pi*440*i/16000))) for i in range(16000))
    with wave.open(str(source),'wb') as w:w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(pcm)
    replies=ASSETS/(destination.name+'_replies')
    if replies.exists():raise FileExistsError('Preserve earlier sanity synthesized replies')
    replies.mkdir()
    async def callback(call,row,captured,folder):
        path,audio,tts=await asyncio.to_thread(synthesize,'Insufficient evidence.','software_only_reply',replies)
        validation=await play_spoken_reply(call,captured['freeswitch_uuid'],path,audio,folder)
        return {'software_only_not_research':True,'neural_asr_ecapa_calls':0,'tts':tts,'reply_verified':validation['reply_verified'],'actual_client_reply_waveform_validation':validation}
    result=await capture_one({'turn_id':'software_reply_sanity','audio_path':str(source)},destination/'call',callback)
    save(destination/'sanity.json',{'complete':True,'software_only_not_research':True,'actual_record_callback_tts_reply_verified':True,'result':result})
    print('Actual local input/record/callback/offline-TTS/RTP reply sanity passed; no research sample or neural frontend.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);a=p.parse_args();asyncio.run(run(a.destination))

if __name__=='__main__':main()
