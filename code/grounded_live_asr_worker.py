"""Persistent CPU Whisper subprocess over private stdin/stdout; no listener."""
import argparse,importlib.metadata,json,os,sys,time
from pathlib import Path
from .grounded_followup_data import save,sha

def main():
    p=argparse.ArgumentParser();p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='-1' or os.environ.get('HF_HUB_OFFLINE')!='1':raise PermissionError('CPU/offline guards required')
    if a.destination.exists():raise FileExistsError('Preserve earlier ASR worker output')
    a.destination.mkdir(parents=True)
    from faster_whisper import WhisperModel
    import soundfile as sf
    modelpath=Path('models/whisper-small').resolve()
    model=WhisperModel(str(modelpath),device='cpu',compute_type='int8',cpu_threads=4,num_workers=1,local_files_only=True)
    if model.model.device!='cpu':raise PermissionError('Whisper backend is not CPU')
    save(a.destination/'backend.json',{'device':model.model.device,'compute_type':model.model.compute_type,'cpu_threads':4,
         'weights_sha256':sha(modelpath/'model.bin'),'packages':{x:importlib.metadata.version(x) for x in ['faster-whisper','ctranslate2','av']},
         'options':{'language':'en','beam_size':5,'temperature':0,'condition_on_previous_text':False,'vad_filter':False},
         'input':'actual caller-leg recording, shared explicitly resampled16k PCM array; no transcript or speaker labels',
         'offline':True,'transport':'private parent process stdin/stdout, no network service'})
    print(json.dumps({'ready':True,'device':'cpu'}),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('action')=='stop':return
        target=a.destination/(request['turn_id']+'.json')
        if target.exists():raise FileExistsError('Ambiguous repeated ASR request; do not retry')
        path=Path(request['resampled_path'])
        if sha(path)!=request['resampled_audio_sha256']:raise ValueError('Actual audio input changed')
        waveform,rate=sf.read(path,dtype='float32')
        if rate!=16000 or waveform.ndim!=1:raise ValueError('Explicit16k mono array required')
        began=time.perf_counter();segments,info=model.transcribe(waveform,language='en',beam_size=5,temperature=0,condition_on_previous_text=False,vad_filter=False)
        segments=[{'start':s.start,'end':s.end,'text':s.text,'avg_logprob':s.avg_logprob,'no_speech_prob':s.no_speech_prob} for s in segments]
        result={k:request[k] for k in ['turn_id','stream_id','role','stream_position','captured_audio_sha256','resampled_audio_sha256']}
        result.update({'asr_text':' '.join(s['text'].strip() for s in segments).strip(),'segments':segments,'device':'cpu',
                       'origin':'actual_live_cpu_whisper_on_current_freeswitch_capture','seconds':time.perf_counter()-began})
        save(target,result);print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
