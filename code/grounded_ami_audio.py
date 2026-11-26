"""Download only exact official AMI WAV ranges named by the frozen contract."""
import argparse,hashlib,io,json,struct,urllib.request,wave
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from .grounded_followup_data import rows,save,sha

def range_get(url,start,end):
    req=urllib.request.Request(url+f'?speechmemory_range={start}-{end}',headers={'User-Agent':'SpeechMemory-research','Range':f'bytes={start}-{end}'})
    with urllib.request.urlopen(req,timeout=90) as r:
        content_range=r.headers.get('Content-Range','')
        if r.status!=206 or not content_range.startswith(f'bytes {start}-{end}/'):raise ValueError('Exact partial response required; refusing complete WAV download')
        raw=r.read(end-start+2)
        if len(raw)!=end-start+1:raise ValueError('Short or excess publisher range')
        return raw,{'url':url,'final_url':r.url,'content_range':content_range,'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}

def wav_header(raw):
    if raw[:4]!=b'RIFF' or raw[8:12]!=b'WAVE':raise ValueError('Publisher source is not RIFF WAV')
    offset=12;fmt=None
    while offset+8<=len(raw):
        name=raw[offset:offset+4];size=struct.unpack_from('<I',raw,offset+4)[0]
        if name==b'fmt ':fmt=struct.unpack_from('<HHIIHH',raw,offset+8)
        if name==b'data':
            if fmt is None or fmt[0]!=1 or fmt[1]!=1 or fmt[2]!=16000 or fmt[5]!=16:raise ValueError('Expected publisher mono16k PCM16')
            return {'data_offset':offset+8,'data_bytes':size,'sample_rate':fmt[2],'frame_bytes':2}
        offset+=8+size+(size%2)
    raise ValueError('WAV data chunk not present in bounded header range')

def acquire(prepared):
    prepared=Path(prepared);contract=json.loads((prepared/'contract.json').read_text())
    if not contract['frozen_before_neural_inference'] or contract['clips']!=80:raise ValueError('Frozen complete80 cohort required')
    labels=rows(prepared/'private_labels.jsonl');inputs={r['turn_id']:r for r in rows(prepared/'inputs.jsonl')}
    audio=prepared/'audio';audio.mkdir(exist_ok=True);receipts=prepared/'range_receipts';receipts.mkdir(exist_ok=True)
    def acquire_one(label):
        target=Path(inputs[label['turn_id']]['audio_path']);receipt=receipts/(label['turn_id']+'.json')
        if target.exists() and receipt.exists():
            old=json.loads(receipt.read_text())
            if sha(target)!=old['audio_sha256']:raise ValueError('Previously acquired source crop changed')
            return
        url=label['source_url']
        raw,head_receipt=range_get(url,0,65535);header=wav_header(raw)
        first=int(label['start_s']*16000);last=int(label['end_s']*16000)
        if not 0<=first<last<=header['data_bytes']//2:raise ValueError('Annotation exceeds publisher waveform')
        pcm,body_receipt=range_get(url,header['data_offset']+first*2,header['data_offset']+last*2-1)
        if not target.resolve().is_relative_to(audio.resolve()):raise ValueError('Frozen source path escapes audio folder')
        with wave.open(str(target),'wb') as w:w.setparams((1,2,16000,0,'NONE','not compressed'));w.writeframes(pcm)
        with wave.open(str(target),'rb') as w:
            if w.getnframes()!=last-first or w.readframes(last-first)!=pcm:raise ValueError('Source crop PCM mismatch')
        save(receipt,{'turn_id':label['turn_id'],'header':header,'header_range':head_receipt,'pcm_range':body_receipt,
                      'audio_sha256':sha(target),'audio_frames':last-first,'full_remote_waveform_checksum_verified':False,
                      'annotation_source':'frozen human words/segments/global_name','no_asr_or_voice_filtering':True})
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending=[pool.submit(acquire_one,label) for label in labels]
        for i,future in enumerate(as_completed(pending),1):
            future.result()
            print(json.dumps({'official_ami_crops_acquired':i,'planned':len(labels),'download_workers':4}),flush=True)
    summary={'complete':True,'clips':len(labels),'official_range_replay_not_full_remote_archive_verification':True,
             'input_contract_sha256':sha(prepared/'contract.json'),'model_calls':0,'gpu_jobs':0,
             'audio_sha256':{r['turn_id']:sha(Path(inputs[r['turn_id']]['audio_path'])) for r in labels}}
    save(prepared/'AUDIO_ACQUIRED.json',summary);print(json.dumps({'complete':True,'clips':len(labels),'model_calls':0}),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);a=p.parse_args();acquire(a.prepared)

if __name__=='__main__':main()
