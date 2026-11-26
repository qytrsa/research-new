"""Label-free offline acquisition and inferred acoustic speaker assignment."""
import base64,hashlib,io,json,math,os,queue,subprocess,sys,tempfile,threading,time,wave
from pathlib import Path
from .io_utils import load,save,rows,write_rows
from .public_data import signature


class AudioStore:
    def __init__(self,root,isolate_parquet=None):
        self.root=Path(root).resolve();self.last=None;self.value=None;self.worker=None;self.worker_reader=None;self.responses=None;self.request_id=0
        flag=os.environ.get('SPEECHLAB_ISOLATE_PARQUET')
        if isolate_parquet is None and flag not in {None,'0','1'}:raise ValueError('Explicit0/1Parquet isolation setting required')
        if isolate_parquet is not None and not isinstance(isolate_parquet,bool):raise ValueError('Boolean Parquet isolation setting required')
        self.isolate_parquet=flag=='1' if isolate_parquet is None else isolate_parquet
    def _isolated_bytes(self,reference):
        if self.worker is None:
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES='-1',SPEECHLAB_ISOLATE_PARQUET='0',PYTHONFAULTHANDLER='1',PYTHONIOENCODING='utf-8')
            project=Path(__file__).resolve().parents[2];env['PYTHONPATH']=str(project)+os.pathsep+env.get('PYTHONPATH','')
            self.worker=subprocess.Popen([sys.executable,'-u','-m','neurips_20261111.code.public_audio_worker','--root',str(self.root)],
                cwd=project,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding='ascii')
            self.responses=queue.Queue()
            def read_responses():
                try:
                    for line in self.worker.stdout:self.responses.put(line)
                finally:self.responses.put(None)
            self.worker_reader=threading.Thread(target=read_responses,daemon=True);self.worker_reader.start()
        self.request_id+=1;request=self.request_id
        self.worker.stdin.write(json.dumps({'id':request,'reference':reference},ensure_ascii=True)+'\n');self.worker.stdin.flush()
        try:line=self.responses.get(timeout=120)
        except queue.Empty:
            self.close();raise RuntimeError('Isolated audio worker timed out; no automatic retry')
        if line is None:raise RuntimeError('Isolated audio worker exited; no in-process fallback')
        reply=json.loads(line)
        if reply.get('id')!=request or reply.get('ok') is not True or reply.get('cpu_only') is not True:raise RuntimeError('Isolated audio extraction failed: '+str(reply.get('error','response identity mismatch')))
        raw=base64.b64decode(reply['bytes_b64'],validate=True)
        if hashlib.sha256(raw).hexdigest()!=reply['sha256']:raise ValueError('Audio worker response digest mismatch')
        return raw
    def close(self):
        if self.worker is None:return
        process=self.worker
        if process.stdin and not process.stdin.closed:
            try:process.stdin.close()
            except OSError:pass
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()
            try:process.wait(timeout=5)
            except subprocess.TimeoutExpired:process.kill();process.wait()
        if self.worker_reader:self.worker_reader.join(timeout=2)
        if process.stdout:process.stdout.close()
        self.worker=None;self.worker_reader=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def bytes(self,reference):
        if 'path' in reference:
            path=(self.root/reference['path']).resolve()
            if not path.is_relative_to(self.root):raise ValueError('Audio pointer outside project')
            return path.read_bytes()
        if self.isolate_parquet:return self._isolated_bytes(reference)
        import pyarrow.parquet as pq
        key=(reference['parquet'],reference['row_index'])
        if key!=self.last:
            path=(self.root/reference['parquet']).resolve()
            if not path.is_relative_to(self.root):raise ValueError('Audio pointer outside project')
            parquet=pq.ParquetFile(path);remaining=reference['row_index']
            for i in range(parquet.num_row_groups):
                n=parquet.metadata.row_group(i).num_rows
                if remaining<n:self.value=parquet.read_row_group(i).slice(remaining,1).to_pylist()[0];break
                remaining-=n
            else:raise IndexError('Audio row outside publisher shard')
            self.last=key
        if reference.get('field')=='question_audio':return self.value['question_audio']['bytes']
        return self.value['sessions'][reference['session_index']]['turns'][reference['turn_index']]['audio']['bytes']


class Frontend:
    def __init__(self,backend,store,output,identity,allow_new=True):
        self.backend=backend;self.store=store;self.output=Path(output);self.identity=identity;self.records={};self.allow_new=allow_new
        contract=self.output/'contract.json'
        if contract.exists() and load(contract)!=identity:raise ValueError('ASR/speaker cache runtime changed')
        if (self.output/'items').exists():
            for path in (self.output/'items').glob('*.json'):
                r=load(path)
                if r['origin']!=backend.evidence_origin or r['key'] in self.records:raise ValueError('Cache origin/duplicate mismatch')
                self.records[r['key']]=r
        save(contract,identity)

    def acquire(self,reference,info=None):
        trace=os.environ.get('SPEECHLAB_TRACE_ACQUISITION')=='1'
        def phase(name,sha):
            if trace:print('AUDIO_ACQUISITION_PHASE',json.dumps({'phase':name,'audio_sha256':sha}),flush=True)
        expected=(info or {}).get('sha256')
        # A saved manifest supplies content IDs. Missing IDs require a source read.
        raw=None
        if not expected:raw=self.store.bytes(reference);expected=hashlib.sha256(raw).hexdigest()
        key=signature({'audio':expected,'runtime':self.identity})
        if key in self.records:return self.records[key],True
        if not self.allow_new:raise FileNotFoundError('Frozen frontend acquisition absent; run public_asr first')
        phase('READ_SOURCE',expected);raw=raw if raw is not None else self.store.bytes(reference)
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Audio differs from prepared publisher input')
        with tempfile.TemporaryDirectory(dir=self.output) as temp:
            path=Path(temp)/'source.wav';path.write_bytes(raw);began=time.perf_counter();error=None
            try:
                phase('ASR_BEGIN',expected)
                asr=self.backend.transcribe(str(path))
                if trace:self.backend.sync()
                phase('ASR_DONE',expected)
                if not isinstance(asr.get('text'),str):raise ValueError('ASR missing text')
                phase('SPEAKER_BEGIN',expected)
                embedding=self.backend.embed(str(path)) if self.identity.get('speaker_enabled') else None
                phase('SPEAKER_DONE',expected)
            except (RuntimeError,ValueError,TimeoutError) as exc:asr={'text':'','words':[]};embedding=None;error=type(exc).__name__+': '+str(exc)
            self.backend.sync();elapsed=(time.perf_counter()-began)*1000
        record={'key':key,'audio_sha256':expected,'source_reference':reference,'asr':asr,'embedding':embedding,'error':error,'acquisition_ms':elapsed,'origin':self.backend.evidence_origin,'runtime':self.identity,
                'source_io':'isolated_cpu_parquet_v1' if 'parquet' in reference and getattr(self.store,'isolate_parquet',False) else 'path_or_inprocess'}
        self.records[key]=record;save(self.output/'items'/(key+'.json'),record)
        return record,False


def speaker_assign(vector,bank,threshold):
    if vector is None:return 'SPEAKER_UNKNOWN'
    if not vector or any(not isinstance(x,(int,float)) or not math.isfinite(x) for x in vector):raise ValueError('Invalid speaker vector')
    norm=math.sqrt(sum(x*x for x in vector))
    if norm<=0:raise ValueError('Zero speaker vector')
    v=[x/norm for x in vector]
    if any(len(b)!=len(v) for b in bank):raise ValueError('Speaker dimension mismatch')
    similarities=[sum(a*b for a,b in zip(v,item)) for item in bank]
    if similarities and max(similarities)>=threshold:index=max(range(len(bank)),key=lambda i:similarities[i])
    else:index=len(bank);bank.append(v)
    # Frozen prototypes: order is observed chronology, never gold identity.
    return 'SPEAKER_'+str(index+1).zfill(2)


def render_frontend(view,frontend,threshold=.65,reference=None,speakers=True):
    documents=[];bank=[];hits=0;acquired_ms=0.;failures=[];utterances=[]
    for doc in view['documents']:
        d={k:v for k,v in doc.items() if k!='audio_turns'}
        if doc.get('audio_turns'):
            parts=[];vectors=[]
            for index,turn in enumerate(doc['audio_turns']):
                if turn['role']=='assistant':parts.append('assistant: '+turn['text']);continue
                record,hit=frontend.acquire(turn['audio_reference'],turn.get('audio_info'));hits+=hit;acquired_ms+=0 if hit else record['acquisition_ms']
                if record['error']:failures.append(record['error'])
                tag=speaker_assign(record['embedding'],bank,threshold) if speakers else 'user';vectors.append((tag,record['embedding']))
                text=record['asr']['text']
                if reference is not None:text=reference[doc['session_id']][index]['text']
                parts.append(tag+': '+text);utterances.append({'record_id':doc['id'],'turn_index':index,'text':text,'speaker':tag,'asr':record['asr']})
            d['text']='\n'.join(parts);d['speaker_tags']=sorted({tag for tag,_ in vectors}) if speakers else []
        documents.append(d)
    query=view['query'];query_speaker=None;asr=None
    if query.get('audio_reference'):
        record,hit=frontend.acquire(query['audio_reference'],query.get('audio_info'));hits+=hit;acquired_ms+=0 if hit else record['acquisition_ms'];asr=record['asr'];text=asr['text']
        query_speaker=speaker_assign(record['embedding'],bank,threshold) if speakers else None
        if record['error']:failures.append(record['error'])
    else:text=query['text']
    return {'query':text,'query_timestamp':query.get('timestamp'),'query_speaker':query_speaker,'query_asr':asr,'documents':documents,'utterances':utterances,'frontend_cache_hits':hits,'frontend_new_acquisition_ms':acquired_ms,'frontend_errors':failures}


def speaker_calibration(records,grid=(.3,.5,.65,.8)):
    if not records or any(r['split']!='development' or r['origin']!='actual_run' or not r.get('embedding') for r in records):raise ValueError('Actual AMI development speaker acquisitions only')
    examples=[]
    for i,a in enumerate(records):
        for b in records[i+1:]:
            if a['source_session_id']==b['source_session_id']:continue
            x=a['embedding'];y=b['embedding'];cos=sum(p*q for p,q in zip(x,y))/max(math.sqrt(sum(p*p for p in x)*sum(q*q for q in y)),1e-12)
            examples.append((cos,a['global_person_id']==b['global_person_id']))
    if not any(y for _,y in examples) or not any(not y for _,y in examples):raise ValueError('Both same/different held-session development pairs required')
    def loss(t):return .5*sum(s<t for s,y in examples if y)/sum(y for _,y in examples)+.5*sum(s>=t for s,y in examples if not y)/sum(not y for _,y in examples)
    best=min(grid,key=lambda t:(loss(t),t))
    return {'threshold':best,'selection_split':'development','pairs_are_not_independent_people':True,'development_balanced_error':loss(best),'test_used':False}


class AcquisitionBackend:
    evidence_origin='actual_run'
    def __init__(self,config,policy):
        from .runtime import require_a100
        require_a100(policy)
        import torch
        if torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name(0):raise PermissionError('Allocated single A100 only')
        from faster_whisper import WhisperModel
        self.torch=torch;self.asr=WhisperModel(config['asr_path'],device='cuda',compute_type='float16',local_files_only=True)
        self.speaker=None
        if config.get('speaker_enabled'):
            from speechbrain.inference.speaker import SpeakerRecognition
            folder=Path(config['speaker_path']).resolve()
            self.speaker=SpeakerRecognition.from_hparams(source=str(folder),savedir=str(Path(config['results_root'])/'speaker_runtime'),overrides={'pretrained_path':str(folder)},run_opts={'device':'cuda:0'})
    def sync(self):self.torch.cuda.synchronize(0)
    def transcribe(self,path):
        segments,_=self.asr.transcribe(path,language='en',beam_size=5,word_timestamps=True,vad_filter=True,condition_on_previous_text=False,temperature=0)
        segments=list(segments)
        return {'text':' '.join(x.text.strip() for x in segments),'words':[{'text':w.word,'probability':float(w.probability)} for s in segments for w in (s.words or [])]}
    def embed(self,path):
        if self.speaker is None:return None
        import math,numpy as np,soundfile as sf
        from scipy.signal import resample_poly
        x,rate=sf.read(path,dtype='float32');g=math.gcd(rate,16000);x=resample_poly(x,16000//g,rate//g)
        with self.torch.inference_mode():v=self.speaker.encode_batch(self.torch.from_numpy(np.asarray(x)).unsqueeze(0).to('cuda:0'))
        return v.detach().cpu().reshape(-1).tolist()
