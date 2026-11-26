"""Offline A100 adapters. Construction is forbidden until explicit execution release."""
import importlib.metadata
import os
from contextlib import nullcontext
from pathlib import Path
from .io_utils import load


def require_a100(policy_path, env=None):
    env=os.environ if env is None else env;p=load(policy_path)
    if p.get('gpu_execution')!='released_by_user' or p.get('authorized_targets',{}).get('bscc_a100') is not True:
        raise PermissionError('Deployment paused; explicit BSCC execution release required')
    if env.get('SPEECHLAB_COMPUTE_TARGET')!='bscc_a100' or not env.get('SLURM_JOB_ID') or env.get('SLURM_JOB_PARTITION')!='gpu':raise PermissionError('Verified BSCC Slurm gpu allocation required')
    visible=env.get('CUDA_VISIBLE_DEVICES','').split(',')
    if len(visible)!=1 or not visible[0] or visible[0]=='-1':raise PermissionError('Exactly one allocated GPU required')
    return p


class CausalGenerator:
    evidence_origin='actual_run'

    def __init__(self,config,policy_path):
        require_a100(policy_path)
        if not config.get('model_revision') or config['model_revision'].startswith('__'):raise ValueError('Verified exact model revision required')
        if not Path(config['model_path']).is_dir():raise FileNotFoundError('Offline model directory missing')
        import torch
        if torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name(0):raise PermissionError('Only allocated single A100 supported; 3080 forbidden')
        from transformers import AutoModelForCausalLM,AutoTokenizer
        for key in ['model_path']:
            if not Path(config[key]).is_dir():raise FileNotFoundError('Offline model directory missing: '+key)
        self.torch=torch;self.device='cuda:0'
        self.use_cache=config.get('use_kv_cache',False)
        if not isinstance(self.use_cache,bool):raise ValueError('Explicit boolean KV cache setting required')
        self.tokenizer=AutoTokenizer.from_pretrained(config['model_path'],local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForCausalLM.from_pretrained(config['model_path'],local_files_only=True,trust_remote_code=False,torch_dtype=torch.float16).to(self.device)
        self.adapter=config.get('adapter_path')
        if self.adapter:
            from peft import PeftModel
            if not Path(self.adapter).is_dir():raise FileNotFoundError('Adapter missing')
            self.model=PeftModel.from_pretrained(self.model,self.adapter,local_files_only=True,is_trainable=False)
        self.model.eval()
        self.metadata={'model_path':config['model_path'],'adapter_path':self.adapter,'model_revision':config['model_revision'],
                       'versions':{n:importlib.metadata.version(n) for n in ['torch','transformers','peft']},'gpu':torch.cuda.get_device_name(0)}
        self.metadata['use_kv_cache']=self.use_cache
        self.batch_size=config.get('inference_batch_size',1)
        if isinstance(self.batch_size,bool) or not isinstance(self.batch_size,int) or not 1<=self.batch_size<=8:raise ValueError('Batch size must be an integer from1to8')
        self.metadata['inference_batch_size']=self.batch_size
        if self.batch_size>1:
            self.tokenizer.padding_side='left'
            if self.tokenizer.pad_token_id is None:self.tokenizer.pad_token=self.tokenizer.eos_token
        # Fixed synthetic warmup, never a held-out outcome; each real generation is fresh.
        self.generate([{'role':'user','content':'Return UNKNOWN.'}],2,'reader')

    def sync(self):self.torch.cuda.synchronize(0)

    def generate(self,messages,max_new_tokens,role,*,force_max_tokens=False):
        text=self.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(text,return_tensors='pt',add_special_tokens=False).to(self.device)
        inputs={k:v for k,v in inputs.items() if k in {'input_ids','attention_mask'}}
        # Adapter is used only for the corrector. Reader and prompt control are the same base.
        ctx=self.model.disable_adapter() if self.adapter and role!='corrector' else nullcontext()
        extra={'min_new_tokens':max_new_tokens} if force_max_tokens else {}
        with ctx,self.torch.inference_mode():
            result=self.model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,use_cache=getattr(self,'use_cache',False),pad_token_id=self.tokenizer.eos_token_id,**extra)
        self.last_generation={'input_tokens':inputs['input_ids'].shape[1],'output_tokens':result.shape[1]-inputs['input_ids'].shape[1]}
        return self.tokenizer.decode(result[0,inputs['input_ids'].shape[1]:],skip_special_tokens=True)

    def generate_batch(self,messages,max_new_tokens,role,*,force_max_tokens=False):
        if not messages or len(messages)>self.batch_size:raise ValueError('Batch exceeds frozen maximum')
        texts=[self.tokenizer.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
        inputs=self.tokenizer(texts,return_tensors='pt',padding=True,add_special_tokens=False).to(self.device)
        inputs={k:v for k,v in inputs.items() if k in {'input_ids','attention_mask'}}
        lengths=inputs['attention_mask'].sum(dim=1).tolist();prefix=inputs['input_ids'].shape[1]
        ctx=self.model.disable_adapter() if self.adapter and role!='corrector' else nullcontext()
        extra={'min_new_tokens':max_new_tokens} if force_max_tokens else {}
        with ctx,self.torch.inference_mode():
            result=self.model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False,use_cache=self.use_cache,pad_token_id=self.tokenizer.pad_token_id,**extra)
        self.last_batch_generation={'input_tokens':lengths,'output_tokens':result.shape[1]-prefix,'batch_size':len(messages)}
        return self.tokenizer.batch_decode(result[:,prefix:],skip_special_tokens=True)


class OfflineBackend(CausalGenerator):
    def __init__(self,config,policy_path):
        require_a100(policy_path)
        if not Path(config['asr_path']).is_dir() or not config.get('asr_revision') or config['asr_revision'].startswith('__'):raise ValueError('Verified offline ASR asset/revision required')
        super().__init__(config,policy_path)
        from faster_whisper import WhisperModel
        if not Path(config['asr_path']).is_dir() or not config.get('asr_revision') or config['asr_revision'].startswith('__'):raise ValueError('Verified offline ASR asset/revision required')
        self.asr=WhisperModel(config['asr_path'],device='cuda',device_index=0,compute_type='float16',local_files_only=True)
        self.metadata.update(asr_path=config['asr_path'],asr_revision=config['asr_revision'])
        self.metadata['versions']['faster-whisper']=importlib.metadata.version('faster-whisper')
        import tempfile,math
        from speechlab.audio import write_pcm_wav,pcm_bytes
        # A fixed synthetic waveform warms ASR without evaluating a test case.
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'warmup.wav';write_pcm_wav(path,pcm_bytes([1000*math.sin(2*math.pi*440*i/8000) for i in range(8000)]))
            segments,_=self.asr.transcribe(str(path),language='en',beam_size=5,word_timestamps=True,vad_filter=False,condition_on_previous_text=False,temperature=0)
            list(segments)

    def transcribe(self,path):
        segments,info=self.asr.transcribe(path,language='en',beam_size=5,word_timestamps=True,vad_filter=True,condition_on_previous_text=False,temperature=0)
        segments=list(segments)
        return {'text':' '.join(s.text.strip() for s in segments),'words':[{'text':w.word,'probability':float(w.probability),'start':float(w.start),'end':float(w.end)} for s in segments for w in (s.words or [])], 'language':info.language}
