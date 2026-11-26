"""Actual SONAR, Qwen rewriting and entity-correction implementations (lazy models)."""
import json
import math
import time
from difflib import SequenceMatcher
from .resources import require_execution
from .backends import OpenAIResponder,EmbeddingBridge

CORRECTION_SYSTEM='Correct the observed entity using only the supplied candidates. Return exactly one candidate entity or UNKNOWN, with no explanation.'


def correction_prompt(row):
    return 'Correct only the entity. Choose from candidates or output UNKNOWN.\nObserved: '+row['observed']+'\nCandidates: '+json.dumps(row['candidate_entities'])+'\nEntity:'


class SonarEncoder:
    def __init__(self,device='cuda:0',speech_encoder='sonar_speech_encoder_eng',text_encoder='text_sonar_basic_encoder',language='eng_Latn'):
        require_execution()
        import torch
        from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
        from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
        self.torch=torch;self.device=torch.device(device);self.language=language
        dtype=torch.float16 if self.device.type=='cuda' else torch.float32
        self.text=TextToEmbeddingModelPipeline(encoder=text_encoder,tokenizer=text_encoder,device=self.device,dtype=dtype)
        self.speech=SpeechToEmbeddingModelPipeline(encoder=speech_encoder,device=self.device,fbank_dtype=dtype)
        self.space='SONAR:'+text_encoder+':'+speech_encoder

    def _sync(self):
        if self.device.type=='cuda':self.torch.cuda.synchronize(self.device)

    def encode_text(self,texts):
        self._sync();t=time.perf_counter()
        with self.torch.inference_mode():out=self.text.predict(list(texts),source_lang=self.language)
        self._sync();return out.detach().float().cpu().numpy(),(time.perf_counter()-t)*1000

    def encode_audio(self,paths):
        import soundfile as sf
        import numpy as np
        from scipy.signal import resample_poly
        arrays=[]
        for path in paths:
            audio,rate=sf.read(path,dtype='float32',always_2d=True)
            if audio.shape[1]!=1:raise ValueError('Audio manifest must select a speaker channel before encoding')
            audio=audio[:,0]
            if rate!=16000:
                g=math.gcd(rate,16000);audio=resample_poly(audio,16000//g,rate//g).astype(np.float32)
            arrays.append(self.torch.from_numpy(audio).unsqueeze(0))
        self._sync();t=time.perf_counter()
        with self.torch.inference_mode():out=self.speech.predict(arrays)
        self._sync();return out.detach().float().cpu().numpy(),(time.perf_counter()-t)*1000


class BridgeEncoder:
    def __init__(self,url,space):
        require_execution();self.bridge=EmbeddingBridge(url,space);self.space=space
    def encode_text(self,texts):
        import numpy as np
        t=time.perf_counter();v=self.bridge.encode(texts=list(texts));return np.asarray(v,dtype=float),(time.perf_counter()-t)*1000
    def encode_audio(self,paths):
        import numpy as np
        values=[];t=time.perf_counter()
        for path in paths:
            x=self.bridge.encode(audio_path=path)
            if len(x)!=1:raise ValueError('Bridge must return one embedding for one audio')
            values.append(x[0])
        return np.asarray(values,dtype=float),(time.perf_counter()-t)*1000


def make_encoder(config):
    require_execution()
    if config['backend']=='sonar':return SonarEncoder(**{k:v for k,v in config.items() if k!='backend'})
    if config['backend']=='http':return BridgeEncoder(config['url'],config['space'])
    raise ValueError('Unknown shared encoder backend')


class QueryRewriter:
    def __init__(self,url,model):
        self.client=OpenAIResponder(url,model,max_tokens=96,raw_user=True,
            system_prompt='Return only one concise search query. Preserve uncertain identifiers and use the supplied ASR alternatives. Do not answer the question or invent facts.')
    def rewrite(self,query,hypotheses):
        require_execution();r=self.client._answer(json.dumps({'asr_text':query,'asr_hypotheses':hypotheses},ensure_ascii=False),[])
        return {'query':r['text'].strip(),'llm_calls':r['llm_calls'],'timing':r}


class LocalEntityModel:
    def __init__(self,model,adapter=None,device='cuda:0'):
        require_execution()
        import torch
        from transformers import AutoModelForCausalLM,AutoTokenizer
        self.torch=torch;self.device=torch.device(device)
        self.tokenizer=AutoTokenizer.from_pretrained(adapter or model,trust_remote_code=False)
        dtype=torch.float16 if self.device.type=='cuda' else torch.float32
        self.model=AutoModelForCausalLM.from_pretrained(model,torch_dtype=dtype,trust_remote_code=False).to(self.device)
        if adapter:
            from peft import PeftModel
            self.model=PeftModel.from_pretrained(self.model,adapter)
        self.model.eval();self.name=adapter or model
    def predict(self,row):
        text=self.tokenizer.apply_chat_template([{'role':'system','content':CORRECTION_SYSTEM},{'role':'user','content':correction_prompt(row)}],tokenize=False,add_generation_prompt=True)
        inputs=self.tokenizer(text,return_tensors='pt',add_special_tokens=False).to(self.device)
        if self.device.type=='cuda':self.torch.cuda.synchronize(self.device)
        start=time.perf_counter()
        with self.torch.inference_mode():
            out=self.model.generate(**inputs,max_new_tokens=24,do_sample=False,return_dict_in_generate=True,output_scores=True)
        if self.device.type=='cuda':self.torch.cuda.synchronize(self.device)
        suffix=out.sequences[0,inputs['input_ids'].shape[1]:]
        predicted=self.tokenizer.decode(suffix,skip_special_tokens=True).strip()
        scores=self.model.compute_transition_scores(out.sequences,out.scores,normalize_logits=True)
        confidence=float(scores.exp().mean().cpu()) if scores.numel() else 0.
        return {'prediction':predicted,'confidence':confidence,'confidence_kind':'mean_generated_token_probability_uncalibrated','total_ms':(time.perf_counter()-start)*1000,'llm_calls':1,'backend':self.name}


class RemoteEntityModel:
    def __init__(self,url,model):
        self.client=OpenAIResponder(url,model,max_tokens=24,system_prompt=CORRECTION_SYSTEM,raw_user=True);self.name=model
    def predict(self,row):
        require_execution();r=self.client._answer(correction_prompt(row),[])
        return {'prediction':r['text'].strip(),'confidence':None,'confidence_kind':'unavailable','total_ms':r['request_to_complete_ms'],'llm_calls':r['llm_calls'],'backend':self.name}


class ModelCorrector:
    def __init__(self,model,entities,max_candidates=16):
        self.model=model;self.entities=sorted(set(entities));self.max_candidates=max_candidates
    def correct(self,observed,context=None):
        # Customer memory influences candidate priority, never supplies a test target.
        remembered={str(v) for d in context or [] for v in (d.entities or {}).values()}
        pool=set(self.entities)|remembered
        candidates=sorted(pool,key=lambda e:(e not in remembered,-SequenceMatcher(None,observed.casefold(),e.casefold()).ratio(),e))[:self.max_candidates]
        r=self.model.predict({'observed':observed,'candidate_entities':candidates})
        prediction=r['prediction'];valid=prediction in candidates or prediction=='UNKNOWN'
        return {**r,'entity':prediction if valid and prediction!='UNKNOWN' else None,'changed':valid and prediction not in {'UNKNOWN',observed},'abstained':not valid or prediction=='UNKNOWN','valid_output':valid,'candidates':candidates}


def make_corrector(config,entities):
    if config['backend']=='lexical':
        from .core import EntityCorrector
        return EntityCorrector(entities,config.get('threshold',.72),config.get('margin',.08))
    if config['backend'] in {'prompt','lora_served'}:model=RemoteEntityModel(config['url'],config['model'])
    elif config['backend']=='lora_local':model=LocalEntityModel(config['model'],config['adapter'],config.get('device','cuda:0'))
    else:raise ValueError('Unknown correction backend')
    return ModelCorrector(model,entities,config.get('max_candidates',16))
