"""Separate timed XGrammar/8-batch profile; old LMFE pilots stay immutable."""
import gc,json,time,importlib.metadata
from pathlib import Path
from collections import defaultdict
from .io_utils import load,save,rows,write_rows
from .runtime import CausalGenerator
from .revision_reader import SCHEMA,batches,validate_inputs
from .revision_analysis import endpoints
from .public_metrics import parse_response

class FastReader(CausalGenerator):
    def __init__(self,config,policy):
        super().__init__(config,policy)
        import xgrammar as xgr
        from .revision_native_mask import NativeLogitsProcessor
        self.processor_class=NativeLogitsProcessor
        info=xgr.TokenizerInfo.from_huggingface(self.tokenizer,vocab_size=self.model.config.vocab_size)
        self.compiled=xgr.GrammarCompiler(info,max_threads=4).compile_json_schema(json.dumps(SCHEMA))
        self.metadata.update(grammar_backend='xgrammar',xgrammar_version=importlib.metadata.version('xgrammar'),mask_backend='torch_native',execution_profile='native_xgrammar_batch8_v1')

    def respond(self,messages,mode):
        if mode=='free':return self.generate_batch(messages,192,'reader')
        if mode!='json':raise ValueError('Unknown generation mode')
        texts=[self.tokenizer.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
        inputs=self.tokenizer(texts,return_tensors='pt',padding=True,add_special_tokens=False).to(self.device)
        inputs={k:v for k,v in inputs.items() if k in {'input_ids','attention_mask'}};prefix=inputs['input_ids'].shape[1]
        with self.torch.inference_mode():
            output=self.model.generate(**inputs,max_new_tokens=192,do_sample=False,use_cache=True,pad_token_id=self.tokenizer.pad_token_id,logits_processor=[self.processor_class(self.compiled)])
        return self.tokenizer.batch_decode(output[:,prefix:],skip_special_tokens=True)

def execute(config,prepared,destination,model_key,policy,pilot=False):
    prepared=Path(prepared);dest=Path(destination)
    if dest.exists():raise ValueError('Fresh profile output required')
    inputs=rows(prepared/'inputs.jsonl');contract=load(prepared/'contract.json');labels={r['id']:r for r in rows(prepared/'labels.jsonl')}
    validate_inputs(inputs,contract,labels)
    if pilot:inputs=[r for r in inputs if r['id'] in set(contract['probe_ids'])]
    model=next(m for m in config['models'] if m['key']==model_key);dest.mkdir(parents=True)
    save(dest/'contract.json',{'config':config,'prepared_contract':contract,'model':model,'pilot':pilot,'actual_run':True,'execution_profile':'native_xgrammar_batch8_v1','inference_adapter':None})
    before=time.perf_counter();reader=FastReader({**model,'use_kv_cache':True,'inference_batch_size':8},policy);load_seconds=time.perf_counter()-before
    save(dest/'backend.json',reader.metadata);cohorts=list(batches(inputs,8));counts=defaultdict(int);repeat=[];probes=set(contract['probe_ids']);start=time.perf_counter()
    with (dest/'predictions.jsonl').open('x',encoding='utf-8',buffering=1) as stream:
        for mode in ['free','json']:
            for batch in cohorts:
                reader.sync();before=time.perf_counter();raw=reader.respond([r['messages'] for r in batch],mode);reader.sync();seconds=time.perf_counter()-before
                if len(raw)!=len(batch):raise RuntimeError('Incomplete actual generation batch')
                for r,text in zip(batch,raw):
                    row={'id':r['id'],'dataset':r['dataset'],'arm':r['arm'],'mode':mode,'model':model_key,'raw':text,'parsed':parse_response(text),'selected_ids':r['selected_ids'],'batch_seconds':seconds,'batch_size':len(batch),'origin':'actual_run','execution_profile':'native_xgrammar_batch8_v1'}
                    stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n');counts[mode]+=1
                if batch[0]['id'] in probes:repeat.append((mode,batch,raw))
                print(json.dumps({'stage':'reader_fast','model':model_key,'mode':mode,'done':counts[mode],'planned_per_mode':len(inputs),'seconds':round(time.perf_counter()-start,2)}),flush=True)
    first_pass_seconds=time.perf_counter()-start;before=time.perf_counter();replays=[]
    for mode,batch,first in repeat:
        second=reader.respond([r['messages'] for r in batch],mode)
        if len(second)!=len(batch):raise RuntimeError('Incomplete new-profile replay')
        for r,a,b in zip(batch,first,second):replays.append({'id':r['id'],'dataset':r['dataset'],'arm':r['arm'],'mode':mode,'first':a,'repeat':b,'raw_equal':a==b,'parsed_equal':parse_response(a)==parse_response(b),'endpoint_equal':endpoints(a,labels[r['id']],r['dataset'])==endpoints(b,labels[r['id']],r['dataset'])})
    replay_seconds=time.perf_counter()-before
    if len(replays)!=sum(len(b) for _,b,_ in repeat) or set(counts)!={'free','json'} or any(n!=len(inputs) for n in counts.values()):raise RuntimeError('Incomplete planned population/replays')
    write_rows(dest/'replay.jsonl',replays)
    report={'actual_run':True,'pilot':pilot,'counts':dict(counts),'expected_per_mode':len(inputs),'seconds':time.perf_counter()-start,'model_load_seconds':load_seconds,'first_pass_seconds':first_pass_seconds,'replay_seconds':replay_seconds,'replays':len(replays),'raw_mismatches':sum(not r['raw_equal'] for r in replays),'parsed_mismatches':sum(not r['parsed_equal'] for r in replays),'endpoint_mismatches':sum(not r['endpoint_equal'] for r in replays),'old_replay_gate_remains_failed':True,'execution_profile':'native_xgrammar_batch8_v1'}
    save(dest/'complete.json',report);del reader;gc.collect()
    import torch
    torch.cuda.empty_cache();return report
