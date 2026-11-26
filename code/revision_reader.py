"""Additive matched reader/format execution; raw generations are never repaired."""
import argparse, gc, json, time
from collections import defaultdict
from pathlib import Path
from .io_utils import load, save, rows
from .runtime import CausalGenerator
from .public_metrics import parse_response

SCHEMA={'type':'object','properties':{'answer':{'type':'string'},'abstained':{'type':'boolean'},'citations':{'type':'array','items':{'type':'string'}}},'required':['answer','abstained','citations'],'additionalProperties':False}

def batches(inputs, size=4):
    """Keep each question's fixed arm cohorts identical across mode and replay."""
    groups={}
    for r in inputs:
        groups.setdefault((r['dataset'],r['id']),[]).append(r)
    for group in groups.values():
        for i in range(0,len(group),size):yield group[i:i+size]

def validate_inputs(inputs,contract,labels):
    ids=contract['case_ids'];dataset='lsprobe' if contract.get('synthetic_assigned_codes') else 'voxmem'
    if len(set(ids))!=len(ids) or set(labels)!=set(ids):raise ValueError('Declared case/label population mismatch')
    if dataset=='voxmem':
        if len(ids)!=379 or len(contract['answerable_ids'])!=321:raise ValueError('Frozen379/321 Vox population required')
        arms=['p00','p10','p01','p11','p_shuffle','p_rename','p_no_history']
        expected={(dataset,q,a) for q in ids for a in arms}|{(dataset,q,a) for q in contract['answerable_ids'] for a in ['oracle_evidence_asr','oracle_evidence_reference']}
    else:expected={(dataset,q,a) for q in ids for a in ['neutral','inferred','shuffle','rename','true_tag_oracle','gold_record_oracle']}
    actual=[(r['dataset'],r['id'],r['arm']) for r in inputs]
    if len(set(actual))!=len(actual) or set(actual)!=expected or len(inputs)!=contract['inputs']:raise ValueError('Missing, foreign or duplicate planned input cells')
    if not set(contract['probe_ids'])<=set(ids):raise ValueError('Replay case outside population')
    return expected

class Reader(CausalGenerator):
    def __init__(self, config, policy):
        super().__init__(config,policy)
        from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
        self.enforcer_data=build_token_enforcer_tokenizer_data(self.tokenizer)

    def respond(self, messages, mode, limit=192):
        if mode=='free':return self.generate_batch(messages,limit,'reader')
        if mode!='json':raise ValueError('Unknown generation mode')
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        texts=[self.tokenizer.apply_chat_template(m,tokenize=False,add_generation_prompt=True) for m in messages]
        tokenized=self.tokenizer(texts,return_tensors='pt',padding=True,add_special_tokens=False).to(self.device)
        tokenized={k:v for k,v in tokenized.items() if k in {'input_ids','attention_mask'}}
        prefix=tokenized['input_ids'].shape[1]
        fn=build_transformers_prefix_allowed_tokens_fn(self.enforcer_data,JsonSchemaParser(SCHEMA))
        with self.torch.inference_mode():
            output=self.model.generate(**tokenized,max_new_tokens=limit,do_sample=False,use_cache=True,
                pad_token_id=self.tokenizer.pad_token_id,prefix_allowed_tokens_fn=fn)
        return self.tokenizer.batch_decode(output[:,prefix:],skip_special_tokens=True)

def execute(config, prepared, destination, model_key, policy, pilot=False):
    dest=Path(destination)
    if dest.exists():raise ValueError('Fresh execution destination required; no implicit resume')
    inputs=rows(Path(prepared)/'inputs.jsonl');contract=load(Path(prepared)/'contract.json')
    labels={r['id']:r for r in rows(Path(prepared)/'labels.jsonl')}
    validate_inputs(inputs,contract,labels)
    model=next(m for m in config['models'] if m['key']==model_key)
    if pilot:
        ids=set(contract['probe_ids'])
        inputs=[r for r in inputs if r['id'] in ids]
    dest.mkdir(parents=True)
    save(dest/'contract.json',{'config':config,'prepared_contract':contract,'model':model,'pilot':pilot,'actual_run':True,'inference_adapter':None})
    loading=time.perf_counter();reader=Reader({**model,'use_kv_cache':True,'inference_batch_size':4},policy);load_seconds=time.perf_counter()-loading
    save(dest/'backend.json',reader.metadata)
    cohorts=list(batches(inputs));t0=time.perf_counter();counts=defaultdict(int);repeat=[]
    probes=set(contract['probe_ids']);mismatches=[]
    with (dest/'predictions.jsonl').open('x',encoding='utf-8',buffering=1) as stream:
        for mode in ['free','json']:
            for batch in cohorts:
                before=time.perf_counter();reader.sync()
                raw=reader.respond([r['messages'] for r in batch],mode);reader.sync()
                elapsed=time.perf_counter()-before
                if len(raw)!=len(batch):raise RuntimeError('Incomplete batch')
                for r,text in zip(batch,raw):
                    out={'id':r['id'],'dataset':r['dataset'],'arm':r['arm'],'mode':mode,'model':model_key,
                         'raw':text,'parsed':parse_response(text),'selected_ids':r['selected_ids'],
                         'batch_seconds':elapsed,'batch_size':len(batch),'origin':'actual_run'}
                    stream.write(json.dumps(out,ensure_ascii=False,allow_nan=False)+'\n');counts[mode]+=1
                if batch[0]['id'] in probes:repeat.append((mode,batch,raw))
                print(json.dumps({'stage':'reader','model':model_key,'mode':mode,'done':counts[mode],'planned_per_mode':len(inputs),'seconds':round(time.perf_counter()-t0,2)}),flush=True)
    first_pass_seconds=time.perf_counter()-t0;replay_start=time.perf_counter()
    from .revision_analysis import endpoints
    for mode,batch,first in repeat:
        second=reader.respond([r['messages'] for r in batch],mode)
        if len(second)!=len(batch):raise RuntimeError('Incomplete replay batch')
        for r,a,b in zip(batch,first,second):
            mismatches.append({'id':r['id'],'dataset':r['dataset'],'arm':r['arm'],'mode':mode,'first':a,'repeat':b,
                'raw_equal':a==b,'parsed_equal':parse_response(a)==parse_response(b),
                'endpoint_equal':endpoints(a,labels[r['id']],r['dataset'])==endpoints(b,labels[r['id']],r['dataset'])})
    from .io_utils import write_rows
    write_rows(dest/'replay.jsonl',mismatches)
    expected_replays=sum(len(batch) for _,batch,_ in repeat)
    if len(mismatches)!=expected_replays:raise RuntimeError('Incomplete replay rows')
    report={'actual_run':True,'pilot':pilot,'counts':dict(counts),'expected_per_mode':len(inputs),'seconds':time.perf_counter()-t0,
            'model_load_seconds':load_seconds,'first_pass_seconds':first_pass_seconds,'replay_seconds':time.perf_counter()-replay_start,
            'replays':len(mismatches),'raw_mismatches':sum(not x['raw_equal'] for x in mismatches),
            'parsed_mismatches':sum(not x['parsed_equal'] for x in mismatches),'endpoint_mismatches':sum(not x['endpoint_equal'] for x in mismatches),'old_replay_gate_remains_failed':True}
    if set(counts)!={'free','json'} or any(n!=len(inputs) for n in counts.values()):raise RuntimeError('Reader completeness failure')
    save(dest/'complete.json',report);del reader;gc.collect()
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--prepared',required=True);p.add_argument('--destination',required=True);p.add_argument('--model',required=True);p.add_argument('--policy',default='.aris/resource_policy.json');p.add_argument('--pilot',action='store_true');a=p.parse_args()
    print(json.dumps(execute(load(a.config),a.prepared,a.destination,a.model,a.policy,a.pilot)))

if __name__=='__main__':main()
