"""New-interface LoRA: real optimization, atomic resume and held-out evaluation."""
import copy
import json
import math
import random
import time
from pathlib import Path
from .collection import correction_messages
from .io_utils import load,save,write_rows,rows as read_rows
from .paired_audit import percentile,bootstrap_groups,mean

DEFAULTS={'rank':8,'alpha':16,'dropout':.05,'lr':2e-4,'steps':300,'accumulation':8,'max_length':1024,'save_every':50,'eval_every':50,'seed':42}


def convert_synthetic(training,development,test):
    """Explicit legacy adapter. Text-only rule labels remain rule labels."""
    output={}
    for split,examples in [('train',training),('development',development),('test',test)]:
        output[split]=[{'id':r['id'],'group_id':r['source_entity'],'split':split,'source_entity':r['source_entity'],
                        'asr_text':r['observed'],'observed':r['observed'],'candidate_entities':r['candidate_entities'],'target_entity':r['target_entity'],
                        'label_provenance':'legacy generated correction example; no actual ASR transcript','label_type':'rule_based_synthetic'} for r in examples]
    audit=audit_data(output['train'],output['development'],output['test'])
    return output,{'scope':'rule_based_synthetic_text_only','split_audit':audit,'human_acoustic_labels':False}


def audit_data(train,development,test=None,shared_catalogue=(),allow_fixtures=False):
    splits={'train':train,'development':development}
    if test is not None:splits['test']=test
    seen={};groups={};pools={};sources={}
    for split,rows in splits.items():
        if not rows:raise ValueError('Empty correction split')
        pools[split]=set();sources[split]=set()
        for r in rows:
            if r.get('split')!=split or r['id'] in seen:raise ValueError('Correction split/ID mismatch')
            seen[r['id']]=split
            if r['group_id'] in groups and groups[r['group_id']]!=split:raise ValueError('Correction source group crosses splits')
            groups[r['group_id']]=split
            allowed={'human_verified_binding','rule_based_synthetic'}|({'software_fixture'} if allow_fixtures else set())
            if not r.get('source_entity') or not r.get('label_provenance') or r.get('label_type') not in allowed:raise ValueError('Independent label provenance required; fixture labels forbidden')
            if not isinstance(r.get('asr_text'),str) or not isinstance(r.get('observed'),str):raise ValueError('Exact inference prompt fields required')
            if len(r['candidate_entities'])>16 or len(set(r['candidate_entities']))!=len(r['candidate_entities']):raise ValueError('Frozen unique candidate budget required')
            if r['target_entity']!='UNKNOWN' and r['target_entity'] not in r['candidate_entities']:raise ValueError('Target absent from visible candidates')
            pools[split].update(r['candidate_entities']);sources[split].add(r['source_entity'])
    names=list(splits)
    for i,a in enumerate(names):
        for b in names[i+1:]:
            if sources[a]&sources[b] or ((pools[a]|sources[a])&(pools[b]|sources[b]))-set(shared_catalogue):raise ValueError('Correction source/candidate entity leakage')
    if any(sources[s]&set(shared_catalogue) for s in sources if s!='train'):raise ValueError('Held-out source identifiers cannot be in training catalogue')
    return {'rows':{k:len(v) for k,v in splits.items()},'candidate_source_entity_disjoint':True,'test_used_for_gradient':False}


def from_collected(rows,allow_fixtures=False):
    output=[]
    for r in rows:
        if r['action']!='base' or not r.get('asr') or r['case']['task_type']!='prior_required' or not r['case']['eligible']:continue
        if r['evidence_origin']!='actual_run' and not (allow_fixtures and r['evidence_origin']=='software_fixture'):raise ValueError('Real LoRA data cannot be built from fixtures')
        c=r['case'];truth=c['query_binding_gold'];candidates=r['candidates']
        output.append({'id':c['episode_id']+'/'+c['audio']+'/'+c['history'],'group_id':c['group_id'],'split':c['split'],
                       'source_entity':truth,'asr_text':r['asr']['text'],'observed':r['observed_hint'],'candidate_entities':candidates,
                       'target_entity':truth if truth in candidates else 'UNKNOWN','label_provenance':c['annotation_provenance'],'label_type':'human_verified_binding' if r['evidence_origin']=='actual_run' else 'software_fixture'})
    return output


def encode(tokenizer,row,max_length):
    prompt=tokenizer.apply_chat_template(correction_messages(row['asr_text'],row['observed'],row['candidate_entities']),tokenize=False,add_generation_prompt=True)
    x=tokenizer.encode(prompt,add_special_tokens=False);y=tokenizer.encode(row['target_entity'],add_special_tokens=False)+[tokenizer.eos_token_id]
    if not x or tokenizer.eos_token_id is None or len(x)+len(y)>max_length:raise ValueError('Invalid/overlong sequence; no silent truncation')
    return x+y,[-100]*len(x)+y


def attach(model,hp):
    from peft import get_peft_model,LoraConfig
    import torch
    torch.manual_seed(hp.get('seed',42))
    return get_peft_model(model,LoraConfig(r=hp['rank'],lora_alpha=hp['alpha'],lora_dropout=hp['dropout'],target_modules=['q_proj','v_proj'],bias='none',task_type='CAUSAL_LM'))


def train(model,tokenizer,training,development,output,hparams=None,resume=None,base_identity=None,shared_catalogue=(),allow_fixtures=False,task='entity_hint'):
    import torch
    from speechlab.checkpoints import atomic_checkpoint
    hp={**DEFAULTS,**(hparams or {})}
    if any(hp[k]<1 for k in ['rank','steps','accumulation','save_every','eval_every','max_length']) or not math.isfinite(hp['lr']) or hp['lr']<=0 or not 0<=hp['dropout']<1:raise ValueError('Invalid training hyperparameters')
    requested_prompt={'entity_hint':'new_revision_corrector_v1','public_transcript_postcorrection_v1':'public_transcript_postcorrection_v1','librispeech_transcript_postcorrection_v1':'public_transcript_postcorrection_v1'}.get(task)
    if requested_prompt is None:raise ValueError('Unknown adapter task')
    if resume and load(Path(resume)/'contract.json').get('prompt_system')!=requested_prompt:raise ValueError('Resume adapter task differs from requested task')
    if any(r.get('task',task)!=task for r in training+development):raise ValueError('Correction row task differs from requested task')
    if task=='entity_hint':
        audit=audit_data(training,development,shared_catalogue=shared_catalogue,allow_fixtures=allow_fixtures);encoder=encode;prompt_identity='new_revision_corrector_v1'
    elif task=='public_transcript_postcorrection_v1':
        from .public_lora import audit_data as audit_transcripts,encode as encode_transcript
        audit=audit_transcripts(training,development,allow_fixtures=allow_fixtures);encoder=encode_transcript;prompt_identity=task
    elif task=='librispeech_transcript_postcorrection_v1':
        from .revision_adaptation import audit_pairs
        from .public_lora import encode as encode_transcript
        audit=audit_pairs(training,development);encoder=encode_transcript;prompt_identity='public_transcript_postcorrection_v1'
    else:raise ValueError('Unknown adapter task')
    output=Path(output)
    contract={'hparams':hp,'train':training,'development':development,'base_identity':base_identity,'shared_catalogue':list(shared_catalogue),'prompt_system':prompt_identity}
    if not resume and output.exists() and any(output.iterdir()):raise ValueError('Explicit exact-checkpoint resume required')
    if resume and (output/'contract.json').exists() and load(output/'contract.json')!=contract:raise ValueError('Resume destination has another run contract')
    random.seed(hp['seed']);torch.manual_seed(hp['seed']);rng=random.Random(hp['seed'])
    encoded=[encoder(tokenizer,r,hp['max_length']) for r in training];validation=[encoder(tokenizer,r,hp['max_length']) for r in development]
    device=next(model.parameters()).device
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=hp['lr'])
    start_step=0;logs=[];best_loss=float('inf');best_checkpoint=None
    if resume:
        resume=Path(resume)
        if not (resume/'complete.json').is_file() or load(resume/'contract.json')!=contract:raise ValueError('Resume checkpoint/config/data mismatch')
        from peft.utils.save_and_load import load_peft_weights,set_peft_model_state_dict
        weights=load_peft_weights(str(resume),device=str(device));set_peft_model_state_dict(model,weights)
        state=torch.load(resume/'optimizer_rng.pt',map_location=device,weights_only=False)
        optimizer.load_state_dict(state['optimizer']);rng.setstate(state['sampler_rng']);torch.set_rng_state(state['torch_rng'].cpu())
        if device.type=='cuda':torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])
        info=load(resume/'training_state.json');start_step=info['step'];logs=info['logs'];best_loss=info['best_loss'] if info['best_loss'] is not None else float('inf');best_checkpoint=info['best_checkpoint']
    output.mkdir(parents=True,exist_ok=True);save(output/'contract.json',contract)
    def batch(pair):
        ids,labels=pair;x=torch.tensor([ids],device=device)
        return {'input_ids':x,'attention_mask':torch.ones_like(x),'labels':torch.tensor([labels],device=device)}
    def loss_on_validation():
        model.eval();total=0.;n=0
        with torch.inference_mode():
            for pair in validation:
                count=sum(x!=-100 for x in pair[1][1:]);v=float(model(**batch(pair)).loss)
                if not math.isfinite(v):raise RuntimeError('Nonfinite validation loss')
                total+=v*count;n+=count
        return total/n
    for step in range(start_step,hp['steps']):
        step_started=time.perf_counter()
        model.train();optimizer.zero_grad();total=0.
        for _ in range(hp['accumulation']):
            loss=model(**batch(rng.choice(encoded))).loss/hp['accumulation']
            if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss')
            loss.backward();total+=float(loss.detach())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True);optimizer.step()
        entry={'step':step+1,'train_loss':total}
        if task=='librispeech_transcript_postcorrection_v1':entry['optimization_seconds']=time.perf_counter()-step_started
        evaluate=(step+1)%hp['eval_every']==0 or step+1==hp['steps']
        folder=output/('step_'+str(step+1).zfill(6))
        if evaluate:
            validation_started=time.perf_counter()
            entry['development_loss']=loss_on_validation()
            if task=='librispeech_transcript_postcorrection_v1':entry['development_ce_seconds']=time.perf_counter()-validation_started
            if entry['development_loss']<best_loss:best_loss=entry['development_loss'];best_checkpoint=str(folder.resolve())
        logs.append(entry)
        # Every evaluated candidate is saved, so best.json always points to a real adapter.
        if evaluate or (step+1)%hp['save_every']==0:
            def writer(staging):
                model.save_pretrained(staging);tokenizer.save_pretrained(staging);save(staging/'contract.json',contract)
                torch.save({'optimizer':optimizer.state_dict(),'sampler_rng':rng.getstate(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else []},staging/'optimizer_rng.pt')
                save(staging/'training_state.json',{'step':step+1,'logs':logs,'best_loss':best_loss if math.isfinite(best_loss) else None,'best_checkpoint':best_checkpoint})
            atomic_checkpoint(folder,writer);save(output/'latest.json',{'checkpoint':str(folder.resolve()),'step':step+1})
        save(output/'training_log.json',{'logs':logs,'split_audit':audit})
    if best_checkpoint is None:raise ValueError('No development-selected checkpoint')
    save(output/'best.json',{'checkpoint':best_checkpoint,'development_loss':best_loss,'selection_split':'development','test_used_for_selection':False,'base_identity':base_identity})
    save(output/'complete.json',{'steps':hp['steps'],'best_checkpoint':best_checkpoint,'actual_optimization':True,'device':str(device),'test_used_for_gradient':False})
    return load(output/'best.json')


def validate_evaluation(rows):
    if not rows or len({r['split'] for r in rows})!=1 or rows[0]['split'] not in {'test','development'}:raise ValueError('One frozen correction evaluation split required')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate correction evaluation IDs')


def evaluate(rows,predictor,origin):
    if not rows or origin not in {'actual_run','software_fixture'}:raise ValueError('Evaluation rows and origin required')
    split=rows[0]['split']
    validate_evaluation(rows)
    if split not in {'development','test'}:raise ValueError('Correction evaluation uses development or held-out test')
    results=[]
    for r in rows:
        if r['split']!=split:raise ValueError('One frozen correction split per evaluation')
        allowed={'human_verified_binding','rule_based_synthetic'}|({'software_fixture'} if origin=='software_fixture' else set())
        if not r.get('label_provenance') or r.get('label_type') not in allowed:raise ValueError('Independent correction targets required')
        t=time.perf_counter();error=None
        try:raw=predictor(correction_messages(r['asr_text'],r['observed'],r['candidate_entities']),24,'corrector').strip()
        except (RuntimeError,TimeoutError) as exc:raw='';error=type(exc).__name__+': '+str(exc)
        elapsed=(time.perf_counter()-t)*1000
        valid=raw=='UNKNOWN' or raw in r['candidate_entities']
        results.append({'id':r['id'],'group_id':r['group_id'],'prediction':raw,'target':r['target_entity'],'correct':int(valid and raw==r['target_entity']),'valid':valid,'processing_ms':elapsed,'label_type':r['label_type'],'error':error,'completed_reply':error is None})
    return correction_summary(results,split,origin)


def correction_summary(results,split,origin):
    groups={g:[x for x in results if x['group_id']==g] for g in {x['group_id'] for x in results}}
    group_values=[mean([x['correct'] for x in v]) for v in groups.values()]
    completed=[x['processing_ms'] for x in results if x.get('completed_reply',True)]
    return {'scope':'software_fixture_only' if origin=='software_fixture' else 'heldout_correction_not_live_telephony','label_types':sorted({r['label_type'] for r in results}),
            'split':split,'groups':len(groups),'exact_match_group_weighted':mean(group_values),'group_bootstrap_95ci':bootstrap_groups(group_values),
            'p50_ms':percentile(completed,.5),'p95_ms':percentile(completed,.95),'completed_observations':len(completed),'failed_observations':len(results)-len(completed),'latency_scope':'completed correction-only calls, no ASR/reader/live latency','rows':results,'submission_ready':False}


def compare(rows,base_predictor,adapter_predictor,origin,seed=42,output=None,resume=False,backend_identity=None):
    if not rows:raise ValueError('No correction comparison data')
    validate_evaluation(rows)
    predictions={'prompt':base_predictor,'lora':adapter_predictor};outputs={k:[] for k in predictions};rng=random.Random(seed);saved=[]
    contract={'rows':rows,'origin':origin,'seed':seed,'backend_identity':backend_identity}
    if output is not None:
        output=Path(output)
        if output.exists() and any(output.iterdir()):
            if not resume or load(output/'contract.json')!=contract:raise ValueError('Correction evaluation resume contract changed')
            saved=read_rows(output/'rows.jsonl') if (output/'rows.jsonl').exists() else []
        output.mkdir(parents=True,exist_ok=True);save(output/'contract.json',contract)
    done={(r['id'],r['method']) for r in saved}
    if len(done)!=len(saved) or any(r['id'] not in {x['id'] for x in rows} or r['method'] not in predictions for r in saved):raise ValueError('Duplicate/unknown correction evaluation trial')
    for r in saved:outputs[r['method']].append({k:v for k,v in r.items() if k!='method'})
    for row in rows:
        order=list(predictions);rng.shuffle(order)
        for name in order:
            if (row['id'],name) in done:continue
            result=evaluate([row],predictions[name],origin)['rows'][0];outputs[name].append(result);saved.append({**result,'method':name})
            if output is not None:write_rows(output/'rows.jsonl',saved)
    report={'same_base_required':True,'seed':seed,'counterbalanced_order':True,'models':{name:correction_summary(value,rows[0]['split'],origin) for name,value in outputs.items()},'submission_ready':False}
    if output is not None:save(output/'report.json',report);save(output/'complete.json',{'trials':len(saved),'scope':report['models']['prompt']['scope']})
    return report
