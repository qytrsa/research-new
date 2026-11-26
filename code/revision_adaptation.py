"""Three-seed publisher-transcript correction with development-only selection."""
import argparse,gc,json,time
from pathlib import Path
from .io_utils import rows,load,save,write_rows
from .public_metrics import edit_counts,words
from .public_collection import correction_messages
from .runtime import CausalGenerator

TASK='librispeech_transcript_postcorrection_v1'
VOX_ARMS=('prompt_p00','prompt_p11','lora_p00','lora_p11')
VOX_PROFILE='original_free_batch4_transcript_lora'

def check_batch_texts(raw, batch, role):
    if not isinstance(raw,list) or len(raw)!=len(batch) or any(not isinstance(text,str) for text in raw):
        raise RuntimeError('Incomplete or non-text '+role+' batch')

def original_vox_queries(path, ids):
    from .public_ablation import correction_text
    source=[r for r in rows(path) if r['dataset']=='voxmem' and r['method']=='prompt_bm25']
    if (len(source)!=379 or len(set(ids))!=379 or {r['id'] for r in source}!=set(ids)
            or any(r.get('evidence_origin')!='actual_run' for r in source)):
        raise ValueError('Complete frozen379 actual source and prompt rewrites required')
    queries={}
    for r in source:
        query=correction_text(r)
        if query is None:raise ValueError('Frozen prompt correction missing')
        event=next(e for e in r['trace'] if e['role']=='prompt_corrector')
        messages=event['messages'];asr=json.loads(messages[1]['content'])['asr_text']
        if not isinstance(asr,str) or messages!=correction_messages(asr):raise ValueError('Original corrector messages differ')
        queries[r['id']]=(asr,query)
    return queries

def audit_pairs(train,development,test=None):
    splits={'train':train,'development':development}
    if test is not None:splits['test']=test
    owners={};ids=set();texts={}
    for split,items in splits.items():
        if not items:raise ValueError('Empty correction split')
        for r in items:
            if r['id'] in ids or r['split']!=split:raise ValueError('Duplicate or mismatched correction ID')
            ids.add(r['id'])
            if r.get('task')!=TASK or r.get('source_dataset')!='LibriSpeech' or r.get('origin')!='actual_run' or r.get('label_type')!='publisher_human_reference_actual_asr':raise ValueError('Actual LibriSpeech ASR and released human references required')
            if not isinstance(r['asr_text'],str) or not r['reference_text'].strip() or not r['asr_revision']:raise ValueError('Missing correction provenance')
            for key in [('speaker',r['person_id']),('chapter',r['source_session_id']),('audio',r['audio_sha256'])]:
                if key in owners and owners[key]!=split:raise ValueError('Correction source leakage')
                owners[key]=split
            text=tuple(words(r['reference_text']))
            if len(text)>=8:
                if text in texts and texts[text]!=split:raise ValueError('Repeated long reference across splits')
                texts[text]=split
    return {'rows':{k:len(v) for k,v in splits.items()},'speakers':{k:len({r['person_id'] for r in v}) for k,v in splits.items()},'task':TASK,'speaker_chapter_audio_disjoint':True,'test_used_for_gradient_or_selection':False}

def correction_results(backend,items,destination,role='corrector'):
    output=[]
    for i in range(0,len(items),4):
        batch=items[i:i+4]
        raw=backend.generate_batch([correction_messages(r['asr_text']) for r in batch],128,role)
        check_batch_texts(raw,batch,role)
        for r,text in zip(batch,raw):
            output.append({'id':r['id'],'person_id':r['person_id'],'split':r['split'],'raw':text,
                'reference_text':r['reference_text'],'asr_text':r['asr_text'],
                'raw_counts':edit_counts(r['reference_text'],r['asr_text']),'corrected_counts':edit_counts(r['reference_text'],text),
                'origin':'actual_run'})
    write_rows(destination,output);return output

def summarize(items):
    n=sum(r['raw_counts']['reference_words'] for r in items)
    clean=[r for r in items if r['raw_counts']['word_errors']==0]
    by={p:[r for r in items if r['person_id']==p] for p in sorted({r['person_id'] for r in items})}
    from .revision_analysis import bootstrap
    delta=[sum(r['corrected_counts']['word_errors']-r['raw_counts']['word_errors'] for r in v)/sum(r['raw_counts']['reference_words'] for r in v) for v in by.values()]
    return {'n':len(items),'speakers':len(by),
            'reference_words':n,'raw_wer':sum(r['raw_counts']['word_errors'] for r in items)/n,
            'corrected_wer':sum(r['corrected_counts']['word_errors'] for r in items)/n,
            'clean_input_n':len(clean),'clean_inputs_damaged':sum(r['corrected_counts']['word_errors']>0 for r in clean),
            'speaker_equal_mean_wer_delta':sum(delta)/len(delta),'speaker_descriptive_bootstrap_95':bootstrap(delta),'interval_is_speaker_macro_delta_not_corpus_micro_wer':True}

def run(config,acquisitions,destination,policy,seeds=(42,43,44),steps=300):
    from .lora import attach,train
    import torch
    acquired=Path(acquisitions);dest=Path(destination)
    if dest.exists():raise ValueError('Fresh adaptation destination required')
    splits={s:rows(acquired/('pairs_'+s+'.jsonl')) for s in ['train','development','test']}
    audit=audit_pairs(splits['train'],splits['development'],splits['test']);dest.mkdir(parents=True)
    save(dest/'split_audit.json',audit);model=next(m for m in config['models'] if m['key']=='small')
    reports=[];base_dev=None;selections=[]
    if steps==300:
        base=CausalGenerator({**model,'use_kv_cache':True,'inference_batch_size':4},policy)
        base_dev=summarize(correction_results(base,splits['development'],dest/'base_prompt_development.jsonl'))
        save(dest/'base_prompt_development_summary.json',base_dev)
        del base;gc.collect();torch.cuda.empty_cache()
    for seed in seeds:
        out=dest/('seed_'+str(seed));loading=time.perf_counter();backend=CausalGenerator({**model,'use_kv_cache':True,'inference_batch_size':4},policy);loading_seconds=time.perf_counter()-loading
        hp={'rank':8,'alpha':16,'dropout':.05,'lr':2e-5,'steps':steps,'accumulation':8,'max_length':1024,'save_every':50,'eval_every':50,'seed':seed}
        backend.model=attach(backend.model,hp)
        start=time.perf_counter()
        best=train(backend.model,backend.tokenizer,splits['train'],splits['development'],out,hp,base_identity=model,task=TASK)
        if steps==2:
            # Functional/timing pilot: no test outcomes or checkpoint selection.
            t=time.perf_counter();sample=correction_results(backend,splits['development'][:8],out/'pilot_development_predictions.jsonl');generation_seconds=time.perf_counter()-t
            logs=load(out/'training_log.json')['logs']
            timing={'actual_run':True,'steps':2,'optimization_seconds_per_step':sum(x['optimization_seconds'] for x in logs)/len(logs),
                'development_ce_seconds':sum(x.get('development_ce_seconds',0) for x in logs),'generation_seconds_per_example':generation_seconds/len(sample),
                'model_load_seconds':loading_seconds,'test_generated':False,'test_used_for_selection':False}
            save(dest/'pilot_timing.json',timing);del backend;gc.collect();torch.cuda.empty_cache();return timing
        last=load(out/'latest.json');candidates=sorted({best['checkpoint'],last['checkpoint']})
        del backend;gc.collect();torch.cuda.empty_cache()
        development=[]
        for checkpoint in candidates:
            b=CausalGenerator({**model,'adapter_path':checkpoint,'use_kv_cache':True,'inference_batch_size':4},policy)
            data=correction_results(b,splits['development'],out/('development_'+Path(checkpoint).name+'.jsonl'))
            development.append({'checkpoint':checkpoint,'step':load(Path(checkpoint)/'training_state.json')['step'],**summarize(data)})
            del b;gc.collect();torch.cuda.empty_cache()
        chosen=min(development,key=lambda r:(r['corrected_wer'],r['step']))
        selection={'candidates':development,'chosen':chosen,'selection_split':'development','test_used_for_selection':False,
                   'development_beats_copy':chosen['corrected_wer']<chosen['raw_wer'],
                   'development_beats_base_prompt':chosen['corrected_wer']<base_dev['corrected_wer'],'qualification_not_assumed':True}
        save(out/'development_wer_selection.json',selection)
        selections.append({'seed':seed,'selection':selection,'fit_and_selection_seconds':time.perf_counter()-start})
        print(json.dumps({'adaptation_seed_selected':seed,'test_not_yet_generated':True}),flush=True)
    save(dest/'all_selections_frozen.json',{'selections':selections,'test_generated':False})
    for selected in selections:
        seed=selected['seed'];selection=selected['selection'];chosen=selection['chosen'];out=dest/('seed_'+str(seed));start=time.perf_counter()
        b=CausalGenerator({**model,'adapter_path':chosen['checkpoint'],'use_kv_cache':True,'inference_batch_size':4},policy)
        test=correction_results(b,splits['test'],out/'test_predictions.jsonl')
        report={'seed':seed,'selection':selection,'test':summarize(test),'fit_and_selection_seconds':selected['fit_and_selection_seconds'],'heldout_seconds':time.perf_counter()-start,'actual_optimization':True,'all_three_selections_frozen_before_test':True}
        save(out/'heldout_report.json',report);reports.append(report)
        # Only declared seed42 is carried into the already exposed Vox diagnostic.
        if seed==42 and steps==300:
            vox_rewrite_and_qa(b,config,out,policy)
        del b;gc.collect();torch.cuda.empty_cache()
        print(json.dumps({'adaptation_seed_completed':seed,'report':report}),flush=True)
    base=CausalGenerator({**model,'use_kv_cache':True,'inference_batch_size':4},policy)
    base_test=summarize(correction_results(base,splits['test'],dest/'base_prompt_test.jsonl'))
    save(dest/'base_prompt_test_summary.json',base_test)
    del base;gc.collect();torch.cuda.empty_cache()
    save(dest/'complete.json',{'actual_run':True,'seeds':list(seeds),'reports':reports,'base_prompt_development':base_dev,'base_prompt_test':base_test,'steps_per_seed':steps})
    return reports

def vox_rewrite_and_qa(corrector,config,out,policy):
    """One corrector checkpoint, frozen old histories, two matched base-reader paths."""
    from .public_ablation import FrozenFrontend,TokenBudget
    from .public_jobs import selected_cases,frontend_identity
    from .public_data import visible
    from .public_audio import render_frontend
    from .revision_prepare import operational_rows
    base=load(config['base_config']);frontend=FrozenFrontend(Path(base['results_root'])/'frontend_cache',frontend_identity(base))
    cases=sorted((c for c in selected_cases(base) if c['dataset']=='voxmem'),key=lambda c:c['id'])
    budget=TokenBudget(corrector.metadata['model_path']);inputs=[];rewrites=[]
    if len(cases)!=379 or any(c.get('label_origin')!='publisher_annotations' or c.get('split')!='test' for c in cases):
        raise ValueError('Complete frozen379 publisher test cases required')
    queries=original_vox_queries(Path(base['results_root'])/'public_main/predictions.jsonl',[c['id'] for c in cases])
    model=next(m for m in config['models'] if m['key']=='small')
    meta=corrector.metadata
    if (corrector.evidence_origin!='actual_run' or not meta.get('adapter_path') or meta.get('use_kv_cache') is not True
            or meta.get('inference_batch_size')!=4 or any(meta.get(k)!=model[k] for k in ('model_path','model_revision'))):
        raise ValueError('Loaded correction adapter, base identity or decoding profile differs')
    for i in range(0,len(cases),4):
        batch=cases[i:i+4];views=[visible(c) for c in batch]
        neutrals=[render_frontend(v,frontend,.65,speakers=False) for v in views]
        messages=[correction_messages(v['query']) for v in neutrals]
        for c,n in zip(batch,neutrals):
            if n['frontend_errors'] or n['query']!=queries[c['id']][0]:raise ValueError('Frozen input ASR or corrector prompt differs')
        texts=corrector.generate_batch(messages,128,'corrector')
        check_batch_texts(texts,batch,'corrector')
        for c,v,n,text in zip(batch,views,neutrals,texts):
            tagged=render_frontend(v,frontend,.65,speakers=True)
            if tagged['frontend_errors']:raise ValueError('Frozen speaker acquisition error')
            for method,query in [('prompt',queries[c['id']][1]),('lora',text)]:
                arm,_=operational_rows(c['id'],n,tagged,query,budget,base,42)
                inputs.extend({**r,'arm':method+'_'+r['arm']} for r in arm if r['arm'] in {'p00','p11'})
            rewrites.append({'id':c['id'],'asr_text':n['query'],'raw':text,'origin':'actual_run'})
    expected=[(c['id'],a) for c in cases for a in VOX_ARMS]
    if [(r['id'],r['arm']) for r in inputs]!=expected or len(rewrites)!=379:raise RuntimeError('All four matched input arms and379rewrites required')
    write_rows(out/'vox_rewrites.jsonl',rewrites)
    write_rows(out/'vox_inputs.jsonl',inputs)
    from .public_data import signature
    save(out/'vox_execution_contract.json',{'actual_run':True,'execution_profile':VOX_PROFILE,
        'cases':379,'inputs':1516,'input_signature':signature(inputs),'rewrite_signature':signature(rewrites),
        'source_query_signature':signature(queries),'reader_base_model':model,'corrector_adapter_path':meta['adapter_path'],
        'corrector_call_role':'corrector','reader_adapter_enabled':False,
        'reader_call_role':'reader','reader_role_uses_disable_adapter_context':True,
        'reader_max_new_tokens':192,'corrector_max_new_tokens':128,'same_question_reader_batch_size':4})
    # Adapter remains loaded but the inherited generator disables it for reader role.
    generated=[]
    for i in range(0,len(inputs),4):
        batch=inputs[i:i+4];text=corrector.generate_batch([r['messages'] for r in batch],192,'reader')
        check_batch_texts(text,batch,'base-reader')
        generated.extend({'id':r['id'],'dataset':'voxmem','arm':r['arm'],'mode':'free','model':'small_lora_seed42','raw':t,'selected_ids':r['selected_ids'],'origin':'actual_run',
                          'execution_profile':VOX_PROFILE,'batch_size':len(batch),'reader_role':'reader'} for r,t in zip(batch,text))
    write_rows(out/'vox_predictions.jsonl',generated)

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--acquisitions',required=True);p.add_argument('--destination',required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args()
    print(json.dumps(run(load(a.config),a.acquisitions,a.destination,'.aris/resource_policy.json',seeds=(42,) if a.pilot else (42,43,44),steps=2 if a.pilot else 300)))
if __name__=='__main__':main()
