"""Preflight, native corpus audit and shared-ledger A100 campaign stages."""
import copy,json,time
from pathlib import Path
from .io_utils import load,save,rows,write_rows
from .public_data import audit,iter_cases,audit_ami,signature
from .public_audio import Frontend,AudioStore,AcquisitionBackend,render_frontend
from .public_collection import collect,run_one
from .public_lora import build_pairs,TASK

PROJECT=Path(__file__).resolve().parents[2]
POLICY=PROJECT/'.aris/resource_policy.json'


def frontend_identity(config):
    return {k:config[k] for k in ['asr_revision','speaker_enabled','speaker_revision']}|{'decoder':'en_beam5_word_times_vad_true_context_false_temperature0'}


def ami(config):
    return {s:rows(Path(config['prepared'])/('ami_asr_'+s+'.jsonl')) for s in ['train','development','test']}


def pairs_paths(config):return {s:str(Path(config['results_root'])/'correction_data'/(s+'.jsonl')) for s in ['train','development','test']}


def judge_predictions(config):
    root=Path(config['results_root']);output=[]
    for method in config.get('judge_methods',[]):
        if method in config['methods']:producer='public_main'
        elif method in config['controls']:producer='public_controls'
        elif method in config['lora_methods']:producer='public_lora_eval'
        else:raise ValueError('Unplanned or diagnostic judge method')
        folder=root/producer
        if not (folder/'complete.json').exists() or load(folder/'contract.json')['config']!=config:raise ValueError('Every planned judge producer must complete first')
        output.extend(r for r in rows(folder/'predictions.jsonl') if r['method']==method)
    return output


def selected_cases(config,split='test'):
    limits=config.get('dataset_limits',{});counts={}
    for c in iter_cases(config,split):
        counts[c['dataset']]=counts.get(c['dataset'],0)+1
        limit=limits.get(c['dataset'],0)
        if not limit or counts[c['dataset']]<=limit:yield c


def prepare(config):
    report=audit(config);report['ami']=audit_ami(ami(config));report['model_inference']=False
    report['real_correction_pairs_ready']=all(Path(p).exists() for p in pairs_paths(config).values())
    report['execution_hold']=load(POLICY)['gpu_execution'];report['ready_to_submit']=False
    report['case_manifest_digest']=signature(report['case_manifest'])
    save(Path(config['results_root'])/'data_audit.json',report)
    return report


def preflight(config):
    required=['prepared','results_root','datasets','methods','model_path','model_revision','asr_path','asr_revision','speaker_enabled','speaker_revision','lora_output','max_input_tokens']
    absent=[key for key in required if key not in config]
    if absent:raise ValueError('Missing public configuration '+str(absent))
    if config['max_input_tokens']<256 or config.get('reader_max_tokens',192)<1:raise ValueError('Invalid explicit context/token budget')
    from .budget import stage_seconds
    if not isinstance(config.get('use_kv_cache',False),bool):raise ValueError('Explicit boolean KV cache setting required')
    if config.get('cost_protocol') not in {None,'forced_full_context_v2','forced_full_context_batch_v3'}:raise ValueError('Unknown cost protocol')
    size=config.get('inference_batch_size',1)
    if isinstance(size,bool) or not isinstance(size,int) or not 1<=size<=8:raise ValueError('Invalid batch size')
    if size>1 and (size!=8 or config.get('cost_protocol')!='forced_full_context_batch_v3' or not config.get('use_kv_cache')):raise ValueError('Batching requires frozen v3 measured protocol')
    if config.get('cost_protocol')=='forced_full_context_batch_v3' and size!=8:raise ValueError('The v3 protocol requires batch size8')
    for stage in ['public_smoke','public_pilot','public_asr','public_main','public_controls','public_lora_smoke','public_lora','public_lora_eval']:stage_seconds(stage,config)
    for key in ['model_revision','asr_revision']+(['speaker_revision'] if config['speaker_enabled'] else []):
        if not config[key] or config[key].startswith('__'):raise ValueError('Exact offline model revisions required')
    missing=[key for key in ['model_path','asr_path']+(['speaker_path'] if config['speaker_enabled'] else []) if not Path(config.get(key,'__missing')).is_dir()]
    if any(x in config.get('methods',[]) for x in ['evidence_oracle','reference_ceiling']):raise ValueError('Oracles must be separate diagnostic jobs')
    if not 0<=config.get('speaker_threshold',.65)<=1 or config.get('speaker_boost',2.)<0:raise ValueError('Frozen speaker settings invalid')
    return {'missing_models':missing,'execution_hold':load(POLICY)['gpu_execution'],'ready_to_submit':False,'gpu_used':False,'paid_jobs':0,'budget_total_cny':200,'gpu_cap_cny':178.75}


def validate_job_inputs(config,stage,resume=False,checkpoint=None):
    p=preflight(config)
    if p['missing_models']:raise FileNotFoundError(str(p['missing_models']))
    root=Path(config['results_root']);data_audit=load(root/'data_audit.json')
    if data_audit['case_manifest_digest']!=signature(audit(config)['case_manifest']):raise ValueError('Public source cases changed since preparation')
    leak=load(root/'leakage_audit.json')
    if not leak.get('passed') or leak['case_manifest_digest']!=data_audit['case_manifest_digest']:raise ValueError('Current leakage audit required')
    if stage in {'public_lora','public_lora_eval','public_lora_smoke'}:
        from .public_lora import audit_data
        data={s:rows(path) for s,path in pairs_paths(config).items()};audit_data(data['train'],data['development'],data['test'])
        if resume and stage in {'public_lora','public_lora_smoke'} and not checkpoint:raise ValueError('Explicit adapter checkpoint required')
        if stage=='public_lora_eval':selected_adapter(config)
    if stage not in {'public_smoke','public_pilot'}:
        plan=load(root/'pilot_plan.json')
        if not plan['can_run'] or plan['config']!=config:raise ValueError('Frozen development cost pilot required')
        if config.get('cost_protocol') in {'forced_full_context_v2','forced_full_context_batch_v3'} and stage not in plan['stage_estimates_seconds']:raise ValueError('Optional stage requires its own cost plan')
        from .budget import stage_seconds
        if plan['stage_estimates_seconds'].get(stage,0)>stage_seconds(stage,config):raise ValueError('Pilot estimate exceeds stage reservation; do not launch')
    if stage in {'public_main','public_controls','public_diagnostics','public_lora_eval','public_judge'}:
        acquired=load(root/'frontend_complete.json')
        if acquired.get('actual_run') is not True or acquired['identity']!=frontend_identity(config) or acquired['case_manifest_digest']!=data_audit['case_manifest_digest']:raise ValueError('Complete actual frozen frontend acquisition required')
    if stage=='public_judge' and not config.get('local_judge_enabled'):raise ValueError('Optional local judging is disabled')
    if stage=='public_judge':judge_predictions(config)
    folder=root/stage
    if (folder/'complete.json').exists():raise ValueError('Complete stage: finalize on CPU, do not reserve another job')
    if folder.exists() and any(folder.iterdir()) and not resume:raise ValueError('Partial stage requires exact resume')
    if stage in {'public_lora','public_lora_smoke'}:
        target=Path(config['lora_output']+('_smoke' if stage.endswith('_smoke') else ''))
        if (target/'complete.json').exists():raise ValueError('Completed adapter cannot be charged twice')
        if target.exists() and any(target.iterdir()) and not resume:raise ValueError('Adapter checkpoint resume required')
    if stage=='public_lora_eval' and (root/'public_lora_correction/contract.json').exists() and not resume:raise ValueError('Partial correction evaluation requires resume')
    return True


def selected_adapter(config):
    best=load(Path(config['lora_output'])/'best.json');checkpoint=Path(best['checkpoint']);contract=load(checkpoint/'contract.json')
    if best['selection_split']!='development' or best['base_identity']!=config['model_revision'] or contract['prompt_system']!=TASK or not (checkpoint/'complete.json').exists():raise ValueError('Wrong/incomplete adapter or selection source')
    paths=pairs_paths(config)
    if contract['train']!=rows(paths['train']) or contract['development']!=rows(paths['development']):raise ValueError('Adapter data changed')
    return str(checkpoint)


class Generator:
    def __init__(self,config,adapter=False):
        from .runtime import CausalGenerator
        c=copy.deepcopy(config)
        if adapter:c['adapter_path']=selected_adapter(config)
        else:c.pop('adapter_path',None)
        self.inner=CausalGenerator(c,POLICY);self.metadata=self.inner.metadata;self.evidence_origin=self.inner.evidence_origin;self.limit=config.get('max_input_tokens',8192)
    def generate(self,*args):
        if self.input_tokens(args[0])>self.limit:raise ValueError('Explicit model input budget exceeded; no silent truncation')
        return self.inner.generate(*args)
    def generate_batch(self,messages,limit,role):
        if any(self.input_tokens(m)>self.limit for m in messages):raise ValueError('Explicit batch input budget exceeded; no silent truncation')
        return self.inner.generate_batch(messages,limit,role)
    def sync(self):return self.inner.sync()
    def input_tokens(self,messages):return len(self.inner.tokenizer.encode(self.inner.tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True),add_special_tokens=False))
    def text_tokens(self,text):return len(self.inner.tokenizer.encode(text,add_special_tokens=False))
    def trim_text(self,text,count):return self.inner.tokenizer.decode(self.inner.tokenizer.encode(text,add_special_tokens=False)[:count],skip_special_tokens=True)


def acquire_ami(config,frontend,output,splits=None):
    result=[]
    for split,records in ami(config).items():
        if splits and split not in splits:continue
        for r in records:
            record,_=frontend.acquire({'path':r['audio_path']})
            result.append({'id':r['id'],'split':split,'source_session_id':r['source_session_id'],'global_person_id':r['global_person_id'],'audio_path':r['audio_path'],
                           'asr_text':record['asr']['text'],'audio_sha256':record['audio_sha256'],'asr_revision':config['asr_revision'],'embedding':record['embedding'],'error':record['error'],'origin':record['origin'],'acquisition_ms':record['acquisition_ms']})
    write_rows(output,result);return result


def create_pairs(config):
    root=Path(config['results_root']);data,report=build_pairs(ami(config),rows(root/'ami_acquisition.jsonl'),config['asr_revision'])
    for s,path in pairs_paths(config).items():write_rows(path,data[s])
    save(root/'correction_data/audit.json',report);return report


def pilot_plan(config,observed,acquisition,counts,correction_ms=0.):
    from .budget import STAGES
    qa=[r['processing_ms'] for r in observed if not r.get('error')];audio=[r['acquisition_ms'] for r in acquisition if not r.get('error')]
    if not qa or not audio:raise ValueError('Actual successful development QA/ASR pilot required')
    if any(r.get('evidence_origin')!='actual_run' for r in observed) or any(r['origin']!='actual_run' or r['split']!='development' for r in acquisition):raise ValueError('Pilot cannot use fixtures/test outcomes')
    # Conservative observed maximum, two extra corrector calls,25% margin.
    scaled=[]
    for row in observed:
        if row.get('error'):continue
        trace=next(t for t in row['trace'] if t['role']=='reader')
        factor=max(config.get('max_input_tokens',8192)/max(trace['input_tokens'],1),config.get('reader_max_tokens',192)/max(trace['output_tokens'],1),1.)
        scaled.append(row['processing_ms']*factor)
    qa_seconds=(max(scaled)+correction_ms)/1000*1.25;frontend_seconds=max(audio)/1000*1.25
    estimates={'public_asr':frontend_seconds*counts['unique_audio'],'public_main':qa_seconds*counts['main_paths'],
               'public_controls':qa_seconds*counts['control_paths'],'public_diagnostics':qa_seconds*counts['diagnostic_paths'],
               'public_lora':STAGES['public_lora'],'public_lora_eval':qa_seconds*counts['lora_paths'],'public_judge':qa_seconds*counts.get('judge_paths',0)}
    can=all(v<=STAGES[s] for s,v in estimates.items())
    return {'config':config,'selection_source':'AMI development and QMSum development only','stage_estimates_seconds':estimates,'can_run':can,'test_used_for_tuning':False,'observed_max_QA_ms':max(qa),'observed_max_acquisition_ms':max(audio),'margin':1.25,'counts':counts,'timing_bound_is_planning_estimate_not_finish_guarantee':True}


def campaign(config,stage,resume=False,checkpoint=None):
    from .runtime import require_a100
    from .budget import STAGES
    require_a100(POLICY);validate_job_inputs(config,stage,resume,checkpoint);root=Path(config['results_root'])
    if stage in {'public_lora','public_lora_smoke'}:
        from .lora import train,attach,DEFAULTS
        base=Generator(config).inner;hp={**DEFAULTS,**config.get('lora_hparams',{})}
        if stage=='public_lora_smoke':hp.update(steps=2,save_every=1,eval_every=1,accumulation=1)
        model=attach(base.model,hp);paths=pairs_paths(config)
        result=train(model,base.tokenizer,rows(paths['train']),rows(paths['development']),config['lora_output']+('_smoke' if stage.endswith('_smoke') else ''),hp,resume=checkpoint,base_identity=config['model_revision'],task=TASK)
        save(root/stage/'complete.json',result);return result
    acquisition=AcquisitionBackend(config,POLICY) if stage in {'public_smoke','public_pilot','public_asr'} else type('CachedBackend',(),{'evidence_origin':'actual_run'})()
    cache_path=root/'frontend_cache'
    if stage=='public_smoke':cache_path=root/stage/('attempt_'+str(len(list((root/stage).glob('attempt_*')))+1))
    frontend=Frontend(acquisition,AudioStore(PROJECT),cache_path,frontend_identity(config),allow_new=stage in {'public_smoke','public_pilot','public_asr'})
    if stage=='public_asr':
        acquire_ami(config,frontend,root/'ami_acquisition.jsonl')
        for c in selected_cases(config):
            if c['dataset']=='voxmem':
                result=render_frontend(__import__('neurips_20261111.code.public_data',fromlist=['visible']).visible(c),frontend,config['speaker_threshold'])
        failures=[r for r in frontend.records.values() if r['error']]
        if not any(not r['error'] for r in frontend.records.values()):raise RuntimeError('Global frontend failure: no successful acquisition')
        try:result=create_pairs(config)
        except ValueError as exc:result={'correction_data_ready':False,'reason':str(exc),'no_synthetic_substitution':True}
        result['acquisition_failures']=len(failures);result['QA_failures_remain_in_denominator']=True
        save(root/'frontend_complete.json',{'actual_run':True,'identity':frontend_identity(config),'case_manifest_digest':load(root/'data_audit.json')['case_manifest_digest'],'attempts_complete':True,'acquisition_failures':len(failures)})
        frontend.store.close()
        save(root/stage/'complete.json',result);return result
    generator=Generator(config,stage=='public_lora_eval')
    if stage=='public_smoke':
        cache_check=None
        if config.get('cost_protocol') in {'forced_full_context_v2','forced_full_context_batch_v3'}:
            import hashlib
            prompt=[{'role':'user','content':'Synthetic software check: continue the sequence alpha beta gamma.'}]
            generator.inner.use_cache=False
            try:uncached=generator.inner.generate(prompt,32,'reader',force_max_tokens=True)
            finally:generator.inner.use_cache=True
            cached=generator.inner.generate(prompt,32,'reader',force_max_tokens=True)
            cache_check={'synthetic_only':True,'labels_used':False,'forced_output_tokens':32,'greedy_decoded_output_equal':uncached==cached,
                         'uncached_sha256':hashlib.sha256(uncached.encode()).hexdigest(),'cached_sha256':hashlib.sha256(cached.encode()).hexdigest()}
            if config.get('inference_batch_size',1)>1:
                batch=generator.inner.generate_batch([prompt]*config['inference_batch_size'],32,'reader',force_max_tokens=True)
                cache_check['batch_size']=len(batch);cache_check['batch_greedy_output_equal']=all(text==cached for text in batch)
                cache_check['batch_sha256']=[hashlib.sha256(text.encode()).hexdigest() for text in batch]
                if not cache_check['batch_greedy_output_equal']:raise RuntimeError('Actual fixed synthetic batch greedy equivalence failed')
            save(cache_path/'kv_cache_equivalence.json',cache_check)
            if not cache_check['greedy_decoded_output_equal']:raise RuntimeError('Actual synthetic KV cache greedy equivalence failed')
        batch_observations=None
        if config.get('cost_protocol')=='forced_full_context_batch_v3':
            from itertools import islice
            from .public_collection import run_batch
            samples=list(islice(iter_cases(config,'development'),8));assert len(samples)==8
            batch_observations=run_batch([(c,'bm25') for c in samples],generator,frontend,config)
            assert [r['id'] for r in batch_observations]==[c['id'] for c in samples]
            assert all(r['evidence_origin']=='actual_run' and any(t['role']=='reader' and isinstance(t.get('raw'),str) and bool(t['raw']) for t in r['trace']) for r in batch_observations)
            save(cache_path/'batch_reader_observations.json',batch_observations);out=batch_observations[0]
        else:
            sample=next(iter_cases(config,'development'));out=run_one(sample,'bm25',generator,frontend,config)
        record,_=frontend.acquire({'path':ami(config)['development'][0]['audio_path']})
        passed=not out['error'] and not record['error'];report={'passed':passed,'actual_run':True,'config':config,'actual_ASR':True,'actual_reader':True,'actual_speaker':config['speaker_enabled'],'no_test_used':True,
            'reader_error':out['error'],'acquisition_error':record['error'],'slurm_job_id':__import__('os').environ.get('SLURM_JOB_ID')}
        if cache_check is not None:report['kv_cache_check']=cache_check
        if batch_observations is not None:report['actual_batch_reader']={'rows':8,'unique_ids':len({r['id'] for r in batch_observations}),'development_only':True,'parse_errors':sum(bool(r['error']) for r in batch_observations)}
        save(cache_path/'reader_observation.json',out)
        save(root/'public_smoke/last_attempt.json',report);save(PROJECT/'results/bscc/public_smoke.json',report)
        if passed:save(root/'public_smoke/complete.json',report)
        if not passed:raise RuntimeError('Actual public A100 smoke failed')
        return report
    if stage=='public_pilot':
        samples=list(iter_cases(config,'development'))[:config.get('pilot_questions',8)];observed=[run_one(c,'bm25',generator,frontend,config) for c in samples]
        acquired=acquire_ami(config,frontend,root/'development_acquisition.jsonl',['development'])
        from .public_metrics import applicable_methods
        counts={'main_paths':0,'control_paths':0,'diagnostic_paths':0,'lora_paths':0,'judge_paths':0,'unique_audio':sum(len(x) for x in ami(config).values()),'main_correction_paths':0,'lora_qa_paths':0,'correction_eval_paths':2*len(ami(config)['test'])};hashes=set();correction_ms=0.
        from .public_collection import correction_messages
        for record in acquired[:config.get('pilot_questions',8)]:
            start=time.perf_counter();raw=generator.generate(correction_messages(record['asr_text']),config.get('correction_max_tokens',128),'prompt_corrector');generator.sync()
            correction_ms=max(correction_ms,(time.perf_counter()-start)*1000*config.get('correction_max_tokens',128)/max(generator.text_tokens(raw),1))
        for c in selected_cases(config):
            methods=applicable_methods(c)
            counts['main_correction_paths']+=len(set(config['methods'])&methods&{'prompt_bm25','prompt_speaker','lora_bm25','lora_speaker'})
            counts['lora_qa_paths']+=len(set(config['lora_methods'])&methods)
            for target,key in [('methods','main_paths'),('controls','control_paths'),('diagnostics','diagnostic_paths'),('lora_methods','lora_paths')]:counts[key]+=len(set(config.get(target,[]))&methods)
            if config.get('local_judge_enabled'):counts['judge_paths']+=len(set(config.get('judge_methods',[]))&methods)
            if c['dataset']=='voxmem':
                hashes.add(c['query']['audio_info']['sha256'])
                for d in c['documents']:
                    for t in d.get('audio_turns',[]):
                        if t['role']=='user':hashes.add(t['audio_info']['sha256'])
        counts['unique_audio']+=len(hashes);counts['lora_paths']+=2*len(ami(config)['test'])
        if config.get('cost_protocol') in {'forced_full_context_v2','forced_full_context_batch_v3'}:
            from .public_cost import generation_witness,plan
            witness=generation_witness(generator,config);save(root/'cost_generation_witness.json',witness)
            from .budget import gpu_ceiling
            ledger=load(PROJECT/'results/bscc/budget.json');site=load(PROJECT/'.local/bscc_site_verified.json')
            report=plan(config,observed,acquired,counts,witness,sum(j['reserved_cny'] for j in ledger['jobs']),gpu_ceiling(site))
        else:report=pilot_plan(config,observed,acquired,counts,correction_ms)
        save(root/'pilot_plan.json',report);write_rows(root/'pilot_observations.jsonl',observed);save(root/stage/'complete.json',report);return report
    if stage=='public_lora_eval':
        from .public_lora import compare
        report=compare(rows(pairs_paths(config)['test']),generator,root/'public_lora_correction',resume)
        cases=[c for c in selected_cases(config) if c['dataset']=='voxmem'];collect(cases,config,generator,frontend,root/stage,config['lora_methods'],resume);return report
    if stage=='public_judge':
        from .public_judge import judge
        predictions=judge_predictions(config)
        report=judge(selected_cases(config),predictions,generator,root/stage,resume,config['judge_methods']);save(root/stage/'complete.json',{'actual_run':True});return report
    key={'public_main':'methods','public_controls':'controls','public_diagnostics':'diagnostics'}[stage]
    return collect(selected_cases(config),config,generator,frontend,root/stage,config[key],resume)
