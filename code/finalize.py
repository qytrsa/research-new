"""Finish reports from exact saved trials without loading models or reserving a GPU."""
from pathlib import Path
from .io_utils import load,save,rows,write_rows
from .collection import validate_recorded
from .paired_audit import analyze


def recorded(config,folder,split,actions,adapter=False):
    contract=load(folder/'input_contract.json');expected=rows(config['cases'][split]);wanted=dict(config)
    if adapter:wanted['backend_config_id']+='-lora'
    if folder.name=='smoke':
        eid=next(c['episode_id'] for c in expected if c['eligible'] and c['task_type']=='prior_required');expected=[c for c in expected if c['episode_id']==eid]
    if contract['config']!=wanted or contract['cases']!=expected or contract['actions']!=list(actions):raise ValueError('Cached rows do not match frozen collection contract')
    outputs=rows(folder/'outcomes.jsonl');validate_recorded(outputs,expected,actions,True)
    return outputs


def correction_data(path,outputs,allow_fixtures):
    from .lora import from_collected
    path=Path(path);converted=from_collected(outputs,allow_fixtures)
    if path.exists() and rows(path)!=converted:raise ValueError('Refusing to overwrite different correction examples')
    write_rows(path,converted);base=[r for r in outputs if r['action']=='base' and r['case']['eligible'] and r['case']['task_type']=='prior_required']
    save(path.with_suffix('.audit.json'),{'eligible_base_paths':len(base),'converted_with_observed_asr':len(converted),'missing_asr_excluded_from_correction_only':sum(not r.get('asr') for r in base),'main_task_denominator_preserved':True})


def finalize(config,stage,project,allow_fixtures=False):
    root=Path(config['results_root']);project=Path(project)
    if stage in {'smoke','main','replication'}:
        data=recorded(config,root/stage,'development' if stage=='smoke' else 'test',('base','correct'));report=analyze(data,allow_fixtures)
        save(root/stage/'analysis.json',report)
        if stage=='smoke':save(project/'results/bscc/neurips_smoke.json',{'actual_run':not allow_fixtures and all(r['evidence_origin']=='actual_run' for r in data),'passed':all(r['completed_reply'] and not r['collection_error'] for r in data),'rows':len(data),'report':report})
        if stage=='main':correction_data(config['lora_data']['test'],data,allow_fixtures)
        if config.get('analysis_mode')=='confirmatory' and stage!='smoke':
            from .planning import confirmation_report
            save(root/stage/'confirmation.json',confirmation_report(data,config.get('confirmation_procedure')))
        return report
    if stage=='pilot':
        from .controls import fit_policies
        from .planning import pilot_plan
        data={s:recorded(config,root/s,s,('base','correct')) for s in ['train','development','calibration']}
        for split,value in data.items():
            save(root/split/'analysis.json',analyze(value,allow_fixtures))
            if split in config['lora_data']:correction_data(config['lora_data'][split],value,allow_fixtures)
        artifact=fit_policies(data['train'],data['development'],data['calibration'],config.get('selector_cost_per_second',0.),allow_fixtures)
        if Path(config['policy_artifact']).exists() and load(config['policy_artifact'])!=artifact:raise ValueError('Existing frozen policy differs; use new study output')
        save(config['policy_artifact'],artifact);plan=pilot_plan(data['development'],rows(config['cases']['test']),config.get('analysis_mode','exploratory'),allow_fixtures=allow_fixtures,confirmation_procedure=config.get('confirmation_procedure'));save(root/'pilot_plan.json',plan)
        return plan
    if stage=='controls':
        from .controls import summarize,oracle_diagnostic
        data=recorded(config,root/'main','test',('base','correct'));baseline=list(data)
        data+=recorded(config,root/'controls/fixed','test',('temporal_base','temporal_correct','lookup_base','lookup_correct'))
        artifact=load(config['policy_artifact'])
        for name in ['development_fixed','threshold','ridge','ridge_no_history','matched_random']:
            folder=root/'controls'/name
            if load(folder/'input_contract.json')['selector_artifact']!=artifact:raise ValueError('Selected policy content changed')
            data+=recorded(config,folder,'test',('selected',))
        report=summarize(data,allow_fixtures);report['oracle_diagnostic']=oracle_diagnostic(baseline,config.get('selector_cost_per_second',0.));save(root/'controls/comparison.json',report);return report
    if stage=='lora_eval':
        from .planning import compare_adaptation
        a=recorded(config,root/'main','test',('base','correct'));b=recorded(config,root/'lora_paired','test',('base','correct'),True)
        # The same declared reader and ASR are required in both model cohorts.
        ma=load(root/'main/input_contract.json')['backend_metadata'];mb=load(root/'lora_paired/input_contract.json')['backend_metadata']
        for key in ['model_path','model_revision','asr_path','asr_revision']:
            if ma.get(key)!=mb.get(key):raise ValueError('Prompt/adapter comparison changed frozen reader or ASR')
        save(root/'lora_paired/analysis.json',analyze(b,allow_fixtures));report=compare_adaptation(a,b,allow_fixtures);save(root/'lora_paired/prompt_vs_adapter.json',report);return report
    raise ValueError('Stage has no CPU finalizer')
