"""CPU-only asset checks; never imports a neural runtime or opens a service."""
from pathlib import Path
from .io_utils import load,rows
from .dataset import validate_manifest


def validate_replication(config):
    if not config.get('replication_of'):raise ValueError('Replication requires an explicit frozen primary reference config')
    primary=load(config['replication_of'])
    if config['backend_config_id']==primary['backend_config_id'] or config['results_root']==primary['results_root']:raise ValueError('Replication needs its own backend identity/output')
    if all(config[k]==primary[k] for k in ['model_path','model_revision','asr_path','asr_revision','cases']):raise ValueError('Replication must change reader/frontend/source')
    if config['lora_data']==primary['lora_data'] or config['policy_artifact']==primary['policy_artifact']:raise ValueError('Replication may not overwrite primary correction/policy artifacts')
    return True


def validate_adapter_eval(config):
    best=load(Path(config['lora_output'])/'best.json');p=Path(best['checkpoint'])
    if not (p/'complete.json').exists() or not (p/'adapter_model.safetensors').exists():raise ValueError('Selected adapter is not a completed checkpoint')
    contract=load(p/'contract.json')
    if best['base_identity']!=config['model_revision'] or contract['base_identity']!=config['model_revision']:raise ValueError('Selected adapter base mismatch')
    if contract['train']!=rows(config['lora_data']['train']) or contract['development']!=rows(config['lora_data']['development']) or contract['shared_catalogue']!=config.get('catalogue',[]):raise ValueError('Selected adapter training/evaluation contract changed')
    from .paired_audit import analyze
    analyze(rows(Path(config['results_root'])/'main/outcomes.jsonl'))
    return True


def validate_job_inputs(config,stage,resume=False,checkpoint=None):
    for k in ['backend_config_id','model_path','model_revision','asr_path','asr_revision','cases','results_root','lora_data','lora_output','policy_artifact']:
        if k not in config:raise ValueError('Missing config '+k)
    for k in ['model_revision','asr_revision']:
        if not config[k] or config[k].startswith('__'):raise ValueError('Record actual exact model revision before execution')
    for k in ['model_path','asr_path']:
        if not Path(config[k]).is_dir():raise FileNotFoundError('Offline weights missing '+k)
    splits=['development'] if stage=='smoke' else ['train','development','calibration'] if stage=='pilot' else ['test']
    if stage in {'lora','lora_smoke','lora_eval'}:
        from .lora import audit_data
        selected=['train','development','test'] if stage=='lora_eval' else ['train','development']
        audit_data(*(rows(config['lora_data'][s]) for s in selected),shared_catalogue=config.get('catalogue',[]))
        if stage=='lora_eval':validate_adapter_eval(config)
        elif resume and not checkpoint and not config.get('lora_resume'):raise ValueError('LoRA resume requires an explicit checkpoint path')
    else:
        validate_manifest([r for path in config['cases'].values() for r in rows(path)])
        for split in splits:
            data=rows(config['cases'][split]);validate_manifest(data)
            if any(c['split']!=split or c.get('data_origin')!='human_reviewed' or not c.get('reference_text') or not c.get('transcript_provenance') for c in data):raise ValueError('Human-reviewed inputs, independent reference and declared split required')
        if stage in {'main','replication','controls'}:
            from .controls import check_policy_test
            check_policy_test(load(config['policy_artifact']),rows(config['cases']['test']),config['backend_config_id'],'actual_run')
        if stage in {'main','replication'}:
            from .budget import STAGES
            plan=load(Path(config['results_root'])/'pilot_plan.json')
            if not plan['can_run'] or plan['mode']!=config.get('analysis_mode','exploratory') or plan['estimated_main_seconds_with_25pct_margin']>STAGES[stage]:raise ValueError('Actual pilot precision/mode/time gate failed')
        if stage=='replication':validate_replication(config)
        if stage=='controls':
            from .paired_audit import analyze
            main=Path(config['results_root'])/'main'
            main_contract=load(main/'input_contract.json')
            if main_contract['config']!=config or main_contract['cases']!=rows(config['cases']['test']):raise ValueError('Actual fixed baseline contract differs')
            analyze(rows(main/'outcomes.jsonl'))
    root=Path(config['results_root'])
    outputs=[root/stage] if stage in {'smoke','main','replication'} else [root/s for s in ['train','development','calibration']] if stage=='pilot' else []
    if stage=='controls':
        if (root/'controls/comparison.json').exists():raise ValueError('Complete controls cannot be charged twice')
        outputs=[root/'controls'/s for s in ['fixed','development_fixed','threshold','ridge','ridge_no_history','matched_random']]
    if outputs and all((out/'complete.json').exists() for out in outputs):raise ValueError('Collection already complete; run CPU cli finalize instead of reserving another paid job')
    for out in outputs:
        if out.exists() and any(out.iterdir()):
            if not resume:raise ValueError('Partial stage requires --resume before paid submission')
            contract=load(out/'input_contract.json')
            if contract['config']!=config:raise ValueError('Partial-run config changed')
            split='development' if stage=='smoke' else out.name if stage=='pilot' else 'test'
            expected=rows(config['cases'][split])
            if stage=='smoke':
                eid=next(c['episode_id'] for c in expected if c['eligible'] and c['task_type']=='prior_required');expected=[c for c in expected if c['episode_id']==eid]
            if contract['cases']!=expected:raise ValueError('Partial-run input population changed')
            if stage=='controls' and out.name!='fixed' and contract['selector_artifact']!=load(config['policy_artifact']):raise ValueError('Partial-run selector content changed')
    if stage in {'lora','lora_smoke'}:
        out=Path(config['lora_output']+('_smoke' if stage=='lora_smoke' else ''))
        if (out/'complete.json').exists():raise ValueError('Completed adapter stage cannot be charged twice')
        if out.exists() and any(out.iterdir()) and not resume:raise ValueError('Partial adapter training requires explicit checkpoint resume')
        if resume:
            p=Path(checkpoint or config.get('lora_resume'))
            if not (p/'complete.json').exists():raise ValueError('Resume needs a completed adapter checkpoint')
    if stage=='lora_eval':
        if (root/'lora_paired/prompt_vs_adapter.json').exists():raise ValueError('Complete LoRA comparison cannot be charged twice')
        if ((root/'lora_correction').exists() or (root/'lora_paired').exists()) and not resume:raise ValueError('Partial LoRA evaluation requires --resume')
    return True


def preflight(config,root):
    root=Path(root);missing=[]
    for k in ['model_path','asr_path']:
        if not Path(config.get(k,'__missing')).is_dir():missing.append(k)
    for s,p in config.get('cases',{}).items():
        if not Path(p).is_file():missing.append('cases.'+s)
    policy=load(root/'.aris/resource_policy.json')
    return {'local_read_only':True,'model_loaded':False,'remote_connected':False,'missing_assets':missing,
            'execution_hold':policy.get('gpu_execution'),'released':policy.get('gpu_execution')=='released_by_user',
            'target':'BSCC-N32-H A100 gpu only','budget_total_cny':200,'gpu_cost_cap_cny':178.75,
            'actual_gpu_smoke_passed':False,'ready_to_submit':False,'next':'independent labels/assets and actual site/price/balance verification, then user release'}
