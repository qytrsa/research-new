"""Revision entrypoint. Model and paid execution are opt-in and guarded."""
import argparse
import copy
import json
from pathlib import Path
from .io_utils import rows, save, load, write_rows
from .paired_audit import analyze

PROJECT=Path(__file__).resolve().parents[2]
POLICY=PROJECT/'.aris/resource_policy.json'


def backend(config,adapter=False,asr=True):
    from .runtime import OfflineBackend,CausalGenerator
    c=copy.deepcopy(config)
    if adapter:
        best=load(config['lora_output']+'/best.json');c['adapter_path']=best['checkpoint']
        if best['base_identity']!=config['model_revision']:raise ValueError('Adapter and reader base revisions differ')
    else:c.pop('adapter_path',None)
    return (OfflineBackend if asr else CausalGenerator)(c,POLICY)


def collect_job(config,split,output,actions=('base','correct'),resume=False,adapter=False,selector=None,policy_name=None):
    from .collection import collect
    from .runtime import require_a100
    require_a100(POLICY)
    c=copy.deepcopy(config)
    if adapter:c['backend_config_id']+='-lora'
    from .dataset import validate_manifest
    validate_manifest([r for path in config['cases'].values() for r in rows(path)])
    data=rows(c['cases'][split])
    if split=='test' and not adapter:
        from .controls import check_policy_test
        check_policy_test(load(config['policy_artifact']),data,config['backend_config_id'],'actual_run')
    if resume and (Path(output)/'complete.json').exists():
        from .finalize import recorded
        return recorded(config,Path(output),split,actions,adapter)
    b=backend(c,adapter)
    return collect(data,c,b,output,actions,resume,selector,policy_name)


def train_job(config,resume=None,smoke=False):
    from .runtime import CausalGenerator,require_a100
    from .lora import audit_data,train,attach,DEFAULTS
    require_a100(POLICY)
    paths=config['lora_data'];tr=rows(paths['train']);dev=rows(paths['development'])
    audit_data(tr,dev,shared_catalogue=config.get('catalogue',[]))
    hp={**DEFAULTS,**config.get('lora_hparams',{})}
    if smoke:hp.update(steps=2,save_every=1,eval_every=2,accumulation=1)
    base=copy.deepcopy(config);base.pop('adapter_path',None);b=CausalGenerator(base,POLICY)
    model=attach(b.model,hp)
    return train(model,b.tokenizer,tr,dev,config['lora_output']+('_smoke' if smoke else ''),hp,resume,config['model_revision'],config.get('catalogue',[]))


def evaluate_lora_job(config,resume=False):
    from .lora import audit_data,compare
    from .runtime import require_a100
    require_a100(POLICY);data=config['lora_data'];tr=rows(data['train']);dev=rows(data['development']);test=rows(data['test'])
    audit_data(tr,dev,test,config.get('catalogue',[]))
    contract=load(Path(load(config['lora_output']+'/best.json')['checkpoint'])/'contract.json')
    if contract['train']!=tr or contract['development']!=dev or contract['shared_catalogue']!=config.get('catalogue',[]):raise ValueError('Evaluation does not match selected adapter training contract')
    b=backend(config,True,False)
    def prompt(messages,limit,role):return b.generate(messages,limit,'prompt_corrector')
    b.generate([{'role':'user','content':'Return UNKNOWN.'}],2,'corrector')
    report=compare(test,prompt,b.generate,b.evidence_origin,config.get('seed',42),Path(config['results_root'])/'lora_correction',resume,b.metadata);report['backend_metadata']=b.metadata
    save(Path(config['results_root'])/'lora_correction_comparison.json',report)
    return report


def control_job(config,resume=False):
    from .collection import collect
    from .controls import check_policy_test,frozen_selector,summarize,oracle_diagnostic
    from .runtime import require_a100
    require_a100(POLICY);data=rows(config['cases']['test']);artifact=load(config['policy_artifact']);check_policy_test(artifact,data,config['backend_config_id'],'actual_run')
    root=Path(config['results_root']);main_contract=load(root/'main/input_contract.json')
    if main_contract['config']!=config or main_contract['cases']!=data:raise ValueError('Fixed baseline must match actual primary input contract')
    records=rows(root/'main/outcomes.jsonl');analyze(records)
    b=backend(config);output=root/'controls'
    if b.metadata!=artifact['runtime_metadata']:raise ValueError('Selected-path runtime differs from frozen fitting runtime')
    records+=collect(data,config,b,output/'fixed',('temporal_base','temporal_correct','lookup_base','lookup_correct'),resume)
    for name in ['development_fixed','threshold','ridge','ridge_no_history','matched_random']:
        records+=collect(data,config,b,output/name,('selected',),resume,frozen_selector(artifact,name,config.get('seed',42)),name,selector_artifact=artifact)
    from .finalize import finalize
    return finalize(config,'controls',PROJECT)


def campaign(config,stage,resume=False,checkpoint=None):
    from .runtime import require_a100
    from .finalize import finalize
    require_a100(POLICY);root=Path(config['results_root'])
    if stage=='smoke':
        from .collection import collect
        data=rows(config['cases']['development']);eid=next(c['episode_id'] for c in data if c['eligible'] and c['task_type']=='prior_required');data=[c for c in data if c['episode_id']==eid]
        output=collect(data,config,backend(config),root/'smoke',resume=resume)
        return finalize(config,'smoke',PROJECT)
    if stage=='pilot':
        for split in ['train','development','calibration']:
            collect_job(config,split,root/split,resume=resume)
        return finalize(config,'pilot',PROJECT)
    if stage in {'main','replication'}:
        if stage=='replication':
            from .preflight import validate_replication
            validate_replication(config)
        from .budget import STAGES
        plan=load(root/'pilot_plan.json')
        if not plan['can_run'] or plan['mode']!=config.get('analysis_mode','exploratory') or plan['estimated_main_seconds_with_25pct_margin']>STAGES[stage]:raise ValueError('Pilot precision/mode/cost gate failed before test inference')
        collect_job(config,'test',root/stage,resume=resume)
        return finalize(config,stage,PROJECT)
    if stage in {'lora','lora_smoke'}:return train_job(config,checkpoint or config.get('lora_resume'),stage=='lora_smoke')
    if stage=='lora_eval':
        report=evaluate_lora_job(config,resume)
        collect_job(config,'test',root/'lora_paired',resume=resume,adapter=True)
        return finalize(config,'lora_eval',PROJECT)
    if stage=='controls':return control_job(config,resume)
    raise ValueError('Unknown campaign stage')


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('analyze'); p.add_argument('--input', required=True); p.add_argument('--output', required=True); p.add_argument('--allow-fixtures', action='store_true')
    p=commands.add_parser('prepare');p.add_argument('--episodes',required=True);p.add_argument('--output',required=True)
    p=commands.add_parser('derive');p.add_argument('--episodes',required=True);p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=42)
    p=commands.add_parser('summarize');p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--allow-fixtures',action='store_true')
    p=commands.add_parser('fit');p.add_argument('--train',required=True);p.add_argument('--development',required=True);p.add_argument('--calibration',required=True);p.add_argument('--output',required=True);p.add_argument('--cost-per-second',type=float,default=0.);p.add_argument('--allow-fixtures',action='store_true')
    p=commands.add_parser('convert-synthetic');p.add_argument('--train',required=True);p.add_argument('--development',required=True);p.add_argument('--test',required=True);p.add_argument('--output',required=True)
    for name in ['collect','controls','train-lora','lora-eval','campaign','preflight','render','submit']:
        p=commands.add_parser(name);p.add_argument('--config',required=True);p.add_argument('--execute',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--checkpoint')
        if name=='collect':p.add_argument('--split',choices=['train','development','calibration','test'],default='test');p.add_argument('--output',required=True)
        if name in {'campaign','render','submit'}:
            from .budget import STAGES
            p.add_argument('--stage',choices=STAGES,required=True)
    p=commands.add_parser('account');p.add_argument('--job-id',required=True);p.add_argument('--receipt',required=True)
    p=commands.add_parser('finalize');p.add_argument('--config',required=True);p.add_argument('--stage',choices=['smoke','pilot','main','replication','controls','lora_eval'],required=True);p.add_argument('--allow-fixtures',action='store_true')
    a = parser.parse_args()
    if a.command == 'analyze':
        save(a.output, analyze(rows(a.input), a.allow_fixtures))
    elif a.command in {'prepare','derive'}:
        from .dataset import prepare
        episodes=rows(a.episodes);output=Path(a.output)
        if output.exists() and any(output.iterdir()):raise ValueError('Use fresh data output')
        output.mkdir(parents=True,exist_ok=True)
        if a.command=='derive':
            from speechlab.audio import derive_channel
            for i,e in enumerate(episodes):
                e['audio_assets']={}
                for name,legacy in [('base','telephone'),('degraded','strong_degradation')]:
                    path=output/(str(i)+'_'+name+'.wav');provenance=derive_channel(e['raw_audio_path'],path,legacy,a.seed+i)
                    e['audio_assets'][name]={'id':e['case']['episode_id']+'-'+name,'path':str(path.resolve()),'provenance':provenance}
            write_rows(output/'derived_episodes.jsonl',episodes)
        cases=prepare(episodes);write_rows(output/'cases.jsonl',cases)
        for split in ['train','development','calibration','test']:write_rows(output/(split+'.jsonl'),[c for c in cases if c['split']==split])
    elif a.command=='summarize':
        from .controls import summarize
        save(a.output,summarize(rows(a.input),a.allow_fixtures))
    elif a.command=='fit':
        from .controls import fit_policies
        save(a.output,fit_policies(rows(a.train),rows(a.development),rows(a.calibration),a.cost_per_second,a.allow_fixtures))
    elif a.command=='convert-synthetic':
        from .lora import convert_synthetic
        out=Path(a.output)
        if out.exists() and any(out.iterdir()):raise ValueError('Use a fresh synthetic conversion output')
        data,audit=convert_synthetic(rows(a.train),rows(a.development),rows(a.test))
        for split,value in data.items():write_rows(out/(split+'.jsonl'),value)
        save(out/'audit.json',audit)
    elif a.command=='account':
        from .budget import account
        print(json.dumps(account(PROJECT,a.job_id,load(a.receipt))))
    elif a.command=='finalize':
        from .finalize import finalize
        finalize(load(a.config),a.stage,PROJECT,a.allow_fixtures)
    else:
        config=load(a.config)
        if a.command=='preflight':
            from .preflight import preflight
            print(json.dumps(preflight(config,PROJECT),indent=2));return
        if a.command in {'render','submit'}:
            from .budget import render,submit
            result={'script':str(render(a.stage,a.config,PROJECT,a.resume,a.checkpoint)),'submitted':False} if a.command=='render' else submit(a.stage,a.config,PROJECT,a.execute,a.resume,a.checkpoint)
            print(json.dumps(result,indent=2));return
        if not a.execute:raise PermissionError('Model execution requires --execute and actual released A100 allocation')
        if a.command=='collect':collect_job(config,a.split,a.output,resume=a.resume)
        elif a.command=='controls':control_job(config,a.resume)
        elif a.command=='train-lora':train_job(config,a.checkpoint or config.get('lora_resume'))
        elif a.command=='lora-eval':evaluate_lora_job(config,a.resume)
        elif a.command=='campaign':campaign(config,a.stage,a.resume,a.checkpoint)


if __name__ == '__main__':
    main()
