"""CPU preparation/metrics and separately guarded public A100 execution."""
import argparse,json
from pathlib import Path
from .io_utils import load,save,rows
from . import public_jobs


def main():
    parser=argparse.ArgumentParser();sub=parser.add_subparsers(dest='command',required=True)
    for name in ['prepare','audit','preflight','pairs','campaign','submit','render','evaluate','finalize','compare']:
        p=sub.add_parser(name);p.add_argument('--config',required=True)
        if name in {'campaign','submit','render','finalize'}:
            stages=['public_main','public_controls','public_diagnostics','public_lora_eval'] if name=='finalize' else [s for s in __import__('neurips_20261111.code.budget',fromlist=['STAGES']).STAGES if s.startswith('public_')]
            p.add_argument('--stage',choices=stages,required=True)
        if name in {'campaign','submit'}:p.add_argument('--execute',action='store_true')
        if name in {'campaign','submit','render'}:p.add_argument('--resume',action='store_true');p.add_argument('--checkpoint')
        if name=='evaluate':p.add_argument('--input',required=True);p.add_argument('--output',required=True)
        if name=='compare':p.add_argument('--stages',nargs='+',default=['public_main','public_controls','public_lora_eval'])
    a=parser.parse_args();config=load(a.config)
    if a.command=='prepare':result=public_jobs.prepare(config)
    elif a.command=='audit':
        from .public_leakage import check
        result=check(config)
    elif a.command=='preflight':result=public_jobs.preflight(config)
    elif a.command=='pairs':result=public_jobs.create_pairs(config)
    elif a.command=='compare':
        from .public_finalize import compare
        result=compare(config,a.stages)
    elif a.command=='campaign':
        if not a.execute:raise PermissionError('Explicit --execute required')
        result=public_jobs.campaign(config,a.stage,a.resume,a.checkpoint)
    elif a.command in {'render','submit'}:
        from .budget import render,submit
        result=render(a.stage,a.config,public_jobs.PROJECT,a.resume,a.checkpoint) if a.command=='render' else submit(a.stage,a.config,public_jobs.PROJECT,a.execute,a.resume,a.checkpoint)
        if isinstance(result,Path):result={'script':str(result),'submitted':False}
    elif a.command=='finalize':
        from .public_metrics import aggregate
        folder=Path(config['results_root'])/a.stage;contract=load(folder/'contract.json')
        if contract['config']!=config:raise ValueError('Finalization configuration differs')
        cases=list(public_jobs.selected_cases(config));expected=[{'dataset':c['dataset'],'id':c['id'],'signature':public_jobs.signature(c)} for c in cases]
        if a.stage=='public_lora_eval':cases=[c for c in cases if c['dataset']=='voxmem'];expected=[e for e in expected if e['dataset']=='voxmem']
        if contract['cases']!=expected:raise ValueError('Finalization source cases differ')
        predictions=[load(p) for p in sorted((folder/'items').glob('*.json'))]
        result=aggregate(cases,predictions,expected_methods=contract['methods']);save(folder/'metrics.json',result)
    else:
        from .public_metrics import aggregate
        result=aggregate(public_jobs.selected_cases(config),rows(a.input),expected_methods=config['methods']);save(a.output,result)
    print(json.dumps({k:v for k,v in result.items() if k not in {'case_manifest','per_item'}} if isinstance(result,dict) else result,ensure_ascii=True,indent=2))


if __name__=='__main__':main()
