"""CPU-only cross-stage comparisons under matching frozen native contracts."""
from pathlib import Path
from .io_utils import load,save,rows
from .public_data import signature
from .public_jobs import selected_cases
from .public_metrics import aggregate,applicable_methods


def compare(config,stages=('public_main','public_controls','public_lora_eval'),allow_fixtures=False):
    root=Path(config['results_root']);cases=list(selected_cases(config));signatures={(c['dataset'],c['id']):signature(c) for c in cases};predictions=[];methods=[];identities=set()
    for stage in stages:
        if stage not in {'public_main','public_controls','public_lora_eval'}:raise ValueError('Operational stages only; diagnostics cannot select a winner')
        folder=root/stage;contract=load(folder/'contract.json')
        if not (folder/'complete.json').exists() or contract['config']!=config:raise ValueError('Incomplete or mismatched operational stage')
        if contract['backend']['model_revision']!=config['model_revision']:raise ValueError('Different reader base across stages')
        if stage=='public_lora_eval' and not contract['backend'].get('adapter_path'):raise ValueError('Missing selected adapter lineage')
        if contract['origin']!='actual_run' and not (allow_fixtures and contract['origin']=='software_fixture'):raise ValueError('Fixture stage cannot enter actual comparison')
        if any(signatures.get((r['dataset'],r['id']))!=r['signature'] for r in contract['cases']):raise ValueError('Source labels/history changed across stages')
        stage_cases={(r['dataset'],r['id']) for r in contract['cases']};expected_cases={(c['dataset'],c['id']) for c in cases if stage!='public_lora_eval' or c['dataset']=='voxmem'}
        if stage_cases!=expected_cases:raise ValueError('Stage silently changes population')
        if set(methods)&set(contract['methods']):raise ValueError('Repeated methods across stage outputs')
        methods+=contract['methods'];records=rows(folder/'predictions.jsonl');expected={(c['dataset'],c['id'],m) for c in cases if (c['dataset'],c['id']) in stage_cases for m in contract['methods'] if m in applicable_methods(c)}
        observed={(r['dataset'],r['id'],r['method']) for r in records}
        if expected!=observed or len(observed)!=len(records):raise ValueError('Complete marker has missing/duplicate records')
        predictions.extend(records)
    report=aggregate(cases,predictions,allow_fixtures,methods);report['source_stages']=list(stages);report['same_frozen_base_and_data']=True
    save(root/'operational_comparison.json',report);return report
