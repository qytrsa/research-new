"""Full-denominator analysis of actual local-judge annotations, not ground truth."""
import argparse
from collections import defaultdict,Counter
import hashlib,json
from pathlib import Path
from .io_utils import rows,load,save,write_rows
from .revision_semantic_judge import verdict
from .revision_gap_analysis import paired_interval


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def annotation_bounds(correct,protocol_valid=True):
    if correct is not None and type(correct) is not bool:raise ValueError('Binary automatic annotation or unresolved only')
    return (0.,0.) if not protocol_valid else ((0.,1.) if correct is None else (float(correct),float(correct)))


def contrast(first,second,metric):
    if not first or set(first)!=set(second):raise ValueError('Exact full matched contrast required')
    lower=upper=0.;groups=defaultdict(list);unresolved=0
    for ident,a in first.items():
        b=second[ident]
        if (a['group_id'],a['stratum'],a['evidence_type'])!=(b['group_id'],b['stratum'],b['evidence_type']):raise ValueError('Pairing metadata changed')
        al,au=a[metric+'_lower'],a[metric+'_upper'];bl,bu=b[metric+'_lower'],b[metric+'_upper']
        lower+=bl-au;upper+=bu-al
        unresolved+=int(al!=au or bl!=bu)
        groups[a['group_id']].append(bl-al)
    means=[sum(v)/len(v) for _,v in sorted(groups.items())]
    return {'n':len(first),'groups':len(means),'automatic_annotation_delta_lower':lower/len(first),
            'automatic_annotation_delta_upper':upper/len(first),'unresolved_pairs':unresolved,
            'group_equal_mean_delta':sum(means)/len(means) if not unresolved else None,
            'descriptive_group_bootstrap_95':paired_interval(means) if not unresolved else None,
            'confirmatory':False,'not_bounds_on_true_semantic_accuracy':True}


def analyze(export,judgments,legacy_analysis,audit_sample,destination):
    export=Path(export);judgments=Path(judgments);legacy_analysis=Path(legacy_analysis);audit_sample=Path(audit_sample);dest=Path(destination)
    if dest.exists():raise ValueError('New actual semantic analysis destination required')
    execution=load(judgments/'execution_summary.json');run=load(judgments/'run_contract.json');contract=load(export/'export_contract.json')
    if execution.get('complete') is not True or execution.get('completed_requests')!=2021 or execution.get('missing')!=0:
        raise ValueError('Incomplete semantic execution cannot be a full main result')
    if run['export_contract_sha256']!=sha(export/'export_contract.json'):raise ValueError('Executed blinded source contract drift')
    for name,key in [('blind_requests.jsonl','blind_request_file_sha256'),('private_condition_mapping.jsonl','mapping_file_sha256')]:
        if sha(export/name)!=contract[key]:raise ValueError('Request/mapping bytes changed')
    requests={r['request_id']:r for r in rows(export/'blind_requests.jsonl')}
    files=list((judgments/'items').glob('*.json'))
    if len(files)!=2021 or {p.stem for p in files}!=set(requests):raise ValueError('Missing/foreign/duplicate semantic judgments')
    actual={}
    for path in files:
        r=load(path)
        if r['request_id']!=path.stem or r['model_digest']!=run['digest'] or r.get('ground_truth') is not False:
            raise ValueError('Automatic-judge provenance drift')
        if r.get('hardware_ok') is not True or r['options']['num_gpu']!=0 or any(x['size_vram']!=0 for x in r['cpu_runner_receipt']):
            raise ValueError('CPU execution could not be verified')
        if r['correct'] is not None:
            if verdict(r['raw']) is not r['correct'] or r['reply'].get('done_reason')!='stop':raise ValueError('Saved automatic verdict differs from complete raw reply')
        elif not r.get('error'):raise ValueError('Unresolved judgment lacks retained error')
        actual[r['request_id']]=r
    mapping=rows(export/'private_condition_mapping.jsonl')
    if len(mapping)!=3032 or len({(r['model'],r['id'],r['arm'],r['mode']) for r in mapping})!=3032:
        raise ValueError('Primary3032 mappings incomplete')
    legacy={}
    source_hashes={str(judgments/'execution_summary.json'):sha(judgments/'execution_summary.json'),str(judgments/'run_contract.json'):sha(judgments/'run_contract.json'),str(export/'export_contract.json'):sha(export/'export_contract.json')}
    for model in ['small','strong']:
        path=legacy_analysis/(model+'_vox')/'per_item.jsonl';source_hashes[str(path)]=sha(path)
        for r in rows(path):
            if r['arm'] in ['p00','p11']:legacy[model,r['id'],r['arm'],r['mode']]=r
    details=[]
    for row in mapping:
        key=tuple(row[k] for k in ['model','id','arm','mode']);old=legacy[key];judge=actual[row['request_id']]
        if (row['group_id'],row['stratum'],row['evidence_type'])!=(old['group_id'],old['stratum'],old['evidence_type']):raise ValueError('Automatic/legacy cohort mismatch')
        detail={**row,'judge_correct':judge['correct'],'strict_shape':old['schema_valid'],'frozen_parser_valid':old['frozen_proxy_valid'],
                'legacy_reference_f1':old['token_f1_proxy'],'not_human_annotation':True}
        for metric,valid in [('semantic',True),('joint_protocol_semantic',old['schema_valid'] and old['frozen_proxy_valid'])]:
            lo,hi=annotation_bounds(judge['correct'],valid)
            detail[metric+'_lower']=lo;detail[metric+'_upper']=hi
        details.append(detail)
    levels=[];pairs=[];interactions=[]
    for model in ['small','strong']:
        for stratum in ['answerable','refusal']:
            for subset in ['all','speaker_information','speech_semantics']:
                selected=[r for r in details if r['model']==model and r['stratum']==stratum and (subset=='all' or r['evidence_type']==subset)]
                if not selected:continue
                cells={(mode,arm):{r['id']:r for r in selected if r['mode']==mode and r['arm']==arm} for mode in ['free','json'] for arm in ['p00','p11']}
                if any(set(c)!=set(cells['free','p00']) for c in cells.values()):raise ValueError('Full same-question primary cells missing')
                for (mode,arm),data in cells.items():
                    for metric in ['semantic','joint_protocol_semantic']:
                        levels.append({'model':model,'mode':mode,'arm':arm,'stratum':stratum,'subset':subset,'metric':metric,'n':len(data),
                            'automatic_correct_lower':sum(r[metric+'_lower'] for r in data.values())/len(data),
                            'automatic_correct_upper':sum(r[metric+'_upper'] for r in data.values())/len(data),
                            'unresolved':sum(r[metric+'_lower']!=r[metric+'_upper'] for r in data.values()),
                            'strict_shape_n':sum(r['strict_shape'] for r in data.values()),'not_true_accuracy_certificate':True})
                for metric in ['semantic','joint_protocol_semantic']:
                    for mode in ['free','json']:
                        pairs.append({'model':model,'mode':mode,'stratum':stratum,'subset':subset,'metric':metric,
                                      'contrast':'p11 minus p00',**contrast(cells[mode,'p00'],cells[mode,'p11'],metric)})
                    ds=defaultdict(list);unknown=False;low=up=0.
                    for ident,r in cells['free','p00'].items():
                        il=iu=0.
                        for mode,arm,sign in [('json','p11',1),('json','p00',-1),('free','p11',-1),('free','p00',1)]:
                            a=cells[mode,arm][ident];lo=a[metric+'_lower'];hi=a[metric+'_upper']
                            il+=sign*(lo if sign>0 else hi);iu+=sign*(hi if sign>0 else lo);unknown|=lo!=hi
                        low+=il;up+=iu;ds[r['group_id']].append(il)
                    means=[sum(v)/len(v) for _,v in sorted(ds.items())]
                    interactions.append({'model':model,'stratum':stratum,'subset':subset,'metric':metric,
                        'contrast':'(JSON p11-p00) minus (free p11-p00)','n':len(cells['free','p00']),'groups':len(means),
                        'automatic_annotation_delta_lower':low/len(cells['free','p00']),'automatic_annotation_delta_upper':up/len(cells['free','p00']),
                        'group_equal_mean_delta':sum(means)/len(means) if not unknown else None,
                        'descriptive_group_bootstrap_95':paired_interval(means) if not unknown else None,'confirmatory':False})
    annotations=rows(audit_sample/'blind_audit_annotations.jsonl');sample=rows(audit_sample/'blind_audit_items.jsonl')
    sample_contract=load(audit_sample/'sample_contract.json')
    if sha(audit_sample/'blind_audit_items.jsonl')!=sample_contract['public_sha256'] or len(annotations)!=100 or {r['request_id'] for r in annotations}!={r['request_id'] for r in sample}:
        raise ValueError('Independent automatic audit sample missing/changed')
    checked=[]
    for annotation in annotations:
        v=annotation['verdict']
        if v not in ['correct','incorrect','unresolved'] or annotation.get('ground_truth') is not False:
            raise ValueError('Invalid automatic audit annotation')
        primary=actual[annotation['request_id']]['correct'];audit=None if v=='unresolved' else v=='correct'
        checked.append({'request_id':annotation['request_id'],'primary_judge':primary,'blind_automatic_audit':audit,
                        'agreement':None if primary is None or audit is None else primary==audit})
    comparable=[r for r in checked if r['agreement'] is not None]
    agreement={'sample_n':100,'comparable_n':len(comparable),'unresolved_n':100-len(comparable),
        'agree_n':sum(r['agreement'] for r in comparable),'disagree_n':sum(not r['agreement'] for r in comparable),
        'concordance_on_comparable':sum(r['agreement'] for r in comparable)/len(comparable) if comparable else None,
        'full100_concordance_lower':sum(r['agreement'] for r in comparable)/100,
        'full100_concordance_upper':(sum(r['agreement'] for r in comparable)+100-len(comparable))/100,
        'confusion_counts':dict(Counter(str(r['primary_judge'])+'|'+str(r['blind_automatic_audit']) for r in checked)),
        'stratified_sample_not_population_accuracy':True,'neither_judge_is_human_or_publisher_ground_truth':True,
        'audit_runtime_identity_unattested':True}
    source_hashes[str(audit_sample/'blind_audit_annotations.jsonl')]=sha(audit_sample/'blind_audit_annotations.jsonl')
    source_hashes[str(audit_sample/'sample_contract.json')]=sha(audit_sample/'sample_contract.json')
    dest.mkdir(parents=True);write_rows(dest/'per_primary_cell.jsonl',details);write_rows(dest/'automatic_audit_comparisons.jsonl',checked)
    report={'complete':True,'model_judge_annotations':True,'model_ground_truth_created':False,'human_validation':False,
        'official_leaderboard_score':False,'exposed_vox_population':True,'new_test_population':False,
        'primary_cells':3032,'unique_model_requests':2021,'model':run['model'],'model_digest':run['digest'],
        'levels':levels,'paired_comparisons':pairs,'decoder_interactions':interactions,'automatic_crosscheck':agreement,
        'total_judge_wall_seconds_sum':sum(r['elapsed_seconds'] for r in actual.values()),
        'uncertainty':'Descriptive family bootstrap, conditioning on fixed fallible automatic judgments; shared histories/voices and multiple contrasts limit generalization.',
        'source_hashes':source_hashes,'analysis_code_sha256':sha(__file__),'gpu_used':False}
    save(dest/'summary.json',report);return report


def main():
    p=argparse.ArgumentParser()
    for name in ['export','judgments','legacy-analysis','audit-sample','destination']:p.add_argument('--'+name,required=True)
    a=p.parse_args();r=analyze(a.export,a.judgments,a.legacy_analysis,a.audit_sample,a.destination)
    print(json.dumps({'complete':True,'primary_cells':r['primary_cells'],'crosscheck':r['automatic_crosscheck']}),flush=True)


if __name__=='__main__':main()
