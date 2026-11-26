"""Frozen automatic reference proxies and conservative typed secondary checks."""
import argparse,json,random
from collections import Counter,defaultdict
from pathlib import Path
from .io_utils import rows,load,save,write_rows
from .public_metrics import parse_response,equivalent,token_f1,normalize
from .revision_metrics import typed_check,probe_score,strict_schema_valid

def endpoints(raw,label,dataset):
    if dataset=='lsprobe':return probe_score(raw,label)
    pred,error=parse_response(raw);valid=error is None
    expected=label['expected_abstention'];answers=label.get('answers',[label['reference']])
    em=float(valid and (pred['abstained'] if expected else not pred['abstained'] and any(equivalent(pred['answer'],a,label.get('answer_normalization','')) for a in answers)))
    f1=float(valid and pred['abstained']) if expected else (max(token_f1(pred['answer'],normalize(a)) for a in answers) if valid and not pred['abstained'] else 0.)
    typed=typed_check(raw,{**label,'expected_response':'refuse' if expected else 'answer'})
    structural=strict_schema_valid(raw)
    return {'schema_valid':structural,'frozen_proxy_valid':valid,'reference_em':em,'token_f1_proxy':f1,
        'strict_reference_em':em*structural,'strict_token_f1_proxy':f1*structural,
        'typed_lower':typed['correct_lower'],'typed_upper':typed['correct_upper'],'typed_resolved':typed['resolved']}

def bootstrap(values,seed=42):
    if len(values)<2:return None
    rng=random.Random(seed);xs=sorted(sum(rng.choice(values) for _ in values)/len(values) for _ in range(2000))
    return [xs[49],xs[1949]]

def typed_contrast(first,second):
    """Item-weighted partial identification on the complete matched population."""
    return {'metric':'typed_identification_bounds','n':len(first),
            'delta_lower':sum(second[i]['typed_lower']-first[i]['typed_upper'] for i in first)/len(first),
            'delta_upper':sum(second[i]['typed_upper']-first[i]['typed_lower'] for i in first)/len(first),
            'both_resolved':sum(first[i]['typed_resolved'] and second[i]['typed_resolved'] for i in first),
            'not_confidence_interval':True,'full_population_retained':True}

def check_probe_source(prepared,config,contract,labels,inputs):
    """Reproduce the unsigned released probe prompts from source records and actual saved embeddings."""
    from .revision_probe import ordinary_probe,messages
    root=Path(__file__).resolve().parents[2]
    source_dir=root/config['source']
    source=rows(source_dir/'probe_test.jsonl')
    declared=load(source_dir/'SOURCE_VALIDATION.json')['probe']
    if (len(source)!=declared['cases'] or len(source)!=len(labels) or
            [r['id'] for r in source]!=contract['case_ids'] or set(contract['case_ids'])!=set(labels)):
        raise ValueError('Controlled probe differs from program-specified source population')
    audio={r['id']:r for r in rows(source_dir/'source_audio.jsonl')}
    acquired_rows=rows((prepared.parent/Path(config['acquisitions']).name)/'acquisitions.jsonl')
    acquired={r['id']:r for r in acquired_rows}
    if len(acquired)!=len(acquired_rows):raise ValueError('Duplicate source acquisitions')
    by_input={(r['id'],r['arm']):r for r in inputs}
    for index,c in enumerate(source):
        label=labels[c['id']]
        if any(label[k]!=c[k] for k in ['reference','target_record_id','query_source_speaker_id','label_origin','natural_spoken_fact']):
            raise ValueError('Controlled code/reference/identity labels differ from source')
        records=c['records'];query=audio[c['query_audio_id']]
        if (len(records)!=8 or any(len({r[k] for r in records})!=8 for k in ['record_id','source_speaker_id','code']) or
                query['speaker_id']!=c['query_source_speaker_id'] or query['chapter_id']!=c['query_chapter_id']):
            raise ValueError('Controlled candidate population or query identity differs from source audio')
        for aid in [c['query_audio_id']]+[r['audio_id'] for r in records]:
            if (audio[aid]['source_split']!='test-other' or acquired[aid]['origin']!='actual_run' or
                    audio[aid]['audio_info']['sha256']!=acquired[aid]['audio_sha256']):
                raise ValueError('Probe clip differs from actual held-out acquisition')
        for r in records:
            clip=audio[r['audio_id']]
            if r['source_speaker_id']!=clip['speaker_id'] or r['reference_text']!=clip['reference_text']:
                raise ValueError('Controlled record speaker/transcript differs from source audio')
        targets=[j for j,r in enumerate(records) if r['source_speaker_id']==query['speaker_id']]
        if len(targets)!=1:raise ValueError('Exactly one publisher-identity target required')
        j=targets[0];target=records[j]
        if target['record_id']!=label['target_record_id'] or target['code']!=label['reference'] or audio[target['audio_id']]['chapter_id']==query['chapter_id']:
            raise ValueError('Assigned reference must equal the cross-chapter identity target record code')
        visible=[{k:r[k] for k in ['record_id','reference_text','code']}|{'embedding':acquired[r['audio_id']]['embedding']} for r in records]
        ordinary,_=ordinary_probe(c['id'],visible,acquired[c['query_audio_id']]['embedding'],42+index)
        true_docs=[{'id':r['record_id'],'text':f"SPEAKER_{i+1:02d}: {r['reference_text']}\nAssigned code: {r['code']}"} for i,r in enumerate(records)]
        for arm,docs,tag in ordinary+[('true_tag_oracle',true_docs,f'SPEAKER_{j+1:02d}'),('gold_record_oracle',[true_docs[j]],None)]:
            saved=by_input[c['id'],arm]
            if (saved['messages']!=messages(docs,tag) or saved['selected_ids']!=[d['id'] for d in docs] or
                    saved['diagnostic']!=arm.endswith('oracle')):
                raise ValueError('Prepared controlled probe prompt or record IDs differ from reconstruction')

def check_reader_metadata(execution,receipt,backend,contract,predictions):
    if any(x.get('actual_run') is not True or x.get('pilot') is not False for x in (execution,receipt)):
        raise ValueError('Complete actual main outputs required; pilots/fixtures stay separate')
    if execution.get('prepared_contract')!=contract:
        raise ValueError('Executed input contract differs from supplied preparation')
    profile=execution.get('execution_profile')
    configs=Path(__file__).resolve().parents[1]/'configs'
    if profile not in (None,'native_xgrammar_batch8_v1'):raise ValueError('Unknown reader execution profile')
    config=load(configs/('readiness_revision_fast_20261113.json' if profile else 'readiness_revision_20261113.json'))
    model=execution['model']
    if (config!=execution['config'] or config['models']!=contract['models'] or model not in config['models'] or
            backend.get('model_revision')!=model['model_revision'] or backend.get('model_path')!=model['model_path'] or
            backend.get('adapter_path','missing') is not None or execution.get('inference_adapter','missing') is not None or
            backend.get('use_kv_cache') is not True or 'A100' not in backend.get('gpu','')):
        raise ValueError('Reader model, backend or configuration differs from frozen study')
    if (receipt.get('execution_profile')!=profile or backend.get('execution_profile')!=profile or
            backend.get('inference_batch_size')!=(8 if profile else 4) or
            profile and (backend.get('grammar_backend')!='xgrammar' or backend.get('mask_backend')!='torch_native' or
                         backend.get('xgrammar_version')!='0.2.9') or
            any(r.get('execution_profile')!=profile for r in predictions)):
        raise ValueError('Mixed or inconsistent reader execution profile')
    return config,model

def check_replays(executed,receipt,contract,predictions,labels):
    if (receipt.get('counts')!=dict.fromkeys(contract['modes'],contract['inputs']) or
            receipt.get('expected_per_mode')!=contract['inputs'] or receipt.get('old_replay_gate_remains_failed') is not True):
        raise ValueError('Completion counts or historical replay status differ from frozen study')
    def key(r):return (r['dataset'],r['id'],r['arm'],r['mode'])
    selected=set(contract['probe_ids']);first={key(r):r['raw'] for r in predictions if r['id'] in selected}
    replay=rows(executed/'replay.jsonl')
    if len(replay)!=len(first) or {key(r) for r in replay}!=set(first) or receipt.get('replays')!=len(replay):
        raise ValueError('Missing, duplicate or foreign replay cells')
    totals=Counter()
    for r in replay:
        a,b=r['first'],r['repeat'];label=labels[r['id']]
        if a!=first[key(r)] or not isinstance(b,str):raise ValueError('Replay differs from corresponding raw first pass')
        checks={'raw':a==b,'parsed':parse_response(a)==parse_response(b),
                'endpoint':endpoints(a,label,r['dataset'])==endpoints(b,label,r['dataset'])}
        for name,equal in checks.items():
            if r.get(name+'_equal') is not equal:raise ValueError('Replay comparison disagrees with saved raw outputs')
            totals[name]+=int(not equal)
    if any(receipt.get(name+'_mismatches')!=totals[name] for name in ['raw','parsed','endpoint']):
        raise ValueError('Replay mismatch totals differ from complete receipt')

def linked_vox_records(row):
    payload=json.loads(row['messages'][1]['content'])
    history=payload['history'];tag=payload['inferred_query_speaker']
    if [d['id'] for d in history]!=row['selected_ids']:raise ValueError('Serialized Vox history differs from selected IDs')
    return {d['id'] for d in history if tag is not None and tag in d['inferred_speakers']}

def analyze(prepared,executed,destination):
    prepared=Path(prepared);executed=Path(executed);dest=Path(destination)
    if dest.exists():raise ValueError('New analysis destination required')
    label_rows=rows(prepared/'labels.jsonl');labels={r['id']:r for r in label_rows};inputs=rows(prepared/'inputs.jsonl');predictions=rows(executed/'predictions.jsonl')
    contract=load(prepared/'contract.json')
    from .revision_reader import batches,validate_inputs
    from .public_data import signature
    if len(labels)!=len(label_rows):raise ValueError('Duplicate analysis labels')
    validate_inputs(inputs,contract,labels)
    probe=contract.get('synthetic_assigned_codes') is True
    if not probe:
        if signature(inputs)!=contract.get('input_signature'):raise ValueError('Prepared input content differs from frozen contract')
        if signature(label_rows)!=contract.get('label_signature'):raise ValueError('Prepared labels differ from frozen contract')
        if set(contract['answerable_ids'])!={q for q,l in labels.items() if not l['expected_abstention']}:raise ValueError('Vox oracle eligibility differs from labels')
    if (contract['cases']!=len(labels) or contract['modes']!=['free','json'] or
            contract['expected_generations_per_model']!=len(inputs)*2 or not contract['probe_ids'] or
            len(set(contract['probe_ids']))!=len(contract['probe_ids'])):
        raise ValueError('Declared population, modes or replay selection inconsistent')
    execution_contract=load(executed/'contract.json');execution=load(executed/'complete.json')
    config,model=check_reader_metadata(execution_contract,execution,load(executed/'backend.json'),contract,predictions)
    if any(r.get('model')!=model['key'] for r in predictions):raise ValueError('Mixed/wrong reader prediction models')
    input_by={(r['dataset'],r['id'],r['arm']):r for r in inputs}
    if any((r.get('dataset'),r.get('id'),r.get('arm')) not in input_by for r in predictions):raise ValueError('Unknown analysis input cell')
    if any(r.get('selected_ids')!=input_by[(r['dataset'],r['id'],r['arm'])]['selected_ids'] for r in predictions):raise ValueError('Reader delivery differs from prepared inputs')
    if probe:check_probe_source(prepared,config,contract,labels,inputs)
    planned={(r['dataset'],r['id'],r['arm'],mode) for r in inputs for mode in ['free','json']}
    if any(r.get('origin')!='actual_run' for r in predictions):raise ValueError('Complete actual main outputs required; pilots/fixtures stay separate')
    actual=[(r['dataset'],r['id'],r['arm'],r['mode']) for r in predictions]
    if len(set(actual))!=len(actual) or set(actual)!=planned:raise ValueError('Incomplete/duplicate result population')
    cohorts=batches(inputs,8 if execution_contract.get('execution_profile') else 4)
    sizes={(r['dataset'],r['id'],r['arm']):len(group) for group in cohorts for r in group}
    if any(r.get('batch_size')!=sizes[r['dataset'],r['id'],r['arm']] for r in predictions):
        raise ValueError('Prediction batch size differs from declared same-question cohorts')
    if any(not isinstance(r.get('raw'),str) or r.get('parsed')!=list(parse_response(r['raw'])) for r in predictions):
        raise ValueError('Reader raw text and stored parser outcome disagree')
    check_replays(executed,execution,contract,predictions,labels)
    details=[];groups=defaultdict(list)
    for r in predictions:
        label=labels[r['id']];score=endpoints(r['raw'],label,r['dataset'])
        row={k:r[k] for k in ['id','dataset','arm','mode','model']};row.update(score)
        row['group_id']=label.get('group_id',label.get('query_source_speaker_id',r['id']))
        row['stratum']='refusal' if label.get('expected_abstention') else 'answerable'
        row['evidence_type']=label.get('evidence_type','controlled_identity_code');details.append(row)
        for subset in ['all',row['evidence_type']]:groups[(r['arm'],r['mode'],row['stratum'],subset)].append(row)
    levels=[]
    for (arm,mode,stratum,subset),items in sorted(groups.items()):
        metrics={k:sum(float(x[k]) for x in items)/len(items) for k in items[0] if k in {'schema_valid','frozen_proxy_valid','reference_em','token_f1_proxy','strict_reference_em','strict_token_f1_proxy','typed_lower','typed_upper','code_em','record_em','joint_code_record_em'}}
        if 'typed_resolved' in items[0]:metrics.update(typed_resolved_n=sum(x['typed_resolved'] for x in items),typed_unresolved_n=sum(not x['typed_resolved'] for x in items))
        levels.append({'arm':arm,'mode':mode,'stratum':stratum,'subset':subset,'n':len(items),'groups':len({x['group_id'] for x in items}),**metrics})
    comparisons=[]
    pairs=[('p00','p11'),('p00','p10'),('p00','p01'),('p11','p_shuffle'),('p11','p_rename'),('neutral','inferred'),('inferred','shuffle'),('inferred','rename'),('inferred','true_tag_oracle')]
    for first,second in pairs:
        for mode in ['free','json']:
            for stratum in ['answerable','refusal']:
                for subset in sorted({'all'}|{r['evidence_type'] for r in details}):
                    a={r['id']:r for r in groups[(first,mode,stratum,subset)]};b={r['id']:r for r in groups[(second,mode,stratum,subset)]}
                    if not a and not b:continue
                    if set(a)!=set(b):raise ValueError('Mismatched comparison populations')
                    if 'typed_lower' in next(iter(a.values())):
                        comparisons.append({'first':first,'second':second,'mode':mode,'stratum':stratum,'subset':subset,**typed_contrast(a,b)})
                    for metric in ['reference_em','token_f1_proxy','joint_code_record_em']:
                        if metric not in next(iter(a.values())):continue
                        delta=defaultdict(list)
                        for identifier in a:delta[a[identifier]['group_id']].append(b[identifier][metric]-a[identifier][metric])
                        means=[sum(x)/len(x) for x in delta.values()]
                        comparisons.append({'first':first,'second':second,'mode':mode,'stratum':stratum,'subset':subset,'metric':metric,'n':len(a),'groups':len(means),'group_equal_mean_delta':sum(means)/len(means),'descriptive_group_bootstrap_95':bootstrap(means),'confirmatory':False})
    format_comparisons=[]
    for arm in sorted({r['arm'] for r in details}):
        for stratum in ['answerable','refusal']:
            for subset in sorted({'all'}|{r['evidence_type'] for r in details}):
                a={r['id']:r for r in groups[(arm,'free',stratum,subset)]};b={r['id']:r for r in groups[(arm,'json',stratum,subset)]}
                if not a and not b:continue
                if set(a)!=set(b):raise ValueError('Mismatched format pair population')
                if 'typed_lower' in next(iter(a.values())):
                    format_comparisons.append({'arm':arm,'first':'free','second':'json','stratum':stratum,'subset':subset,**typed_contrast(a,b)})
                for metric in ['schema_valid','frozen_proxy_valid','reference_em','token_f1_proxy','strict_reference_em','strict_token_f1_proxy','joint_code_record_em']:
                    if metric not in next(iter(a.values())):continue
                    ds=defaultdict(list)
                    for i in a:ds[a[i]['group_id']].append(float(b[i][metric])-float(a[i][metric]))
                    means=[sum(x)/len(x) for x in ds.values()]
                    format_comparisons.append({'arm':arm,'first':'free','second':'json','stratum':stratum,'subset':subset,'metric':metric,'n':len(a),'groups':len(means),'group_equal_mean_delta':sum(means)/len(means),'descriptive_group_bootstrap_95':bootstrap(means),'confirmatory':False})
    dest.mkdir(parents=True);write_rows(dest/'per_item.jsonl',details)
    interactions=[]
    for mode in ['free','json']:
        for stratum in ['answerable','refusal']:
            for subset in sorted({'all'}|{r['evidence_type'] for r in details}):
                cells={arm:{r['id']:r for r in groups[(arm,mode,stratum,subset)]} for arm in ['p00','p10','p01','p11']}
                if not any(cells.values()):continue
                if any(set(v)!=set(cells['p00']) for v in cells.values()):raise ValueError('Incomplete matched four-cell contrast')
                for metric in ['reference_em','token_f1_proxy']:
                    ds=defaultdict(list)
                    for i,r in cells['p00'].items():ds[r['group_id']].append(cells['p11'][i][metric]-cells['p10'][i][metric]-cells['p01'][i][metric]+r[metric])
                    means=[sum(v)/len(v) for v in ds.values()]
                    interactions.append({'mode':mode,'stratum':stratum,'subset':subset,'metric':metric,'n':len(cells['p00']),'groups':len(means),'contrast':'p11-p10-p01+p00','group_equal_mean_delta':sum(means)/len(means),'descriptive_group_bootstrap_95':bootstrap(means),'confirmatory':False})
    cue_checks=[];by_input={(r['id'],r['arm']):r for r in inputs}
    if inputs[0]['dataset']=='voxmem':
        for identifier,label in labels.items():
            baseline=by_input[(identifier,'p11')];shuffled=by_input[(identifier,'p_shuffle')]
            original_links=linked_vox_records(baseline);shuffled_links=linked_vox_records(shuffled)
            target=set(label['evidence_ids'])
            cue_checks.append({'id':identifier,'p11_linked_record_ids':sorted(original_links),'p_shuffle_linked_record_ids':sorted(shuffled_links),
                'query_link_set_changed':original_links!=shuffled_links,'stratum':'refusal' if label['expected_abstention'] else 'answerable',
                'delivered_annotated_support_link_changed':(original_links&target)!=(shuffled_links&target),
                'gold_used_only_for_offline_diagnostic':True})
        write_rows(dest/'delivered_cue_checks.jsonl',cue_checks)
    report={'complete':True,'model':model['key'],'model_spec':model,'execution_profile':execution_contract.get('execution_profile','lmfe_batch4'),
        'levels':levels,'paired_comparisons':comparisons,'format_comparisons':format_comparisons,'matched_four_cell_interactions':interactions,
        'vox_delivered_cue_measurement':{'source':'serialized reader messages: inferred_query_speaker membership in each delivered history record inferred_speakers','superseded_prepared_field':'selected_query_link_ids was empty in the frozen Vox preparation','annotated_ids_used_only_after_reconstructing_visible_links':True} if cue_checks else None,
        'delivered_cue_checks':{'n':len(cue_checks),'query_link_set_changed':sum(x['query_link_set_changed'] for x in cue_checks),'annotated_support_link_changed':sum(x['delivered_annotated_support_link_changed'] for x in cue_checks)},
        'automatic_reference_proxies_not_official_semantic_judge':True,'exposed_vox_is_exploratory':True,'replay':execution}
    save(dest/'summary.json',report);return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',required=True);p.add_argument('--executed',required=True);p.add_argument('--destination',required=True);a=p.parse_args()
    report=analyze(a.prepared,a.executed,a.destination);print(json.dumps({'levels':len(report['levels']),'paired':len(report['paired_comparisons'])}))
if __name__=='__main__':main()
