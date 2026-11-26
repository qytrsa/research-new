"""Calibrate development routing, predict without test gold, then score replay."""
import argparse,collections,json,random
from pathlib import Path
from .grounded_followup_data import rows,save,sha,write_rows
from .grounded_memory_policies import EntityPolicy,ContinuousRecordPolicy,calibrate_eer
from .public_metrics import edit_counts

METHODS=('fixed_hard_065','evo_calibrated_fixed','evo_update','evo_gated','evo_top5','continuous_record_earliest')
SEEDS=(20261114,20261115,20261116)

def frontend(prepared,ecapa,asr):
    prepared=Path(prepared);ecapa=Path(ecapa);asr=Path(asr)
    for folder in [ecapa,asr]:
        c=json.loads((folder/'complete.json').read_text(encoding='utf-8'))
        if not c['complete'] or c['clips']!=80 or c['device']!='cpu' or c['gpu_used']:raise ValueError('Complete actual CPU frontend required')
    vectors={r['turn_id']:r for r in rows(ecapa/'embeddings.jsonl')};transcripts={r['turn_id']:r for r in rows(asr/'transcripts.jsonl')}
    inputs=rows(prepared/'inputs.jsonl')
    if len(vectors)!=80 or set(vectors)!=set(transcripts) or set(vectors)!={r['turn_id'] for r in inputs}:raise ValueError('Complete matched80 frontend required')
    out=[]
    for r in inputs:
        v=vectors[r['turn_id']];t=transcripts[r['turn_id']]
        if v['captured_audio_sha256']!=t['captured_audio_sha256'] or v['device']!='cpu' or t['device']!='cpu':raise ValueError('Different capture/device between models')
        out.append({**{k:r[k] for k in ['turn_id','role','stream_id','stream_position']},'embedding':v['embedding'],'asr_text':t['asr_text']})
    return out

def calibrate(prepared,ecapa,asr,destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier development routing calibration')
    operational=frontend(prepared,ecapa,asr);dev=[r for r in operational if r['role']=='development']
    # Only development annotation values are passed to the threshold function.
    labels={r['turn_id']:r for r in rows(Path(prepared)/'private_labels.jsonl') if r['role']=='development'}
    if len(labels)!=32 or {r['turn_id'] for r in dev}!=set(labels):raise ValueError('Frozen32 development-only calibration required')
    c=calibrate_eer([r['embedding'] for r in dev],[labels[r['turn_id']]['global_person_id'] for r in dev],[r['stream_id'] for r in dev])
    c.update({'complete':True,'test_labels_used':False,'development_calls':32,'development_people':8,'development_families':2,
              'gated_update_margin':0.091,'gated_update_threshold':min(1.,c['threshold']+0.091),'gated_clamp_active':c['threshold']+0.091>1.,'top_m':5,
              'source':'actual captured-development-audio ECAPA, within-family pair trials','methods':list(METHODS),'order_seeds':list(SEEDS),
              'ecapa_complete_sha256':sha(Path(ecapa)/'complete.json'),'asr_complete_sha256':sha(Path(asr)/'complete.json')})
    destination.mkdir(parents=True);save(destination/'calibration.json',c);print(json.dumps(c),flush=True)
    return c

def make_policy(method,threshold):
    if method=='fixed_hard_065':return EntityPolicy('fixed',.65)
    if method=='continuous_record_earliest':return ContinuousRecordPolicy(threshold)
    mode={'evo_calibrated_fixed':'fixed','evo_update':'update','evo_gated':'gated','evo_top5':'exemplar'}[method]
    return EntityPolicy(mode,threshold,update_margin=.091,top_m=5)

def ordered_stream(stream,seed):
    stream=sorted(stream,key=lambda r:r['stream_position'])
    if seed==SEEDS[0]:return stream
    # Each frozen four-turn block is one meeting with one turn per participant.
    # Permute only within these blocks; no gold identities are read here.
    if len(stream)!=16:raise ValueError('Four meetings times four people required')
    rng=random.Random(seed);out=[]
    for i in range(0,len(stream),4):
        block=stream[i:i+4];rng.shuffle(block);out.extend(block)
    return out

def replay_stream(stream,method,threshold,seed):
    policy=make_policy(method,threshold);prior=[];out=[]
    for r in ordered_stream(stream,seed):
        query=policy.query(r['embedding'])
        if query['record_id'] is not None and query['record_id'] not in prior:raise ValueError('Noncausal current/future retrieval')
        ingest=policy.ingest({k:r[k] for k in ['turn_id','embedding','asr_text']})
        out.append({'turn_id':r['turn_id'],'role':r['role'],'stream_id':r['stream_id'],'method':method,'order_seed':seed,
                    'prefix_record_count':len(prior),'prefix_ids':list(prior),'query':query,'ingest':ingest,
                    'query_before_ingest':True,'input_contains_gold_person_or_transcript':False})
        prior.append(r['turn_id'])
    return out

def predict(prepared,ecapa,asr,calibration,destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve actual replay predictions')
    c=json.loads((Path(calibration)/'calibration.json').read_text(encoding='utf-8'))
    if not c['complete'] or c['test_labels_used'] or c['methods']!=list(METHODS):raise ValueError('Frozen development calibration required')
    if sha(Path(ecapa)/'complete.json')!=c['ecapa_complete_sha256'] or sha(Path(asr)/'complete.json')!=c['asr_complete_sha256']:raise ValueError('Frontend changed after development calibration')
    operational=frontend(prepared,ecapa,asr);streams=collections.defaultdict(list)
    for r in operational:streams[(r['role'],r['stream_id'])].append(r)
    predictions=[]
    for (_,stream_id),stream in sorted(streams.items()):
        for seed in SEEDS:
            for method in METHODS:predictions.extend(replay_stream(stream,method,c['threshold'],seed))
    destination.mkdir(parents=True);write_rows(destination/'predictions.jsonl',predictions)
    report={'complete':True,'actual_frontend_clips':80,'prediction_cells':len(predictions),'test_primary_cells':48*len(METHODS),
            'methods':list(METHODS),'order_seeds':list(SEEDS),'primary_order_seed':SEEDS[0],'test_gold_loaded_by_predict':False,
            'new_model_calls':0,'new_calls_for_order_views':0,'scope':'deterministic policy replay of shared actually captured/encoded/transcribed audio',
            'calibration_sha256':sha(Path(calibration)/'calibration.json'),'predictions_sha256':sha(destination/'predictions.jsonl')}
    save(destination/'complete.json',report);print(json.dumps(report),flush=True)

def partition_metrics(predictions,labels):
    if any(p['ingest']['entity_id'] is None for p in predictions):return {'applicable':False,'reason':'continuous record policy maintains no discrete user entity partition'}
    by_true=collections.defaultdict(set);by_pred=collections.defaultdict(set)
    for p in predictions:
        key=p['turn_id'];by_true[labels[key]['global_person_id']].add(key);by_pred[(p['stream_id'],p['ingest']['entity_id'])].add(key)
    precision=[];recall=[]
    for p in predictions:
        true=by_true[labels[p['turn_id']]['global_person_id']];pred=by_pred[(p['stream_id'],p['ingest']['entity_id'])];hit=len(true&pred)
        precision.append(hit/len(pred));recall.append(hit/len(true))
    a=sum(precision)/len(precision);b=sum(recall)/len(recall)
    fragmentation=sum(1-max(len(t&p) for p in by_pred.values())/len(t) for t in by_true.values())/len(by_true)
    contaminated=sum(len({labels[k]['global_person_id'] for k in p})>1 for p in by_pred.values())
    return {'applicable':True,'b3_precision':a,'b3_recall':b,'b3_f1':2*a*b/(a+b) if a+b else 0.,'fragmentation_macro_people':fragmentation,
            'predicted_entities':len(by_pred),'contaminated_entities':contaminated,'gold_people':len(by_true)}

def score_predictions(predictions,labels):
    values=[]
    for p in predictions:
        g=labels[p['turn_id']];selected=p['query']['record_id'];target=g['target_first_previous_turn_id'];absent=g['expected_abstention']
        if selected is not None and selected not in p['prefix_ids']:raise ValueError('Prediction violates saved causal prefix')
        same_person=selected is not None and labels[selected]['global_person_id']==g['global_person_id']
        exact=selected==target if not absent else selected is None
        wrong_person=selected is not None and not same_person
        words=edit_counts(labels[target]['reference_text'],p['query']['answer_text'] or '') if target is not None else None
        values.append({'turn_id':p['turn_id'],'family':g['family'],'present':not absent,'exact_target_or_correct_refusal':exact,
                       'same_person_access':same_person,'same_person_wrong_time':same_person and selected!=target,'wrong_person_access':wrong_person,
                       'selected_record':selected,'expected_first_record':target,'prefix_empty':p['prefix_record_count']==0,
                       'returned_text_edits_against_earlier_human_reference':words,'created_new_entity':p['ingest']['created']})
    present=[x for x in values if x['present']];absent=[x for x in values if not x['present']]
    wordrows=[x['returned_text_edits_against_earlier_human_reference'] for x in present]
    errors=sum(x['word_errors'] for x in wordrows);refwords=sum(x['reference_words'] for x in wordrows)
    summary={'cases':len(values),'present':len(present),'absent':len(absent),
             'exact_target_or_refusal_correct':sum(x['exact_target_or_correct_refusal'] for x in values),
             'returning_exact_target_correct':sum(x['exact_target_or_correct_refusal'] for x in present),
             'returning_any_correct_person':sum(x['same_person_access'] for x in present),
             'same_person_wrong_time':sum(x['same_person_wrong_time'] for x in present),'wrong_person_access_all_cases':sum(x['wrong_person_access'] for x in values),
             'first_observation_false_authorizations':sum(x['selected_record'] is not None for x in absent),
             'first_observation_empty_registry_cases':sum(x['prefix_empty'] for x in absent),
             'first_observation_nonempty_registry_cases':sum(not x['prefix_empty'] for x in absent),
             'first_observation_nonempty_false_authorizations':sum(not x['prefix_empty'] and x['selected_record'] is not None for x in absent),
             'returning_rejections':sum(x['selected_record'] is None for x in present),
             'returning_false_new_entity_creations':sum(x['created_new_entity'] is True for x in present),
             'returned_earlier_text_word_errors':errors,'returned_earlier_text_reference_words':refwords,
             'returned_earlier_text_wer_including_rejection_deletions':errors/refwords if refwords else None,
             'distinct_earlier_human_reference_clips':len({x['expected_first_record'] for x in present}),
             'source_person_families':len({x['family'] for x in values}),'partition':partition_metrics(predictions,labels)}
    return summary,values

def validate_prediction_cells(inputs,predictions):
    expected={(r['turn_id'],m,s) for r in inputs for m in METHODS for s in SEEDS}
    actual=[(r['turn_id'],r['method'],r['order_seed']) for r in predictions]
    if len(actual)!=len(expected) or set(actual)!=expected:raise ValueError('Missing, duplicate or foreign replay prediction cell')
    by={r['turn_id']:r for r in inputs}
    if any(r['role']!=by[r['turn_id']]['role'] or r['stream_id']!=by[r['turn_id']]['stream_id'] for r in predictions):raise ValueError('Replay role/stream mismatch')

def analyze(prepared,asr,predictions,destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier ground-truth replay scoring')
    complete=json.loads((Path(predictions)/'complete.json').read_text(encoding='utf-8'))
    if not complete['complete']:raise ValueError('Actual policy prediction completion required')
    labels={r['turn_id']:r for r in rows(Path(prepared)/'private_labels.jsonl')};pred=rows(Path(predictions)/'predictions.jsonl')
    frozen_inputs=rows(Path(prepared)/'inputs.jsonl');validate_prediction_cells(frozen_inputs,pred)
    actual_asr=rows(Path(asr)/'transcripts.jsonl');asr_by={r['turn_id']:r for r in actual_asr}
    if len(actual_asr)!=len(frozen_inputs) or set(asr_by)!={r['turn_id'] for r in frozen_inputs}:raise ValueError('Standalone source-WER requires the same complete80 ASR population')
    if any(asr_by[r['turn_id']]['role']!=r['role'] or asr_by[r['turn_id']]['stream_id']!=r['stream_id'] for r in frozen_inputs):raise ValueError('Source-WER ASR role/stream mismatch')
    grouped=collections.defaultdict(list)
    for r in pred:grouped[(r['role'],r['method'],r['order_seed'])].append(r)
    summaries=[];details=[]
    for (role,method,seed),items in sorted(grouped.items()):
        summary,values=score_predictions(items,labels);summaries.append({'role':role,'method':method,'order_seed':seed,**summary})
        details.extend({'role':role,'method':method,'order_seed':seed,**v} for v in values)
    source_wer={}
    for role in ['development','test']:
        actual=[r for r in actual_asr if r['role']==role]
        counts=[edit_counts(labels[r['turn_id']]['reference_text'],r['asr_text']) for r in actual]
        errors=sum(r['word_errors'] for r in counts);words=sum(r['reference_words'] for r in counts)
        source_wer[role]={'clips':len(actual),'word_errors':errors,'reference_words':words,'wer':errors/words}
    destination.mkdir(parents=True);write_rows(destination/'per_case_scored.jsonl',details)
    summary={'complete':True,'primary_test':[r for r in summaries if r['role']=='test' and r['order_seed']==SEEDS[0]],
             'all_role_order_summaries':summaries,'all_source_clip_asr_wer':source_wer,'test_families':3,'test_physical_people':12,
             'actual_test_calls':48,'cached_order_views_are_dependent_not_new_calls':True,
             'no_large_sample_significance_or_population_safety_claim':True,'human_labels':'publisher physical speaker and transcript; constructed first-earlier-record target',
             'not_natural_spoken_question_or_open_answer_qa':True,'no_new_judge_labels_used_for_audio_task':True,
             'main_neurips_readiness_not_automatically_changed':True,'model_calls_in_analysis':0}
    save(destination/'summary.json',summary);print(json.dumps({'complete':True,'primary_test':summary['primary_test'],'source_asr_wer':source_wer}),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['calibrate','predict','analyze']);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--ecapa',type=Path);p.add_argument('--asr',type=Path,required=True);p.add_argument('--calibration',type=Path);p.add_argument('--predictions',type=Path);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    if a.action=='calibrate':calibrate(a.prepared,a.ecapa,a.asr,a.destination)
    elif a.action=='predict':predict(a.prepared,a.ecapa,a.asr,a.calibration,a.destination)
    else:analyze(a.prepared,a.asr,a.predictions,a.destination)

if __name__=='__main__':main()
