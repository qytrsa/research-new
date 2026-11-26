"""Prespecified deterministic open-set acoustic-interface test; no LLM answers.

All three policies receive the same real saved embeddings. Thresholds are
selected on disjoint calibration speakers/books. Codes are artificial metadata,
not naturally spoken personal facts. New test outcomes never select thresholds.
"""
import argparse
from collections import Counter,defaultdict
import hashlib,json,math,random
from pathlib import Path
from .io_utils import rows,load,save,write_rows

SEED=20261114
GRID=tuple(sorted(set([i/20 for i in range(21)]+[.65,1.000000001])))


def cosine(a,b):
    if not a or len(a)!=len(b) or any(not math.isfinite(x) for x in a+b):
        raise ValueError('Nonfinite/empty/mismatched acoustic vectors')
    norm=math.sqrt(sum(x*x for x in a)*sum(x*x for x in b))
    if norm<=0:raise ValueError('Zero acoustic vector')
    return max(-1.,min(1.,sum(x*y for x,y in zip(a,b))/norm))


def predict(query,candidates,threshold,kind):
    if not -1<=threshold<=1.000000001:raise ValueError('Invalid threshold')
    if kind=='continuous':
        scores=[cosine(query,v) for v in candidates]
        best=max(scores)
        winners=[i for i,x in enumerate(scores) if abs(x-best)<=1e-12]
        return winners[0] if best>=threshold and len(winners)==1 else None
    if kind!='hard':raise ValueError('Unknown identity policy')
    bank=[];tags=[]
    for vector in candidates:
        scores=[cosine(vector,prototype) for prototype in bank]
        if scores and max(scores)>=threshold:tag=max(range(len(bank)),key=lambda i:scores[i])
        else:tag=len(bank);bank.append(vector)
        tags.append(tag)
    scores=[cosine(query,prototype) for prototype in bank]
    if max(scores)<threshold:return None
    tag=max(range(len(bank)),key=lambda i:scores[i])
    linked=[i for i,t in enumerate(tags) if t==tag]
    return linked[0] if len(linked)==1 else None


def prepare(source,destination):
    source=Path(source);dest=Path(destination)
    if dest.exists():raise ValueError('New frozen episode destination required')
    validation=load(source/'source_validation.json')
    if validation.get('complete_archive_md5_verified') is not True or validation.get('source_clips')!=128:
        raise ValueError('Fully verified new publisher source required')
    audio=rows(source/'source_audio.jsonl');by=defaultdict(list)
    for r in audio:by[r['role'],r['speaker_id']].append(r)
    if any(len(rs)!=2 or len({r['chapter_id'] for r in rs})!=2 for rs in by.values()):raise ValueError('Two cross-chapter clips per speaker required')
    rng=random.Random(SEED);inputs=[];labels=[]
    for role,n in [('calibration',16),('test',48)]:
        speakers=sorted(s for r,s in by if r==role)
        if len(speakers)!=n:raise ValueError('Frozen64-speaker role population changed')
        positions=list(range(8))*(2*n//8);rng.shuffle(positions)
        for person_index,speaker in enumerate(speakers):
            pair=sorted(by[role,speaker],key=lambda r:int(r['chapter_id']))
            for direction in [0,1]:
                query,target=pair[direction],pair[1-direction]
                pool=[s for s in speakers if s!=speaker]
                for present in [True,False]:
                    chosen=rng.sample(pool,7 if present else 8)
                    records=[rng.choice(by[role,s]) for s in chosen]
                    rng.shuffle(records)
                    position=positions[person_index*2+direction] if present else None
                    if present:records.insert(position,target)
                    private_case_key='|'.join([str(SEED),role,speaker,str(direction),str(present)])
                    ident='case_'+hashlib.sha256(private_case_key.encode()).hexdigest()[:24]
                    codes=['CODE_'+hashlib.sha256((str(SEED)+'|'+ident+'|'+str(i)).encode()).hexdigest()[:16] for i in range(8)]
                    if len(set(codes))!=8:raise ValueError('Assigned-code collision')
                    candidates=[{'record_id':'slot_'+str(i),'audio_id':'audio_'+r['audio_sha256'],'assigned_code':codes[i]} for i,r in enumerate(records)]
                    true_positions=[i for i,r in enumerate(records) if r['speaker_id']==speaker]
                    if true_positions!=([position] if present else []):raise ValueError('Presence/absence source-identity label incorrect')
                    if any(r['id']==query['id'] for r in records) or len({r['speaker_id'] for r in records})!=8:
                        raise ValueError('Duplicate candidate identity or self-audio leakage')
                    inputs.append({'id':ident,'role':role,'query_audio_id':'audio_'+query['audio_sha256'],'candidates':candidates})
                    labels.append({'id':ident,'role':role,'source_speaker_id':speaker,'target_present':present,
                        'target_position':position,'target_record_id':candidates[position]['record_id'] if present else None,
                        'reference_code':codes[position] if present else None,'label_origin':'publisher_identity_plus_program_assigned_metadata',
                        'natural_spoken_fact':False})
    # Public identities are content-addressed; no publisher speaker/chapter ID or
    # presence flag may reach a policy. Shuffle the presence ordering via opaque IDs.
    inputs.sort(key=lambda r:r['id']);labels.sort(key=lambda r:r['id'])
    if any(not r['id'].startswith('case_') or len(r['id'])!=29 or len(r['query_audio_id'])!=70 for r in inputs):raise ValueError('Opaque input IDs required')
    dest.mkdir(parents=True);write_rows(dest/'inputs.jsonl',inputs);write_rows(dest/'private_labels.jsonl',labels)
    contract={'seed':SEED,'source_clips':128,'calibration_cases':64,'test_cases':192,'target_present_absent_test':[96,96],
        'calibration_speakers':16,'test_speakers':48,'candidate_count':8,
        'test_target_position_counts':dict(Counter(str(r['target_position']) for r in labels if r['role']=='test' and r['target_present'])),
        'threshold_grid':GRID,'calibration_false_accept_ceiling':.05,
        'selection_rule':'Maximize .5*correct_present_acceptance+.5*absent_rejection subject to absent FAR<=.05; tie higher threshold',
        'policies':['hard_fixed_.65','hard_calibrated','continuous_calibrated'],
        'threshold_selection_uses_test':False,'new_embeddings_seen_at_preparation':False,'natural_calls':False,
        'public_ids_contain_source_speaker_chapter_or_presence':False,
        'policy_input_boundary':'Only actual numeric query/candidate vectors; no record filenames, IDs, codes, source labels or case metadata enter predict()',
        'source_validation_sha256':hashlib.sha256((source/'source_validation.json').read_bytes()).hexdigest(),
        'source_audio_sha256':validation['source_audio_sha256'],
        'inputs_sha256':hashlib.sha256((dest/'inputs.jsonl').read_bytes()).hexdigest(),
        'private_labels_sha256':hashlib.sha256((dest/'private_labels.jsonl').read_bytes()).hexdigest()}
    save(dest/'contract.json',contract);return contract


def metrics(cases,predictions):
    if len(cases)!=len(predictions) or not cases:raise ValueError('Exact nonempty outcome population required')
    present=[i for i,r in enumerate(cases) if r['target_present']]
    absent=[i for i,r in enumerate(cases) if not r['target_present']]
    if not present or not absent:raise ValueError('Both target-present/absent conditions required')
    good=sum(predictions[i]==cases[i]['target_position'] for i in present)
    wrong=sum(predictions[i] is not None and predictions[i]!=cases[i]['target_position'] for i in present)
    rejected=sum(predictions[i] is None for i in present)
    fa=sum(predictions[i] is not None for i in absent)
    return {'n':len(cases),'present_n':len(present),'absent_n':len(absent),
            'correct_present':good,'missed_correct_present':len(present)-good,
            'wrong_user_present':wrong,'false_accept_absent':fa,
            'rejected_present':rejected,'false_reject_rate':rejected/len(present),'wrong_user_rate_present':wrong/len(present),
            'true_positive_rate':good/len(present),'false_accept_rate':fa/len(absent),
            'balanced_correct_rate':.5*(good/len(present)+1-fa/len(absent)),
            'joint_correct':good+len(absent)-fa,'joint_rate':(good+len(absent)-fa)/len(cases)}


def calibrate(cases,vectors,kind):
    if not cases or any(r['role']!='calibration' for r in cases):raise ValueError('Calibration-only speaker roles required')
    results=[]
    for threshold in GRID:
        preds=[predict(q,cs,threshold,kind) for q,cs in vectors]
        report=metrics(cases,preds)
        results.append({'threshold':threshold,**report})
    feasible=[r for r in results if r['false_accept_rate']<=.05]
    if not feasible:raise ValueError('No feasible calibration operating point')
    chosen=max(feasible,key=lambda r:(r['balanced_correct_rate'],r['threshold']))
    return {'kind':kind,'chosen':chosen,'all_operating_points':results,'test_used':False}


def evaluate(prepared,acquisitions,destination):
    prepared=Path(prepared);acquisitions=Path(acquisitions);dest=Path(destination)
    if dest.exists():raise ValueError('New test-analysis destination required')
    contract=load(prepared/'contract.json')
    for name,key in [('inputs.jsonl','inputs_sha256'),('private_labels.jsonl','private_labels_sha256')]:
        if hashlib.sha256((prepared/name).read_bytes()).hexdigest()!=contract[key]:raise ValueError('Frozen open-set cases changed')
    receipt=load(acquisitions/'complete.json')
    if receipt.get('complete') is not True or receipt.get('device')!='cpu' or receipt.get('clips')!=128:
        raise ValueError('All128 actual CPU acoustic acquisitions required')
    data=rows(acquisitions/'embeddings.jsonl');by_audio={'audio_'+r['audio_sha256']:r for r in data}
    if (hashlib.sha256((acquisitions/'embeddings.jsonl').read_bytes()).hexdigest()!=receipt['embeddings_sha256'] or
        receipt['source_validation_sha256']!=contract['source_validation_sha256'] or receipt['source_audio_sha256']!=contract['source_audio_sha256']):
        raise ValueError('Actual acoustic file/source identity differs from frozen cohort')
    if len(by_audio)!=128 or len(data)!=128 or any(r.get('origin')!='actual_cpu_ecapa' or r.get('device')!='cpu' for r in data):
        raise ValueError('Missing/duplicate/nonactual acoustic data')
    visible=rows(prepared/'inputs.jsonl');label_rows=rows(prepared/'private_labels.jsonl')
    labels={r['id']:r for r in label_rows}
    if len(labels)!=256 or {r['id'] for r in visible}!=set(labels):raise ValueError('Full256 paired open-set cases required')
    role_cases={role:[r for r in label_rows if r['role']==role] for role in ['calibration','test']}
    if len(role_cases['calibration'])!=64 or len(role_cases['test'])!=192:raise ValueError('Role counts differ from frozen design')
    if {r['source_speaker_id'] for r in role_cases['calibration']}&{r['source_speaker_id'] for r in role_cases['test']}:
        raise ValueError('Calibration/test speaker leakage')
    inputs={r['id']:r for r in visible}
    def features(cases):
        return [(by_audio[inputs[r['id']]['query_audio_id']]['embedding'],
                 [by_audio[c['audio_id']]['embedding'] for c in inputs[r['id']]['candidates']]) for r in cases]
    cal_features=features(role_cases['calibration'])
    choices={kind:calibrate(role_cases['calibration'],cal_features,kind) for kind in ['hard','continuous']}
    # Freeze all operating points before even constructing test feature pairs.
    dest.mkdir(parents=True);save(dest/'frozen_calibration_selection.json',choices)
    if set(by_audio)!={r['query_audio_id'] for r in visible}:raise ValueError('Acquisition identities differ from full128 query population')
    all_out=[];levels=[]
    for name,kind,threshold in [('hard_fixed_.65','hard',.65),('hard_calibrated','hard',choices['hard']['chosen']['threshold']),
                               ('continuous_calibrated','continuous',choices['continuous']['chosen']['threshold'])]:
        for role,cases in role_cases.items():
            predictions=[predict(q,cs,threshold,kind) for q,cs in features(cases)]
            levels.append({'method':name,'role':role,'threshold':threshold,**metrics(cases,predictions)})
            for label,pred in zip(cases,predictions):
                record=inputs[label['id']]['candidates'][pred] if pred is not None else None
                prediction={'answer':record['assigned_code'] if record else '',
                            'abstained':record is None,'citations':[record['record_id']] if record else []}
                all_out.append({'id':label['id'],'role':role,'method':name,'predicted_position':pred,
                                'prediction':prediction,'raw':json.dumps(prediction),
                                'origin':'deterministic_policy_on_actual_saved_embeddings_not_llm_generation',
                                'joint_correct':pred==label['target_position'],'source_speaker_id':label['source_speaker_id'],
                                'target_present':label['target_present']})
    write_rows(dest/'per_case.jsonl',all_out)
    from .revision_gap_analysis import paired_interval
    paired=[]
    for first,second in [('hard_fixed_.65','hard_calibrated'),('hard_calibrated','continuous_calibrated')]:
        a={r['id']:r for r in all_out if r['role']=='test' and r['method']==first}
        b={r['id']:r for r in all_out if r['role']=='test' and r['method']==second}
        for subset in ['all','present','absent']:
            groups=defaultdict(list)
            for ident,r in a.items():
                if subset!='all' and r['target_present']!=(subset=='present'):continue
                groups[r['source_speaker_id']].append(float(b[ident]['joint_correct'])-float(r['joint_correct']))
            means=[sum(v)/len(v) for _,v in sorted(groups.items())]
            paired.append({'first':first,'second':second,'subset':subset,'n':sum(map(len,groups.values())),
                           'speaker_groups':len(means),'group_equal_delta':sum(means)/len(means),
                           'descriptive_speaker_bootstrap_95':paired_interval(means),'confirmatory':False})
    report={'complete':True,'levels':levels,'paired_comparisons':paired,'source_speakers_test':48,'test_cases':192,
        'source_kind':'real_publisher_book_audio_with_program_assigned_codes','natural_call_memory':False,
        'policy_receives_gold_identity':False,'calibration_test_disjoint':True,
        'zero_observed_false_accepts_not_a_global_safety_guarantee':True,'neural_acquisition_device':'cpu','gpu_used':False,
        'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'acquisition_complete_sha256':hashlib.sha256((acquisitions/'complete.json').read_bytes()).hexdigest()}
    save(dest/'summary.json',report);return report


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','evaluate']);p.add_argument('--source');p.add_argument('--prepared');p.add_argument('--acquisitions');p.add_argument('--destination',required=True)
    a=p.parse_args()
    r=prepare(a.source,a.destination) if a.action=='prepare' else evaluate(a.prepared,a.acquisitions,a.destination)
    print(json.dumps(r,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
