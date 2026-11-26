"""Score CPU predictions against preserved publisher HUMAN AE ratings."""
import argparse,collections,json,random,re,string,time
from pathlib import Path
from .grounded_followup_data import rows,save,sha

def tokens(text):
    text=''.join(c for c in text.lower() if c not in string.punctuation)
    return re.sub(r'\b(a|an|the)\b',' ',text).split()

def f1(reference,candidate):
    a=tokens(reference);b=tokens(candidate)
    if not a or not b:return float(a==b)
    common=sum((collections.Counter(a)&collections.Counter(b)).values())
    return 2*common/(len(a)+len(b)) if common else 0.

def confusion(labels,predictions):
    if len(labels)!=len(predictions):raise ValueError('Scoring population mismatch')
    matrix={k:{'positive':0,'negative':0,'missing':0} for k in ['equivalent','not_equivalent','human_tie']}
    for g,p in zip(labels,predictions):
        if p is not None and type(p) is not bool:raise ValueError('Binary verdict or missing only')
        row='human_tie' if g is None else ('equivalent' if g else 'not_equivalent')
        matrix[row]['missing' if p is None else ('positive' if p else 'negative')]+=1
    pos=sum(matrix['equivalent'].values());neg=sum(matrix['not_equivalent'].values());n=pos+neg
    correct=matrix['equivalent']['positive']+matrix['not_equivalent']['negative']
    available=n-matrix['equivalent']['missing']-matrix['not_equivalent']['missing']
    sensitivity=matrix['equivalent']['positive']/pos if pos else None
    specificity=matrix['not_equivalent']['negative']/neg if neg else None
    return {'confusion':matrix,'human_majority_resolved':n,'human_ties':sum(matrix['human_tie'].values()),
            'model_resolved_on_human_resolved':available,'correct_agreement_count':correct,
            'agreement_full_human_resolved_denominator':correct/n if n else None,
            'agreement_available_only':correct/available if available else None,
            'sensitivity_full_denominator':sensitivity,'specificity_full_denominator':specificity,
            'balanced_agreement_full_denominator':(sensitivity+specificity)/2 if sensitivity is not None and specificity is not None else None,
            'missing_model_outcomes_count_as_nonagreement':True}

def calibrate(prepared):
    prepared=Path(prepared);target=prepared/'f1_calibration.json'
    if target.exists():raise FileExistsError('Preserve development calibration')
    dev=rows(prepared/'development_labels.jsonl');labels=[r['gold_equivalent'] for r in dev]
    scores=[f1(r['reference'],r['candidate']) for r in dev];rank=[]
    for i in range(101):
        threshold=i/100;result=confusion(labels,[x>=threshold for x in scores])
        rank.append((result['balanced_agreement_full_denominator'],result['specificity_full_denominator'],threshold,result))
    best=max(rank,key=lambda x:x[:3])
    report={'frozen_before_model_inference':True,'threshold':best[2],'rule':'F1 >= threshold; grid0..1 step.01; maximize dev balanced agreement, then specificity, then higher threshold',
            'development_examples':len(dev),'development_summary':best[3],'used_test_labels':False,'phi_development_calls':0,
            'normalization':'SQuAD-style lowercase, strip punctuation, drop English articles, whitespace tokens',
            'development_file_sha256':sha(prepared/'development_labels.jsonl'),'code_sha256':sha(__file__),'generated_at_unix':time.time()}
    save(target,report);print(json.dumps({'calibration_frozen':True,'development_examples':len(dev),'F1_threshold':best[2],'phi_calls':0}),flush=True)
    return report

def percentile(values,p):
    values=sorted(values);index=(len(values)-1)*p;lo=int(index);hi=min(lo+1,len(values)-1)
    return values[lo]*(hi-index)+values[hi]*(index-lo) if hi!=lo else values[lo]

def cluster_interval(values,groups,repetitions=2000):
    by=collections.defaultdict(list)
    for v,g in zip(values,groups):by[g].append(v)
    if not by:return None
    keys=sorted(by);rng=random.Random(20261114);boot=[]
    for _ in range(repetitions):
        sampled=[v for g in rng.choices(keys,k=len(keys)) for v in by[g]];boot.append(sum(sampled)/len(sampled))
    return [percentile(boot,.025),percentile(boot,.975)]

def analyze(prepared,execution,destination):
    prepared=Path(prepared);execution=Path(execution);destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier AE statistics')
    complete=json.loads((execution/'complete.json').read_text());calibration=json.loads((prepared/'f1_calibration.json').read_text())
    if not complete['complete'] or not complete['all_cpu_receipts_valid'] or calibration['used_test_labels']:raise ValueError('Missing actual CPU execution or valid calibration')
    if sha(prepared/'development_labels.jsonl')!=calibration['development_file_sha256']:raise ValueError('Development data drift')
    labels=rows(prepared/'test_labels.jsonl');mapping=rows(prepared/'condition_mapping.jsonl');byid={r['sample_id']:r for r in labels}
    conditions={};joined=[]
    for form in ['native','answer_field_json']:
        bycell={m['sample_id']:m for m in mapping if m['form']==form}
        if set(bycell)!=set(byid) or len(bycell)!=len(labels):raise ValueError('Exact paired test population required')
        predictions=[]
        for r in labels:
            cell=bycell[r['sample_id']];out=json.loads((execution/'items'/(cell['request_id']+'.json')).read_text())
            if out['request_id']!=cell['request_id'] or not out['hardware_ok']:raise ValueError('Foreign or nonCPU actual result')
            predictions.append(out['correct']);joined.append({'sample_id':r['sample_id'],'qid':r['qid'],'context_group':r['context_group'],
                'form':form,'request_id':cell['request_id'],'human_majority_equivalent':r['gold_equivalent'],
                'human_votes_equivalent':r['equivalent_votes'],'n_human_ratings':r['n_ratings'],'model_equivalent':out['correct']})
        result=confusion([r['gold_equivalent'] for r in labels],predictions)
        eligible=[(r,p) for r,p in zip(labels,predictions) if r['gold_equivalent'] is not None]
        result['agreement_context_cluster_bootstrap_95ci']=cluster_interval([int(p is not None and p==r['gold_equivalent']) for r,p in eligible],[r['context_group'] for r,p in eligible])
        result['predictions']=predictions;conditions[form]=result
    baselines={}
    for name,predictions in [('exact_match',[tokens(r['reference'])==tokens(r['candidate']) for r in labels]),
                             ('dev_selected_token_f1',[f1(r['reference'],r['candidate'])>=calibration['threshold'] for r in labels])]:
        baselines[name]=confusion([r['gold_equivalent'] for r in labels],predictions)
    eligible=[i for i,r in enumerate(labels) if r['gold_equivalent'] is not None]
    deltas=[];flips={'positive_to_negative':0,'negative_to_positive':0,'one_or_both_missing':0}
    for i in eligible:
        a=conditions['native']['predictions'][i];b=conditions['answer_field_json']['predictions'][i];g=labels[i]['gold_equivalent']
        deltas.append(int(b is not None and b==g)-int(a is not None and a==g))
        if a is None or b is None:flips['one_or_both_missing']+=1
        elif a and not b:flips['positive_to_negative']+=1
        elif not a and b:flips['negative_to_positive']+=1
    for result in conditions.values():del result['predictions']
    summary={'complete':True,'test_tuples':len(labels),'distinct_qids':len({r['qid'] for r in labels}),'distinct_contexts':len({r['context_group'] for r in labels}),
             'human_majority_resolved':len(eligible),'human_ties':len(labels)-len(eligible),
             'tuples_with_human_disagreement':sum(0<r['equivalent_votes']<r['n_ratings'] for r in labels),
             'total_test_human_ratings':sum(r['n_ratings'] for r in labels),'conditions':conditions,'metric_controls':baselines,
             'json_minus_native_agreement':sum(deltas)/len(deltas),'paired_context_cluster_95ci':cluster_interval(deltas,[labels[i]['context_group'] for i in eligible]),
             'judgment_flips':flips,'calibration':calibration,
             'scope':'external no-context transfer agreement with publisher-human asymmetric reference-equivalence, not old VoxMem factual accuracy',
             'json_labels_are_inherited_answer_content_labels_not_independent_full_response_human_judgments':True,
             'refusal_or_evidence_validity_validated':False,'old_voxmem_outputs_human_annotated':False,'model_calls_in_analysis':0}
    destination.mkdir(parents=True);save(destination/'summary.json',summary)
    from .grounded_followup_data import write_rows
    write_rows(destination/'per_cell.jsonl',joined)
    print(json.dumps({'complete':True,'test_tuples':len(labels),'human_resolved':len(eligible),'conditions':conditions,'paired_delta':summary['json_minus_native_agreement']}),flush=True)
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['calibrate','analyze']);p.add_argument('--prepared',type=Path,required=True);p.add_argument('--execution',type=Path);p.add_argument('--destination',type=Path);a=p.parse_args()
    if a.action=='calibrate':calibrate(a.prepared)
    else:analyze(a.prepared,a.execution,a.destination)

if __name__=='__main__':main()
