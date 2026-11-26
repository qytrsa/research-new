"""All eight dependent candidate rotations with frozen primary thresholds."""
import argparse,hashlib,json
from collections import defaultdict
from pathlib import Path
from .io_utils import rows,load,save,write_rows
from .revision_open_probe import predict,metrics
from .revision_gap_analysis import paired_interval

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def evaluate(prepared,acquisitions,primary,destination):
    prepared=Path(prepared);acquisitions=Path(acquisitions);primary=Path(primary);dest=Path(destination)
    if dest.exists():raise ValueError('New order-sensitivity output required')
    contract=load(prepared/'contract.json');complete=load(acquisitions/'complete.json');main=load(primary/'summary.json')
    if not main['complete'] or not complete['complete'] or complete['device']!='cpu':raise ValueError('Complete actual CPU primary analysis required')
    for name,key in [('inputs.jsonl','inputs_sha256'),('private_labels.jsonl','private_labels_sha256')]:
        if sha(prepared/name)!=contract[key]:raise ValueError('Prepared source changed')
    if sha(acquisitions/'embeddings.jsonl')!=complete['embeddings_sha256'] or sha(acquisitions/'complete.json')!=main['acquisition_complete_sha256']:
        raise ValueError('Acquisitions changed after primary')
    by_audio={'audio_'+r['audio_sha256']:r['embedding'] for r in rows(acquisitions/'embeddings.jsonl')}
    visible={r['id']:r for r in rows(prepared/'inputs.jsonl')}
    labels=[r for r in rows(prepared/'private_labels.jsonl') if r['role']=='test']
    if len(labels)!=192 or len({r['source_speaker_id'] for r in labels})!=48 or len(by_audio)!=128:raise ValueError('Frozen test population mismatch')
    main_predictions={(r['method'],r['id']):r for r in rows(primary/'per_case.jsonl') if r['role']=='test'}
    policies=[r for r in main['levels'] if r['role']=='test']
    if len(policies)!=3 or len(main_predictions)!=576:raise ValueError('All primary three-policy test records required')
    output=[];levels=[];by_method={}
    for policy in policies:
        method=policy['method'];kind='continuous' if method=='continuous_calibrated' else 'hard';per_case=defaultdict(list)
        for shift in range(8):
            rotated_labels=[];selections=[]
            for label in labels:
                case=visible[label['id']];original=case['candidates'];candidates=original[shift:]+original[:shift]
                query=by_audio[case['query_audio_id']];vectors=[by_audio[c['audio_id']] for c in candidates]
                selected=predict(query,vectors,policy['threshold'],kind)
                original_position=(selected+shift)%8 if selected is not None else None
                rotated_target=(label['target_position']-shift)%8 if label['target_present'] else None
                expected={**label,'target_position':rotated_target};good=selected==rotated_target
                if shift==0:
                    old=main_predictions[method,label['id']]
                    if old['predicted_position']!=original_position or old['joint_correct']!=good:raise ValueError('Original view differs from saved primary prediction')
                output.append({'method':method,'id':label['id'],'source_speaker_id':label['source_speaker_id'],
                    'shift':shift,'target_present':label['target_present'],'predicted_original_position':original_position,
                    'joint_correct':good,'origin':'deterministic_policy_rotation_of_actual_cpu_acoustic_vectors_not_new_model_generation'})
                per_case[label['id']].append(output[-1]);rotated_labels.append(expected);selections.append(selected)
            levels.append({'method':method,'shift':shift,'threshold_frozen_from_primary':policy['threshold'],**metrics(rotated_labels,selections)})
        by_method[method]=per_case
    stability=[]
    for method,cases in by_method.items():
        unstable=[ident for ident,rs in cases.items() if len({r['predicted_original_position'] for r in rs})!=1]
        stability.append({'method':method,'base_test_cases':192,'speaker_groups':48,'dependent_views_per_case':8,
            'selection_unstable_cases':len(unstable),'unstable_case_ids':unstable,
            'mean_joint_correct_rate':sum(r['joint_correct'] for rs in cases.values() for r in rs)/(192*8)})
        if method=='continuous_calibrated' and unstable:raise ValueError('Continuous policy is not permutation-invariant')
    comparisons=[]
    for first,second in [('hard_fixed_.65','hard_calibrated'),('hard_calibrated','continuous_calibrated')]:
        groups=defaultdict(list)
        for ident,rs in by_method[first].items():
            other=by_method[second][ident]
            groups[rs[0]['source_speaker_id']].append(sum(float(b['joint_correct'])-float(a['joint_correct']) for a,b in zip(rs,other))/8)
        means=[sum(v)/len(v) for _,v in sorted(groups.items())]
        comparisons.append({'first':first,'second':second,'n_base_cases':192,'speaker_groups':48,
            'group_equal_mean_delta_over_all8_views':sum(means)/len(means),
            'descriptive_speaker_bootstrap_95':paired_interval(means),'confirmatory':False})
    dest.mkdir(parents=True);write_rows(dest/'per_view.jsonl',output)
    report={'complete':True,'test_base_cases':192,'test_speakers':48,'dependent_views_per_case':8,
        'independent_sample_size_is_not1536':True,'original_view_matches_saved_primary':True,
        'thresholds_reselected':False,'new_model_inference':False,'gpu_used':False,
        'levels':levels,'stability':stability,'paired_comparisons':comparisons,
        'code_sha256':sha(__file__),'primary_summary_sha256':sha(primary/'summary.json'),
        'amendment_sha256':sha('refine-logs/GAP_CLOSURE_20261114/OPEN_ORDER_SENSITIVITY_AMENDMENT.md')}
    save(dest/'summary.json',report);return report

def main():
    p=argparse.ArgumentParser()
    for name in ['prepared','acquisitions','primary','destination']:p.add_argument('--'+name,required=True)
    a=p.parse_args();r=evaluate(a.prepared,a.acquisitions,a.primary,a.destination)
    print(json.dumps({'complete':True,'stability':r['stability'],'paired_comparisons':r['paired_comparisons']}),flush=True)

if __name__=='__main__':main()
