"""Mechanical checks of frozen source roles/identities/causality, not universal decontamination."""
import collections,json,zipfile
from pathlib import Path
from .grounded_followup_data import ROOT,rows,sha,save

def run():
    dest=ROOT/'results/grounded_followup_20261114/source_leakage_audit_v1.json'
    if dest.exists():raise FileExistsError('Preserve earlier source audit')
    prepared=ROOT/'data/grounded_followup_20261114/prepared_ami_v1'
    inputs=rows(prepared/'inputs.jsonl');labels=rows(prepared/'private_labels.jsonl')
    acquired=json.loads((prepared/'AUDIO_ACQUIRED.json').read_text(encoding='utf-8'))
    contract=json.loads((prepared/'contract.json').read_text(encoding='utf-8'))
    people={role:{r['global_person_id'] for r in labels if r['role']==role} for role in ['development','test']}
    families={role:{r['family'] for r in labels if r['role']==role} for role in people}
    prior=rows(ROOT/'data/multisession_public/prepared/ami_person_sessions.jsonl')
    old_people={r['global_person_id'] for r in prior};old_families={r['meeting_id'][:-1] for r in prior}
    allowed={'turn_id','role','stream_id','stream_position','audio_path'}
    audio_hashes={r['turn_id']:sha(r['audio_path']) for r in inputs}
    by={r['turn_id']:r for r in labels};history=collections.defaultdict(list);causal=[]
    for x in inputs:
        g=by[x['turn_id']];previous=[k for k in history[x['stream_id']] if by[k]['global_person_id']==g['global_person_id']]
        causal.append(g['previous_same_person_turn_ids']==previous and g['target_first_previous_turn_id']==(previous[0] if previous else None)
                      and g['expected_abstention']==(not previous))
        history[x['stream_id']].append(x['turn_id'])
    archive=ROOT/'data/multisession_public/ami/ami_public_manual_1.6.2.zip'
    with zipfile.ZipFile(archive) as z:crc_ok=z.testzip() is None
    checks={'ami80_population':len(inputs)==len(labels)==80 and set(by)=={r['turn_id'] for r in inputs},
      'ami_exact_operational_input_keys_only':all(set(r)==allowed for r in inputs),
      'ami_role_people_disjoint':not(people['development']&people['test']),
      'ami_role_families_disjoint':not(families['development']&families['test']),
      'ami_prior_people_disjoint':not(set.union(*people.values())&old_people),
      'ami_prior_families_disjoint':not(set.union(*families.values())&old_families),
      'ami_all_source_hashes_match_frozen_acquisition':acquired['complete'] and audio_hashes==acquired['audio_sha256'],
      'ami_no_exact_duplicate_source_wave_files':len(set(audio_hashes.values()))==80,
      'ami_all80_strict_prefix_targets_recomputed':len(causal)==80 and all(causal),
      'ami_publisher_annotation_archive_crc_and_hash':crc_ok and sha(archive)==contract['source_annotation_archive_sha256']}
    ae=ROOT/'data/grounded_followup_20261114/prepared_ae_v1'
    dev=rows(ae/'development_labels.jsonl');test=rows(ae/'test_labels.jsonl')
    source=ROOT/'data/grounded_followup_20261114/sources/answer_equivalence/v1'
    train=rows(source/'train.jsonl');all_dev=rows(source/'ae_dev.jsonl')
    overlap={
      'selected_dev_test_qids':len({r['qid'] for r in dev}&{r['qid'] for r in test}),
      'selected_dev_test_contexts':len({r['context'] for r in dev}&{r['context'] for r in test}),
      'test_qids_against_all_publisher_dev':len({r['qid'] for r in test}&{r['qid'] for r in all_dev}),
      'test_qids_against_publisher_train':len({r['qid'] for r in test}&{r['qid'] for r in train}),
      'test_contexts_against_publisher_train':len({r['context'] for r in test}&{r['context'] for r in train})}
    checks.update({'ae_'+k+'_zero':v==0 for k,v in overlap.items()})
    report={'complete':True,'status':'PASS_SCOPED' if all(checks.values()) else 'WARN_RETAIN_AND_REPORT',
       'checks':checks,'ae_exact_overlap_counts':overlap,'ami_people':{k:len(v) for k,v in people.items()},
       'ami_families':{k:len(v) for k,v in families.items()},'prior_ami_people':len(old_people),'prior_ami_families':len(old_families),
       'observed_model_outcomes_used_for_selection':False,'datasets_or_predictions_modified':False,'model_calls':0,
       'full_remote_ami_wav_archive_checksum_verified':False,
       'limits':['Only selected exact overlap/role/causal checks; not universal decontamination.',
                 'Pretraining exposure and partial/transformed waveform overlap are not excluded.',
                 'Shared scenario content is not independently annotated natural personal-memory QA.'],
       'inputs_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [prepared/'inputs.jsonl',prepared/'private_labels.jsonl',prepared/'AUDIO_ACQUIRED.json',ae/'development_labels.jsonl',ae/'test_labels.jsonl']},
       'code_sha256':sha(__file__)}
    save(dest,report);print(json.dumps({'status':report['status'],'checks':checks,'ae_exact_overlap_counts':overlap}))
    return report
if __name__=='__main__':run()
