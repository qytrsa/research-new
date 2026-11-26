"""CPU-only analysis of complete three-seed actual correction and Vox outputs."""
import argparse,json,statistics,math
from pathlib import Path
from collections import defaultdict
from .io_utils import load,rows,save,write_rows
from .revision_analysis import endpoints,bootstrap
from .revision_adaptation import summarize,original_vox_queries,VOX_ARMS,VOX_PROFILE
from .public_metrics import edit_counts
from .public_data import signature

def verify_corrections(predictions,pairs):
    expected={r['id']:r for r in pairs}
    if len(expected)!=len(pairs) or len(predictions)!=len(pairs) or len({r['id'] for r in predictions})!=len(predictions) or {r['id'] for r in predictions}!=set(expected):raise ValueError('Correction outputs differ from frozen source population')
    for r in predictions:
        source=expected[r['id']]
        if r.get('origin')!='actual_run' or any(r.get(k)!=source[k] for k in ['person_id','split','reference_text','asr_text']):raise ValueError('Correction source/reference/ASR provenance differs')
        raw=edit_counts(source['reference_text'],source['asr_text']);corrected=edit_counts(source['reference_text'],r['raw'])
        if raw!=r['raw_counts'] or corrected!=r['corrected_counts']:raise ValueError('Stored edit counts differ from raw text')
    return summarize(predictions)

def verify_vox_delivery(config,root,labels,predictions,checkpoint):
    from .revision_reader import validate_inputs
    from .public_collection import READER
    folder=root/'seed_42';inputs=rows(folder/'vox_inputs.jsonl');rewrites=rows(folder/'vox_rewrites.jsonl');contract=load(folder/'vox_execution_contract.json')
    prepared=Path(config['prepared_vox']);original=rows(prepared/'inputs.jsonl');frozen=load(prepared/'contract.json')
    validate_inputs(original,frozen,labels)
    if signature(original)!=frozen['input_signature']:raise ValueError('Frozen prompt input content differs')
    shared={r['id']:r['query'] for r in original if r['arm']=='p00'}
    ids=sorted(labels);expected=[(i,a) for i in ids for a in VOX_ARMS]
    if ([(r['id'],r['arm']) for r in inputs]!=expected or [r['id'] for r in rewrites]!=ids
            or frozen['case_ids']!=ids or set(shared)!=set(ids)):
        raise ValueError('Complete ordered same-question four-arm cohorts and rewrites required')
    path=config.get('original_vox_predictions')  # Local analysis may use an extracted copy of the original run.
    if path is None:path=Path(load(config['base_config'])['results_root'])/'public_main/predictions.jsonl'
    queries=original_vox_queries(path,ids)
    rewrite_by={r['id']:r for r in rewrites}
    for i in ids:
        r=rewrite_by[i]
        if (r.get('origin')!='actual_run' or not isinstance(r.get('raw'),str) or r.get('asr_text')!=queries[i][0]
                or shared[i]!=queries[i][1] or labels[i].get('label_origin')!='publisher_annotations'):
            raise ValueError('Original ASR, publisher label or frozen prompt rewrite differs')
    model=next(m for m in config['models'] if m['key']=='small')
    required={'actual_run':True,'execution_profile':VOX_PROFILE,'cases':379,'inputs':1516,
        'input_signature':signature(inputs),'rewrite_signature':signature(rewrites),'reader_base_model':model,
        'source_query_signature':signature(queries),'corrector_call_role':'corrector','reader_adapter_enabled':False,
        'corrector_adapter_path':checkpoint,'reader_call_role':'reader','reader_role_uses_disable_adapter_context':True,
        'reader_max_new_tokens':192,'corrector_max_new_tokens':128,'same_question_reader_batch_size':4}
    if (not checkpoint or Path(checkpoint).parent.name!='seed_42' or model not in frozen['models']
            or signature(contract)!=signature(required)):raise ValueError('Actual downstream input/role contract differs')
    if [(r['id'],r['arm']) for r in predictions]!=expected:raise ValueError('Actual downstream prediction/input order differs')
    for r,p in zip(inputs,predictions):
        query=shared[r['id']] if r['arm'].startswith('prompt_') else rewrite_by[r['id']]['raw']
        messages=r['messages']
        if len(messages)!=2 or messages[0]!={'role':'system','content':READER} or messages[1]['role']!='user':raise ValueError('Downstream reader messages differ')
        message=json.loads(messages[1]['content']);delivered=[d['id'] for d in message['history']]
        if (r['dataset']!='voxmem' or r.get('diagnostic') is not False or r['query']!=query or message['question']!=query
                or delivered!=r['selected_ids'] or len(set(delivered))!=len(delivered) or delivered!=r['ranked_ids'][:len(delivered)]
                or message['inferred_query_speaker']!=r['query_speaker']):raise ValueError('Recorded downstream prompt/delivery differs')
        if (p.get('selected_ids')!=delivered or p.get('execution_profile')!=VOX_PROFILE or p.get('batch_size')!=4
                or p.get('reader_role')!='reader' or p.get('origin')!='actual_run' or p.get('model')!='small_lora_seed42'
                or p.get('dataset')!='voxmem' or p.get('mode')!='free' or not isinstance(p.get('raw'),str)):
            raise ValueError('Prediction differs from actual saved downstream inputs/role')
    return {'cases':379,'inputs':1516,'input_signature':contract['input_signature'],'rewrite_signature':contract['rewrite_signature'],
        'profile':contract['execution_profile'],'reader_base_model':model,'corrector_adapter_path':checkpoint,
        'reader_adapter_context_protocol_recorded':True,'no_inference_reconstruction_or_output_repair':True}

def analyze(config,destination):
    output=Path(config['output']);root=output/'adaptation';dest=Path(destination)
    if dest.exists():raise ValueError('New analysis destination required')
    complete=load(root/'complete.json')
    if complete.get('actual_run') is not True or complete.get('seeds')!=[42,43,44] or complete.get('steps_per_seed')!=300:raise ValueError('All three completed actual fits required')
    frozen=load(root/'all_selections_frozen.json')
    if frozen.get('test_generated') is not False or len(frozen['selections'])!=3:raise ValueError('Development selections were not frozen')
    frozen_by_seed={r['seed']:r for r in frozen['selections']}
    if set(frozen_by_seed)!={42,43,44}:raise ValueError('Frozen selection seeds mismatch')
    sources={s:rows(Path(config['acquisitions'])/('pairs_'+s+'.jsonl')) for s in ['development','test']}
    acquisitions=rows(Path(config['acquisitions'])/'acquisitions.jsonl');acquired={r['id']:r for r in acquisitions}
    if len(acquired)!=len(acquisitions):raise ValueError('Duplicate acquisitions')
    for split,n in [('development',128),('test',256)]:
        publisher=rows(Path(config['source'])/('correction_'+split+'.jsonl'));published={r['id']:r for r in publisher}
        if len(publisher)!=n or len(sources[split])!=n or {r['id'] for r in sources[split]}!=set(published):raise ValueError('Wrong publisher source population')
        for r in sources[split]:
            a=acquired[r['id']];p=published[r['id']]
            if a.get('origin')!='actual_run' or r['asr_text']!=a['asr_text'] or r['audio_sha256']!=a['audio_sha256'] or a['audio_sha256']!=p['audio_info']['sha256'] or r['reference_text']!=p['reference_text'] or r['person_id']!=p['speaker_id']:raise ValueError('Publisher/acquisition pair mismatch')
    base_dev=verify_corrections(rows(root/'base_prompt_development.jsonl'),sources['development'])
    seed_reports=[];expected_test=None
    for seed in [42,43,44]:
        folder=root/('seed_'+str(seed));selection=load(folder/'development_wer_selection.json');predictions=rows(folder/'test_predictions.jsonl')
        fitted=load(folder/'complete.json');heldout=load(folder/'heldout_report.json');log=load(folder/'training_log.json')['logs'];training_contract=load(folder/'contract.json')
        if fitted.get('actual_optimization') is not True or fitted.get('steps')!=300 or not fitted.get('device','').startswith('cuda') or heldout.get('actual_optimization') is not True or heldout.get('seed')!=seed or heldout.get('all_three_selections_frozen_before_test') is not True or training_contract['hparams']['seed']!=seed:raise ValueError('Actual CUDA seed fit provenance missing')
        if [r['step'] for r in log]!=list(range(1,301)) or any(not math.isfinite(r['train_loss']) for r in log):raise ValueError('Incomplete/nonfinite300-update fit log')
        validations=[r for r in log if 'development_loss' in r]
        if [r['step'] for r in validations]!=[50,100,150,200,250,300] or any(not math.isfinite(r['development_loss']) for r in validations):raise ValueError('Expected six development CE checks required')
        best=load(folder/'best.json');last=load(folder/'latest.json')
        best_step=min(validations,key=lambda r:(r['development_loss'],r['step']))['step']
        if Path(best['checkpoint']).name!='step_'+str(best_step).zfill(6) or last['step']!=300 or Path(last['checkpoint']).name!='step_000300' or best.get('test_used_for_selection') is not False:raise ValueError('CE-best/last candidates disagree with actual training')
        if {r['checkpoint'] for r in selection['candidates']}!={best['checkpoint'],last['checkpoint']}:raise ValueError('Wrong fixed development candidates')
        if selection!=frozen_by_seed[seed]['selection'] or selection.get('selection_split')!='development' or selection.get('test_used_for_selection') is not False:raise ValueError('Selection not frozen to development')
        for candidate in selection['candidates']:
            if Path(candidate['checkpoint']).parent.name!='seed_'+str(seed):raise ValueError('Candidate checkpoint belongs to another seed')
            dev=rows(folder/('development_'+Path(candidate['checkpoint']).name+'.jsonl'));checked=verify_corrections(dev,sources['development'])
            if any(candidate[k]!=checked[k] for k in checked):raise ValueError('Development candidate differs from actual raw outputs')
        if selection['chosen']!=min(selection['candidates'],key=lambda r:(r['corrected_wer'],r['step'])):raise ValueError('Development-only WER/earlier-step selection differs')
        if selection['development_beats_copy']!=(selection['chosen']['corrected_wer']<selection['chosen']['raw_wer']) or selection['development_beats_base_prompt']!=(selection['chosen']['corrected_wer']<base_dev['corrected_wer']):raise ValueError('Development qualification differs from raw outputs')
        if len(predictions)!=256 or len({r['id'] for r in predictions})!=256 or any(r['origin']!='actual_run' or r['split']!='test' for r in predictions):raise ValueError('Incomplete/fixture test outputs')
        ids={r['id'] for r in predictions}
        if expected_test is not None and ids!=expected_test:raise ValueError('Seed test populations differ')
        expected_test=ids;report=verify_corrections(predictions,sources['test'])
        if report!=load(folder/'heldout_report.json')['test']:raise ValueError('Stored heldout summary differs')
        seed_reports.append({'seed':seed,'selection':selection,'test':report})
    base=rows(root/'base_prompt_test.jsonl')
    if len(base)!=256 or {r['id'] for r in base}!=expected_test or any(r['origin']!='actual_run' for r in base):raise ValueError('Missing matched unadapted baseline')
    verify_corrections(base,sources['test'])
    label_rows=rows(Path(config['prepared_vox'])/'labels.jsonl');labels={r['id']:r for r in label_rows};contract=load(Path(config['prepared_vox'])/'contract.json')
    if len(label_rows)!=379 or len(labels)!=379 or set(labels)!=set(contract['case_ids']) or signature(label_rows)!=contract['label_signature']:raise ValueError('Frozen379Vox labels differ')
    if {i for i,l in labels.items() if not l['expected_abstention']}!=set(contract['answerable_ids']) or len(contract['answerable_ids'])!=321:raise ValueError('Vox answerability population differs')
    predictions=rows(root/'seed_42/vox_predictions.jsonl');arms=['prompt_p00','prompt_p11','lora_p00','lora_p11']
    identities=[(r['id'],r['arm']) for r in predictions]
    if len(predictions)!=1516 or len(set(identities))!=len(identities) or set(identities)!={(i,a) for i in labels for a in arms}:raise ValueError('Incomplete four-arm Vox output')
    delivery=verify_vox_delivery(config,root,labels,predictions,seed_reports[0]['selection']['chosen']['checkpoint'])
    details=[];groups=defaultdict(list)
    for r in predictions:
        label=labels[r['id']];score=endpoints(r['raw'],label,'voxmem')
        item={'id':r['id'],'arm':r['arm'],'group_id':label['group_id'],'stratum':'refusal' if label['expected_abstention'] else 'answerable','evidence_type':label['evidence_type'],**score}
        details.append(item)
        for subset in ['all',item['evidence_type']]:groups[(r['arm'],item['stratum'],subset)].append(item)
    levels=[];comparisons=[]
    for (arm,stratum,subset),items in sorted(groups.items()):
        metrics={k:sum(float(r[k]) for r in items)/len(items) for k in ['schema_valid','frozen_proxy_valid','reference_em','token_f1_proxy','strict_reference_em','strict_token_f1_proxy','typed_lower','typed_upper']}
        levels.append({'arm':arm,'stratum':stratum,'subset':subset,'n':len(items),'typed_resolved_n':sum(r['typed_resolved'] for r in items),**metrics})
    for first,second in [('prompt_p00','lora_p00'),('prompt_p11','lora_p11'),('lora_p00','lora_p11'),('prompt_p00','prompt_p11')]:
        for stratum in ['answerable','refusal']:
            for subset in ['all','speaker_information','speech_semantics']:
                a={r['id']:r for r in groups[(first,stratum,subset)]};b={r['id']:r for r in groups[(second,stratum,subset)]}
                if not a and not b:continue
                if set(a)!=set(b):raise ValueError('Mismatched QA comparison')
                comparisons.append({'first':first,'second':second,'stratum':stratum,'subset':subset,'metric':'typed_identification_bounds','n':len(a),'delta_lower':sum(b[i]['typed_lower']-a[i]['typed_upper'] for i in a)/len(a),'delta_upper':sum(b[i]['typed_upper']-a[i]['typed_lower'] for i in a)/len(a),'both_resolved':sum(a[i]['typed_resolved'] and b[i]['typed_resolved'] for i in a),'not_confidence_interval':True})
                for metric in ['reference_em','token_f1_proxy']:
                    ds=defaultdict(list)
                    for i in a:ds[a[i]['group_id']].append(b[i][metric]-a[i][metric])
                    means=[sum(x)/len(x) for x in ds.values()]
                    comparisons.append({'first':first,'second':second,'stratum':stratum,'subset':subset,'metric':metric,'n':len(a),'group_equal_mean_delta':sum(means)/len(means),'descriptive_group_bootstrap_95':bootstrap(means),'confirmatory':False})
    wers=[r['test']['corrected_wer'] for r in seed_reports]
    report={'actual_run':True,'seeds':seed_reports,'baseline_development':base_dev,'baseline_test':summarize(base),'seed_test_micro_wer_mean':statistics.mean(wers),'seed_test_micro_wer_sample_std':statistics.stdev(wers),
        'three_seeds_do_not_establish_general_adapter_failure':True,'vox_delivery':delivery,'vox_levels':levels,'vox_paired_comparisons':comparisons,'qa_is_exposed_exploratory_diagnostic':True,'old_replay_gate_still_failed':True}
    dest.mkdir(parents=True);write_rows(dest/'vox_per_item.jsonl',details);save(dest/'summary.json',report);return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--destination',required=True);a=p.parse_args()
    report=analyze(load(a.config),a.destination);print(json.dumps({'actual_run':report['actual_run'],'seeds':3,'vox_levels':len(report['vox_levels'])}))
if __name__=='__main__':main()
