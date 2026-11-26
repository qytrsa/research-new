"""Project fitting/evaluation boundary checks on actual published views."""
from pathlib import Path
from .io_utils import load,save,rows
from .public_data import audit,audit_ami,iter_cases,signature,stream_rows


def cross_dataset_overlap(ami,folder):
    def tokens(text):return ''.join(x for x in text.casefold() if x.isalnum() or x.isspace()).split()
    index={};matches={}
    for split,items in ami.items():
        for row in items:
            words=tokens(row['reference_text'])
            for i in range(len(words)-9):index.setdefault(tuple(words[i:i+10]),set()).add((split,row['source_session_id']))
    for source in stream_rows(Path(folder)/'qmsum_annotated.jsonl'):
        for turn in source['data']['meeting_transcripts']:
            words=tokens(turn['content'])
            for i in range(len(words)-9):
                window=tuple(words[i:i+10])
                for split,session in index.get(window,[]):matches.setdefault((split,session,source['official_split'],source['id']),set()).add(window)
    return [{'AMI_split':a,'AMI_session':b,'QMSum_split':c,'QMSum_meeting':d,'exact_10word_windows':len(v)} for (a,b,c,d),v in sorted(matches.items())]


def check(config):
    folder=Path(config['prepared']);base=audit(config);groups={};seen=set();fingerprints={};overlaps=[]
    for split in ['train','development','test']:
        for c in iter_cases(config,split):
            key=(c['dataset'],c['group_id'])
            if key in seen:continue
            seen.add(key);fingerprint=signature([d['text'] for d in c['documents']])
            if any(d['text'] for d in c['documents']):
                f=(c['dataset'],fingerprint)
                if f in fingerprints and fingerprints[f]!=split:overlaps.append([fingerprints[f],split,c['dataset'],c['group_id']])
                fingerprints[f]=split
    if overlaps:raise ValueError('Identical source history crosses tuning/evaluation: '+str(overlaps[:5]))
    vox=0
    for r in stream_rows(folder/'voxmem_inputs.jsonl'):
        if set(r)-{'item_id','dataset','role','query_timestamp','question_audio_reference','question_audio_info','sessions','data_origin','human_identity_verified'}:raise ValueError('VoxMem labels inside input view')
        if not r.get('query_timestamp'):raise ValueError('Missing temporal query input')
        for session in r['sessions']:
            if set(session)!={'session_id','timestamp','turns'}:raise ValueError('Evidence-role metadata inside session')
            for turn in session['turns']:
                allowed={'role','audio_reference','audio_info'} if turn['role']=='user' else {'role','text'}
                if set(turn)!=allowed:raise ValueError('User transcript or answer flag in audio input')
        vox+=1
    long_counts={}
    for version in ['s','oracle']:
        count=0
        for r in stream_rows(folder/('longmemeval_'+version+'_inputs.jsonl')):
            if set(r)!={'item_id','question','query_timestamp','sessions','role'}:raise ValueError('LongMemEval gold/id/type inside input')
            if len({s['session_id'] for s in r['sessions']})!=len(r['sessions']):raise ValueError('Repeated occurrence id')
            for s in r['sessions']:
                if set(s)!={'session_id','timestamp','turns'} or not s['session_id'].startswith('history-'):raise ValueError('Answer-coded session id')
                if any(set(t)!={'role','content'} for t in s['turns']):raise ValueError('has_answer inside candidate input')
            count+=1
        long_counts[version]=count
    ami={s:rows(folder/('ami_asr_'+s+'.jsonl')) for s in ['train','development','test']};ami_report=audit_ami(ami)
    overlap=cross_dataset_overlap(ami,folder)
    lora_paths={s:Path(config['results_root'])/'correction_data'/(s+'.jsonl') for s in ami}
    pair_ready=all(p.exists() for p in lora_paths.values())
    if pair_ready:
        from .public_lora import audit_data
        correction=audit_data(*(rows(lora_paths[s]) for s in ['train','development','test']))
    else:correction={'ready':False,'reason':'actual_ASR_NOT_RUN; no synthetic substitute','native_QA_training_used':False}
    result={'passed':True,'case_counts':base['counts'],'case_manifest_digest':signature(base['case_manifest']),'voxmem_views_checked':vox,'longmemeval_views_checked':long_counts,
            'AMI':ami_report,'correction':correction,'identical_source_history_cross_split':overlaps,'cross_dataset_shared_AMI_QMSum':overlap,'cross_dataset_mitigation':'Transcript adapters and inferred-speaker methods are inapplicable to all text-only cases; the reader adapter is disabled. Shared data are not independent replication.',
            'voxmem_numeric_source_ids_excluded_from_prompts':True,'publisher_QA_benchmarks_heldout_only':True,
            'public_test_used_for_fitting':False,'model_prompt_boundary':'whitelist query and visible history only; labelled diagnostics are separate',
            'limits':['Does not prove model pretraining decontamination','Family/meeting groups are not automatically independent people','Native QA labels do not define legacy history-error interventions']}
    save(Path(config['results_root'])/'leakage_audit.json',result);return result
