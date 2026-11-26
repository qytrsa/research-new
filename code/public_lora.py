"""AMI publisher references + actual ASR -> transcript LoRA, never QA labels."""
import math,time
from pathlib import Path
from .io_utils import load,save,rows,write_rows
from .public_collection import correction_messages
from .public_data import audit_ami,signature
from .public_metrics import edit_counts,words

TASK='public_transcript_postcorrection_v1'


def audit_data(train,development,test=None,allow_fixtures=False):
    data={'train':train,'development':development}
    if test is not None:data['test']=test
    owners={};texts={};seen=set();counts={}
    for split,items in data.items():
        if not items:raise ValueError('Empty transcript correction split')
        counts[split]=len(items)
        for r in items:
            if r['id'] in seen or r['split']!=split:raise ValueError('Correction split/ID mismatch')
            seen.add(r['id'])
            if r.get('task')!=TASK or r.get('source_dataset')!='AMI':raise ValueError('Public evaluation QA cannot train the transcript adapter')
            valid=r.get('label_type')=='publisher_human_reference_actual_asr' and r.get('origin')=='actual_run'
            if not valid and not (allow_fixtures and r.get('label_type')=='software_fixture' and r.get('origin')=='software_fixture'):raise ValueError('Actual ASR plus released human transcript required')
            if not isinstance(r.get('asr_text'),str) or not isinstance(r.get('reference_text'),str) or not r['reference_text'].strip() or not r.get('asr_revision'):raise ValueError('ASR/reference/revision missing')
            for key in [('person',r['person_id']),('session',r['source_session_id']),('audio',r['audio_sha256'])]:
                if key in owners and owners[key]!=split:raise ValueError('Correction person/session/audio leakage')
                owners[key]=split
            text=tuple(words(r['reference_text']))
            if len(text)>=8:
                if text in texts and texts[text]!=split:raise ValueError('Repeated long reference across correction splits')
                texts[text]=split
    return {'rows':counts,'task':TASK,'evaluation_answers_used':False,'test_used_for_gradient':False,'person_source_audio_disjoint':True}


def build_pairs(ami_splits,acquisitions,asr_revision,allow_fixtures=False):
    audit_ami(ami_splits);expected={r['id']:r for records in ami_splits.values() for r in records};by_id={}
    for r in acquisitions:
        if r['id'] in by_id or r['id'] not in expected:raise ValueError('Duplicate or foreign ASR acquisition')
        by_id[r['id']]=r
    if set(by_id)!=set(expected):raise ValueError('Actual ASR acquisition is incomplete; do not invent correction errors')
    output={s:[] for s in ami_splits}
    for identifier,reference in expected.items():
        acquired=by_id[identifier];origin=acquired['origin']
        if origin!='actual_run' and not (allow_fixtures and origin=='software_fixture'):raise ValueError('Fixture acquisition rejected')
        if acquired.get('error') or acquired.get('asr_revision')!=asr_revision or acquired.get('audio_path')!=reference['audio_path'] or acquired.get('source_session_id')!=reference['source_session_id'] or acquired.get('global_person_id')!=reference['global_person_id'] or acquired.get('split')!=reference['split']:raise ValueError('Failed or mismatched ASR provenance')
        if not acquired.get('audio_sha256') or not isinstance(acquired.get('asr_text'),str):raise ValueError('Incomplete acquisition')
        row={'id':identifier,'split':reference['split'],'task':TASK,'source_dataset':'AMI','person_id':reference['global_person_id'],'source_session_id':reference['source_session_id'],
             'audio_sha256':acquired['audio_sha256'],'audio_path':reference['audio_path'],'asr_text':acquired['asr_text'],'reference_text':reference['reference_text'],
             'asr_revision':asr_revision,'origin':origin,'label_type':'publisher_human_reference_actual_asr' if origin=='actual_run' else 'software_fixture',
             'label_provenance':reference['transcript_source'],'raw_error_counts':edit_counts(reference['reference_text'],acquired['asr_text'])}
        output[row['split']].append(row)
    # Conservative predeclared dedup; never move a held-out observation.
    test_text={tuple(words(r['reference_text'])) for r in output.get('test',[]) if len(words(r['reference_text']))>=8}
    dev_excluded=[r['id'] for r in output['development'] if tuple(words(r['reference_text'])) in test_text]
    output['development']=[r for r in output['development'] if r['id'] not in dev_excluded]
    held={tuple(words(r['reference_text'])) for s in ['development','test'] for r in output.get(s,[]) if len(words(r['reference_text']))>=8}
    excluded=[r['id'] for r in output['train'] if tuple(words(r['reference_text'])) in held]
    output['train']=[r for r in output['train'] if r['id'] not in excluded]
    audit=audit_data(output['train'],output['development'],output.get('test'),allow_fixtures)
    return output,{'audit':audit,'excluded_train_exact_reference_overlap':excluded,'excluded_development_exact_reference_overlap':dev_excluded,'unchanged_rows_retained':True,'actual_ASR_errors':{s:sum(r['raw_error_counts']['word_errors']>0 for r in records) for s,records in output.items()}}


def encode(tokenizer,row,max_length):
    prompt=tokenizer.apply_chat_template(correction_messages(row['asr_text']),tokenize=False,add_generation_prompt=True)
    x=tokenizer.encode(prompt,add_special_tokens=False);y=tokenizer.encode(row['reference_text'],add_special_tokens=False)+[tokenizer.eos_token_id]
    if not x or tokenizer.eos_token_id is None or len(x)+len(y)>max_length:raise ValueError('Transcript sequence exceeds frozen token limit')
    return x+y,[-100]*len(x)+y


def compare(test,backend,output,resume=False):
    if not test or any(r['split']!='test' for r in test):raise ValueError('Held-out correction test required')
    if not backend.metadata.get('adapter_path'):raise ValueError('Selected adapter required')
    output=Path(output);contract={'rows':test,'backend':backend.metadata,'task':TASK,'origin':backend.evidence_origin}
    if (output/'contract.json').exists() and (not resume or load(output/'contract.json')!=contract):raise ValueError('Exact LoRA evaluation resume required')
    save(output/'contract.json',contract);results=[]
    for row in test:
        allowed=row['label_type']=='publisher_human_reference_actual_asr' and row['origin']=='actual_run'
        if not allowed and not (backend.evidence_origin=='software_fixture' and row['origin']=='software_fixture'):raise ValueError('Real independent test references required')
        for method,role in [('prompt','prompt_corrector'),('lora','corrector')]:
            path=output/'items'/(signature([row['id'],method])+'.json')
            if path.exists():result=load(path)
            else:
                started=time.perf_counter();error=None
                try:text=backend.generate(correction_messages(row['asr_text']),256,role).strip();backend.sync()
                except (RuntimeError,ValueError,TimeoutError) as exc:text='';error=type(exc).__name__+': '+str(exc)
                result={'id':row['id'],'person_id':row['person_id'],'method':method,'text':text,'error':error,'elapsed_ms':(time.perf_counter()-started)*1000,
                        'before':edit_counts(row['reference_text'],row['asr_text']),'after':edit_counts(row['reference_text'],text),'origin':backend.evidence_origin}
                save(path,result)
            results.append(result)
    report={}
    for method in ['prompt','lora']:
        items=[r for r in results if r['method']==method];n=sum(r['before']['reference_words'] for r in items)
        report[method]={'n':len(items),'people':len({r['person_id'] for r in items}),'failures':sum(bool(r['error']) for r in items),
                        'raw_micro_wer':sum(r['before']['word_errors'] for r in items)/max(n,1),'corrected_micro_wer':sum(r['after']['word_errors'] for r in items)/max(n,1),
                        'overcorrections':sum(r['before']['word_errors']==0 and r['after']['word_errors']>0 for r in items)}
    save(output/'comparison.json',report);write_rows(output/'predictions.jsonl',results);return report
