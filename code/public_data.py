"""Native publisher adapters. Gold stays behind the visible-input boundary."""
import copy,hashlib,json,re
from pathlib import Path
from .io_utils import load,rows


def stream_rows(path):
    with Path(path).open(encoding='utf-8-sig') as f:
        for line in f:
            if line.strip():yield json.loads(line)


def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()


def document(identifier,text,session,ordinal,timestamp=None,audio=None,speaker=None):
    result={'id':identifier,'text':text,'session_id':session,'ordinal':ordinal,'timestamp':timestamp}
    if audio:result['audio_turns']=audio
    if speaker:result['speaker']=speaker
    return result


def case(identifier,dataset,split,group,query,documents,gold,origin='publisher_annotations'):
    result={'id':identifier,'dataset':dataset,'split':split,'group_id':group,'query':query,'documents':documents,'gold':gold,'label_origin':origin}
    validate_case(result);return result


def validate_case(c):
    if c['label_origin'] not in {'publisher_annotations','software_fixture'}:raise ValueError('Publisher annotation provenance required')
    if c['split'] not in {'train','development','test'} or not c['id'] or not c['group_id']:raise ValueError('Explicit source split/group required')
    if len({d['id'] for d in c['documents']})!=len(c['documents']):raise ValueError('Duplicate visible document id')
    if not isinstance(c['query'],dict) or set(c['query'])-{'text','audio_reference','audio_info','timestamp'}:raise ValueError('Invalid query input fields')
    if not (isinstance(c['query'].get('text'),str) or c['query'].get('audio_reference')):raise ValueError('Text or actual audio query required')
    if any(set(d)-{'id','text','session_id','ordinal','timestamp','audio_turns','speaker'} for d in c['documents']):raise ValueError('Unexpected visible record fields')
    if not isinstance(c['gold'].get('expected_abstention'),bool):raise ValueError('Declared answer/refusal stratum required')
    return True


def visible(c):
    validate_case(c)
    # Do not pass case IDs, group, task type, references, gold or labels to a backend.
    return copy.deepcopy({'query':c['query'],'documents':c['documents']})


def voxmem(folder):
    labels={r['item_id']:r for r in stream_rows(Path(folder)/'voxmem_labels.jsonl')}
    for r in stream_rows(Path(folder)/'voxmem_inputs.jsonl'):
        label=labels[r['item_id']];docs=[];neutral={s['session_id']:'history-'+str(i).zfill(4) for i,s in enumerate(r['sessions'])}
        for i,s in enumerate(r['sessions']):
            turns=[]
            for t in s['turns']:
                if t['role']=='user':turns.append({'role':'user','audio_reference':t['audio_reference'],'audio_info':t['audio_info']})
                else:turns.append({'role':'assistant','text':t['text']})
            docs.append(document(neutral[s['session_id']],'',neutral[s['session_id']],i,s['timestamp'],turns))
        refs={neutral[s['session_id']]:s['turns'] for s in label['reference_transcripts']}
        gold={'answers':[json.loads(label['gold_json']) if label['gold_json'] else None],
              'expected_abstention':label['expected_response']=='insufficient_evidence','evidence_ids':[neutral[s] for s in label['evidence_session_ids']],
              'evidence_available':True,'reference_query':label['question_text'],'reference_documents':refs,'answer_type':label['answer_type'],
              'answer_normalization':label['answer_normalization'],'evidence_type':label['evidence_type'],'memory_operation':label['memory_operation'],'family_id':label['family_id'],'source_session_ids':list(neutral),'session_id_mapping':neutral}
        yield case(r['item_id'],'voxmem','test',label['family_id'],{'audio_reference':r['question_audio_reference'],'audio_info':r['question_audio_info'],'timestamp':r['query_timestamp']},docs,gold)


def longmemeval(folder,version='s'):
    labels={r['item_id']:r for r in stream_rows(Path(folder)/('longmemeval_'+version+'_labels.jsonl'))}
    for r in stream_rows(Path(folder)/('longmemeval_'+version+'_inputs.jsonl')):
        label=labels[r['item_id']];docs=[]
        for i,s in enumerate(r['sessions']):
            if not re.fullmatch('history-[0-9]{4}',s['session_id']):raise ValueError('Source session label may leak answer membership')
            if any(set(t)!={'role','content'} for t in s['turns']):raise ValueError('Unstripped publisher answer flag')
            text='\n'.join(t['role']+': '+t['content'] for t in s['turns'])
            docs.append(document(s['session_id'],text,s['session_id'],i,s['timestamp']))
        gold={'answers':[label['answer']],'expected_abstention':label['original_question_id'].endswith('_abs'),'evidence_ids':label['answer_session_ids'],'evidence_available':True,
              'source_session_ids':[x['publisher_session_id'] for x in label['session_id_mapping']],'original_question_id':label['original_question_id'],'question_type':label['question_type']}
        yield case(r['item_id'],'longmemeval_'+version,'test',label['original_question_id'],{'text':r['question'],'timestamp':r['query_timestamp']},docs,gold)


def locomo(folder,include_captions=True):
    for sample in stream_rows(Path(folder)/'locomo_annotated.jsonl'):
        docs=[]
        for s in sample['sessions']:
            for t in s['turns']:
                text=t['speaker']+': '+t['text']
                if include_captions and t.get('blip_caption'):text+='\n[publisher-provided image caption; no image fetched]: '+str(t['blip_caption'])
                docs.append(document(t['dia_id'],text,s['session_id'],len(docs),s['timestamp'],speaker=t['speaker']))
        for i,qa in enumerate(sample['qa']):
            adverse=qa['category']==5
            gold={'answers':[] if adverse else [qa['answer']],'expected_abstention':adverse,'evidence_ids':qa['normalized_evidence_ids'] if qa['evidence_retrieval_eligible'] else [],
                  'evidence_available':qa['evidence_retrieval_eligible'],'category':qa['category'],'reference_issues':qa['unresolved_publisher_references'],'input_condition':'utterances_plus_released_captions' if include_captions else 'utterance_text_only'}
            yield case(sample['group_id']+'/'+str(i),'locomo','test',sample['group_id'],{'text':qa['question']},docs,gold)


def qmsum(folder,split='test'):
    source_split={'development':'val'}.get(split,split)
    for r in stream_rows(Path(folder)/'qmsum_annotated.jsonl'):
        if r['official_split']!=source_split:continue
        source=r['data'];docs=[document('turn-'+str(i).zfill(5),t['speaker']+': '+t['content'],r['id'],i,speaker=t['speaker']) for i,t in enumerate(source['meeting_transcripts'])]
        for kind in ['general','specific']:
            for i,qa in enumerate(source[kind+'_query_list']):
                indices=set() if kind=='general' else {j for b,e in qa['relevant_text_span'] for j in range(int(b),int(e)+1)}
                gold={'answers':[qa['answer']],'expected_abstention':False,'evidence_ids':[docs[j]['id'] for j in sorted(indices)],'evidence_available':kind=='specific','query_kind':kind}
                if kind=='general':gold['whole_context_oracle_ids']=[d['id'] for d in docs]
                yield case(r['id']+'/'+kind+'/'+str(i),'qmsum',split,r['id'],{'text':qa['query']},docs,gold)


def iter_cases(config,split='test'):
    folder=config['prepared'];enabled=config.get('datasets',['voxmem','longmemeval_s','locomo','qmsum'])
    for name in enabled:
        if name=='qmsum':yield from qmsum(folder,split)
        elif split!='test':continue
        elif name=='voxmem':yield from voxmem(folder)
        elif name=='locomo':yield from locomo(folder,config.get('include_locomo_captions',True))
        elif name in {'longmemeval_s','longmemeval_oracle'}:yield from longmemeval(folder,name.split('_')[-1])
        else:raise ValueError('Unknown native benchmark '+name)


def audit(config):
    counts={};ids=set();train_groups=set();test_groups=set();manifest=[]
    for split in ['train','development','test']:
        for c in iter_cases(config,split):
            key=(c['dataset'],c['id'])
            if key in ids:raise ValueError('Duplicate native evaluation case')
            ids.add(key);counts[c['dataset']+'/'+split]=counts.get(c['dataset']+'/'+split,0)+1
            (test_groups if split=='test' else train_groups).add((c['dataset'],c['group_id']))
            manifest.append({'dataset':c['dataset'],'id':c['id'],'split':split,'signature':signature(c)})
            v=visible(c)
            if any(k in v for k in ['gold','label','answer','reference_query']):raise ValueError('Gold crossed model boundary')
            if c['dataset'].startswith('longmemeval') and any('answer_' in d['id'] for d in v['documents']):raise ValueError('Answer-labelled source id')
    if train_groups&test_groups:raise ValueError('Source meeting crosses tuning/test')
    if not manifest:raise ValueError('No native cases')
    return {'counts':counts,'case_manifest':manifest,'labels_separate':True,'native_eval_training_forbidden':['voxmem','locomo','longmemeval_s','longmemeval_oracle'],'source_groups_are_not_independent_people':True}


def audit_ami(splits):
    people={};sessions={};audio={};identifiers=set();counts={}
    for split,records in splits.items():
        if not records:raise ValueError('Empty AMI split')
        counts[split]=len(records)
        for r in records:
            if r['split']!=split or r['id'] in identifiers:raise ValueError('AMI split/ID mismatch')
            identifiers.add(r['id'])
            if r.get('transcript_source')!='publisher human word annotations' or not r.get('reference_text'):raise ValueError('Released human transcript required')
            for table,key in [(people,r['global_person_id']),(sessions,r['source_session_id']),(audio,str(Path(r['audio_path']).resolve()))]:
                if key in table and table[key]!=split:raise ValueError('AMI person/session/audio crosses splits')
                table[key]=split
    return {'rows':counts,'people':len(people),'cross_split_people':0,'cross_split_source_sessions':0}
