"""Strict records and write helpers. Gold fields stay in the evaluation boundary."""
import json
import math
from pathlib import Path


def read_rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8-sig').splitlines() if l.strip()]


def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(p)


def write_rows(path,rows):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix(p.suffix+'.tmp');temp.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows),encoding='utf-8');temp.replace(p)


def validate_audio_records(rows,documents,check_files=True,require_speaker=True):
    if not rows:raise ValueError('Empty audio dataset')
    ids=set();doc_ids={d['id'] for d in documents}
    if len(doc_ids)!=len(documents):raise ValueError('Duplicate document IDs')
    if any(not d.get('text') for d in documents):raise ValueError('Missing document text')
    for r in rows:
        for field in ['id','audio_path','reference','dataset','dataset_version','split','speaker_id','relevant_ids','annotation_status']:
            if not r.get(field):raise ValueError('Missing '+field+' in '+str(r.get('id')))
        if r['id'] in ids:raise ValueError('Duplicate query ID')
        ids.add(r['id'])
        if r.get('reference_source') not in {'human','corpus_human_reference'}:raise ValueError('Human reference provenance required')
        channel=r.get('channel_provenance',{})
        if channel.get('kind') not in {'original_recording','derived_not_live_telephone'}:raise ValueError('Original/derived audio provenance required')
        if r['annotation_status']!='verified':raise ValueError('Unverified relevance annotation: '+r['id'])
        if not set(r['relevant_ids'])<=doc_ids:raise ValueError('Unknown relevant document')
        if require_speaker and r.get('speaker_identity_scope')!='corpus_person':raise ValueError('Person-level speaker identity required, not dialogue/channel proxy')
        if check_files and not Path(r['audio_path']).is_file():raise ValueError('Missing audio: '+r['audio_path'])
    return True


def validate_split_disjoint(groups):
    seen={}
    for name,rows in groups.items():
        for r in rows:
            key=(r['dataset'],r['speaker_id'])
            if key in seen and seen[key]!=name:raise ValueError('Speaker appears across splits: '+str(key))
            seen[key]=name
    return True


def inference_view(row):
    # Whitelist, never pass human targets/reference/relevant IDs into a model.
    return {k:row[k] for k in ['id','audio_path','dataset','asr_text','asr_hypotheses','observed_entity','entity_confidence'] if k in row}


def entity_exact(predicted,gold):
    if not gold:return None
    return all(str(predicted.get(k,'')).strip().casefold()==str(v).strip().casefold() for k,v in gold.items())
