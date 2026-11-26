"""Independent labels -> four controlled input cases. No automatic gold labels."""
import copy
import wave
from collections import defaultdict
from pathlib import Path
from .paired_audit import validate_case


def waveform(path):
    with wave.open(str(path), 'rb') as w:
        if w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getframerate()!=8000 or w.getnframes()==0:
            raise ValueError('Frozen inputs must be nonempty mono 8k PCM16 WAV')
        data=w.readframes(w.getnframes())
        if len(data)!=w.getnframes()*2: raise ValueError('Truncated input waveform')
        return data


def prepare(episodes, check_audio=True):
    cases=[]
    for episode in episodes:
        shared=copy.deepcopy(episode['case'])
        if shared.get('annotation_status')!='verified': raise ValueError('Review human annotations first')
        for audio in ['base','degraded']:
            asset=episode['audio_assets'][audio]
            if not asset.get('provenance'): raise ValueError('Acoustic transform provenance required')
            for history in ['consistent','incorrect']:
                c=copy.deepcopy(shared)
                c.update(audio=audio,history=history,audio_path=asset['path'],audio_input_id=asset['id'],audio_provenance=asset['provenance'])
                if c['task_type']=='prior_required':
                    for field,value in c['perturbed_entities'].items():
                        c['sources'][c['perturbed_record_id']]['entities'][field]=value if history=='incorrect' else c['gold_entities'][field]
                validate_case(c);cases.append(c)
    validate_manifest(cases,check_audio)
    return cases


def validate_manifest(cases, check_audio=True):
    if not cases: raise ValueError('Empty case population')
    blocks=defaultdict(dict);owners={};identities={};dependencies={};audio_owners={};path_owners={}
    for c in cases:
        validate_case(c)
        eid=c['episode_id'];cell=(c['audio'],c['history'])
        if cell in blocks[eid]: raise ValueError('Duplicate case cell')
        blocks[eid][cell]=c
        for table,key in [(owners,c['group_id']),(identities,c['identity'])]:
            if key in table and table[key]!=c['split']: raise ValueError('Group/person crosses frozen splits')
            table[key]=c['split']
        for key in c.get('dependency_ids',[]):
            if key in dependencies and dependencies[key]!=c['split']: raise ValueError('Donor/template/source crosses splits')
            dependencies[key]=c['split']
        key=c['audio_input_id']
        if key in audio_owners and audio_owners[key]!=c['split']:raise ValueError('Acoustic source crosses splits')
        audio_owners[key]=c['split']
        path=str(Path(c['audio_path']).resolve())
        if path in path_owners and path_owners[path]!=c['split']:raise ValueError('Physical audio path crosses splits')
        path_owners[path]=c['split']
    expected={(a,h) for a in ['base','degraded'] for h in ['consistent','incorrect']}
    for eid,block in blocks.items():
        if set(block)!=expected: raise ValueError('Need all four conditions before model evaluation')
        anchor=block['base','consistent']
        for (a,h),c in block.items():
            fixed=['group_id','identity','split','current_call_id','required_prior_call_id','gold_entities','query_binding_gold','query_binding_field','task_type','eligible','resolution_stratum','perturbed_record_id','perturbed_entities','admissible_supports']
            if any(c[k]!=anchor[k] for k in fixed) or any(c.get(k)!=anchor.get(k) for k in ['metadata_hint','reference_text','transcript_provenance']): raise ValueError('Paired labels or canonical support changed')
            if c['sources']!=block['base',h]['sources']: raise ValueError('Acoustic transform changed inventory')
            if any(c[k]!=block[a,'consistent'][k] for k in ['audio_path','audio_input_id']): raise ValueError('History changed waveform')
        repaired=copy.deepcopy(block['base','incorrect']['sources'])
        if anchor['task_type']=='prior_required':
            for f,v in anchor['gold_entities'].items():repaired[anchor['perturbed_record_id']]['entities'][f]=v
        if repaired!=anchor['sources']: raise ValueError('Undeclared history intervention')
        base=block['base','consistent'];bad=block['degraded','consistent']
        if base['audio_path']==bad['audio_path'] or base['audio_input_id']==bad['audio_input_id']:raise ValueError('Distinct acoustic assets required')
        if check_audio and waveform(base['audio_path'])==waveform(bad['audio_path']): raise ValueError('Acoustic assets contain identical samples')
    return {'episodes':len(blocks),'cases':len(cases),'groups':len(owners),'splits':dict(__import__('collections').Counter(c['split'] for c in cases))}


def visible(c):
    """Whitelist inference inputs. Never pass the case or annotation dictionary."""
    sources={}
    for rid,s in c['sources'].items():
        sources[rid]={k:copy.deepcopy(s[k]) for k in ['identity','call_id','event_time','entities','source_kind','text','status'] if k in s}
    output={'identity':c['identity'],'prior_call_id':c['required_prior_call_id'],'current_call_id':c['current_call_id'],
            'binding_field':c['query_binding_field'],'answer_field':next(iter(c['gold_entities'])),
            'audio_path':c['audio_path'],'sources':sources}
    if c.get('metadata_hint'):output['metadata_hint']=c['metadata_hint']
    return output
