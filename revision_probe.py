"""Closed binding probe; opaque facts are assigned stimuli, not spoken facts."""
import argparse,copy,json,random
from pathlib import Path
from .io_utils import rows,load,save,write_rows
from .public_audio import speaker_assign
from .revision_prepare import CommonBudget,mutate_tags
from .public_ablation import TokenBudget

def ordinary_probe(identifier,records,query_embedding,seed):
    """No publisher identity, target record or reference is accepted here."""
    bank=[];docs=[]
    for r in records:
        tag=speaker_assign(r['embedding'],bank,.65)
        docs.append({'id':r['record_id'],'text':tag+': '+r['reference_text']+'\nAssigned code: '+r['code'],'speaker_tags':[tag]})
    query_tag=speaker_assign(query_embedding,bank,.65)
    neutral=[{**d,'text':'user:'+d['text'].split(':',1)[1],'speaker_tags':[]} for d in docs]
    sh,qs,shuffle=mutate_tags(docs,query_tag,'shuffle',seed)
    rn,qr,rename=mutate_tags(docs,query_tag,'rename',seed)
    arms=[('neutral',neutral,None),('inferred',docs,query_tag),('shuffle',sh,qs),('rename',rn,qr)]
    return arms,{'id':identifier,'shuffle':shuffle,'rename':rename}

def messages(documents,query_tag):
    # Code assignment is explained honestly rather than presented as transcribed speech.
    system='This is a controlled voice-to-record experiment. History transcript excerpts are real read speech. Codes are independently assigned metadata, not words spoken in the audio. Anonymous speaker tags, when present, come from a voice clustering system. Find the history record belonging to the query voice and return its assigned code literally. Return only JSON with string answer, Boolean abstained, and citations containing the single chosen record ID. If the identity cannot be determined, abstain with an empty answer and empty citations.'
    user={'query_speaker':query_tag,'instruction':'Return the assigned code for this query voice.','history':[{'record_id':d['id'],'content':d['text']} for d in documents]}
    return [{'role':'system','content':system},{'role':'user','content':json.dumps(user,ensure_ascii=False)}]

def prepare(source,acquisitions,destination,models):
    source=Path(source);dest=Path(destination)
    if dest.exists():raise ValueError('Fresh probe destination required')
    acquired={r['id']:r for r in rows(Path(acquisitions)/'acquisitions.jsonl')}
    cases=rows(source/'probe_test.jsonl');inputs=[];labels=[];checks=[]
    budget=CommonBudget([TokenBudget(m['model_path']) for m in models])
    for i,c in enumerate(cases):
        rs=[{k:r[k] for k in ['record_id','reference_text','code']}|{'embedding':acquired[r['audio_id']]['embedding']} for r in c['records']]
        ordinary,check=ordinary_probe(c['id'],rs,acquired[c['query_audio_id']]['embedding'],42+i)
        # Privileged rows are built after operational arms, and marked separately.
        true_docs=[{'id':r['record_id'],'text':'SPEAKER_'+str(j+1).zfill(2)+': '+r['reference_text']+'\nAssigned code: '+r['code']} for j,r in enumerate(c['records'])]
        true_index=next(j for j,r in enumerate(c['records']) if r['source_speaker_id']==c['query_source_speaker_id'])
        if c['records'][true_index]['record_id']!=c['target_record_id']:raise ValueError('Publisher source identity and target disagree')
        arms=ordinary+[('true_tag_oracle',true_docs,'SPEAKER_'+str(true_index+1).zfill(2)),('gold_record_oracle',[true_docs[true_index]],None)]
        for arm,docs,tag in arms:
            msg=messages(docs,tag);n=budget.input_tokens(msg)
            if n>8192:raise ValueError('Probe input overflow')
            inputs.append({'id':c['id'],'dataset':'lsprobe','arm':arm,'diagnostic':arm.endswith('oracle'),'messages':msg,'selected_ids':[d['id'] for d in docs],'max_model_input_tokens':n})
        inferred=next(x for x in ordinary if x[0]=='inferred');shuffled=next(x for x in ordinary if x[0]=='shuffle')
        target=c['target_record_id']
        check['offline_target_link_before']=any(d['id']==target and inferred[2] in d.get('speaker_tags',[]) for d in inferred[1])
        check['offline_target_link_after_shuffle']=any(d['id']==target and shuffled[2] in d.get('speaker_tags',[]) for d in shuffled[1])
        check['gold_used_only_after_ordinary_input_construction']=True
        labels.append({k:c[k] for k in ['id','reference','target_record_id','query_source_speaker_id','label_origin','natural_spoken_fact']});checks.append(check)
    dest.mkdir(parents=True);write_rows(dest/'inputs.jsonl',inputs);write_rows(dest/'labels.jsonl',labels);write_rows(dest/'cue_checks.jsonl',checks)
    report={'cases':len(cases),'inputs':len(inputs),'modes':['free','json'],'expected_generations_per_model':len(inputs)*2,
        'case_ids':[c['id'] for c in cases],'probe_ids':[c['id'] for c in cases[::10]][:8],'models':models,'synthetic_assigned_codes':True,'real_human_audio':True,
        'publisher_speaker_ids_visible_to_operational_reader':False,'not_natural_spoken_memory_benchmark':True}
    save(dest/'contract.json',report);return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',required=True);p.add_argument('--acquisitions',required=True);p.add_argument('--destination',required=True);p.add_argument('--config',required=True);a=p.parse_args()
    print(json.dumps(prepare(a.source,a.acquisitions,a.destination,load(a.config)['models'])))
if __name__=='__main__':main()
