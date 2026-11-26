"""Deterministic BM25 and visible temporal filtering, independent of labels."""
import json
import math
import re
from collections import Counter
from datetime import datetime


def tokens(text):return re.findall(r'[a-z0-9]+',text.casefold())


def ranked(query, sources, k):
    if not sources:return []
    ids=sorted(sources);docs={rid:Counter(tokens(json.dumps(sources[rid],sort_keys=True))) for rid in ids}
    lengths={rid:sum(d.values()) for rid,d in docs.items()};avg=sum(lengths.values())/len(ids);query=set(tokens(query))
    df={t:sum(t in d for d in docs.values()) for t in query}
    def value(rid):
        d=docs[rid];score=0.
        for t in query:
            tf=d[t];idf=math.log(1+(len(ids)-df[t]+.5)/(df[t]+.5))
            score+=idf*tf*2.2/(tf+1.2*(.25+.75*lengths[rid]/max(avg,1)))
        return score
    return [(rid,value(rid)) for rid in sorted(ids,key=lambda rid:(-value(rid),rid))[:k]]


def latest_inventory(sources,binding,answer):
    maxima={}
    for rid,s in sources.items():
        key=s['entities'].get(binding)
        if key is None or answer not in s['entities']:continue
        t=datetime.fromisoformat(s['event_time'].replace('Z','+00:00'))
        if t.tzinfo is None:raise ValueError('Timezone-aware event times required')
        maxima[key]=max(maxima.get(key,t),t)
    return {rid:s for rid,s in sources.items() if s['entities'].get(binding) in maxima and datetime.fromisoformat(s['event_time'].replace('Z','+00:00'))==maxima[s['entities'][binding]]}


def retrieve(view,text,hint,temporal=False):
    sources=view['sources'];memory={rid:s for rid,s in sources.items() if s.get('source_kind','memory')!='knowledge'}
    knowledge={rid:s for rid,s in sources.items() if s.get('source_kind')=='knowledge'}
    if temporal:memory=latest_inventory(memory,view['binding_field'],view['answer_field'])
    query=text+' '+(hint if hint!='UNKNOWN' else '')
    selected=ranked(query,memory,2)+ranked(query,knowledge,3)
    # These exact records are serialized into the reader's input, including bindings.
    records=[{'record_id':rid,**sources[rid]} for rid,_ in selected]
    facts=[{'record_id':r['record_id'],'field':f,'value':v,'event_time':r['event_time']} for r in records for f,v in r['entities'].items()]
    return records,facts,selected
