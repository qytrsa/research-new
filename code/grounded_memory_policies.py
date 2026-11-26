"""Causal, label-blind acoustic policies for a shared earliest-memory task."""
import copy,math

def unit(vector):
    if not vector or any(not math.isfinite(x) for x in vector):raise ValueError('Invalid embedding')
    norm=math.sqrt(sum(x*x for x in vector))
    if norm<=0:raise ValueError('Zero embedding')
    return [x/norm for x in vector]

def cosine(a,b):
    if len(a)!=len(b):raise ValueError('Embedding dimensions differ')
    return sum(x*y for x,y in zip(unit(a),unit(b)))

def calibrate_eer(embeddings,people,streams=None):
    if len(embeddings)!=len(people):raise ValueError('Calibration population mismatch')
    genuine=[];impostor=[]
    for i in range(len(embeddings)):
        for j in range(i):
            if streams is not None and streams[i]!=streams[j]:continue
            (genuine if people[i]==people[j] else impostor).append(cosine(embeddings[i],embeddings[j]))
    if not genuine or not impostor:raise ValueError('Both calibration classes required')
    scores=sorted(set(genuine+impostor));thresholds=[-1.000001]+[(a+b)/2 for a,b in zip(scores,scores[1:])]+[1.000001]
    candidates=[]
    for t in thresholds:
        fnr=sum(s<t for s in genuine)/len(genuine);fpr=sum(s>=t for s in impostor)/len(impostor)
        candidates.append((abs(fnr-fpr),(fnr+fpr)/2,-t,t,fnr,fpr))
    best=min(candidates)
    return {'threshold':best[3],'fnr':best[4],'fpr':best[5],'genuine_pairs':len(genuine),'impostor_pairs':len(impostor),
            'objective':'absolute FNR-FPR, mean error, higher threshold; development only'}

class EntityPolicy:
    def __init__(self,mode,threshold,update_margin=0.091,top_m=5):
        if mode not in ('fixed','update','gated','exemplar'):raise ValueError('Unknown entity policy')
        self.mode=mode;self.threshold=threshold;self.update_threshold=min(1.,threshold+update_margin);self.top_m=top_m;self.entities=[]
        if mode=='gated' and self.update_threshold<=threshold:raise ValueError('Gated update threshold must be stricter')

    def scores(self,embedding):
        out=[]
        for e in self.entities:
            if self.mode=='exemplar':
                best=sorted((cosine(embedding,x) for x in e['exemplars']),reverse=True)[:self.top_m]
                out.append(sum(best)/len(best))
            else:out.append(cosine(embedding,e['center']))
        return out

    def match(self,embedding):
        scores=self.scores(embedding)
        if not scores:return None,None
        selected=max(range(len(scores)),key=lambda i:(scores[i],-i))
        return (selected if scores[selected]>=self.threshold else None),scores[selected]

    def query(self,embedding):
        # This method must not create entities, update centers, append evidence,
        # increase link counts, or write the current query into memory.
        entity,score=self.match(embedding)
        record=self.entities[entity]['records'][0] if entity is not None else None
        return {'record_id':None if record is None else record['turn_id'],'answer_text':None if record is None else record['asr_text'],
                'entity_id':entity,'score':score,'query_state_changed':False}

    def ingest(self,record):
        if set(record)!={'turn_id','embedding','asr_text'}:raise ValueError('Inference record must not contain gold metadata')
        vector=unit(record['embedding']);entity,score=self.match(vector)
        if entity is None:
            entity=len(self.entities);self.entities.append({'center':vector,'n':1,'exemplars':[vector],'records':[copy.deepcopy(record)]})
            return {'entity_id':entity,'created':True,'center_updated':False,'link_score':score}
        e=self.entities[entity];n=e['n'];updated=self.mode=='update' or (self.mode=='gated' and score>=self.update_threshold)
        if updated:e['center']=[(n*x+y)/(n+1) for x,y in zip(e['center'],vector)]
        if self.mode=='exemplar':e['exemplars'].append(vector)
        e['n']+=1  # Paper Eq3: every accepted link counts, including no-update.
        e['records'].append(copy.deepcopy(record))
        return {'entity_id':entity,'created':False,'center_updated':updated,'link_score':score}

class ContinuousRecordPolicy:
    def __init__(self,threshold):self.threshold=threshold;self.records=[]
    def query(self,embedding):
        scored=[(r,cosine(embedding,r['embedding'])) for r in self.records]
        eligible=[(r,s) for r,s in scored if s>=self.threshold]
        record,score=eligible[0] if eligible else (None,max((s for _,s in scored),default=None))
        return {'record_id':None if record is None else record['turn_id'],'answer_text':None if record is None else record['asr_text'],
                'entity_id':None,'score':score,'query_state_changed':False}
    def ingest(self,record):
        if set(record)!={'turn_id','embedding','asr_text'}:raise ValueError('Inference record must not contain gold metadata')
        self.records.append(copy.deepcopy(record));return {'entity_id':None,'created':None,'center_updated':False}
