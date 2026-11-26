import asyncio
import json
import math
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Optional
from contextlib import closing


def tokens(text):
    return re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())


@dataclass
class Document:
    id: str
    text: str
    source: str = "knowledge"
    caller_key: Optional[str] = None
    origin_call_uuid: Optional[str] = None
    entities: Optional[dict] = None


class BM25:
    def __init__(self, documents, k1=1.2, b=0.75):
        self.documents = list(documents)
        if len({d.id for d in self.documents}) != len(self.documents):
            raise ValueError("Duplicate document ids")
        self.k1, self.b = k1, b
        self.tf = [Counter(tokens(d.text)) for d in self.documents]
        self.lengths = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.lengths) / max(1, len(self.lengths))
        self.df = Counter(w for t in self.tf for w in t)

    def scores(self, query):
        result = []
        n = len(self.documents)
        for tf, length in zip(self.tf, self.lengths):
            score = 0.0
            for word in set(tokens(query)):
                freq = tf[word]
                if not freq:
                    continue
                idf = math.log(1 + (n - self.df[word] + .5) / (self.df[word] + .5))
                norm = self.k1 * (1 - self.b + self.b * length / max(self.avg, 1e-9))
                score += idf * freq * (self.k1 + 1) / (freq + norm)
            result.append(score)
        return result

    def search(self, query, k=5):
        scores = self.scores(query)
        ids = sorted(range(len(scores)), key=lambda i: (-scores[i], self.documents[i].id))
        return [(self.documents[i], scores[i]) for i in ids[:k] if scores[i] > 0]


class Memory:
    """Persistent caller/arm scope with explicit prior-call provenance."""
    def __init__(self, path):
        Path(path).parent.mkdir(parents=True,exist_ok=True)
        self.path = str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS memories (caller TEXT, item TEXT, text TEXT, PRIMARY KEY(caller,item))")
            columns={r[1] for r in db.execute('PRAGMA table_info(memories)')}
            # Existing v0.1 local databases are retained and gain concrete metadata.
            for name,kind in [('origin_call_uuid','TEXT'),('entities','TEXT')]:
                if name not in columns:db.execute('ALTER TABLE memories ADD COLUMN '+name+' '+kind)

    def put(self, caller_key, item_id, text, origin_call_uuid=None, entities=None):
        if not caller_key or not item_id:raise ValueError('caller_key and item_id required')
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('INSERT OR REPLACE INTO memories(caller,item,text,origin_call_uuid,entities) VALUES(?,?,?,?,?)',
                       (caller_key,item_id,text,origin_call_uuid,json.dumps(entities or {},ensure_ascii=False)))

    def documents(self, caller_key, exclude_call_uuid=None):
        if not caller_key:return []
        with closing(sqlite3.connect(self.path)) as db, db:
            rows=db.execute('SELECT item,text,origin_call_uuid,entities FROM memories WHERE caller=? ORDER BY item',(caller_key,)).fetchall()
        return [Document('memory:'+caller_key+':'+item,text,'memory',caller_key,origin,json.loads(entity_json or '{}'))
                for item,text,origin,entity_json in rows if exclude_call_uuid is None or origin!=exclude_call_uuid]

    def retrieve(self, caller_key, query, knowledge, mode='separate', k=5, exclude_call_uuid=None):
        if mode not in {'none','separate','coindex'}:raise ValueError(mode)
        if mode=='none':return BM25(knowledge).search(query,k)
        memories=self.documents(caller_key,exclude_call_uuid)
        if mode=='coindex':return BM25(list(knowledge)+memories).search(query,k)
        return BM25(knowledge).search(query,k-k//2)+BM25(memories).search(query,k//2)


class EntityCorrector:
    """Non-neural baseline. Abstains on ties/weak matches, never consults targets."""
    def __init__(self, entities, threshold=.72, margin=.08):
        self.entities = sorted(set(entities))
        self.threshold, self.margin = threshold, margin

    def correct(self, observed, context=None):
        available=sorted(set(self.entities)|{str(v) for d in context or [] for v in (d.entities or {}).values()})
        if observed in available:
            return {"entity": observed, "confidence": 1., "changed": False, "backend": "lexical"}
        candidates = sorted(((SequenceMatcher(None, observed.lower(), e.lower()).ratio(), e)
                             for e in available), reverse=True)
        best = candidates[0] if candidates else (0., None)
        second = candidates[1][0] if len(candidates) > 1 else 0.
        accepted = best[0] >= self.threshold and best[0] - second >= self.margin
        return {"entity": best[1] if accepted else None, "confidence": best[0],
                "changed": accepted, "backend": "lexical", "abstained": not accepted}


class ExtractiveResponder:
    """Offline software check only; no LLM/TTS or acoustic latency claim."""
    async def answer(self, query, evidence):
        return {"text": "\n".join(d.text for d, _ in evidence) if evidence else "证据不足，请补充型号或订单号。",
                "backend": "extractive", "llm_calls": 0}


class Pipeline:
    def __init__(self,knowledge,memory,responder=None,corrector=None,memory_mode='separate',k=5,rewriter=None,trigger_threshold=.8,retrieval=None):
        if memory_mode not in {'none','separate','coindex'}:raise ValueError(memory_mode)
        if k<1:raise ValueError('k must be positive')
        self.knowledge=list(knowledge);self.memory=memory;self.responder=responder or ExtractiveResponder()
        self.corrector=corrector;self.memory_mode=memory_mode;self.k=k;self.rewriter=rewriter;self.trigger_threshold=trigger_threshold;self.retrieval=retrieval

    def _rank(self,documents,query,k,audio_path=None):
        return self.retrieval.rank(documents,query,k,audio_path) if self.retrieval else BM25(documents).search(query,k)

    def _knowledge_work(self,query,hypotheses,rewrite,search=True,audio_path=None):
        info={'query':query,'llm_calls':0}
        if rewrite and self.rewriter:info=self.rewriter.rewrite(query,hypotheses or [])
        if not isinstance(info.get('query'),str) or not info['query'].strip():raise ValueError('Empty rewritten query')
        hits=self._rank(self.knowledge,info['query'],self.k-self.k//2,audio_path) if search else []
        return info,hits

    async def prepare(self,query,caller_key,config,observed_entity=None,confidence=1.,current_call_uuid=None,hypotheses=None,audio_path=None):
        if config not in {'A0','A1','A2','A3'}:raise ValueError(config)
        if config=='A3' and self.corrector is None:raise ValueError('A3 requires a configured corrector')
        if config in {'A1','A2','A3'} and self.memory_mode=='none':raise ValueError('Memory configurations require separate or coindex')
        if not 0<=confidence<=1:raise ValueError('Invalid entity confidence')
        start=time.perf_counter();stages={};correction=None;calls={'retriever':0,'memory':0,'corrector':0,'answer':0}
        if config=='A3' and confidence<self.trigger_threshold and observed_entity:
            t=time.perf_counter();context=self.memory.documents(caller_key,current_call_uuid)
            correction=await asyncio.to_thread(self.corrector.correct,observed_entity,context)
            calls['corrector']=int(correction.get('llm_calls',0))
            if correction.get('entity'):query=query.replace(observed_entity,correction['entity'])
            stages['correction_ms']=(time.perf_counter()-t)*1000
        t=time.perf_counter();rewrite={'query':query,'llm_calls':0}
        if config=='A0':evidence=await asyncio.to_thread(self._rank,self.knowledge,query,self.k,audio_path)
        elif config=='A1':
            memory_docs=await asyncio.to_thread(self.memory.documents,caller_key,current_call_uuid)
            if self.memory_mode=='coindex':evidence=await asyncio.to_thread(self._rank,self.knowledge+memory_docs,query,self.k,audio_path)
            else:
                evidence=await asyncio.to_thread(self._rank,self.knowledge,query,self.k-self.k//2,audio_path)
                evidence+=await asyncio.to_thread(self._rank,memory_docs,query,self.k//2,audio_path)
        else:
            def memory_work():
                docs=self.memory.documents(caller_key,current_call_uuid)
                hits=self._rank(docs,query,self.k//2,audio_path) if self.memory_mode=='separate' else []
                return docs,hits
            (rewrite,hits),(memory_docs,memory_hits)=await asyncio.gather(
                asyncio.to_thread(self._knowledge_work,query,hypotheses,True,self.memory_mode=='separate',audio_path),asyncio.to_thread(memory_work))
            calls['retriever']=int(rewrite.get('llm_calls',0))
            if self.memory_mode=='coindex':evidence=await asyncio.to_thread(self._rank,self.knowledge+memory_docs,rewrite['query'],self.k,audio_path)
            else:evidence=hits+memory_hits
        stages['retrieval_ms']=(time.perf_counter()-t)*1000
        stages['prepare_ms']=(time.perf_counter()-start)*1000
        return {'config':config,'query':query,'retrieval_query':rewrite['query'],'evidence':evidence,'correction':correction,'timing':stages,'model_calls':calls}

    async def run(self,query,caller_key,config,observed_entity=None,confidence=1.,current_call_uuid=None,hypotheses=None,audio_path=None):
        start=time.perf_counter();prepared=await self.prepare(query,caller_key,config,observed_entity,confidence,current_call_uuid,hypotheses,audio_path)
        evidence=prepared.pop('evidence');t=time.perf_counter();answer=await self.responder.answer(prepared['query'],evidence)
        prepared['timing']['response_ms']=(time.perf_counter()-t)*1000
        prepared['timing']['python_total_ms']=(time.perf_counter()-start)*1000
        prepared['model_calls']['answer']=int(answer.get('llm_calls',0))
        return {**prepared,'answer':answer,'evidence_ids':[d.id for d,_ in evidence],
                'evidence':[{'id':d.id,'source':d.source,'caller_key':d.caller_key,'origin_call_uuid':d.origin_call_uuid,'entities':d.entities or {}} for d,_ in evidence],
                'memory_ids':[d.id for d,_ in evidence if d.source=='memory'],'audible_first_packet_ms':None,'transport':'text','barge_in_recovered':None}


def load_documents(path):
    return [Document(**json.loads(line)) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
