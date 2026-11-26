"""Shared-space retriever used to carry a validation-frozen representation online."""
import threading
from .main_experiment import normalize,fuse,document_embeddings,ranking
from .models import make_encoder


class SharedRetriever:
    def __init__(self,encoder_config,representation,alpha=.5):
        if representation not in {'asr','speech','hybrid'}:raise ValueError(representation)
        self.encoder=make_encoder(encoder_config);self.representation=representation;self.alpha=alpha
        self.documents={};self.queries={};self.lock=threading.Lock()
    def warm_documents(self,documents):
        with self.lock:
            for d in documents:
                key=(d.id,d.text)
                if key not in self.documents:self.documents[key]=document_embeddings(self.encoder,[{'id':d.id,'text':d.text}])[0][0]

    def rank(self,documents,query,k,audio_path=None):
        if not documents or k<=0:return []
        import numpy as np
        # SONAR's model objects are shared; serialize their calls, not orchestration I/O.
        with self.lock:
            vectors=[]
            for d in documents:
                key=(d.id,d.text)
                if key not in self.documents:self.documents[key]=document_embeddings(self.encoder,[{'id':d.id,'text':d.text}])[0][0]
                vectors.append(self.documents[key])
            matrix=normalize(vectors);ids=[d.id for d in documents];lookup={d.id:d for d in documents};key=(query,str(audio_path),self.representation)
            if key not in self.queries:
                tq=aq=None
                if self.representation!='speech':tq=normalize(self.encoder.encode_text([query])[0])[0]
                if self.representation!='asr':
                    if not audio_path:raise ValueError('Selected audio representation requires actual utterance WAV')
                    aq=normalize(self.encoder.encode_audio([audio_path])[0])[0]
                if len(self.queries)>=16:self.queries.pop(next(iter(self.queries)))
                self.queries[key]=(tq,aq)
            tq,aq=self.queries[key]
            tr=ranking(matrix@tq,ids) if tq is not None else None;ar=ranking(matrix@aq,ids) if aq is not None else None
            ranks=tr if self.representation=='asr' else ar if self.representation=='speech' else fuse(tr,ar,self.alpha)
            # Scores are ranking positions; they are never compared with BM25 scores.
            return [(lookup[x],1./(i+1)) for i,x in enumerate(ranks[:k])]
