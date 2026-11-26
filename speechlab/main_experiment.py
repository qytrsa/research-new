"""Six-cell paired speech retrieval with ground-truth-only evaluation."""
import csv,json,time
from collections import defaultdict
from pathlib import Path
from .core import Document
from .models import make_encoder
from .backends import WhisperASR
from .records import read_rows,write_rows,write_json,validate_audio_records,validate_split_disjoint,entity_exact
from .evaluation import recall,wer,attribute_error,percentile
from .resources import require_execution,PROJECT


def normalize(x):
    import numpy as np
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all() or (np.linalg.norm(x,axis=1)==0).any():raise ValueError('Invalid embedding matrix')
    return x/np.linalg.norm(x,axis=1,keepdims=True)


def ranking(scores,ids):return [ids[i] for i in sorted(range(len(ids)),key=lambda i:(-float(scores[i]),ids[i]))]


def fuse(a,b,alpha=.5):
    ar={x:i for i,x in enumerate(a,1)};br={x:i for i,x in enumerate(b,1)}
    def score(x):return (alpha/(60+ar[x]) if x in ar else 0)+((1-alpha)/(60+br[x]) if x in br else 0)
    return sorted(ar.keys()|br.keys(),key=lambda x:(-score(x),x))


def document_embeddings(encoder,docs,max_words=96):
    import numpy as np
    outputs=[];total_ms=0.
    for doc in docs:
        words=doc['text'].split();chunks=[' '.join(words[i:i+max_words]) for i in range(0,len(words),max_words)]
        if not chunks:raise ValueError('Empty document')
        vectors,ms=encoder.encode_text(chunks);total_ms+=ms
        vector=normalize(vectors).mean(axis=0);outputs.append(vector)
    return normalize(outputs),total_ms


def validate_spec(spec,check_files=True):
    docs=read_rows(PROJECT/spec['documents']);conditions={}
    if any(not d.get('entities') for d in docs):raise ValueError('Main entity-KB documents require annotated entity fields')
    if set(spec['conditions'])!={'telephone','strong_degradation'}:raise ValueError('Exactly two primary conditions required')
    split_rows=defaultdict(list)
    for condition,path in spec['conditions'].items():
        rows=read_rows(PROJECT/path);validate_audio_records(rows,docs,check_files)
        if any(r.get('quality')!=condition for r in rows):raise ValueError('Condition label mismatch')
        if any(r.get('split')!=spec.get('evaluation_split','test') for r in rows):raise ValueError('Grid may contain only the declared evaluation split')
        if any(not r.get('gold_entities') for r in rows):raise ValueError('Main entity task requires gold entity annotations')
        pairs=[r.get('paired_id',r['id']) for r in rows]
        if len(pairs)!=len(set(pairs)):raise ValueError('Duplicate paired IDs within a condition')
        conditions[condition]=rows
        for r in rows:split_rows[r['split']].append(r)
    a,b=conditions.values()
    if {r.get('paired_id',r['id']) for r in a}!={r.get('paired_id',r['id']) for r in b}:raise ValueError('Conditions need the same paired queries')
    by_pair={r.get('paired_id',r['id']):r for r in a}
    for r in b:
        other=by_pair[r.get('paired_id',r['id'])]
        if any(r.get(k)!=other.get(k) for k in ['reference','relevant_ids','gold_entities','speaker_id','split','dataset','dataset_version']):raise ValueError('Paired conditions disagree on ground truth/speaker')
    for path in spec.get('development_manifests',[]):
        for row in read_rows(PROJECT/path):split_rows[row['split']].append(row)
    validate_split_disjoint(split_rows)
    if spec.get('evaluation_split','test')=='test':
        if not spec.get('retrieval_selection'):raise ValueError('Test grid requires frozen validation selection provenance')
        selection=json.loads((PROJECT/spec['retrieval_selection']).read_text())
        if selection.get('split')!='validation':raise ValueError('Selection is not validation-frozen')
        test_people={r['dataset']+':'+r['speaker_id'] for group in conditions.values() for r in group}
        test_pairs={r.get('paired_id',r['id']) for group in conditions.values() for r in group}
        if test_people&set(selection['people']) or test_pairs&set(selection['query_pairs']):raise ValueError('Validation/test selection leakage')
    return docs,conditions


def summarize(rows):
    grouped=defaultdict(list)
    for r in rows:grouped[r['condition']+':'+r['representation']].append(r)
    output={}
    for key,items in grouped.items():
        entity=[r['entity_exact_top1'] for r in items if r['entity_exact_top1'] is not None]
        output[key]={'n':len(items),'recall5':sum(r['recall5'] for r in items)/len(items),'recall10':sum(r['recall10'] for r in items)/len(items),'entity_exact_top1':sum(entity)/len(entity) if entity else None,'entity_n':len(entity),
                     'scoring_p50_ms':percentile([r['scoring_ms'] for r in items],.5),'scoring_p95_ms':percentile([r['scoring_ms'] for r in items],.95),'audible_first_packet_ms':None}
    return output


def run_grid(spec,output,execute=False,resume=False):
    require_execution(execute);docs,conditions=validate_spec(spec)
    output=Path(output)
    contract={'spec':spec,'documents':docs,'conditions':conditions}
    if output.exists() and any(output.iterdir()):
        if not resume:raise ValueError('Use a new run directory or explicit --resume')
        if json.loads((output/'input_contract.json').read_text())!=contract:raise ValueError('Resume input data/config changed')
        if (output/'metrics.json').exists():return json.loads((output/'metrics.json').read_text())
    output.mkdir(parents=True,exist_ok=True);write_json(output/'run_spec.json',spec);write_json(output/'input_contract.json',contract)
    encoder=make_encoder(spec['encoder']);asr=WhisperASR(**spec.get('asr',{}));matrix,document_ms=document_embeddings(encoder,docs,spec.get('document_chunk_words',96))
    ids=[d['id'] for d in docs];lookup={d['id']:d for d in docs};results=read_rows(output/'per_query.jsonl') if resume and (output/'per_query.jsonl').exists() else [];alpha=spec.get('hybrid_alpha',.5)
    if not 0<=alpha<=1:raise ValueError('Invalid hybrid alpha')
    for condition,examples in conditions.items():
        for e in examples:
            previous=[r for r in results if r['condition']==condition and r['id']==e['id']]
            if len(previous)==3 and {r['representation'] for r in previous}=={'asr','speech','hybrid'}:continue
            results=[r for r in results if not (r['condition']==condition and r['id']==e['id'])]
            # Gold text is passed only to oracle diagnostics, not to actual recognition or audio embedding.
            prediction=asr.transcribe(e['audio_path']);audio,ams=encoder.encode_audio([e['audio_path']]);text,tms=encoder.encode_text([prediction['text']]);oracle,oms=encoder.encode_text([e['reference']])
            aq,tq,oq=normalize(audio)[0],normalize(text)[0],normalize(oracle)[0]
            start=time.perf_counter();a=ranking(matrix@aq,ids);audio_score_ms=(time.perf_counter()-start)*1000
            start=time.perf_counter();t=ranking(matrix@tq,ids);text_score_ms=(time.perf_counter()-start)*1000
            o=ranking(matrix@oq,ids)
            start=time.perf_counter();h=fuse(t,a,alpha);hybrid_score_ms=(time.perf_counter()-start)*1000
            for representation,ranked,oracle_ranked,score_ms in [('asr',t,o,text_score_ms),('speech',a,None,audio_score_ms),('hybrid',h,fuse(o,a,alpha),audio_score_ms+text_score_ms+hybrid_score_ms)]:
                top_entities=lookup[ranked[0]].get('entities',{}) if ranked else {}
                row={'id':e['id'],'paired_id':e.get('paired_id',e['id']),'dataset':e['dataset'],'split':e['split'],'speaker_id':e['speaker_id'],'condition':condition,'channel_provenance':e.get('channel_provenance'),
                     'representation':representation,'encoder_space':encoder.space,'asr_text':prediction['text'],'wer':wer(e['reference'],prediction['text']),
                     'recall5':recall(ranked,e['relevant_ids'],5),'recall10':recall(ranked,e['relevant_ids'],10),'entity_exact_top1':entity_exact(top_entities,e.get('gold_entities')),
                     'ranked_ids':ranked[:10],'error_source':attribute_error(ranked,oracle_ranked,e['relevant_ids']) if oracle_ranked is not None else 'not_applicable_direct_speech',
                     'asr_ms':prediction['asr_ms'],'query_text_encoding_ms':tms,'query_audio_encoding_ms':ams,'oracle_encoding_ms':oms,'scoring_ms':score_ms,'audible_first_packet_ms':None}
                results.append(row)
            write_rows(output/'per_query.jsonl',results)
    report={'completed':True,'evaluation_split':spec.get('evaluation_split','test'),'cells':summarize(results),'document_encoding_ms':document_ms,'document_encoder':encoder.space,'scope':'actual_offline_audio_no_live_latency','latency_note':'component timings shared across paired branches; no end-to-end first-packet estimate','rows':len(results)}
    with (output/'six_cells.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['cell','n','recall5','recall10','entity_exact_top1','entity_n','scoring_p50_ms','scoring_p95_ms','audible_first_packet_ms']);writer.writeheader()
        for key,value in report['cells'].items():writer.writerow({'cell':key,**value})
    write_json(output/'metrics.json',report)
    return report
