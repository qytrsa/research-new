import argparse
import asyncio
import csv
import json
import random
import sys
import time
import urllib.request
from pathlib import Path
from .core import BM25, Document, EntityCorrector, Memory, Pipeline, load_documents
from .evaluation import attribute_error, evaluate_rankings, percentile, read_jsonl


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in rows), encoding='utf-8')


def fetch_doc2dial(args):
    out = Path(args.output)
    raw = out / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    base = 'https://raw.githubusercontent.com/doc2dial/sharedtask-dialdoc2021/master/data/doc2dial/v1.0.1/'
    sources = []
    for filename in ['doc2dial_doc.json', 'doc2dial_dial_validation.json']:
        destination = raw / filename
        if not destination.exists():
            with urllib.request.urlopen(base+filename, timeout=120) as response:
                destination.write_bytes(response.read())
        sources.append({'url': base+filename, 'local': str(destination), 'bytes': destination.stat().st_size})
    docs_raw = json.loads((raw/'doc2dial_doc.json').read_text(encoding='utf-8'))['doc_data']
    dials_raw = json.loads((raw/'doc2dial_dial_validation.json').read_text(encoding='utf-8'))['dial_data']
    docs = []
    for domain, group in sorted(docs_raw.items()):
        for doc_id, doc in sorted(group.items()):
            docs.append({'id': domain+':'+doc_id, 'text': doc['title']+'\n'+doc['doc_text']})
    examples = []
    for domain, group in sorted(dials_raw.items()):
        for doc_id, dialogs in sorted(group.items()):
            for dial in dialogs:
                for i, turn in enumerate(dial['turns'][:-1]):
                    next_turn = dial['turns'][i+1]
                    if turn['role'] != 'user' or next_turn['role'] != 'agent' or not next_turn.get('references'):
                        continue
                    examples.append({'id': dial['dial_id']+':'+str(turn['turn_id']),
                                     'query': turn['utterance'], 'reference': turn['utterance'],
                                     'transcript_source': 'reference_control', 'relevant_ids': [domain+':'+doc_id],
                                     'quality': 'clean_text_control', 'dialogue_id': dial['dial_id'],
                                     'speaker_id': None, 'split': 'validation', 'audio_path': None})
    # Deterministic shuffled subset avoids selecting only the first domain.
    random.Random(args.seed).shuffle(examples)
    if args.limit:
        examples = examples[:args.limit]
    write_jsonl(out/'documents.jsonl', docs)
    write_jsonl(out/'queries.jsonl', examples)
    write_json(out/'provenance.json', {'dataset': 'doc2dial v1.0.1', 'sources': sources,
        'split': 'validation', 'seed': args.seed, 'n_documents': len(docs), 'n_queries': len(examples),
        'evidence_scope': 'public_clean_text_control_not_audio',
        'relevance': 'dialogue associated document; context-free user turn',
        'license_source': 'https://github.com/doc2dial/sharedtask-dialdoc2021'})
    print(json.dumps({'documents': len(docs), 'queries': len(examples), 'output': str(out)}))


def evaluate(args):
    docs, examples = load_documents(args.documents), read_jsonl(args.queries)
    index = BM25(docs) if args.representation != 'speech' else None
    document_ids = {d.id for d in docs}
    for e in examples:
        if not set(e['relevant_ids']) <= document_ids:
            raise ValueError('Relevant document missing from corpus: '+e['id'])
    vectors = None
    if args.representation in {'speech', 'hybrid'}:
        if not args.vectors:
            raise ValueError('Speech/hybrid require actual shared-space vectors; no proxy fallback')
        import numpy as np
        vectors = json.loads(Path(args.vectors).read_text(encoding='utf-8'))
        if vectors.get('query_modality') != 'audio' or not vectors.get('encoder_space'):
            raise ValueError('Require audio query modality and encoder_space provenance')
        matrix = np.asarray([vectors['documents'][d.id] for d in docs], dtype=float)
        if matrix.ndim != 2 or not np.isfinite(matrix).all() or (np.linalg.norm(matrix,axis=1)==0).any():
            raise ValueError('Invalid document vectors')
        matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    ranks, timing, oracles = {}, [], {}
    for e in examples:
        start = time.perf_counter()
        text_scores = []
        if args.representation != 'speech':
            query = e['asr_text'] if 'asr_text' in e else e['query']
            text_scores = index.scores(query)
        scores = text_scores
        if vectors:
            v = np.asarray(vectors['queries'][e['id']], dtype=float)
            if v.ndim != 1 or len(v) != matrix.shape[1] or not np.isfinite(v).all() or np.linalg.norm(v)==0:
                raise ValueError('Invalid query vector')
            acoustic = matrix @ (v / np.linalg.norm(v))
            if args.representation == 'speech':
                scores = acoustic.tolist()
            else:
                # Reciprocal rank fusion; avoids incompatible BM25/cosine scales.
                a = sorted((i for i in range(len(docs)) if text_scores[i] > 0), key=lambda i: (-text_scores[i], docs[i].id))
                b = sorted(range(len(docs)), key=lambda i: (-acoustic[i], docs[i].id))
                ar, br = {x:r for r,x in enumerate(a,1)}, {x:r for r,x in enumerate(b,1)}
                scores = [(args.alpha/(60+ar[i]) if i in ar else 0)+(1-args.alpha)/(60+br[i]) for i in range(len(docs))]
        ordering = sorted(range(len(docs)), key=lambda i: (-scores[i], docs[i].id))
        ranks[e['id']] = [docs[i].id for i in ordering if args.representation == 'speech' or scores[i] > 0][:10]
        timing.append((time.perf_counter()-start)*1000)
        if args.representation == 'asr' and e.get('reference') and e.get('transcript_source') == 'asr':
            oracles[e['id']] = [d.id for d,_ in index.search(e['reference'],10)]
    report = evaluate_rankings(examples, ranks)
    for row, e in zip(report['details'], examples):
        if e['id'] in oracles:
            row['error_source'] = attribute_error(ranks[e['id']],oracles[e['id']],e['relevant_ids'])
    report.update({'representation': args.representation, 'retriever': 'BM25' if not vectors else vectors['encoder_space'],
                   'latency_scope': 'retrieval_only_cpu_including_scores_excluding_model_encoding',
                   'retrieval_p50_ms': percentile(timing,.5), 'retrieval_p95_ms': percentile(timing,.95),
                   'evidence_scope': ('declared_audio_embeddings_only' if args.representation == 'speech' else 'declared_audio_embeddings_plus_supplied_text') if vectors else 'supplied_text_only',
                   'documents': len(docs), 'queries': len(examples),
                   'audible_first_packet_ms': None, 'entity_accuracy': None})
    out = Path(args.output)
    write_json(out/'metrics.json', report)
    write_json(out/'rankings.json', ranks)
    write_jsonl(out/'per_query.jsonl', [{**r,'retrieval_ms':t} for r,t in zip(report['details'],timing)])
    print(json.dumps({k:v for k,v in report.items() if k!='details'},ensure_ascii=False,indent=2))


def demo(args):
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    memory = Memory(out/'memory.sqlite')
    knowledge = [Document('k1','型号 X100 保修期限两年；订单 ORD-100 支持退货。'),
                 Document('k2','型号 Z200 保修期限一年；订单 ORD-200 仅支持换货。')]
    memory.put('participant-001','call-1','订单 ORD-100，型号 X100，客户要求退货。')
    memory.put('participant-002','call-1','订单 ORD-200，型号 Z200，客户要求换货。')
    pipeline = Pipeline(knowledge,memory,corrector=EntityCorrector(['X100','Z200']))
    rows=[]
    for config in ['A0','A1','A2','A3']:
        row=asyncio.run(pipeline.run('上次订单 型号 X1OO 退货','participant-001',config,'X1OO',.4))
        rows.append(row)
    write_json(out/'demo.json', {'evidence_scope':'synthetic_software_smoke_only','runs':rows})
    for row in rows:
        print(row['config'], 'evidence=', row['evidence_ids'], 'python_ms=',round(row['timing']['python_total_ms'],3))


def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('fetch-doc2dial'); f.add_argument('--output',default='data/doc2dial');f.add_argument('--limit',type=int,default=1200);f.add_argument('--seed',type=int,default=42);f.set_defaults(func=fetch_doc2dial)
    e=sub.add_parser('evaluate');e.add_argument('--documents',required=True);e.add_argument('--queries',required=True);e.add_argument('--representation',choices=['asr','speech','hybrid'],default='asr');e.add_argument('--vectors');e.add_argument('--alpha',type=float,default=.5);e.add_argument('--output',required=True);e.set_defaults(func=evaluate)
    d=sub.add_parser('demo');d.add_argument('--output',default='results/smoke');d.set_defaults(func=demo)
    args=p.parse_args()
    if hasattr(args,'alpha') and not 0<=args.alpha<=1:
        p.error('alpha must be in [0,1]')
    args.func(args)


if __name__=='__main__':
    main()
