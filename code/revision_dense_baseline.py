"""实验2b（审稿硬伤 #3）：现代 dense retriever 基线（p00_dense）。

新臂 p00_dense：中性呈现 + bge-base-en-v1.5 稠密 top-5，其余（pack/reader_messages/投喂）与
p00（BM25）完全一致。与冻结 p00 对比 QA 端点（token_f1_proxy / reference_em）。

最小跑法：1 臂 × 379 × 2 模式 × 1 模型（strong）= 758 行。检索 embedding 在 CPU 上做（bge CLS
池化 + L2 归一化，与 sentence-transformers 对 bge-base-en-v1.5 的默认一致，短 query 无指令前缀）。

最小侵入：不改 public_collection.choose（脚本内自实现 dense 排名），绕开 revision_reader 的
validate_inputs（臂名白名单），复用 FastReader + revision_analysis.endpoints。
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .io_utils import load, save, rows, write_rows
from .public_data import visible, signature
from .public_collection import choose
from .public_ablation import FrozenFrontend, TokenBudget, correction_text
from .public_audio import render_frontend
from .public_jobs import frontend_identity, selected_cases
from .revision_prepare import CommonBudget, input_row
from .revision_analysis import endpoints, bootstrap

DENSE_ARM = 'p00_dense'
BM25_ARM = 'p00'


class DenseEncoder:
    """bge-base-en-v1.5：CLS token 池化 + L2 归一化（短 query 无指令前缀）。"""

    def __init__(self, model_path):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_path), local_files_only=True)
        self.model = AutoModel.from_pretrained(str(model_path), local_files_only=True)
        self.model.eval()

    def encode(self, texts):
        torch = self.torch
        enc = self.tokenizer(list(texts), padding=True, truncation=True, max_length=512, return_tensors='pt')
        with torch.no_grad():
            out = self.model(**enc)
        cls = out.last_hidden_state[:, 0, :]
        return torch.nn.functional.normalize(cls, p=2, dim=1)


def dense_rank(query, documents, k, encoder):
    """用 query↔doc 的余弦相似度（归一化后即点积）替换 BM25 词法分，返回 top-k 文档 id。"""
    ids = [d['id'] for d in documents]
    texts = [d['text'] for d in documents]
    q = encoder.encode([query])
    d = encoder.encode(texts)
    sim = (q @ d.T)[0]
    order = sorted(range(len(documents)), key=lambda i: -sim[i].item())
    return [ids[i] for i in order[:k]]


def prepare_vox(base_config, model_spec, destination, dense_model, frozen_vox=None):
    config = load(base_config)
    models = load(model_spec)['models']
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New preparation directory required')
    root = Path(config['results_root'])
    frontend = FrozenFrontend(root / 'frontend_cache', frontend_identity(config))
    original = {r['id']: r for r in rows(root / 'public_main/predictions.jsonl')
                if r['dataset'] == 'voxmem' and r['method'] == 'prompt_bm25'}
    cases = sorted((c for c in selected_cases(config) if c['dataset'] == 'voxmem'),
                   key=lambda c: c['id'])
    if len(cases) != 379 or set(original) != {c['id'] for c in cases}:
        raise ValueError('Complete original frozen379 required')

    frozen_inputs = None
    if frozen_vox is not None:
        frozen_vox = Path(frozen_vox)
        frozen_inputs = {(r['id'], r['arm']): r for r in rows(frozen_vox / 'inputs.jsonl')
                         if r['arm'] == BM25_ARM}
        if len(frozen_inputs) != 379:
            raise ValueError('Frozen p00 inputs population mismatch')

    budgets = [TokenBudget(m['model_path']) for m in models]
    backend = CommonBudget(budgets)
    encoder = DenseEncoder(dense_model)
    outputs = []
    labels = []
    for i, c in enumerate(cases):
        view = visible(c)
        neutral = render_frontend(view, frontend, .65, speakers=False)
        if neutral['frontend_errors']:
            raise ValueError('Original acquisitions must be available, no silent case omission')
        query = correction_text(original[c['id']])
        if not query:
            raise ValueError('Original shared question rewrite absent')

        n = neutral['documents']
        stamp = neutral['query_timestamp']
        k = config['retrieval_k']

        bm25_ids = [d['id'] for d in choose(n, query, 'bm25', k)]
        dense_ids = dense_rank(query, n, k, encoder)

        if frozen_inputs is not None:
            recon = input_row(c['id'], 'voxmem', BM25_ARM, n, bm25_ids, query, stamp, None,
                              backend, config['max_input_tokens'])
            f = frozen_inputs[(c['id'], BM25_ARM)]
            if recon['messages'] != f['messages'] or recon['ranked_ids'] != f['ranked_ids']:
                raise ValueError('p00 reconstruction differs from frozen campaign')

        outputs.append(input_row(c['id'], 'voxmem', DENSE_ARM, n, dense_ids, query, stamp, None,
                                 backend, config['max_input_tokens']))

        gold = c['gold']
        labels.append({'id': c['id'], 'item_id': c['id'], 'dataset': 'voxmem', 'group_id': c['group_id'],
                       'reference': gold['answers'][0], 'answers': gold['answers'],
                       'expected_abstention': gold['expected_abstention'],
                       'evidence_ids': gold['evidence_ids'], 'evidence_type': gold['evidence_type'],
                       'answer_type': gold['answer_type'], 'answer_normalization': gold['answer_normalization'],
                       'memory_operation': gold['memory_operation'], 'label_origin': 'publisher_annotations'})
        if (i + 1) % 50 == 0:
            print(json.dumps({'CPU_prepared_dense_baseline': i + 1}), flush=True)

    if len(outputs) != 379:
        raise ValueError('Wrong expected dense arm population')
    for r in outputs:
        for b in budgets:
            if b.input_tokens(r['messages']) > config['max_input_tokens']:
                raise ValueError('Common content overflows a reader')

    dest.mkdir(parents=True)
    write_rows(dest / 'inputs.jsonl', outputs)
    write_rows(dest / 'labels.jsonl', labels)
    contract = {
        'version': 'revision_dense_baseline_v1',
        'cases': 379, 'answerable': 321, 'refusal': 58,
        'arms': [DENSE_ARM], 'bm25_arm': BM25_ARM,
        'inputs': len(outputs), 'models': models, 'base_config': config,
        'dense_model': str(dense_model), 'dense_pooling': 'bge_cls_l2',
        'common_actual_content_for_readers': True, 'neutral_presentation': True,
        'frozen_replay_verified': frozen_inputs is not None,
        'input_signature': signature(outputs), 'label_signature': signature(labels),
        'case_ids': [c['id'] for c in cases],
        'answerable_ids': [c['id'] for c in cases if not c['gold']['expected_abstention']],
        'probe_ids': [c['id'] for c in cases[::47]][:8],
        'modes': ['free', 'json'],
        'expected_generations_per_model': len(outputs) * 2,
        'status': 'CPU_prepared_not_model_generated',
    }
    save(dest / 'contract.json', contract)
    return contract


def generate(config_path, prepared, destination, model_key, policy):
    from .revision_reader_fast import FastReader
    from .revision_reader import batches
    from .public_metrics import parse_response
    config = load(config_path)
    prepared = Path(prepared)
    dest = Path(destination)
    if dest.exists():
        raise ValueError('Fresh output required')
    inputs = rows(prepared / 'inputs.jsonl')
    contract = load(prepared / 'contract.json')
    labels = {r['id']: r for r in rows(prepared / 'labels.jsonl')}
    if {(r['dataset'], r['arm']) for r in inputs} != {('voxmem', DENSE_ARM)}:
        raise ValueError('Unexpected dense arm population')
    if len(inputs) != 379 or len({r['id'] for r in inputs}) != 379:
        raise ValueError('Input population mismatch')
    if set(labels) != {r['id'] for r in inputs} or len(labels) != 379:
        raise ValueError('Label population mismatch')

    model = next(m for m in config['models'] if m['key'] == model_key)
    dest.mkdir(parents=True)
    save(dest / 'contract.json', {'config': config, 'prepared_contract': contract, 'model': model,
                                  'actual_run': True, 'execution_profile': 'native_xgrammar_batch8_v1',
                                  'inference_adapter': None, 'dense_arm': DENSE_ARM})
    reader = FastReader({**model, 'use_kv_cache': True, 'inference_batch_size': 8}, policy)
    save(dest / 'backend.json', reader.metadata)

    cohorts = list(batches(inputs, 8))
    counts = defaultdict(int)
    with (dest / 'predictions.jsonl').open('x', encoding='utf-8', buffering=1) as stream:
        for mode in ['free', 'json']:
            for batch in cohorts:
                reader.sync()
                raw = reader.respond([r['messages'] for r in batch], mode)
                reader.sync()
                if len(raw) != len(batch):
                    raise RuntimeError('Incomplete generation batch')
                for r, text in zip(batch, raw):
                    row = {'id': r['id'], 'dataset': r['dataset'], 'arm': r['arm'], 'mode': mode,
                           'model': model_key, 'raw': text, 'parsed': parse_response(text),
                           'selected_ids': r['selected_ids'], 'batch_size': len(batch),
                           'origin': 'actual_run', 'execution_profile': 'native_xgrammar_batch8_v1'}
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    counts[mode] += 1
    if set(counts) != {'free', 'json'} or any(n != len(inputs) for n in counts.values()):
        raise RuntimeError('Incomplete planned population')
    save(dest / 'complete.json', {'actual_run': True, 'counts': dict(counts),
                                  'expected_per_mode': len(inputs), 'arms': [DENSE_ARM],
                                  'execution_profile': 'native_xgrammar_batch8_v1'})
    return load(dest / 'complete.json')


def _delta(first, second, labels):
    by_group = defaultdict(list)
    for qid in first:
        if qid not in second:
            raise ValueError('Unmatched dense population')
        by_group[labels[qid]['group_id']].append(second[qid] - first[qid])
    means = [sum(v) / len(v) for v in by_group.values()]
    return {'mean': sum(means) / len(means), 'bootstrap_95': bootstrap(means),
            'n': len(first), 'groups': len(means)}


def analyze(prepared, generated_strong, frozen_strong, destination):
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New analysis destination required')
    labels = {r['id']: r for r in rows(Path(prepared) / 'labels.jsonl')}
    dense = [r for r in rows(generated_strong) if r['arm'] == DENSE_ARM]
    bm25 = [r for r in rows(frozen_strong) if r['arm'] == BM25_ARM]
    if len(dense) != 379 * 2 or len(bm25) != 379 * 2:
        raise ValueError('Unexpected dense/bm25 prediction population')

    metrics = defaultdict(dict)
    per_item = []
    for p in dense + bm25:
        if p['id'] not in labels:
            raise ValueError('Unknown prediction id')
        label = labels[p['id']]
        score = endpoints(p['raw'], label, 'voxmem')
        for metric in ['token_f1_proxy', 'reference_em']:
            metrics[(metric, p['arm'], p['model'], p['mode'])][p['id']] = score[metric]
        per_item.append({'id': p['id'], 'arm': p['arm'], 'mode': p['mode'], 'model': p['model'],
                         'stratum': 'refusal' if label['expected_abstention'] else 'answerable',
                         'evidence_type': label.get('evidence_type'),
                         'token_f1_proxy': score['token_f1_proxy'], 'reference_em': score['reference_em']})

    levels = []
    deltas = []
    for model in sorted({p['model'] for p in dense}):
        for mode in ['free', 'json']:
            for metric in ['token_f1_proxy', 'reference_em']:
                for stratum in ['answerable', 'refusal']:
                    b = {qid: v for qid, v in metrics[(metric, BM25_ARM, model, mode)].items()
                         if ('refusal' if labels[qid]['expected_abstention'] else 'answerable') == stratum}
                    d = {qid: v for qid, v in metrics[(metric, DENSE_ARM, model, mode)].items()
                         if ('refusal' if labels[qid]['expected_abstention'] else 'answerable') == stratum}
                    if not b or not d:
                        continue
                    if set(b) != set(d):
                        raise ValueError('Mismatched dense/bm25 population')
                    delta = _delta(b, d, labels)
                    levels.append({'model': model, 'mode': mode, 'metric': metric, 'stratum': stratum,
                                   'n': len(b), 'mean_bm25': sum(b.values()) / len(b),
                                   'mean_dense': sum(d.values()) / len(d)})
                    deltas.append({'model': model, 'mode': mode, 'metric': metric, 'stratum': stratum,
                                   'delta_dense_minus_bm25': delta})

    dest.mkdir(parents=True)
    write_rows(dest / 'per_item.jsonl', per_item)
    report = {'complete': True, 'metric_primary': 'token_f1_proxy',
              'dense_arm': DENSE_ARM, 'bm25_arm': BM25_ARM,
              'levels': levels, 'deltas': deltas,
              'not_official_semantic_judge': True,
              'bootstrap': {'samples': 2000, 'seed': 42, 'indices': [49, 1949]}}
    save(dest / 'summary.json', report)
    return report


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)

    prep = sub.add_parser('prepare')
    prep.add_argument('--base-config', type=Path, required=True)
    prep.add_argument('--model-spec', type=Path, required=True)
    prep.add_argument('--destination', type=Path, required=True)
    prep.add_argument('--dense-model', type=Path, required=True)
    prep.add_argument('--frozen-vox', type=Path, default=None)

    gen = sub.add_parser('generate')
    gen.add_argument('--config', type=Path, required=True)
    gen.add_argument('--prepared', type=Path, required=True)
    gen.add_argument('--destination', type=Path, required=True)
    gen.add_argument('--model', required=True, choices=['small', 'strong'])
    gen.add_argument('--policy', default='.aris/resource_policy.json')

    ana = sub.add_parser('analyze')
    ana.add_argument('--prepared', type=Path, required=True)
    ana.add_argument('--generated-strong', type=Path, required=True)
    ana.add_argument('--frozen-strong', type=Path, required=True)
    ana.add_argument('--destination', type=Path, required=True)

    a = p.parse_args()
    if a.command == 'prepare':
        result = prepare_vox(a.base_config, a.model_spec, a.destination, a.dense_model, a.frozen_vox)
    elif a.command == 'generate':
        result = generate(a.config, a.prepared, a.destination, a.model, a.policy)
    else:
        result = analyze(a.prepared, a.generated_strong, a.frozen_strong, a.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
