# -*- coding: utf-8 -*-
"""raw-ASR query arm：用 Whisper 原始 ASR query（未经 prompt correction）重跑 4 臂。

回应审稿人 2.4：所有 VoxMem arm 都用 prompt-corrected query（WER 9.82% > copy-ASR 6.65%），
"speaker factor 无效"的结论 conditional on 已知劣化的 query。本实验改用 raw ASR query
（render_frontend 返回的 query 字段 = Whisper 转写）重跑 p00/p10/p01/p11，对比 raw-ASR
下的 p11-p00 与 prompt-corrected 下的 p11-p00。若 raw-ASR 下结论仍无效/弱，则结论不再
conditional on degraded query。

最小侵入：只生成 4 臂 inputs.jsonl（query 换成 raw ASR，其余文档/呈现/检索管道与主
campaign 完全一致）；生成复用 FastReader(XGrammar batch8)；端点复用
revision_analysis.endpoints。
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .io_utils import load, save, rows, write_rows
from .public_data import visible, signature
from .public_collection import choose
from .public_ablation import FrozenFrontend, TokenBudget
from .public_audio import render_frontend
from .public_jobs import frontend_identity, selected_cases
from .revision_prepare import CommonBudget, input_row
from .revision_analysis import endpoints, bootstrap

ARMS = ('p00', 'p10', 'p01', 'p11')


def prepare_vox(base_config, destination, models, frozen_vox=None):
    config = load(base_config)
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

    frozen_p00 = None
    if frozen_vox is not None:
        frozen_vox = Path(frozen_vox)
        frozen_p00 = {r['id']: r for r in rows(frozen_vox / 'inputs.jsonl')
                      if r['arm'] == 'p00'}
        if len(frozen_p00) != 379:
            raise ValueError('Frozen p00 inputs population mismatch')

    budgets = [TokenBudget(m['model_path']) for m in models]
    backend = CommonBudget(budgets)
    outputs = []
    labels = []
    changed_retrieval = 0
    for i, c in enumerate(cases):
        view = visible(c)
        neutral = render_frontend(view, frontend, .65, speakers=False)
        tagged = render_frontend(view, frontend, .65, speakers=True)
        if neutral['frontend_errors'] or tagged['frontend_errors']:
            raise ValueError('Original acquisitions must be available, no silent case omission')
        query = neutral['query']
        if not query or not query.strip():
            raise ValueError('Raw ASR query absent')

        n = neutral['documents']
        s = tagged['documents']
        sp = tagged['query_speaker']
        stamp = neutral['query_timestamp']
        k = config['retrieval_k']

        nr = [d['id'] for d in choose(n, query, 'bm25', k)]
        sr = [d['id'] for d in choose(s, query, 'speaker_bm25', k, sp, config['speaker_boost'])]

        if frozen_p00 is not None:
            # raw-ASR 与 prompt-corrected 的 p00 检索差异（预期非零，仅记录不改行为）
            if nr != frozen_p00[c['id']]['ranked_ids']:
                changed_retrieval += 1

        for arm, docs, ids, q in [('p00', n, nr, None), ('p10', n, sr, None),
                                  ('p01', s, nr, sp), ('p11', s, sr, sp)]:
            outputs.append(input_row(c['id'], 'voxmem', arm, docs, ids, query, stamp, q,
                                     backend, config['max_input_tokens']))

        gold = c['gold']
        labels.append({'id': c['id'], 'item_id': c['id'], 'dataset': 'voxmem', 'group_id': c['group_id'],
                       'reference': gold['answers'][0], 'answers': gold['answers'],
                       'expected_abstention': gold['expected_abstention'],
                       'evidence_ids': gold['evidence_ids'], 'evidence_type': gold['evidence_type'],
                       'answer_type': gold['answer_type'], 'answer_normalization': gold['answer_normalization'],
                       'memory_operation': gold['memory_operation'], 'label_origin': 'publisher_annotations'})
        if (i + 1) % 50 == 0:
            print(json.dumps({'CPU_prepared_raw_asr': i + 1}), flush=True)

    if len(outputs) != 379 * 4:
        raise ValueError('Wrong expected raw-ASR arm population')
    for r in outputs:
        for b in budgets:
            if b.input_tokens(r['messages']) > config['max_input_tokens']:
                raise ValueError('Common content overflows a reader')

    dest.mkdir(parents=True)
    write_rows(dest / 'inputs.jsonl', outputs)
    write_rows(dest / 'labels.jsonl', labels)
    contract = {
        'version': 'revision_raw_asr_v1',
        'cases': 379, 'answerable': 321, 'refusal': 58,
        'arms': list(ARMS),
        'inputs': len(outputs), 'models': models, 'base_config': config,
        'common_actual_content_for_readers': True,
        'raw_asr_query': True,
        'query_source': 'render_frontend neutral.query (Whisper raw ASR, no prompt correction)',
        'p00_retrieval_changed_vs_prompt_corrected': changed_retrieval,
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
    if {(r['dataset'], r['arm']) for r in inputs} != {('voxmem', a) for a in ARMS}:
        raise ValueError('Unexpected raw-ASR arm population')
    if len(inputs) != 379 * 4 or len({r['id'] for r in inputs}) != 379:
        raise ValueError('Input population mismatch')
    if set(labels) != {r['id'] for r in inputs} or len(labels) != 379:
        raise ValueError('Label population mismatch')

    model = next(m for m in config['models'] if m['key'] == model_key)
    dest.mkdir(parents=True)
    save(dest / 'contract.json', {'config': config, 'prepared_contract': contract, 'model': model,
                                  'actual_run': True, 'execution_profile': 'native_xgrammar_batch8_v1',
                                  'inference_adapter': None, 'raw_asr_arms': list(ARMS)})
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
                                  'expected_per_mode': len(inputs), 'arms': list(ARMS),
                                  'execution_profile': 'native_xgrammar_batch8_v1'})
    return load(dest / 'complete.json')


def _delta(first, second, labels):
    by_group = defaultdict(list)
    for qid in first:
        if qid not in second:
            raise ValueError('Unmatched population')
        by_group[labels[qid]['group_id']].append(second[qid] - first[qid])
    means = [sum(v) / len(v) for v in by_group.values()]
    return {'mean': sum(means) / len(means), 'bootstrap_95': bootstrap(means),
            'n': len(first), 'groups': len(means)}


def analyze(prepared, generated, frozen, destination):
    """报告 raw-ASR（generated）与 prompt-corrected（frozen）的 4 臂 levels 与 p11-p00 对比。"""
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New analysis destination required')
    labels = {r['id']: r for r in rows(Path(prepared) / 'labels.jsonl')}
    raw_rows = list(rows(Path(generated)))
    frozen_rows = [r for r in rows(Path(frozen)) if r['arm'] in ARMS]

    def load_metrics(preds):
        m = defaultdict(dict)
        for p in preds:
            if p['id'] not in labels:
                raise ValueError('Unknown prediction id')
            score = endpoints(p['raw'], labels[p['id']], 'voxmem')
            for metric in ['token_f1_proxy', 'reference_em']:
                m[(metric, p['arm'], p['model'], p['mode'])][p['id']] = score[metric]
        return m

    raw_m = load_metrics(raw_rows)
    frozen_m = load_metrics(frozen_rows)

    levels = []
    deltas = []
    models = sorted({p['model'] for p in raw_rows})
    for model in models:
        for mode in ['free', 'json']:
            for metric in ['token_f1_proxy', 'reference_em']:
                for stratum in ['answerable', 'refusal']:
                    def cell(m, arm):
                        return {qid: v for qid, v in m[(metric, arm, model, mode)].items()
                                if ('refusal' if labels[qid]['expected_abstention'] else 'answerable') == stratum}

                    if any(not cell(raw_m, a) or not cell(frozen_m, a) for a in ARMS):
                        continue
                    if any(set(cell(raw_m, a)) != set(cell(raw_m, 'p00')) for a in ARMS):
                        raise ValueError('Mismatched raw-ASR population')

                    raw_means = {arm: sum(cell(raw_m, arm).values()) / len(cell(raw_m, arm))
                                 for arm in ARMS}
                    raw_delta = _delta(cell(raw_m, 'p00'), cell(raw_m, 'p11'), labels)
                    frozen_delta = _delta(cell(frozen_m, 'p00'), cell(frozen_m, 'p11'), labels)
                    levels.append({'query': 'raw_asr', 'model': model, 'mode': mode, 'metric': metric,
                                   'stratum': stratum, 'n': len(cell(raw_m, 'p00')),
                                   **{('mean_' + arm): v for arm, v in raw_means.items()}})
                    deltas.append({'model': model, 'mode': mode, 'metric': metric, 'stratum': stratum,
                                   'raw_asr_p11_minus_p00': raw_delta,
                                   'prompt_corrected_p11_minus_p00': frozen_delta})

    dest.mkdir(parents=True)
    report = {'complete': True, 'metric_primary': 'token_f1_proxy',
              'arms': list(ARMS), 'raw_asr_query': True,
              'levels': levels, 'p11_minus_p00': deltas,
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
    prep.add_argument('--frozen-vox', type=Path, default=None)

    gen = sub.add_parser('generate')
    gen.add_argument('--config', type=Path, required=True)
    gen.add_argument('--prepared', type=Path, required=True)
    gen.add_argument('--destination', type=Path, required=True)
    gen.add_argument('--model', required=True, choices=['small', 'strong'])
    gen.add_argument('--policy', default='.aris/resource_policy.json')

    ana = sub.add_parser('analyze')
    ana.add_argument('--prepared', type=Path, required=True)
    ana.add_argument('--generated', type=Path, required=True)
    ana.add_argument('--frozen', type=Path, required=True)
    ana.add_argument('--destination', type=Path, required=True)

    a = p.parse_args()
    if a.command == 'prepare':
        result = prepare_vox(a.base_config, a.destination, load(a.model_spec)['models'], a.frozen_vox)
    elif a.command == 'generate':
        result = generate(a.config, a.prepared, a.destination, a.model, a.policy)
    else:
        result = analyze(a.prepared, a.generated, a.frozen, a.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
