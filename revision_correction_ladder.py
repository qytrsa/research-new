# -*- coding: utf-8 -*-
"""Transcript-correction ladder：三档 query 的 p00 臂下游得分对比。

三档（固定 neutral 无 speaker 条件，p00 臂，唯一差异是 query 文本）：
  - gold reference query：publisher question_text（人工转写，WER 0%），privileged
  - raw ASR query：neutral['query']（Whisper 转写，WER 6.65%），operational
  - prompt-corrected query：correction_text(original)，WER 9.58-9.82%，operational

回应中心主张"评测协议对 query 转写质量/修正方式敏感"：若 gold > raw > corrected
（answerable token-F1 单调随 WER 反向），则给一个真实、可辩护的正结果——常见的
prompt correction 不仅抬高 WER，还压低下游参考得分。

最小侵入：prepare 只生成 gold-query p00 臂（raw / corrected 两档复用已冻结的
predictions），generate 复用 FastReader(XGrammar batch8)，端点复用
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

ARMS = ('p00',)


def prepare_vox(base_config, destination, models):
    config = load(base_config)
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New preparation directory required')
    root = Path(config['results_root'])
    frontend = FrozenFrontend(root / 'frontend_cache', frontend_identity(config))
    cases = sorted((c for c in selected_cases(config) if c['dataset'] == 'voxmem'),
                   key=lambda c: c['id'])
    if len(cases) != 379:
        raise ValueError('Complete original frozen379 required')

    budgets = [TokenBudget(m['model_path']) for m in models]
    backend = CommonBudget(budgets)
    outputs = []
    labels = []
    for i, c in enumerate(cases):
        view = visible(c)
        neutral = render_frontend(view, frontend, .65, speakers=False)
        if neutral['frontend_errors']:
            raise ValueError('Original acquisitions must be available, no silent case omission')
        query = c['gold']['reference_query']
        if not query or not query.strip():
            raise ValueError('Gold reference query absent')

        n = neutral['documents']
        stamp = neutral['query_timestamp']
        k = config['retrieval_k']

        nr = [d['id'] for d in choose(n, query, 'bm25', k)]
        outputs.append(input_row(c['id'], 'voxmem', 'p00', n, nr, query, stamp, None,
                                 backend, config['max_input_tokens']))

        gold = c['gold']
        labels.append({'id': c['id'], 'item_id': c['id'], 'dataset': 'voxmem',
                       'group_id': c['group_id'], 'reference': gold['answers'][0],
                       'answers': gold['answers'],
                       'expected_abstention': gold['expected_abstention'],
                       'evidence_ids': gold['evidence_ids'],
                       'evidence_type': gold['evidence_type'],
                       'answer_type': gold['answer_type'],
                       'answer_normalization': gold['answer_normalization'],
                       'memory_operation': gold['memory_operation'],
                       'label_origin': 'publisher_annotations'})
        if (i + 1) % 50 == 0:
            print(json.dumps({'CPU_prepared_gold_query': i + 1}), flush=True)

    if len(outputs) != 379:
        raise ValueError('Wrong expected gold-query arm population')
    for r in outputs:
        for b in budgets:
            if b.input_tokens(r['messages']) > config['max_input_tokens']:
                raise ValueError('Common content overflows a reader')

    dest.mkdir(parents=True)
    write_rows(dest / 'inputs.jsonl', outputs)
    write_rows(dest / 'labels.jsonl', labels)
    contract = {
        'version': 'revision_correction_ladder_v1',
        'cases': 379, 'answerable': 321, 'refusal': 58,
        'arms': list(ARMS),
        'inputs': len(outputs), 'models': models, 'base_config': config,
        'common_actual_content_for_readers': True,
        'gold_reference_query': True,
        'query_source': 'gold.reference_query (publisher question_text, human transcript, WER 0%)',
        'input_signature': signature(outputs), 'label_signature': signature(labels),
        'case_ids': [c['id'] for c in cases],
        'answerable_ids': [c['id'] for c in cases if not c['gold']['expected_abstention']],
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
    if {(r['dataset'], r['arm']) for r in inputs} != {('voxmem', 'p00')}:
        raise ValueError('Unexpected gold-query arm population')
    if len(inputs) != 379 or len({r['id'] for r in inputs}) != 379:
        raise ValueError('Input population mismatch')
    if set(labels) != {r['id'] for r in inputs} or len(labels) != 379:
        raise ValueError('Label population mismatch')

    model = next(m for m in config['models'] if m['key'] == model_key)
    dest.mkdir(parents=True)
    save(dest / 'contract.json', {'config': config, 'prepared_contract': contract,
                                  'model': model, 'actual_run': True,
                                  'execution_profile': 'native_xgrammar_batch8_v1',
                                  'inference_adapter': None, 'arms': list(ARMS)})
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
                    row = {'id': r['id'], 'dataset': r['dataset'], 'arm': r['arm'],
                           'mode': mode, 'model': model_key, 'raw': text,
                           'parsed': parse_response(text),
                           'selected_ids': r['selected_ids'], 'batch_size': len(batch),
                           'origin': 'actual_run',
                           'execution_profile': 'native_xgrammar_batch8_v1'}
                    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
                    counts[mode] += 1
    if set(counts) != {'free', 'json'} or any(n != len(inputs) for n in counts.values()):
        raise RuntimeError('Incomplete planned population')
    save(dest / 'complete.json', {'actual_run': True, 'counts': dict(counts),
                                  'expected_per_mode': len(inputs), 'arms': list(ARMS),
                                  'execution_profile': 'native_xgrammar_batch8_v1'})
    return load(dest / 'complete.json')


def _cell_means(preds_file, labels, model_key):
    """返回 {metric: {mode: {stratum: {qid: score}}}} 的 p00 token-f1/reference-em。"""
    preds = [r for r in rows(Path(preds_file))
             if r.get('arm') == 'p00' and r.get('model') == model_key]
    if len({p['id'] for p in preds}) != 379:
        raise ValueError('Incomplete p00 prediction population in ' + str(preds_file))
    m = defaultdict(lambda: defaultdict(dict))
    for p in preds:
        if p['id'] not in labels:
            raise ValueError('Unknown prediction id')
        score = endpoints(p['raw'], labels[p['id']], 'voxmem')
        stratum = 'refusal' if labels[p['id']]['expected_abstention'] else 'answerable'
        for metric in ['token_f1_proxy', 'reference_em']:
            m[metric][(p['mode'], stratum)][p['id']] = score[metric]
    return m


def _delta(first, second, labels):
    """按 group 聚合的 paired delta + bootstrap（对齐 revision_raw_asr._delta）。"""
    by_group = defaultdict(list)
    for qid in first:
        if qid not in second:
            raise ValueError('Unmatched population')
        by_group[labels[qid]['group_id']].append(second[qid] - first[qid])
    means = [sum(v) / len(v) for v in by_group.values()]
    return {'mean': sum(means) / len(means), 'bootstrap_95': bootstrap(means),
            'n': len(first), 'groups': len(means)}


def analyze(prepared, generated, raw_asr, corrected, destination):
    """三档 query 的 p00 token-F1 levels + pairwise delta（gold/raw/corrected）。"""
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New analysis destination required')
    labels = {r['id']: r for r in rows(Path(prepared) / 'labels.jsonl')}
    model_key = 'strong'

    gold = _cell_means(generated, labels, model_key)
    raw = _cell_means(raw_asr, labels, model_key)
    corr = _cell_means(corrected, labels, model_key)

    levels = []
    deltas = []
    for metric in ['token_f1_proxy', 'reference_em']:
        for mode in ['free', 'json']:
            for stratum in ['answerable', 'refusal']:
                key = (mode, stratum)
                g, r, c = gold[metric][key], raw[metric][key], corr[metric][key]
                if not (g and r and c):
                    continue
                if set(g) != set(r) or set(g) != set(c):
                    raise ValueError('Mismatched ladder population')
                levels.append({'metric': metric, 'mode': mode, 'stratum': stratum,
                               'n': len(g),
                               'gold_mean': sum(g.values()) / len(g),
                               'raw_mean': sum(r.values()) / len(r),
                               'corrected_mean': sum(c.values()) / len(c)})
                for first_name, first, second_name, second in [
                        ('corrected', c, 'gold', g),
                        ('raw', r, 'gold', g),
                        ('corrected', c, 'raw', r)]:
                    deltas.append({'metric': metric, 'mode': mode, 'stratum': stratum,
                                   'first': first_name, 'second': second_name,
                                   'delta': _delta(first, second, labels)})

    dest.mkdir(parents=True)
    report = {'complete': True, 'metric_primary': 'token_f1_proxy',
              'arms': list(ARMS), 'model': model_key,
              'query_tiers': {'gold': 'publisher question_text (WER 0%)',
                              'raw': 'Whisper ASR (WER 6.65%)',
                              'corrected': 'prompt-corrected (WER 9.58-9.82%)'},
              'levels': levels, 'pairwise_deltas': deltas,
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

    gen = sub.add_parser('generate')
    gen.add_argument('--config', type=Path, required=True)
    gen.add_argument('--prepared', type=Path, required=True)
    gen.add_argument('--destination', type=Path, required=True)
    gen.add_argument('--model', required=True, choices=['small', 'strong'])
    gen.add_argument('--policy', default='.aris/resource_policy.json')

    ana = sub.add_parser('analyze')
    ana.add_argument('--prepared', type=Path, required=True)
    ana.add_argument('--generated', type=Path, required=True)
    ana.add_argument('--raw-asr', type=Path, required=True)
    ana.add_argument('--corrected', type=Path, required=True)
    ana.add_argument('--destination', type=Path, required=True)

    a = p.parse_args()
    if a.command == 'prepare':
        result = prepare_vox(a.base_config, a.destination, load(a.model_spec)['models'])
    elif a.command == 'generate':
        result = generate(a.config, a.prepared, a.destination, a.model, a.policy)
    else:
        result = analyze(a.prepared, a.generated, a.raw_asr, a.corrected, a.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
