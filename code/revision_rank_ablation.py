"""实验1（审稿硬伤 #1，最重）：speaker-conditioned ranking 的 2×2 混淆因子消融。

把现有捆绑的 ranking 干预（p10 vs p00）拆成两个正交因子：
  tag_only   : 注入的 SPEAKER_N: 前缀的词法内容只进入 BM25 打分，不加 2.0 加分。
  bonus_only : 固定的 +2.0 query-tag 匹配加分（由隐藏 speaker_tags 驱动），
               文本仍是中性、reader 不可见标签。
两个新臂都向 reader 投喂「中性」文档（无 SPEAKER_N 文本、无 query_speaker），
与现有 p00/p10 的呈现层对齐。none(=p00) 与 both(=p10) 两个角落直接读取冻结主 campaign。

归因（2×2 全因子）：
  标签效应 = tag_only − none
  加分效应 = bonus_only − none
  总效应   = both − none
  交互项   = 总效应 − 标签效应 − 加分效应  (= both − tag_only − bonus_only + none)

最小侵入：只生成 2 个新臂（tag_only/bonus_only）的 inputs.jsonl；生成复用 FastReader
(XGrammar batch8)，端点复用 revision_analysis.endpoints（token_f1_proxy）；绕开
revision_reader.validate_inputs 里硬编码的臂名白名单。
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

ARMS = ('tag_only', 'bonus_only')
NONE_ARM = 'p00'
BOTH_ARM = 'p10'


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

    # 冻结 p00/p10 inputs，用于逐字节一致性校验（确认新臂与主 campaign 走同一管道）。
    frozen_inputs = None
    if frozen_vox is not None:
        frozen_vox = Path(frozen_vox)
        frozen_inputs = {(r['id'], r['arm']): r for r in rows(frozen_vox / 'inputs.jsonl')
                         if r['arm'] in {NONE_ARM, BOTH_ARM}}
        if len(frozen_inputs) != 379 * 2:
            raise ValueError('Frozen p00/p10 inputs population mismatch')

    budgets = [TokenBudget(m['model_path']) for m in models]
    backend = CommonBudget(budgets)
    outputs = []
    labels = []
    for i, c in enumerate(cases):
        view = visible(c)
        neutral = render_frontend(view, frontend, .65, speakers=False)
        tagged = render_frontend(view, frontend, .65, speakers=True)
        if neutral['frontend_errors'] or tagged['frontend_errors']:
            raise ValueError('Original acquisitions must be available, no silent case omission')
        query = correction_text(original[c['id']])
        if not query:
            raise ValueError('Original shared question rewrite absent')

        n = neutral['documents']
        s = tagged['documents']
        sp = tagged['query_speaker']
        stamp = neutral['query_timestamp']
        k = config['retrieval_k']
        boost = config['speaker_boost']

        nr = [d['id'] for d in choose(n, query, 'bm25', k)]
        sr = [d['id'] for d in choose(s, query, 'speaker_bm25', k, sp, boost)]
        tag_ids = [d['id'] for d in choose(s, query, 'bm25', k)]
        s_by = {d['id']: d for d in s}
        bonus_docs = [{**d, 'speaker_tags': s_by[d['id']]['speaker_tags']} for d in n]
        bonus_ids = [d['id'] for d in choose(bonus_docs, query, 'speaker_bm25', k, sp, boost)]

        if frozen_inputs is not None:
            recon_none = input_row(c['id'], 'voxmem', NONE_ARM, n, nr, query, stamp, None,
                                   backend, config['max_input_tokens'])
            recon_both = input_row(c['id'], 'voxmem', BOTH_ARM, n, sr, query, stamp, None,
                                   backend, config['max_input_tokens'])
            f_none = frozen_inputs[(c['id'], NONE_ARM)]
            f_both = frozen_inputs[(c['id'], BOTH_ARM)]
            if recon_none['messages'] != f_none['messages'] or recon_none['ranked_ids'] != f_none['ranked_ids']:
                raise ValueError('p00 reconstruction differs from frozen campaign')
            if recon_both['messages'] != f_both['messages'] or recon_both['ranked_ids'] != f_both['ranked_ids']:
                raise ValueError('p10 reconstruction differs from frozen campaign')

        for arm, ids in [('tag_only', tag_ids), ('bonus_only', bonus_ids)]:
            outputs.append(input_row(c['id'], 'voxmem', arm, n, ids, query, stamp, None,
                                     backend, config['max_input_tokens']))

        gold = c['gold']
        labels.append({'id': c['id'], 'item_id': c['id'], 'dataset': 'voxmem', 'group_id': c['group_id'],
                       'reference': gold['answers'][0], 'answers': gold['answers'],
                       'expected_abstention': gold['expected_abstention'],
                       'evidence_ids': gold['evidence_ids'], 'evidence_type': gold['evidence_type'],
                       'answer_type': gold['answer_type'], 'answer_normalization': gold['answer_normalization'],
                       'memory_operation': gold['memory_operation'], 'label_origin': 'publisher_annotations'})
        if (i + 1) % 50 == 0:
            print(json.dumps({'CPU_prepared_rank_ablation': i + 1}), flush=True)

    if len(outputs) != 379 * 2:
        raise ValueError('Wrong expected ablation arm population')
    for r in outputs:
        for b in budgets:
            if b.input_tokens(r['messages']) > config['max_input_tokens']:
                raise ValueError('Common content overflows a reader')

    dest.mkdir(parents=True)
    write_rows(dest / 'inputs.jsonl', outputs)
    write_rows(dest / 'labels.jsonl', labels)
    contract = {
        'version': 'revision_rank_ablation_v1',
        'cases': 379, 'answerable': 321, 'refusal': 58,
        'arms': list(ARMS), 'none_arm': NONE_ARM, 'both_arm': BOTH_ARM,
        'inputs': len(outputs), 'models': models, 'base_config': config,
        'common_actual_content_for_readers': True,
        'all_four_corners_neutral_presentation': True,
        'tag_only': 'bm25 over SPEAKER_N-prefixed text, no boost',
        'bonus_only': 'speaker_bm25 (+2.0 boost) over neutral text with hidden speaker_tags',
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
    if {(r['dataset'], r['arm']) for r in inputs} != {('voxmem', a) for a in ARMS}:
        raise ValueError('Unexpected ablation arm population')
    if len(inputs) != 379 * 2 or len({r['id'] for r in inputs}) != 379:
        raise ValueError('Input population mismatch')
    if set(labels) != {r['id'] for r in inputs} or len(labels) != 379:
        raise ValueError('Label population mismatch')

    model = next(m for m in config['models'] if m['key'] == model_key)
    dest.mkdir(parents=True)
    save(dest / 'contract.json', {'config': config, 'prepared_contract': contract, 'model': model,
                                  'actual_run': True, 'execution_profile': 'native_xgrammar_batch8_v1',
                                  'inference_adapter': None, 'ablation_arms': list(ARMS)})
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
            raise ValueError('Unmatched ablation population')
        by_group[labels[qid]['group_id']].append(second[qid] - first[qid])
    means = [sum(v) / len(v) for v in by_group.values()]
    return {'mean': sum(means) / len(means), 'bootstrap_95': bootstrap(means),
            'n': len(first), 'groups': len(means)}


def _interaction(cells, labels):
    by_group = defaultdict(list)
    for qid in cells[NONE_ARM]:
        total = cells[BOTH_ARM][qid] - cells[NONE_ARM][qid]
        tag = cells['tag_only'][qid] - cells[NONE_ARM][qid]
        bonus = cells['bonus_only'][qid] - cells[NONE_ARM][qid]
        by_group[labels[qid]['group_id']].append(total - tag - bonus)
    means = [sum(v) / len(v) for v in by_group.values()]
    return {'mean': sum(means) / len(means), 'bootstrap_95': bootstrap(means),
            'n': len(cells[NONE_ARM]), 'groups': len(means)}


def analyze(prepared, generated_strong, generated_small, frozen_strong, frozen_small, destination):
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New analysis destination required')
    labels = {r['id']: r for r in rows(Path(prepared) / 'labels.jsonl')}
    new = [r for p in [generated_strong, generated_small] for r in rows(p)]
    existing = [r for p in [frozen_strong, frozen_small]
                for r in rows(p) if r['arm'] in {NONE_ARM, BOTH_ARM}]

    metrics = defaultdict(dict)
    per_item = []
    for p in new + existing:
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
    attribution = []
    for model in sorted({p['model'] for p in new}):
        for mode in ['free', 'json']:
            for metric in ['token_f1_proxy', 'reference_em']:
                for stratum in ['answerable', 'refusal']:
                    cells = {}
                    missing = False
                    for arm in [NONE_ARM, 'tag_only', 'bonus_only', BOTH_ARM]:
                        cells[arm] = {qid: v for qid, v in metrics[(metric, arm, model, mode)].items()
                                      if ('refusal' if labels[qid]['expected_abstention'] else 'answerable') == stratum}
                        if not cells[arm]:
                            missing = True
                            break
                    if missing:
                        continue
                    if any(set(cells[arm]) != set(cells[NONE_ARM]) for arm in cells):
                        raise ValueError('Mismatched ablation population')
                    tag_effect = _delta(cells[NONE_ARM], cells['tag_only'], labels)
                    bonus_effect = _delta(cells[NONE_ARM], cells['bonus_only'], labels)
                    total = _delta(cells[NONE_ARM], cells[BOTH_ARM], labels)
                    inter = _interaction(cells, labels)
                    means = {arm: sum(cells[arm].values()) / len(cells[arm]) for arm in cells}
                    levels.append({'model': model, 'mode': mode, 'metric': metric, 'stratum': stratum,
                                   'n': len(cells[NONE_ARM]),
                                   **{('mean_' + arm): v for arm, v in means.items()}})
                    attribution.append({'model': model, 'mode': mode, 'metric': metric, 'stratum': stratum,
                                        'tag_effect': tag_effect, 'bonus_effect': bonus_effect,
                                        'total_effect': total, 'interaction': inter,
                                        'tag_plus_bonus': tag_effect['mean'] + bonus_effect['mean']})

    dest.mkdir(parents=True)
    write_rows(dest / 'per_item.jsonl', per_item)
    report = {'complete': True, 'metric_primary': 'token_f1_proxy',
              'none_arm': NONE_ARM, 'both_arm': BOTH_ARM, 'new_arms': list(ARMS),
              'levels': levels, 'attribution': attribution,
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
    ana.add_argument('--generated-small', type=Path, required=True)
    ana.add_argument('--frozen-strong', type=Path, required=True)
    ana.add_argument('--frozen-small', type=Path, required=True)
    ana.add_argument('--destination', type=Path, required=True)

    a = p.parse_args()
    if a.command == 'prepare':
        result = prepare_vox(a.base_config, a.destination, load(a.model_spec)['models'], a.frozen_vox)
    elif a.command == 'generate':
        result = generate(a.config, a.prepared, a.destination, a.model, a.policy)
    else:
        result = analyze(a.prepared, a.generated_strong, a.generated_small,
                         a.frozen_strong, a.frozen_small, a.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
