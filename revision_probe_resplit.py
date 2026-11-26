"""实验3（审稿硬伤 #3）：录音重切分——移除绑定 probe 与 correction test set 共享的 8 条录音。

定位 probe_test.jsonl 的 62 条录音中与 correction_test.jsonl 重叠的 8 条（audio_id + sha256 双重校验），
生成 probe_test_noshared.jsonl（仅保留完全不引用共享录音的 case），并对比受影响/未受影响 case 的
binding 成功率（joint_code_record_em = 代码 + 记录都正确），证明移除重叠不改变结论。

子命令：
  resplit  —— CPU 数据步：找 8 条共享录音 + 过滤生成 noshared 数据 + 报告。
  generate —— GPU 生成（复用 FastReader，绕开 validate_inputs）。
  analyze  —— CPU 对比：full(62录音) vs unaffected(54录音) vs affected 的 binding 成功率 + bootstrap。
              标签直接从 source/probe_test.jsonl 重建（58 case 全量），无需冻结 prepared labels。
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .io_utils import rows, load, save, write_rows
from .revision_analysis import endpoints, bootstrap

METRIC = 'joint_code_record_em'


def resplit(source, destination):
    source = Path(source)
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New resplit destination required')
    cases = rows(source / 'probe_test.jsonl')
    corr = rows(source / 'correction_test.jsonl')
    audio = {r['id']: r for r in rows(source / 'source_audio.jsonl')}
    corr_ids = {r['id'] for r in corr}
    corr_sha = {r['audio_info']['sha256'] for r in corr}

    def is_shared(aid):
        return aid in corr_ids or audio.get(aid, {}).get('audio_info', {}).get('sha256') in corr_sha

    shared = sorted({aid for c in cases
                     for aid in [c['query_audio_id']] + [r['audio_id'] for r in c['records']]
                     if is_shared(aid)})
    if len(shared) != 8:
        raise ValueError('Expected exactly 8 shared recordings, got %d' % len(shared))

    kept, removed = [], []
    for c in cases:
        ids = [c['query_audio_id']] + [r['audio_id'] for r in c['records']]
        (removed if any(is_shared(aid) for aid in ids) else kept).append(c)

    dest.mkdir(parents=True)
    write_rows(dest / 'probe_test.jsonl', kept)
    report = {
        'version': 'revision_probe_resplit_v1',
        'source_cases': len(cases), 'kept_cases': len(kept), 'removed_cases': len(removed),
        'source_unique_recordings': len({aid for c in cases for aid in [c['query_audio_id']] + [r['audio_id'] for r in c['records']]}),
        'kept_unique_recordings': len({aid for c in kept for aid in [c['query_audio_id']] + [r['audio_id'] for r in c['records']]}),
        'shared_recordings': [{'audio_id': aid, 'sha256': audio[aid]['audio_info']['sha256']} for aid in shared],
        'removed_case_ids': [c['id'] for c in removed],
        'kept_case_ids': [c['id'] for c in kept],
        'note': 'removed entire cases referencing any shared recording (query or record); strictest leak-free version',
    }
    save(dest / 'resplit_report.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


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
    if not inputs or {r['dataset'] for r in inputs} != {'lsprobe'}:
        raise ValueError('Unexpected probe input population')
    if len({r['id'] for r in inputs}) != contract['cases']:
        raise ValueError('Input population mismatch')

    model = next(m for m in config['models'] if m['key'] == model_key)
    dest.mkdir(parents=True)
    save(dest / 'contract.json', {'config': config, 'prepared_contract': contract, 'model': model,
                                  'actual_run': True, 'execution_profile': 'native_xgrammar_batch8_v1'})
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
                                  'expected_per_mode': len(inputs), 'execution_profile': 'native_xgrammar_batch8_v1'})
    return load(dest / 'complete.json')


def _labels(source):
    """从 source/probe_test.jsonl 重建 58 case 全量标签（与 revision_probe.prepare 写入的一致）。"""
    cases = rows(Path(source) / 'probe_test.jsonl')
    return {c['id']: {'id': c['id'], 'reference': c['reference'],
                      'target_record_id': c['target_record_id'],
                      'query_source_speaker_id': c['query_source_speaker_id'],
                      'label_origin': c.get('label_origin'), 'natural_spoken_fact': c.get('natural_spoken_fact')}
            for c in cases}


def _mean_bs(values, labels):
    by_group = defaultdict(list)
    for qid, v in values.items():
        by_group[labels[qid].get('query_source_speaker_id', qid)].append(v)
    means = [sum(x) / len(x) for x in by_group.values()]
    return {'mean': sum(means) / len(means), 'bootstrap_95': bootstrap(means),
            'n': len(values), 'groups': len(means)}


def _scores(predictions, labels):
    """返回 {(arm, mode, model): {qid: joint_code_record_em}}"""
    out = defaultdict(dict)
    for p in predictions:
        if p['id'] not in labels:
            continue
        score = endpoints(p['raw'], labels[p['id']], p['dataset'])
        out[(p['arm'], p['mode'], p['model'])][p['id']] = score[METRIC]
    return out


def analyze(source, generated_strong, generated_small, frozen_strong, frozen_small,
            resplit_report, destination):
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New analysis destination required')
    report = load(resplit_report)
    kept = set(report['kept_case_ids'])
    removed = set(report['removed_case_ids'])
    labels = _labels(source)
    if kept | removed != set(labels):
        raise ValueError('Resplit split must match source labels')

    new = [r for p in [generated_strong, generated_small] for r in rows(p)]
    frozen = [r for p in [frozen_strong, frozen_small] for r in rows(p)]
    if kept - {r['id'] for r in frozen} or removed - {r['id'] for r in frozen}:
        raise ValueError('Frozen predictions must cover all cases')

    frozen_scores = _scores(frozen, labels)
    new_scores = _scores(new, labels)

    rows_out = []
    summaries = []
    for key in sorted(frozen_scores):
        arm, mode, model = key
        full = frozen_scores[key]
        kept_map = {q: v for q, v in full.items() if q in kept}
        removed_map = {q: v for q, v in full.items() if q in removed}
        if not kept_map or not removed_map:
            continue
        full_bs = _mean_bs(full, labels)
        kept_bs = _mean_bs(kept_map, labels)
        removed_bs = _mean_bs(removed_map, labels)
        # 组内配对：对同时存在「未受影响」与「受影响」case 的说话人，比较其 binding 成功率。
        kg = defaultdict(list); rg = defaultdict(list)
        for q, v in kept_map.items():
            kg[labels[q].get('query_source_speaker_id', q)].append(v)
        for q, v in removed_map.items():
            rg[labels[q].get('query_source_speaker_id', q)].append(v)
        both = sorted(set(kg) & set(rg))
        deltas_per_speaker = [sum(kg[s]) / len(kg[s]) - sum(rg[s]) / len(rg[s]) for s in both]
        delta = {'mean': sum(deltas_per_speaker) / len(deltas_per_speaker) if deltas_per_speaker else None,
                 'bootstrap_95': bootstrap(deltas_per_speaker) if len(deltas_per_speaker) >= 2 else None,
                 'n_speakers_both': len(deltas_per_speaker),
                 'n_unaffected': len(kept_map), 'n_affected': len(removed_map)}
        new_map = new_scores.get(key, {})
        reproducibility = None
        if new_map and set(new_map) == set(kept_map):
            reproducibility = {'reproduced_frozen_kept_exactly': all(abs(new_map[q] - kept_map[q]) < 1e-9 for q in kept_map),
                               'n': len(kept_map)}
        summaries.append({'arm': arm, 'mode': mode, 'model': model, 'metric': METRIC,
                          'full': full_bs, 'unaffected': kept_bs, 'affected': removed_bs,
                          'delta_unaffected_minus_affected': delta,
                          'reproducibility': reproducibility})
        for q, v in full.items():
            rows_out.append({'id': q, 'arm': arm, 'mode': mode, 'model': model, 'metric': METRIC,
                             'value': v, 'subset': 'unaffected' if q in kept else 'affected'})

    dest.mkdir(parents=True)
    write_rows(dest / 'per_case.jsonl', rows_out)
    result = {'complete': True, 'metric': METRIC, 'binding_success_metric': METRIC,
              'source_cases': report['source_cases'], 'kept_cases': len(kept),
              'removed_cases': len(removed), 'shared_recordings': report['shared_recordings'],
              'source_recordings': report['source_unique_recordings'],
              'kept_recordings': report['kept_unique_recordings'],
              'summaries': summaries,
              'note': 'unaffected=kept cases (28 cases / %d recordings); affected=removed cases touching the 8 shared recordings' % report['kept_unique_recordings'],
              'bootstrap': {'samples': 2000, 'seed': 42, 'indices': [49, 1949]}}
    save(dest / 'summary.json', result)
    return result


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)

    rs = sub.add_parser('resplit')
    rs.add_argument('--source', type=Path, required=True)
    rs.add_argument('--destination', type=Path, required=True)

    gen = sub.add_parser('generate')
    gen.add_argument('--config', type=Path, required=True)
    gen.add_argument('--prepared', type=Path, required=True)
    gen.add_argument('--destination', type=Path, required=True)
    gen.add_argument('--model', required=True, choices=['small', 'strong'])
    gen.add_argument('--policy', default='.aris/resource_policy.json')

    ana = sub.add_parser('analyze')
    ana.add_argument('--source', type=Path, required=True)
    ana.add_argument('--generated-strong', type=Path, required=True)
    ana.add_argument('--generated-small', type=Path, required=True)
    ana.add_argument('--frozen-strong', type=Path, required=True)
    ana.add_argument('--frozen-small', type=Path, required=True)
    ana.add_argument('--resplit-report', type=Path, required=True)
    ana.add_argument('--destination', type=Path, required=True)

    a = p.parse_args()
    if a.command == 'resplit':
        result = resplit(a.source, a.destination)
    elif a.command == 'generate':
        result = generate(a.config, a.prepared, a.destination, a.model, a.policy)
    else:
        result = analyze(a.source, a.generated_strong, a.generated_small,
                         a.frozen_strong, a.frozen_small, a.resplit_report, a.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
