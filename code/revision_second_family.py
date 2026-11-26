"""实验2a（审稿硬伤 #3）：第二模型家族跨家族复现 p11−p00。

用备选模型 Mistral-7B-Instruct-v0.3 作为独立于 Qwen2.5 的第二家族，对冻结的
4 个核心 cell（p00/p10/p01/p11）重新生成，跨家族复现 p11−p00（及 p10−p00、p01−p00）。

关键点：冻结 prepared_vox/inputs.jsonl 是模型无关的（同一 messages 喂给所有模型），
因此 prepare 只做「从冻结 prepared_vox 过滤出 4 个核心臂」，不重渲染/不重打包，
保证第二家族与主 campaign 的输入逐字节一致。生成复用 FastReader（XGrammar batch8），
端点复用 revision_analysis.endpoints（token_f1_proxy）；绕开 revision_reader.validate_inputs
的臂名白名单。
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from .io_utils import load, save, rows, write_rows
from .revision_analysis import endpoints, bootstrap

ARMS = ('p00', 'p10', 'p01', 'p11')
CONTRASTS = (('p00', 'p11'), ('p00', 'p10'), ('p00', 'p01'))
MODES = ('free', 'json')
METRICS = ('token_f1_proxy', 'reference_em')


def prepare(frozen_vox, destination):
    frozen_vox = Path(frozen_vox)
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New preparation directory required')
    all_inputs = rows(frozen_vox / 'inputs.jsonl')
    inputs = [r for r in all_inputs if r['arm'] in ARMS]
    if len(inputs) != 379 * len(ARMS) or {r['arm'] for r in inputs} != set(ARMS):
        raise ValueError('Frozen 4-cell vox arm population mismatch')
    if len({(r['id'], r['arm']) for r in inputs}) != len(inputs):
        raise ValueError('Duplicate frozen 4-cell vox cells')
    if any(r.get('dataset') != 'voxmem' for r in inputs):
        raise ValueError('Non-voxmem cell leaked into second family')
    labels = rows(frozen_vox / 'labels.jsonl')
    if len(labels) != 379 or {r['id'] for r in labels} != {r['id'] for r in inputs if r['arm'] == 'p00'}:
        raise ValueError('Frozen vox label population mismatch')
    dest.mkdir(parents=True)
    write_rows(dest / 'inputs.jsonl', inputs)
    write_rows(dest / 'labels.jsonl', labels)
    contract = {
        'version': 'revision_second_family_v1',
        'cases': 379,
        'arms': list(ARMS),
        'inputs': len(inputs),
        'source_frozen_vox': str(frozen_vox),
        'note': 'model-agnostic messages filtered from frozen prepared_vox; byte-identical to main campaign',
        'modes': list(MODES),
        'expected_generations_per_model': len(inputs) * len(MODES),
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
        raise ValueError('Unexpected second-family arm population')
    if len(inputs) != 379 * len(ARMS) or len({(r['id'], r['arm']) for r in inputs}) != len(inputs):
        raise ValueError('Input population mismatch')
    if set(labels) != {r['id'] for r in inputs} or len(labels) != 379:
        raise ValueError('Label population mismatch')

    model = next(m for m in config['models'] if m['key'] == model_key)
    dest.mkdir(parents=True)
    save(dest / 'contract.json', {'config': config, 'prepared_contract': contract, 'model': model,
                                  'actual_run': True, 'execution_profile': 'native_xgrammar_batch8_v1',
                                  'inference_adapter': None, 'arms': list(ARMS),
                                  'second_family': True, 'second_family_key': model_key})
    reader = FastReader({**model, 'use_kv_cache': True, 'inference_batch_size': 8}, policy)
    save(dest / 'backend.json', reader.metadata)

    cohorts = list(batches(inputs, 8))
    counts = defaultdict(int)
    with (dest / 'predictions.jsonl').open('x', encoding='utf-8', buffering=1) as stream:
        for mode in MODES:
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
    if set(counts) != set(MODES) or any(n != len(inputs) for n in counts.values()):
        raise RuntimeError('Incomplete planned population')
    save(dest / 'complete.json', {'actual_run': True, 'counts': dict(counts),
                                  'expected_per_mode': len(inputs), 'arms': list(ARMS),
                                  'execution_profile': 'native_xgrammar_batch8_v1',
                                  'second_family_key': model_key})
    return load(dest / 'complete.json')


def _group_delta(a, b, labels):
    delta = defaultdict(list)
    for qid in a:
        delta[labels[qid]['group_id']].append(b[qid] - a[qid])
    means = [sum(x) / len(x) for x in delta.values()]
    return {'n': len(a), 'groups': len(means),
            'group_equal_mean_delta': sum(means) / len(means),
            'descriptive_group_bootstrap_95': bootstrap(means)}


def analyze(prepared, generated_mistral, frozen_strong, frozen_small, destination):
    dest = Path(destination)
    if dest.exists():
        raise ValueError('New analysis destination required')
    labels = {r['id']: r for r in rows(Path(prepared) / 'labels.jsonl')}
    if len(labels) != 379:
        raise ValueError('Label population mismatch')

    # 每个家族 -> {(mode, arm): {id: score_dict}}；score 由 endpoints 计算（token_f1_proxy 等）。
    families = {'mistral7b': generated_mistral, 'strong': frozen_strong, 'small': frozen_small}
    cells = {}
    for family, path in families.items():
        scores = defaultdict(lambda: defaultdict(dict))
        for r in rows(Path(path)):
            if r['arm'] not in ARMS:
                continue
            if r['id'] not in labels:
                raise ValueError('Unknown prediction id')
            scores[(r['mode'], r['arm'])][r['id']] = endpoints(r['raw'], labels[r['id']], 'voxmem')
        cells[family] = scores

    contrasts = []
    for family in families:
        for mode in MODES:
            for metric in METRICS:
                arm_maps = {}
                complete = True
                for arm in ARMS:
                    arm_maps[arm] = {qid: sc[metric] for qid, sc in cells[family][(mode, arm)].items()}
                    if set(arm_maps[arm]) != set(labels):
                        complete = False
                        break
                if not complete:
                    raise ValueError('Incomplete matched 4-cell population for %s/%s/%s' % (family, mode, metric))
                for first, second in CONTRASTS:
                    a = {qid: arm_maps[first][qid] for qid in labels}
                    b = {qid: arm_maps[second][qid] for qid in labels}
                    contrasts.append({'family': family, 'mode': mode, 'metric': metric,
                                      'first': first, 'second': second,
                                      **_group_delta(a, b, labels)})

    dest.mkdir(parents=True)
    report = {
        'complete': True,
        'metric_primary': 'token_f1_proxy',
        'arms': list(ARMS),
        'contrasts': contrasts,
        'note': 'second family (Mistral-7B-Instruct-v0.3) reproduces p11-p00/p10-p00/p01-p00 vs Qwen2.5 strong/small',
        'bootstrap': {'samples': 2000, 'seed': 42, 'indices': [49, 1949]},
        'cross_family_reproduction_target': 'p11-p00 direction/sign consistent with Qwen2.5',
    }
    save(dest / 'summary.json', report)
    return report


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='command', required=True)

    prep = sub.add_parser('prepare')
    prep.add_argument('--frozen-vox', type=Path, required=True)
    prep.add_argument('--destination', type=Path, required=True)

    gen = sub.add_parser('generate')
    gen.add_argument('--config', type=Path, required=True)
    gen.add_argument('--prepared', type=Path, required=True)
    gen.add_argument('--destination', type=Path, required=True)
    gen.add_argument('--model', required=True)
    gen.add_argument('--policy', default='.aris/resource_policy.json')

    ana = sub.add_parser('analyze')
    ana.add_argument('--prepared', type=Path, required=True)
    ana.add_argument('--generated-mistral', type=Path, required=True)
    ana.add_argument('--frozen-strong', type=Path, required=True)
    ana.add_argument('--frozen-small', type=Path, required=True)
    ana.add_argument('--destination', type=Path, required=True)

    a = p.parse_args()
    if a.command == 'prepare':
        result = prepare(a.frozen_vox, a.destination)
    elif a.command == 'generate':
        result = generate(a.config, a.prepared, a.destination, a.model, a.policy)
    else:
        result = analyze(a.prepared, a.generated_mistral, a.frozen_strong, a.frozen_small, a.destination)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
