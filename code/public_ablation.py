"""Frozen supplemental mechanism interventions; never modifies the main campaign.

CPU preparation replays published visible inputs, not answers. GPU inference is
separately budgeted and can start only after the original pipeline is complete.
"""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from .io_utils import load, save, rows, write_rows
from .public_data import visible, signature
from .public_audio import render_frontend
from .public_collection import choose, pack, reader_messages, correction_messages
from .public_metrics import parse_response, score

ARMS = ('query_only_correction', 'retrieval_only_correction',
        'speaker_ranking_only', 'speaker_presentation_only')
BASE_ARMS = ('bm25', 'prompt_bm25', 'speaker_bm25', 'prompt_speaker')
SOURCE_FILES = ('public_collection.py', 'public_audio.py', 'public_data.py',
                'retrieval.py', 'runtime.py', 'public_metrics.py', 'public_jobs.py', 'public_ablation_job.py')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


class FrozenFrontend:
    """Read existing SHA-addressed records without writes, decodes, or inference."""
    def __init__(self, folder, identity):
        folder = Path(folder)
        if load(folder / 'contract.json') != identity:
            raise ValueError('Acquisition identity changed')
        self.identity = identity
        self.records = {}
        state_digest = hashlib.sha256()
        for path in sorted((folder / 'items').glob('*.json')):
            record = load(path)
            if record['origin'] != 'actual_run' or record['runtime'] != identity:
                raise ValueError('Actual unchanged acquisition required')
            if record['key'] in self.records:
                raise ValueError('Duplicate acquisition')
            if record['key'] != signature({'audio': record['audio_sha256'], 'runtime': identity}):
                raise ValueError('Acquisition key mismatch')
            self.records[record['key']] = record
            state_digest.update((path.name + ':' + signature(record) + '\n').encode())
        self.content_sha256 = state_digest.hexdigest()

    def acquire(self, reference, info=None):
        if not info or not info.get('sha256'):
            raise ValueError('Prepared source SHA required; supplemental acquisition forbidden')
        key = signature({'audio': info['sha256'], 'runtime': self.identity})
        if key not in self.records:
            raise ValueError('Frozen acquisition missing')
        return self.records[key], True


class TokenBudget:
    """Identical tokenizer operations to the original reader; CPU preparation."""
    def __init__(self, model_path):
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=False)

    def input_tokens(self, messages):
        return len(self.tokenizer.encode(self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True), add_special_tokens=False))

    def text_tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def trim_text(self, text, count):
        return self.tokenizer.decode(self.tokenizer.encode(
            text, add_special_tokens=False)[:count], skip_special_tokens=True)


def reader_event(prediction):
    events = [e for e in prediction['trace'] if e['role'] == 'reader']
    if len(events) > 1:
        raise ValueError('Ambiguous original reader trace')
    return events[0] if events else None


def correction_text(prediction):
    events = [e for e in prediction['trace'] if e['role'] == 'prompt_corrector']
    if len(events) != 1 or not isinstance(events[0].get('raw'), str) or not events[0]['raw'].strip():
        return None
    text = events[0]['raw'].strip()
    if prediction['query_after_correction'] != text:
        raise ValueError('Saved correction and actual corrected query differ')
    return text


def rank(documents, query, config, speaker=None, boost=None, k=None):
    return choose(documents, query, 'speaker_bm25' if speaker else 'bm25',
                  config['retrieval_k'] if k is None else k, speaker,
                  config['speaker_boost'] if boost is None else boost)


def prepared_reader(c, method, documents, selected_ids, query, speaker, backend, config):
    by_id = {d['id']: d for d in documents}
    if len(by_id) != len(documents) or any(i not in by_id for i in selected_ids):
        raise ValueError('Foreign/duplicate selected document')
    selected = [by_id[i] for i in selected_ids]
    evidence, truncated = pack(selected, query, c['query'].get('timestamp'), speaker,
                               backend, config['max_input_tokens'])
    messages = reader_messages(query, c['query'].get('timestamp'), speaker, evidence)
    return {'id': c['id'], 'dataset': c['dataset'], 'method': method,
            'ranked_ids': list(selected_ids), 'selected_ids': [d['id'] for d in evidence],
            'truncated_ids': truncated, 'query_after_correction': query,
            'messages': messages, 'input_tokens': backend.input_tokens(messages),
            'prerequisite_error': None}


def original_replay(c, prediction, rendered, backend, config):
    correctors = [e for e in prediction['trace'] if e['role'] == 'prompt_corrector']
    if prediction['method'].startswith('prompt_'):
        if len(correctors) != 1 or correctors[0]['messages'] != correction_messages(rendered['query']):
            raise ValueError('Original corrector inputs differ from actual frozen ASR')
    event = reader_event(prediction)
    if event is None:
        if not prediction.get('error'):
            raise ValueError('Original success lacks a reader trace')
        return False
    query = prediction['query_after_correction']
    if prediction['method'].startswith('prompt_'):
        if correction_text(prediction) != query:
            raise ValueError('Original corrected query does not match its prefix trace')
    elif query != rendered['query']:
        raise ValueError('Original raw query does not match actual frozen ASR')
    selected = rank(rendered['documents'], query, config, rendered['query_speaker'])
    selected_ids = [d['id'] for d in selected]
    candidate = prepared_reader(c, prediction['method'], rendered['documents'], selected_ids,
                                query, rendered['query_speaker'], backend, config)
    if selected_ids != prediction['ranked_ids'] or candidate['selected_ids'] != prediction['selected_ids']:
        raise ValueError('Original retrieval IDs did not replay exactly')
    if candidate['truncated_ids'] != prediction['truncated_ids'] or candidate['messages'] != event['messages']:
        raise ValueError('Original reader-visible input did not replay exactly')
    if candidate['input_tokens'] != event['input_tokens']:
        raise ValueError('Original input token count did not replay exactly')
    return True


def crossed_inputs(c, base, neutral, tagged, backend, config):
    """No gold access: compose crossed inputs using actual saved prefix outputs."""
    raw = neutral['query']
    corrected = correction_text(base['prompt_bm25'])
    raw_ids = [d['id'] for d in rank(neutral['documents'], raw, config)]
    corrected_ids = [d['id'] for d in rank(neutral['documents'], corrected, config)] if corrected is not None else []
    speaker_ids = [d['id'] for d in rank(tagged['documents'], raw, config, tagged['query_speaker'])]
    specs = [(ARMS[0], neutral, raw_ids, corrected),
             (ARMS[1], neutral, corrected_ids, raw),
             (ARMS[2], neutral, speaker_ids, raw),
             (ARMS[3], tagged, raw_ids, raw)]
    output = []
    for name, presentation, ids, query in specs:
        error = 'original_correction_prefix_unavailable' if name in ARMS[:2] and corrected is None else None
        if error is None:
            try:
                output.append(prepared_reader(c, name, presentation['documents'], ids, query,
                                              presentation['query_speaker'], backend, config))
                continue
            except ValueError as exc:
                # A case-local question-budget failure stays in this arm's denominator.
                if str(exc) != 'Question/system alone exceeds explicit context budget':
                    raise
                error = 'case_input_budget_exceeded'
        if error:
            output.append({'id': c['id'], 'dataset': c['dataset'], 'method': name,
                           'messages': None, 'ranked_ids': [], 'selected_ids': [],
                           'truncated_ids': [], 'query_after_correction': query,
                           'input_tokens': None, 'prerequisite_error': error})
    return output


def retrieval_replays(c, neutral, tagged, config):
    """Predeclared rank-only interventions; no reader outcomes or gold inputs."""
    output = []
    tags = {d['id']: d.get('speaker_tags', []) for d in tagged['documents']}
    def replay(name, source, boost, k, text):
        documents = [{**d, 'speaker_tags': tags[d['id']]} for d in source['documents']]
        ordered = rank(documents, neutral['query'], config, tagged['query_speaker'],
                       boost=boost, k=len(documents))
        return {'id': c['id'], 'dataset': c['dataset'], 'analysis': name,
                'text': text, 'boost': boost, 'k': k, 'threshold': .65,
                'candidate_count': len(documents),
                'matching_documents': sum(tagged['query_speaker'] in d['speaker_tags'] for d in documents),
                'unique_history_speakers': len({s for d in documents for s in d['speaker_tags']}),
                'all_ranked_ids': [d['id'] for d in ordered],
                'ranked_ids': [d['id'] for d in ordered[:k]]}
    for text in ['neutral', 'tagged']:
        source = neutral if text == 'neutral' else tagged
        for boost in [0., 2.]:
            output.append(replay('rank_text_by_boost', source, boost, 5, text))
        for k in [1, 3, 5, 10]:
            output.append(replay('k_sensitivity', source, 0. if text == 'neutral' else 2., k, text))
    for boost in [0., 1., 2., 4.]:
        output.append(replay('boost_sensitivity', tagged, boost, 5, 'tagged'))
    return output


def source_hashes(config_path, config):
    root = Path(config['results_root'])
    paths = [Path(config_path), root / 'public_main/contract.json',
             root / 'public_main/predictions.jsonl', root / 'frontend_cache/contract.json',
             root / 'frontend_complete.json', root / 'leakage_audit.json', root / 'data_audit.json',
             root / 'pilot_plan.json', root / 'cost_generation_witness.json',
             Path('staging/ABLATION_REVIEWER_PLAN_20261112.md'),
             Path('staging/ABLATION_ASSUMPTIONS_20261112.md'),
             Path('staging/ABLATION_SCOPE_AMENDMENT_20261112.md')]
    paths += [Path(__file__).parent / name for name in SOURCE_FILES]
    return {str(p): digest(p) for p in paths}


def verify_sources(contract):
    for path, expected in contract['source_sha256'].items():
        if digest(path) != expected:
            raise ValueError('Frozen source changed: ' + path)


def prepare(config_path, destination):
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    from .public_jobs import selected_cases, frontend_identity
    began = time.perf_counter()
    config = load(config_path)
    if (config['retrieval_k'], config['speaker_threshold'], config['speaker_boost']) != (5, .65, 2.):
        raise ValueError('This frozen supplement requires original k5/threshold.65/boost2')
    destination = Path(destination)
    if destination.exists() and any(destination.iterdir()):
        raise ValueError('Supplement destination must be new')
    root = Path(config['results_root'])
    if not load(root / 'leakage_audit.json').get('passed'):
        raise ValueError('Actual data leakage audit required')
    source = load(root / 'public_main/contract.json')
    if source['config'] != config or source['origin'] != 'actual_run' or not (root / 'public_main/complete.json').exists():
        raise ValueError('Completed exact actual main run required')
    cases = [c for c in selected_cases(config) if c['dataset'] == 'voxmem']
    if len(cases) != 379:
        raise ValueError('All379 published Vox cases required')
    expected = {(c['dataset'], c['id']): signature(c) for c in cases}
    declared = {(r['dataset'], r['id']): r['signature'] for r in source['cases'] if r['dataset'] == 'voxmem'}
    if expected != declared:
        raise ValueError('Original source cases changed')
    predictions = [r for r in rows(root / 'public_main/predictions.jsonl') if r['dataset'] == 'voxmem']
    indexed = {(r['id'], r['method']): r for r in predictions}
    if len(indexed) != 379 * 4 or len(indexed) != len(predictions):
        raise ValueError('All four actual main arms required')
    if any(r['evidence_origin'] != 'actual_run' for r in predictions):
        raise ValueError('Fixture source forbidden')
    frontend = FrozenFrontend(root / 'frontend_cache', frontend_identity(config))
    if load(root / 'frontend_complete.json')['acquisition_failures'] != 0 or any(r.get('error') for r in frontend.records.values()):
        raise ValueError('This run-specific supplement requires the verified zero-error acquisition; do not drop failed cases')
    backend = TokenBudget(config['model_path'])
    inputs, ranking = [], []
    correction_equality = {'same_input_pairs': 0, 'different_output_pairs': 0}
    replayed = 0
    for i, c in enumerate(sorted(cases, key=lambda c: c['id'])):
        base = {m: indexed[(c['id'], m)] for m in BASE_ARMS}
        neutral = render_frontend(visible(c), frontend, config['speaker_threshold'], speakers=False)
        tagged = render_frontend(visible(c), frontend, config['speaker_threshold'], speakers=True)
        if neutral['frontend_errors'] or tagged['frontend_errors']:
            raise ValueError('Acquisition errors must be resolved before supplemental inference')
        for method in BASE_ARMS:
            replayed += original_replay(c, base[method], tagged if method in BASE_ARMS[2:] else neutral, backend, config)
        a = [e for e in base['prompt_bm25']['trace'] if e['role'] == 'prompt_corrector']
        b = [e for e in base['prompt_speaker']['trace'] if e['role'] == 'prompt_corrector']
        if len(a) == len(b) == 1 and a[0]['messages'] == b[0]['messages']:
            correction_equality['same_input_pairs'] += 1
            correction_equality['different_output_pairs'] += a[0].get('raw') != b[0].get('raw')
        inputs.extend(crossed_inputs(c, base, neutral, tagged, backend, config))
        rank_cells = retrieval_replays(c, neutral, tagged, config)
        for cell in rank_cells:
            if cell['analysis'] == 'rank_text_by_boost' and (cell['text'], cell['boost']) in {('neutral', 0.), ('tagged', 2.)}:
                method = 'bm25' if cell['text'] == 'neutral' else 'speaker_bm25'
                if cell['ranked_ids'] != base[method]['ranked_ids']:
                    raise ValueError('Retrieval replay diagonal differs from actual main ranking')
        ranking.extend(rank_cells)
        for threshold in [.5, .65, .8]:
            changed = tagged if threshold == .65 else render_frontend(visible(c), frontend, threshold, speakers=True)
            ordered = rank(changed['documents'], neutral['query'], config,
                           changed['query_speaker'], k=len(changed['documents']))
            ranking.append({'id': c['id'], 'dataset': c['dataset'], 'analysis': 'threshold_sensitivity',
                            'text': 'tagged', 'boost': 2., 'k': 5, 'threshold': threshold,
                            'candidate_count': len(changed['documents']),
                            'matching_documents': sum(changed['query_speaker'] in d.get('speaker_tags', []) for d in changed['documents']),
                            'unique_history_speakers': len({s for d in changed['documents'] for s in d.get('speaker_tags', [])}),
                            'all_ranked_ids': [d['id'] for d in ordered],
                            'ranked_ids': [d['id'] for d in ordered[:5]]})
        if (i + 1) % 25 == 0:
            print(json.dumps({'CPU_prepare_cases': i + 1, 'total': 379}), flush=True)
    anchor_ids = sorted((c['id'] for c in cases), key=lambda i: hashlib.sha256(
        ('native-anchors-v1|' + i).encode()).hexdigest())[:8]
    anchors = []
    for method in BASE_ARMS:
        for identifier in anchor_ids:
            prediction = indexed[(identifier, method)]
            event = reader_event(prediction)
            anchors.append({'id': identifier, 'dataset': 'voxmem', 'method': method,
                            'messages': event['messages'] if event else None,
                            'raw': event.get('raw') if event else None,
                            'original_prediction': prediction})
    write_rows(destination / 'inputs.jsonl', inputs)
    write_rows(destination / 'ranking.jsonl', ranking)
    save(destination / 'anchors.json', anchors)
    active = sum(r['messages'] is not None for r in inputs)
    pilot = load(root / 'pilot_plan.json')
    ledger = load('results/bscc/budget.json')
    main_receipts = [j for j in ledger['jobs'] if j.get('stage') == 'neurips_public_main'
                     and j.get('status') == 'accounted'
                     and j.get('scheduler_receipt', {}).get('state') == 'COMPLETED'
                     and j.get('scheduler_receipt', {}).get('exit_code') == '0:0']
    if len(main_receipts) != 1:
        raise ValueError('Unique actual successful main allocation required')
    contract = {'version': 'public_mechanism_ablation_v1', 'config': config,
                'config_path': str(config_path), 'cases': [{'id': c['id'], 'signature': signature(c)} for c in cases],
                'arms': list(ARMS), 'case_count': len(cases), 'outputs': len(inputs),
                'model_calls': active, 'prerequisite_failures': len(inputs) - active,
                'original_inputs_exactly_replayed': replayed,
                'correction_trace_equality': correction_equality,
                'reviewer_plan_sha256': digest('staging/ABLATION_REVIEWER_PLAN_20261112.md'),
                'parent_main_scheduler_receipt': main_receipts[0]['scheduler_receipt'],
                'frozen_frontend_content_sha256': frontend.content_sha256,
                'frozen_frontend_records': len(frontend.records),
                'inputs_sha256': digest(destination / 'inputs.jsonl'),
                'ranking_sha256': digest(destination / 'ranking.jsonl'),
                'anchors_sha256': digest(destination / 'anchors.json'),
                'source_sha256': source_hashes(config_path, config),
                'ablation_code_sha256': digest(__file__), 'seed': 42,
                'cpu_prepare_seconds': time.perf_counter() - began,
                'labels_or_answers_used_for_intervention': False,
                'maximum_extra_gpu_seconds': 3600, 'reserved_extra_cny': 6.5,
                'original_plan_can_run': pilot['can_run'],
                'timing_scope': 'offline_shared_reader_batch_not_telephone_latency',
                'status': 'CPU_prepared_not_GPU_run'}
    contract['benchmark_scope'] = 'complete_frozen_VoxMem8K_speech_semantics232_speaker_information147_subset_not_full_release'
    receipt_path = Path(main_receipts[0]['scheduler_receipt']['evidence_file'])
    contract['source_sha256'][str(receipt_path)] = digest(receipt_path)
    save(destination / 'prepared.json', contract)
    return contract


def validate_prepared(destination):
    destination = Path(destination)
    contract = load(destination / 'prepared.json')
    verify_sources(contract)
    for name in ['inputs', 'ranking', 'anchors']:
        suffix = '.json' if name == 'anchors' else '.jsonl'
        if digest(destination / (name + suffix)) != contract[name + '_sha256']:
            raise ValueError('Prepared supplemental input changed')
    if digest(__file__) != contract['ablation_code_sha256']:
        raise ValueError('Supplemental implementation changed after preparation')
    from .public_jobs import frontend_identity
    frontend = FrozenFrontend(Path(contract['config']['results_root']) / 'frontend_cache',
                              frontend_identity(contract['config']))
    if (frontend.content_sha256, len(frontend.records)) != (contract['frozen_frontend_content_sha256'], contract['frozen_frontend_records']):
        raise ValueError('Acquisition cache content changed after preparation')
    inputs = rows(destination / 'inputs.jsonl')
    expected = {(c['id'], arm) for c in contract['cases'] for arm in ARMS}
    observed = {(r['id'], r['method']) for r in inputs}
    if expected != observed or len(inputs) != len(observed) or len(inputs) != 1516:
        raise ValueError('Supplement population mismatch')
    if any(r['dataset'] != 'voxmem' for r in inputs):
        raise ValueError('Supplement scope is all379 Vox cases only')
    return contract, inputs


def check_allocation(jobs, destination, number):
    matches = [j for j in jobs if j.get('slurm_id', '').split(';')[0] == number]
    if len(matches) != 1:
        raise PermissionError('Current allocation lacks a unique shared-ledger reservation')
    job = matches[0]
    if job['stage'] != 'neurips_public_mechanism_ablation_v1' or job['status'] != 'submitted':
        raise PermissionError('Current allocation is not this submitted supplement')
    if (job['reserved_cny'], job['reserved_gpu_seconds']) != (6.5, 3600):
        raise PermissionError('Current allocation must be the one-card-hour reservation')
    if Path(job['prepared_path']).resolve() != (Path(destination) / 'prepared.json').resolve():
        raise ValueError('Allocated prepared path differs')
    if job['prepared_sha256'] != digest(Path(destination) / 'prepared.json'):
        raise ValueError('Allocated prepared manifest differs')
    if sum(j['reserved_cny'] for j in jobs) > 200:
        raise PermissionError('Shared total budget exceeds authorization')
    return job


def allocation_binding(destination, contract):
    """Wait on the submit lock, avoiding the sbatch/start ledger publication race."""
    import fcntl
    with Path('results/bscc/submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        return check_allocation(load('results/bscc/budget.json')['jobs'], destination,
                                os.environ.get('SLURM_JOB_ID'))


def runtime_binding(metadata, contract):
    parent = load(Path(contract['config']['results_root']) / 'public_main/contract.json')['backend']
    keys = ['model_path', 'model_revision', 'adapter_path', 'versions', 'gpu', 'use_kv_cache', 'inference_batch_size']
    if any(metadata.get(k) != parent.get(k) for k in keys) or metadata.get('adapter_path'):
        raise ValueError('Supplement runtime/base differs from actual original reader')
    return parent


def generate(destination, expected_prepared_sha256):
    from .public_jobs import Generator
    destination = Path(destination)
    if not expected_prepared_sha256 or digest(destination / 'prepared.json') != expected_prepared_sha256:
        raise ValueError('Prepared manifest differs from the exact submitted digest')
    contract, inputs = validate_prepared(destination)
    config = contract['config']
    if load('results/deployment/live_status.json').get('pipeline_state') != 'complete':
        raise PermissionError('Original main/controls/LoRA pipeline must complete first')
    job = allocation_binding(destination, contract)
    output = destination / 'actual_run'
    if output.exists() and any(output.iterdir()):
        raise ValueError('No automatic retries or overwrite of partial supplemental runs')
    generator = Generator(config)
    parent_backend = runtime_binding(generator.metadata, contract)
    import torch
    torch.manual_seed(42)
    x = torch.randn(16, 16, device='cuda:0')
    witness = {'passed': bool(torch.isfinite(x @ x).all().item()), 'actual_run': True,
               'seed': 42, 'gpu': torch.cuda.get_device_name(0),
               'gpu_memory_gib': torch.cuda.get_device_properties(0).total_memory / 2 ** 30,
               'cuda': torch.version.cuda, 'slurm_job_id': os.environ.get('SLURM_JOB_ID')}
    if not witness['passed'] or 'A100' not in witness['gpu'] or not 35 <= witness['gpu_memory_gib'] <= 42:
        raise RuntimeError('A100-40 actual kernel witness failed')
    save(output / 'kernel_witness.json', witness)
    anchors = load(destination / 'anchors.json')
    observed_anchors = []
    for offset in range(0, len(anchors), 8):
        cohort = anchors[offset:offset + 8]
        active = [a for a in cohort if a['messages'] is not None]
        generated = generator.generate_batch([a['messages'] for a in active], config['reader_max_tokens'], 'reader') if active else []
        generator.sync()
        if len(generated) != len(active) or any(not isinstance(t, str) for t in generated):
            raise RuntimeError('Anchor batch output identity mismatch')
        observed = iter(generated)
        for anchor in cohort:
            raw = next(observed) if anchor['messages'] is not None else None
            observed_anchors.append({**anchor, 'observed_raw': raw,
                                     'raw_equal': raw == anchor['raw'],
                                     'actual_model_call': anchor['messages'] is not None})
    save(output / 'anchors_observed.json', observed_anchors)
    save(output / 'anchor_stability.json', {'actual_run': True, 'probes': 32,
         'selection': 'eight_SHA256_native-anchors-v1_IDs_all_four_original_corners',
         'raw_discordances': sum(not a['raw_equal'] for a in observed_anchors),
         'missing_original_prefix': sum(a['messages'] is None for a in observed_anchors),
         'clean_mechanism_attribution_allowed': all(a['raw_equal'] and a['messages'] is not None for a in observed_anchors),
         'different_cohort_composition_from_original': True})
    save(output / 'contract.json', {'prepared_sha256': digest(destination / 'prepared.json'),
                                    'input_manifest_sha256': contract['inputs_sha256'],
                                    'parent_main_backend': parent_backend,
                                    'ledger_slurm_id': job['slurm_id'],
                                    'backend': generator.metadata, 'slurm_job_id': os.environ['SLURM_JOB_ID'],
                                    'origin': 'actual_run'})
    pending = list(inputs)
    random.Random(42).shuffle(pending)
    results = []
    for offset in range(0, len(pending), 8):
        cohort = pending[offset:offset + 8]
        active = [r for r in cohort if r['messages'] is not None]
        began = time.perf_counter()
        texts = generator.generate_batch([r['messages'] for r in active], config['reader_max_tokens'], 'reader') if active else []
        generator.sync()
        elapsed = (time.perf_counter() - began) * 1000
        if len(texts) != len(active) or any(not isinstance(t, str) for t in texts):
            raise RuntimeError('Supplemental batch output identity mismatch')
        generated = iter(texts)
        committed = []
        for r in cohort:
            raw = next(generated) if r['messages'] is not None else None
            answer, error = parse_response(raw) if raw is not None else ({'answer': '', 'abstained': False, 'citations': []}, r['prerequisite_error'])
            prediction = {k: v for k, v in r.items() if k not in {'prerequisite_error', 'messages'}}
            prediction.update(answer, error=error, diagnostic=False, evidence_origin='actual_run',
                              model_call_performed=raw is not None,
                              trace=[{'role': 'reader', 'messages': r['messages'], 'raw': raw,
                                      'elapsed_ms': elapsed, 'batch_size': len(active)}] if raw is not None else [],
                              processing_ms=elapsed, timing_scope='shared_reader_batch_not_telephone_latency',
                              slurm_job_id=os.environ['SLURM_JOB_ID'])
            committed.append(prediction)
        save(output / 'batch_journal' / (str(offset).zfill(5) + '.json'), committed)
        for r in committed:
            save(output / 'items' / (signature([r['id'], r['method']]) + '.json'), r)
        results.extend(committed)
        print(json.dumps({'ablation_outputs': len(results), 'total': 1516}), flush=True)
    write_rows(output / 'predictions.jsonl', results)
    save(output / 'complete.json', {'actual_run': True, 'outputs': len(results), 'cases': 379,
                                     'arms': list(ARMS), 'slurm_job_id': os.environ['SLURM_JOB_ID'],
                                     'prerequisite_failures_retained': contract['prerequisite_failures']})
    return load(output / 'complete.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'validate', 'generate'])
    parser.add_argument('--config', default='neurips_20261111/configs/public_batched_v3.json')
    parser.add_argument('--output', default='results/public_ablation_v1')
    parser.add_argument('--expected-prepared-sha256')
    args = parser.parse_args()
    if args.command == 'prepare':
        result = prepare(args.config, args.output)
    elif args.command == 'validate':
        result = validate_prepared(args.output)[0]
    else:
        result = generate(args.output, args.expected_prepared_sha256)
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == '__main__':
    main()
