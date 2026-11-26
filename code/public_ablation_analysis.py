"""Post-generation analysis of real native results and sealed ablation manifests."""
from collections import defaultdict
import argparse
import json
from pathlib import Path
import random

from .io_utils import load, save, rows
from .public_ablation import ARMS, BASE_ARMS, validate_prepared, digest, runtime_binding
from .public_metrics import score, parse_response, edit_counts, normalize
from .public_collection import chronological


def paired_contrast(scored, coefficients, dataset, refusal, name):
    subset = [r for r in scored if r['dataset'] == dataset and r['expected_abstention'] == refusal
              and r['method'] in coefficients]
    by_method = {m: {r['id']: r for r in subset if r['method'] == m} for m in coefficients}
    populations = [set(v) for v in by_method.values()]
    if not populations or not populations[0]:
        return None
    if any(p != populations[0] for p in populations):
        raise ValueError('Contrasts require complete matched populations, never a success intersection')
    groups = defaultdict(list)
    metric = 'reference_em' if refusal else ('rougeL_unstemmed_f1' if dataset == 'qmsum' else 'token_f1_proxy')
    em_groups = defaultdict(list)
    for identifier in sorted(populations[0]):
        records = [by_method[m][identifier] for m in coefficients]
        if len({r['group_id'] for r in records}) != 1:
            raise ValueError('Cross-arm group identity changed')
        group = records[0]['group_id']
        groups[group].append(sum(coefficients[m] * by_method[m][identifier][metric] for m in coefficients))
        em_groups[group].append(sum(coefficients[m] * by_method[m][identifier]['reference_em'] for m in coefficients))
    means = [sum(groups[g]) / len(groups[g]) for g in sorted(groups)]
    interval = None
    if len(means) > 1:
        rng = random.Random(42)
        samples = sorted(sum(rng.choice(means) for _ in means) / len(means) for _ in range(1000))
        interval = [samples[24], samples[974]]
    return {'name': name, 'dataset': dataset, 'stratum': 'refusal' if refusal else 'answerable',
            'coefficients': coefficients, 'n': len(populations[0]), 'groups': len(means),
            'endpoint': metric, 'group_equal_mean_delta': sum(means) / len(means),
            'reference_em_group_equal_delta': sum(sum(v) / len(v) for v in em_groups.values()) / len(em_groups),
            'descriptive_group_bootstrap_95': interval, 'draws': 1000, 'seed': 42,
            'confirmatory': False, 'group_labels_do_not_establish_independence': True}


def arm_levels(scored):
    groups = defaultdict(list)
    for row in scored:
        groups[(row['dataset'], row['method'], row['expected_abstention'])].append(row)
    output = []
    for (dataset, method, refusal), items in sorted(groups.items()):
        item = {'dataset': dataset, 'method': method, 'stratum': 'refusal' if refusal else 'answerable',
                'n': len(items), 'groups': len({r['group_id'] for r in items}),
                'failures': sum(r['failed'] for r in items),
                'completed_nonabstaining': sum(not r['failed'] and not r['abstained'] for r in items),
                'abstentions': sum(not r['failed'] and r['abstained'] for r in items),
                'weighting': 'item_equal'}
        for metric in ['reference_em', 'token_f1_proxy', 'retrieval_id_recall',
                       'delivered_evidence_id_recall', 'all_support_fully_delivered',
                       'cited_fully_delivered_evidence_em_proxy', 'rouge1_unstemmed_f1',
                       'rouge2_unstemmed_f1', 'rougeL_unstemmed_f1']:
            values = [r[metric] for r in items if r.get(metric) is not None]
            item[metric] = sum(values) / len(values) if values else None
            item[metric + '_n'] = len(values)
        item['unsupported_citations'] = sum(r['unsupported_citations'] for r in items)
        output.append(item)
    return output


def retrieval_summary(cases, ranking, main):
    case_by_id = {c['id']: c for c in cases if c['dataset'] == 'voxmem'}
    base = {(r['id'], r['method']): r for r in main if r['dataset'] == 'voxmem'}
    groups = defaultdict(list)
    expected_grid = {('rank_text_by_boost', text, boost, 5, .65) for text in ['neutral', 'tagged'] for boost in [0., 2.]}
    expected_grid |= {('k_sensitivity', text, 0. if text == 'neutral' else 2., k, .65) for text in ['neutral', 'tagged'] for k in [1, 3, 5, 10]}
    expected_grid |= {('boost_sensitivity', 'tagged', boost, 5, .65) for boost in [0., 1., 2., 4.]}
    expected_grid |= {('threshold_sensitivity', 'tagged', 2., 5, threshold) for threshold in [.5, .65, .8]}
    for row in ranking:
        c = case_by_id[row['id']]
        gold = c['gold']
        eligible = gold['evidence_available'] and bool(gold['evidence_ids']) and not gold['expected_abstention']
        wanted = set(gold['evidence_ids'])
        observed = set(row['ranked_ids'])
        baseline_method = 'bm25' if row['text'] == 'neutral' else 'speaker_bm25'
        original = base[(row['id'], baseline_method)]['ranked_ids']
        ordered = row['all_ranked_ids']
        inventory = {d['id'] for d in c['documents']}
        if set(ordered) != inventory or len(ordered) != len(inventory) or row['ranked_ids'] != ordered[:row['k']]:
            raise ValueError('Retrieval grid row does not preserve its full visible inventory')
        ranks = [ordered.index(i) + 1 for i in wanted if i in ordered]
        item = {'id': c['id'], 'eligible': eligible, 'recall': len(observed & wanted) / len(wanted) if eligible else None,
                'all_support': float(wanted <= observed) if eligible else None,
                'best_support_rank': min(ranks) if eligible and ranks else None,
                'last_support_rank': max(ranks) if eligible and len(ranks) == len(wanted) else None,
                'membership_changed': set(original) != observed,
                'order_changed_same_members': set(original) == observed and original != row['ranked_ids'],
                'overlap_jaccard': len(set(original) & observed) / max(len(set(original) | observed), 1),
                'n_le_k': row['candidate_count'] <= row['k'],
                'single_or_zero_history_prototype': row['unique_history_speakers'] <= 1,
                'matching_documents': row['matching_documents'],
                'query_has_history_match': row['matching_documents'] > 0}
        key = (row['analysis'], row['text'], row['boost'], row['k'], row['threshold'])
        groups[key].append(item)
    output = []
    if set(groups) != expected_grid:
        raise ValueError('Every predeclared retrieval grid cell must be reported')
    for (analysis, text, boost, k, threshold), items in sorted(groups.items()):
        if len(items) != 379 or {r['id'] for r in items} != set(case_by_id):
            raise ValueError('Every retrieval grid cell requires all379 cases')
        result = {'analysis': analysis, 'text': text, 'boost': boost, 'k': k, 'threshold': threshold,
                  'n': len(items), 'evidence_eligible_n': sum(r['eligible'] for r in items),
                  'new_QA_outcomes': False, 'delivery_was_not_simulated': True}
        result['rank_comparison_reference'] = 'bm25_top5' if text == 'neutral' else 'speaker_bm25_top5'
        for metric in ['recall', 'all_support', 'best_support_rank', 'last_support_rank', 'overlap_jaccard']:
            values = [r[metric] for r in items if r[metric] is not None]
            result[metric] = sum(values) / len(values) if values else None
            result[metric + '_n'] = len(values)
        for metric in ['membership_changed', 'order_changed_same_members', 'n_le_k',
                       'single_or_zero_history_prototype', 'query_has_history_match']:
            result[metric + '_count'] = sum(r[metric] for r in items)
        result['matching_documents_total'] = sum(r['matching_documents'] for r in items)
        output.append(result)
    return output


def transcript_summary(cases, producers):
    vox = [c for c in cases if c['dataset'] == 'voxmem']
    indexed = {(r['id'], r['method']): r for r in producers if r['dataset'] == 'voxmem'}
    result = []
    for method in ['bm25', 'prompt_bm25', 'lora_bm25']:
        values = []
        for c in vox:
            prediction = indexed[(c['id'], method)]
            raw = indexed[(c['id'], 'bm25')]['query_after_correction']
            if not isinstance(raw, str):
                raise ValueError('Raw query acquisition absent')
            events = [e for e in prediction['trace'] if e['role'] in {'prompt_corrector', 'corrector'}]
            text = raw if method == 'bm25' else (events[0].get('raw') if len(events) == 1 else None)
            missing = not isinstance(text, str) or (method != 'bm25' and not text.strip())
            # Missing model text is scored as all deletions and separately counted,
            # not represented as an observed generated transcript.
            hypothesis = '' if missing else text.strip()
            reference = c['gold']['reference_query']
            before = edit_counts(reference, raw)
            after = edit_counts(reference, hypothesis)
            values.append({'before': before, 'after': after, 'missing': missing,
                           'unchanged': edit_counts(raw, hypothesis)['word_errors'] == 0 if not missing else False})
        nwords = sum(r['after']['reference_words'] for r in values)
        raw_perfect = sum(r['before']['word_errors'] == 0 for r in values)
        result.append({'method': method, 'n': len(values), 'reference_words': nwords,
                       'word_errors': sum(r['after']['word_errors'] for r in values),
                       'micro_wer': sum(r['after']['word_errors'] for r in values) / max(nwords, 1),
                       'missing_text_scored_as_deletions': sum(r['missing'] for r in values),
                       'normalized_unchanged': sum(r['unchanged'] for r in values),
                       'error_reducing': sum(r['after']['word_errors'] < r['before']['word_errors'] for r in values),
                       'error_increasing': sum(r['after']['word_errors'] > r['before']['word_errors'] for r in values),
                       'equal_error_count': sum(r['after']['word_errors'] == r['before']['word_errors'] for r in values),
                       'raw_perfect_n': raw_perfect,
                       'raw_perfect_damaged': sum(r['before']['word_errors'] == 0 and r['after']['word_errors'] > 0 for r in values),
                       'reference_used_only_after_generation': True})
    return result


def validate_ami_lineage(config):
    from .public_jobs import selected_adapter, pairs_paths
    from .public_lora import TASK
    root = Path(config['results_root'])
    folder = root / 'public_lora_correction'
    contract = load(folder / 'contract.json')
    test = rows(pairs_paths(config)['test'])
    checkpoint = Path(selected_adapter(config))
    parent = load(root / 'public_lora_eval/contract.json')
    if contract['rows'] != test or contract['origin'] != 'actual_run' or contract['task'] != TASK or contract['backend'] != parent['backend']:
        raise ValueError('Held-out AMI contract or selected adapter lineage changed')
    if Path(contract['backend']['adapter_path']).resolve() != checkpoint.resolve():
        raise ValueError('AMI evaluation did not use the development-selected adapter')
    expected = {r['id']: r for r in test}
    predictions = rows(folder / 'predictions.jsonl')
    identities = {(r['id'], r['method']) for r in predictions}
    if len(test) != 48 or len(expected) != 48 or len(predictions) != 96 or len(identities) != 96 or identities != {(i, m) for i in expected for m in ['prompt', 'lora']}:
        raise ValueError('Both AMI methods require the same48 held-out IDs')
    for row in predictions:
        source = expected[row['id']]
        if row['origin'] != 'actual_run' or row['person_id'] != source['person_id']:
            raise ValueError('AMI result identity/provenance changed')
        if row['before'] != edit_counts(source['reference_text'], source['asr_text']) or row['after'] != edit_counts(source['reference_text'], row['text']):
            raise ValueError('AMI saved errors differ from actual ASR/reference/generated text')
    paths = [folder / 'contract.json', folder / 'predictions.jsonl', Path(pairs_paths(config)['test']),
             Path(config['lora_output']) / 'best.json', Path(config['lora_output']) / 'complete.json',
             checkpoint / 'contract.json', checkpoint / 'training_state.json', checkpoint / 'complete.json',
             checkpoint / 'adapter_config.json']
    weights = list(checkpoint.glob('adapter_model.*'))
    if len(weights) != 1:
        raise ValueError('Exactly one saved selected adapter weight file required')
    paths += weights
    changed = {method: sum(edit_counts(expected[r['id']]['asr_text'], r['text'])['word_errors'] != 0 for r in predictions if r['method'] == method) for method in ['prompt', 'lora']}
    return predictions, {str(p): digest(p) for p in paths}, changed


def ami_summary(predictions):
    result = []
    for method in ['prompt', 'lora']:
        all_items = [r for r in predictions if r['method'] == method]
        if len(all_items) != 48 or len({r['id'] for r in all_items}) != 48:
            raise ValueError('Full48 AMI held-out clips per method required')
        for person in [None] + sorted({r['person_id'] for r in all_items}):
            items = all_items if person is None else [r for r in all_items if r['person_id'] == person]
            words = sum(r['before']['reference_words'] for r in items)
            result.append({'method': method, 'person_id': person, 'n': len(items),
                           'people': len({r['person_id'] for r in items}),
                           'reference_words': words,
                           'raw_word_errors': sum(r['before']['word_errors'] for r in items),
                           'corrected_word_errors': sum(r['after']['word_errors'] for r in items),
                           'raw_micro_wer': sum(r['before']['word_errors'] for r in items) / max(words, 1),
                           'corrected_micro_wer': sum(r['after']['word_errors'] for r in items) / max(words, 1),
                           'failures': sum(bool(r['error']) for r in items),
                           'empty_outputs': sum(not r['text'].strip() for r in items),
                           'error_reducing': sum(r['after']['word_errors'] < r['before']['word_errors'] for r in items),
                           'error_increasing': sum(r['after']['word_errors'] > r['before']['word_errors'] for r in items),
                           'equal_error_count': sum(r['after']['word_errors'] == r['before']['word_errors'] for r in items),
                           'raw_perfect_n': sum(r['before']['word_errors'] == 0 for r in items),
                           'raw_perfect_damaged': sum(r['before']['word_errors'] == 0 and r['after']['word_errors'] > 0 for r in items),
                           'independent_people_bootstrap': False})
    return result


def delivery_summary(cases, predictions):
    indexed = {(c['dataset'], c['id']): c for c in cases}
    groups = defaultdict(list)
    for prediction in predictions:
        if prediction['method'] not in {'bm25', 'no_history', 'recent', 'full_budget'}:
            continue
        case = indexed[(prediction['dataset'], prediction['id'])]
        event = next((e for e in prediction['trace'] if e['role'] == 'reader'), None)
        payload = json.loads(event['messages'][1]['content']) if event else None
        _, ordering = chronological(case['documents'])
        groups[(prediction['dataset'], prediction['method'])].append({
            'ranked': len(prediction['ranked_ids']), 'delivered': len(prediction['selected_ids']),
            'truncated': bool(prediction['truncated_ids']), 'reader_input_tokens': event.get('input_tokens') if event else None,
            'delivered_character_count': sum(len(d['text']) for d in payload['history']) if payload else None,
            'ordering': ordering, 'has_reader_trace': event is not None})
    result = []
    for (dataset, method), items in sorted(groups.items()):
        row = {'dataset': dataset, 'method': method, 'n': len(items),
               'reader_traces': sum(r['has_reader_trace'] for r in items),
               'with_prefix_truncation': sum(r['truncated'] for r in items),
               'publisher_timestamp_order_cases': sum(r['ordering'] == 'publisher_timestamp' for r in items),
               'published_order_fallback_cases': sum(r['ordering'] == 'published_input_order_no_parsed_time' for r in items),
               'ordering_used_for_ranking': method in {'recent', 'full_budget'}}
        for key in ['ranked', 'delivered', 'reader_input_tokens', 'delivered_character_count']:
            values = [r[key] for r in items if r[key] is not None]
            row[key + '_mean'] = sum(values) / len(values) if values else None
            row[key + '_n'] = len(values)
        result.append(row)
    return result


def rewrite_outcome_crosstabs(cases, predictions):
    vox = [c for c in cases if c['dataset'] == 'voxmem']
    indexed = {(r['id'], r['method']): r for r in predictions if r['dataset'] == 'voxmem'}
    result = []
    direction = lambda x: 'better' if x < 0 else ('worse' if x > 0 else 'same')
    for method in ['prompt_bm25', 'lora_bm25']:
        counts = defaultdict(int)
        for c in vox:
            baseline = indexed[(c['id'], 'bm25')]
            prediction = indexed[(c['id'], method)]
            raw = baseline['query_after_correction']
            events = [e for e in prediction['trace'] if e['role'] in {'prompt_corrector', 'corrector'}]
            text = events[0].get('raw') if len(events) == 1 else None
            missing = not isinstance(text, str) or not text.strip()
            before = edit_counts(c['gold']['reference_query'], raw)['word_errors']
            after = edit_counts(c['gold']['reference_query'], '' if missing else text.strip())['word_errors']
            wer_direction = 'missing' if missing else direction(after - before)
            a, b = score(c, prediction), score(c, baseline)
            qa_direction = direction(b['token_f1_proxy'] - a['token_f1_proxy'])
            stratum = 'refusal' if c['gold']['expected_abstention'] else 'answerable'
            counts[(stratum, wer_direction, qa_direction, prediction['ranked_ids'] != baseline['ranked_ids'])] += 1
        for stratum in ['answerable', 'refusal']:
            for wer_direction in ['better', 'same', 'worse', 'missing']:
                for qa_direction in ['better', 'same', 'worse']:
                    for rank_changed in [False, True]:
                        result.append({'method': method, 'stratum': stratum, 'wer_direction': wer_direction,
                                       'qa_proxy_direction': qa_direction, 'ranked_order_changed': rank_changed,
                                       'n': counts[(stratum, wer_direction, qa_direction, rank_changed)],
                                       'descriptive_posthoc_not_routing_or_causal_evidence': True})
    return result


def packing_summary(inputs, predictions):
    base = {(r['id'], r['method']): r for r in predictions if r['dataset'] == 'voxmem'}
    references = {ARMS[0]: 'bm25', ARMS[1]: 'prompt_bm25',
                  ARMS[2]: 'speaker_bm25', ARMS[3]: 'bm25'}
    result = []
    for method in ARMS:
        items = [r for r in inputs if r['method'] == method]
        available = [r for r in items if r['messages'] is not None]
        result.append({'method': method, 'reference_arm': references[method], 'n': len(items),
                       'prerequisite_failures': len(items) - len(available),
                       'ordered_ranks_changed': sum(r['ranked_ids'] != base[(r['id'], references[method])]['ranked_ids'] for r in available),
                       'delivered_ids_changed': sum(r['selected_ids'] != base[(r['id'], references[method])]['selected_ids'] for r in available),
                       'prefix_truncations_changed': sum(r['truncated_ids'] != base[(r['id'], references[method])]['truncated_ids'] for r in available),
                       'prepared_visible_input_not_a_QA_outcome': True})
    return result


def validate_actual_run(destination, contract, inputs):
    destination = Path(destination)
    folder = destination / 'actual_run'
    completed = load(folder / 'complete.json')
    receipt = load(destination / 'scheduler_receipt.json')
    runtime = load(folder / 'contract.json')
    if receipt['state'] != 'COMPLETED' or receipt['exit_code'] != '0:0' or completed['outputs'] != 1516 or completed.get('actual_run') is not True:
        raise ValueError('Incomplete supplemental output cannot become a full ablation table')
    number = receipt['job_id'].split(';')[0]
    if number != completed['slurm_job_id'] or number != runtime['slurm_job_id'] or receipt['job_id'] != runtime['ledger_slurm_id']:
        raise ValueError('Supplemental receipt/runtime/output job differs')
    if runtime['prepared_sha256'] != digest(destination / 'prepared.json') or runtime['input_manifest_sha256'] != contract['inputs_sha256']:
        raise ValueError('Actual run was not bound to this sealed preparation')
    if runtime['origin'] != 'actual_run' or runtime['parent_main_backend'] != runtime_binding(runtime['backend'], contract):
        raise ValueError('Actual runtime differs from the original reader')
    jobs = [j for j in load('results/bscc/budget.json')['jobs'] if j.get('slurm_id') == receipt['job_id']]
    if len(jobs) != 1 or jobs[0]['status'] != 'accounted' or jobs[0]['scheduler_receipt'] != receipt or jobs[0]['prepared_sha256'] != runtime['prepared_sha256']:
        raise ValueError('Actual run lacks matching accounted ledger evidence')
    witness = load(folder / 'kernel_witness.json')
    if witness.get('passed') is not True or witness.get('actual_run') is not True or witness['slurm_job_id'] != number:
        raise ValueError('Matching actual GPU witness missing')
    predictions = rows(folder / 'predictions.jsonl')
    indexed = {(r['dataset'], r['id'], r['method']): r for r in inputs}
    if len(predictions) != len(indexed) or len({(r['dataset'], r['id'], r['method']) for r in predictions}) != len(predictions):
        raise ValueError('Missing/duplicate supplemental rows')
    for prediction in predictions:
        key = (prediction['dataset'], prediction['id'], prediction['method'])
        if key not in indexed or prediction['evidence_origin'] != 'actual_run' or prediction['slurm_job_id'] != number:
            raise ValueError('Foreign or unproven supplemental row')
        source = indexed[key]
        if any(prediction[k] != source[k] for k in ['ranked_ids', 'selected_ids', 'truncated_ids', 'query_after_correction', 'input_tokens']):
            raise ValueError('Generated row differs from the sealed intervention')
        if source['messages'] is None:
            if prediction['model_call_performed'] or prediction['trace'] or prediction['error'] != source['prerequisite_error']:
                raise ValueError('Prerequisite failure invented a model call')
            answer = {'answer': '', 'abstained': False, 'citations': []}
        else:
            if not prediction['model_call_performed'] or len(prediction['trace']) != 1:
                raise ValueError('Actual model call trace missing')
            event = prediction['trace'][0]
            if event['role'] != 'reader' or event['messages'] != source['messages'] or not isinstance(event['raw'], str):
                raise ValueError('Actual reader message differs from the sealed intervention')
            answer, error = parse_response(event['raw'])
            if prediction['error'] != error:
                raise ValueError('Saved response error differs from fixed parser')
        if any(prediction[k] != answer[k] for k in ['answer', 'abstained', 'citations']):
            raise ValueError('Saved answer differs from actual decoded response')
    sealed_anchors = load(destination / 'anchors.json')
    observed_anchors = load(folder / 'anchors_observed.json')
    if len(observed_anchors) != 32:
        raise ValueError('All32 frozen stability probes required')
    for source, observed in zip(sealed_anchors, observed_anchors):
        if any(observed[k] != v for k, v in source.items()):
            raise ValueError('Stability anchor source differs from sealed manifest')
        if observed['actual_model_call'] != (source['messages'] is not None) or observed['raw_equal'] != (observed['observed_raw'] == source['raw']):
            raise ValueError('Incorrect anchor stability accounting')
    stability = load(folder / 'anchor_stability.json')
    expected_clean = all(a['raw_equal'] and a['actual_model_call'] for a in observed_anchors)
    if stability['clean_mechanism_attribution_allowed'] != expected_clean or stability['raw_discordances'] != sum(not a['raw_equal'] for a in observed_anchors):
        raise ValueError('Anchor stability summary differs from raw probes')
    return predictions, stability, observed_anchors


def analyze(config_path, destination, allow_incomplete=False):
    from .public_jobs import selected_cases
    from .public_finalize import compare
    config = load(config_path)
    root = Path(config['results_root'])
    destination = Path(destination)
    contract, inputs = validate_prepared(destination)
    if contract['config'] != config:
        raise ValueError('Scoring config differs from generation')
    # Re-run the population/base/adapter checks; this performs no new inference.
    compare(config)
    cases = list(selected_cases(config))
    case_map = {(c['dataset'], c['id']): c for c in cases}
    producers = []
    hashes = {}
    for stage in ['public_main', 'public_controls', 'public_lora_eval']:
        path = root / stage / 'predictions.jsonl'
        hashes[str(path)] = digest(path)
        producers.extend(rows(path))
    extras_path = destination / 'actual_run/predictions.jsonl'
    extra_finished = (destination / 'actual_run/complete.json').exists() and (destination / 'scheduler_receipt.json').exists()
    extras, stability, observed_anchors = [], {'clean_mechanism_attribution_allowed': False, 'status': 'not_completed'}, []
    if extra_finished:
        extras, stability, observed_anchors = validate_actual_run(destination, contract, inputs)
        hashes[str(extras_path)] = digest(extras_path)
    elif not allow_incomplete:
        raise ValueError('Supplement incomplete; use explicit producer-only analysis, never a full ablation table')
    producers.extend(extras)
    scored = [score(case_map[(r['dataset'], r['id'])], r) for r in producers]
    contrasts = []
    definitions = [
        ('correction_without_speakers', {'prompt_bm25': 1, 'bm25': -1}),
        ('correction_with_speakers', {'prompt_speaker': 1, 'speaker_bm25': -1}),
        ('speaker_without_correction', {'speaker_bm25': 1, 'bm25': -1}),
        ('speaker_with_correction', {'prompt_speaker': 1, 'prompt_bm25': -1}),
        ('correction_by_speaker_interaction', {'prompt_speaker': 1, 'speaker_bm25': -1, 'prompt_bm25': -1, 'bm25': 1}),
        ('correction_rank_effect_raw_reader', {'retrieval_only_correction': 1, 'bm25': -1}),
        ('correction_rank_effect_corrected_reader', {'prompt_bm25': 1, 'query_only_correction': -1}),
        ('correction_wording_effect_raw_rank', {'query_only_correction': 1, 'bm25': -1}),
        ('correction_wording_effect_corrected_rank', {'prompt_bm25': 1, 'retrieval_only_correction': -1}),
        ('correction_rank_by_wording_interaction', {'prompt_bm25': 1, 'retrieval_only_correction': -1, 'query_only_correction': -1, 'bm25': 1}),
        ('speaker_rank_effect_neutral_reader', {'speaker_ranking_only': 1, 'bm25': -1}),
        ('speaker_rank_effect_tagged_reader', {'speaker_bm25': 1, 'speaker_presentation_only': -1}),
        ('speaker_presentation_effect_neutral_rank', {'speaker_presentation_only': 1, 'bm25': -1}),
        ('speaker_presentation_effect_speaker_rank', {'speaker_bm25': 1, 'speaker_ranking_only': -1}),
        ('speaker_rank_by_presentation_interaction', {'speaker_bm25': 1, 'speaker_ranking_only': -1, 'speaker_presentation_only': -1, 'bm25': 1}),
        ('lora_vs_prompt_without_speakers', {'lora_bm25': 1, 'prompt_bm25': -1}),
        ('lora_vs_prompt_with_speakers', {'lora_speaker': 1, 'prompt_speaker': -1}),
        ('lora_vs_raw_without_speakers', {'lora_bm25': 1, 'bm25': -1}),
        ('lora_vs_raw_with_speakers', {'lora_speaker': 1, 'speaker_bm25': -1}),
    ]
    unrun_contrasts = []
    available_methods = {r['method'] for r in scored}
    for name, coefficients in definitions:
        if not set(coefficients) <= available_methods:
            unrun_contrasts.append(name)
            continue
        for refusal in [False, True]:
            result = paired_contrast(scored, coefficients, 'voxmem', refusal, name)
            if result:
                contrasts.append(result)
    for dataset in config['datasets']:
        for baseline in config['controls']:
            for refusal in [False, True]:
                result = paired_contrast(scored, {'bm25': 1, baseline: -1}, dataset, refusal, 'bm25_vs_' + baseline)
                if result:
                    contrasts.append(result)
    anchor_differences = []
    for anchor in observed_anchors:
        answer, error = parse_response(anchor['observed_raw'])
        observed = {**anchor['original_prediction'], **answer, 'error': error}
        c = case_map[('voxmem', anchor['id'])]
        before, after = score(c, anchor['original_prediction']), score(c, observed)
        anchor_differences.append({'id': anchor['id'], 'method': anchor['method'], 'raw_equal': anchor['raw_equal'],
                                   'parsed_answer_equal': all(observed.get(k) == anchor['original_prediction'].get(k) for k in ['answer', 'abstained', 'citations', 'error']),
                                   'reference_em_delta': after['reference_em'] - before['reference_em'],
                                   'token_f1_delta': after['token_f1_proxy'] - before['token_f1_proxy'],
                                   'actual_model_call': anchor['actual_model_call']})
    result = {'scope': 'real_native_public_benchmark_automatic_metrics',
              'actual_80_phone_calls': 0, 'official_semantic_judge_accuracy': False,
              'source_prediction_sha256': hashes,
              'prepared_sha256': digest(destination / 'prepared.json'),
              'reviewer_plan_sha256': contract['reviewer_plan_sha256'],
              'all_failures_retained': True, 'extra_outputs': len(extras),
              'supplement_complete_and_accounted': extra_finished,
              'unrun_contrasts': unrun_contrasts,
              'analysis_code_sha256': digest(__file__),
              'anchor_stability': stability, 'anchor_differences': anchor_differences,
              'clean_cross_stage_mechanism_attribution_allowed': stability['clean_mechanism_attribution_allowed'],
              'levels': arm_levels(scored), 'paired_contrasts': contrasts,
              'retrieval_only': retrieval_summary(cases, rows(destination / 'ranking.jsonl'), producers),
              'query_transcript_diagnostics': transcript_summary(cases, producers),
              'rewrite_vs_QA_and_rank_crosstabs': rewrite_outcome_crosstabs(cases, producers),
              'control_delivery_and_ordering': delivery_summary(cases, producers),
              'intervention_packing': packing_summary(inputs, producers),
              'ami_transcript_diagnostics': [],
              'statistical_scope': 'single_seed_descriptive_pointwise_group_intervals_no_confirmatory_claim',
              'timing_scope': 'offline_shared_batch_not_telephone_latency'}
    ami_predictions, ami_hashes, changed = validate_ami_lineage(config)
    result['ami_transcript_diagnostics'] = ami_summary(ami_predictions)
    result['source_prediction_sha256'].update(ami_hashes)
    result['ami_transcripts_changed'] = changed
    save(destination / 'analysis.json', result)
    save(destination / 'per_item_scores.json', scored)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='neurips_20261111/configs/public_batched_v3.json')
    parser.add_argument('--output', default='results/public_ablation_v1')
    parser.add_argument('--allow-incomplete-supplement', action='store_true')
    args = parser.parse_args()
    result = analyze(args.config, args.output, args.allow_incomplete_supplement)
    print(json.dumps({k: v for k, v in result.items() if k not in {'levels', 'paired_contrasts', 'retrieval_only', 'anchor_differences'}}, indent=2))


if __name__ == '__main__':
    main()
