import json
import math
from collections import defaultdict
from pathlib import Path


def edit_distance(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (x != y)))
        previous = row
    return previous[-1]


def wer(reference, hypothesis):
    r, h = reference.lower().split(), hypothesis.lower().split()
    if not r:
        raise ValueError("WER undefined for empty reference")
    return edit_distance(r, h) / len(r)


def wilson(successes, n, z=1.959963984540054):
    if n == 0:
        return [None, None]
    p, d = successes / n, 1 + z*z/n
    center = (p + z*z/(2*n))/d
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
    return [max(0., center-half), min(1., center+half)]


def recall(ranked, relevant, k):
    if not relevant:
        raise ValueError("Empty ground truth")
    return len(set(ranked[:k]) & set(relevant)) / len(set(relevant))


def percentile(values, q):
    if not values:
        return None
    x = sorted(values)
    p = (len(x) - 1) * q
    low = int(p)
    return x[low] + (x[min(low+1, len(x)-1)] - x[low]) * (p-low)


def role_decision(delta_completion, delta_first_packet_ms):
    if delta_completion is None or delta_first_packet_ms is None:
        return "insufficient_evidence"
    return "not_worthwhile" if delta_completion < .05 and delta_first_packet_ms > 400 else "threshold_not_rejected"


def read_jsonl(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate_rankings(examples, rankings):
    if len({e['id'] for e in examples}) != len(examples):
        raise ValueError("Duplicate example ids")
    if set(rankings) != {e['id'] for e in examples}:
        raise ValueError("Prediction ids must exactly match examples")
    groups, details = defaultdict(list), []
    for e in examples:
        ranked = rankings[e['id']]
        if len(set(ranked)) != len(ranked):
            raise ValueError("Duplicate predictions inflate ranking")
        row = {"id": e['id'], "quality": e.get('quality', 'unspecified'),
               "recall5": recall(ranked, e['relevant_ids'], 5),
               "recall10": recall(ranked, e['relevant_ids'], 10)}
        row['hit5'] = bool(set(ranked[:5]) & set(e['relevant_ids']))
        if 'reference' in e and 'asr_text' in e and e.get('transcript_source') == 'asr':
            row['wer'] = wer(e['reference'], e['asr_text'])
        # Error attribution requires an oracle-transcript run of the SAME retriever.
        row['error_source'] = 'not_attributed'
        details.append(row)
        groups[row['quality']].append(row)
    summary = {}
    for key, rows in groups.items():
        n = len(rows)
        summary[key] = {"n": n, "recall5": sum(r['recall5'] for r in rows)/n,
                        "recall10": sum(r['recall10'] for r in rows)/n,
                        "hit5_wilson": wilson(sum(r['hit5'] for r in rows), n)}
    return {"summary": summary, "details": details}


def attribute_error(asr_ranked, oracle_ranked, relevant, k=5):
    if set(asr_ranked[:k]) & set(relevant):
        return "success"
    return "asr_sensitive_failure" if set(oracle_ranked[:k]) & set(relevant) else "retrieval_failure_even_with_reference"
