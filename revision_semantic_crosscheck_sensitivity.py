"""Post-hoc descriptions of the frozen automatic crosscheck; no inference or truth labels.

Origin rows are 100 unique sampled requests. Shared response requests can map to
several reader cells; paired coverage uses those memberships, never treats them
as independent samples, and cancels a shared unresolved label algebraically.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
import hashlib
import json
from pathlib import Path


def read_rows(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s]


def unique(records, key):
    result = {}
    for row in records:
        value = key(row)
        if value in result:
            raise ValueError('Duplicate identity')
        result[value] = row
    return result


def describe(records):
    n = len(records)
    comparable = [r for r in records if r['primary_judge'] is not None and r['blind_automatic_audit'] is not None]
    agreement = sum(r['primary_judge'] == r['blind_automatic_audit'] for r in comparable)
    return {'n': n, 'primary_positive': sum(r['primary_judge'] is True for r in records),
            'crosscheck_positive': sum(r['blind_automatic_audit'] is True for r in records),
            'comparable_n': len(comparable), 'agree_n': agreement,
            'disagree_n': len(comparable)-agreement, 'unresolved_n': n-len(comparable),
            'full_n_agreement_lower': agreement/n if n else None,
            'full_n_agreement_upper': (agreement+n-len(comparable))/n if n else None,
            'not_accuracy': True}


def linear_completion_bounds(terms, labels):
    """One binary completion variable per unique request (not per membership)."""
    coefficients = Counter()
    for request_id, coefficient in terms:
        coefficients[request_id] += coefficient
    lower = upper = 0
    for request_id, coefficient in coefficients.items():
        value = labels[request_id]
        if value is not None and type(value) is not bool:
            raise ValueError('Binary annotation or unresolved required')
        if value is None:
            lower += min(0, coefficient)
            upper += max(0, coefficient)
        else:
            lower += coefficient*value
            upper += coefficient*value
    return [lower, upper]


def analyze(origins, items, comparisons, mapping):
    by_origin = unique(origins, lambda r: r['request_id'])
    by_item = unique(items, lambda r: r['request_id'])
    by_comparison = unique(comparisons, lambda r: r['request_id'])
    if not by_origin or set(by_origin) != set(by_item) or set(by_origin) != set(by_comparison):
        raise ValueError('Exact identical sample request sets required')
    cells = unique(mapping, lambda r: tuple(r[k] for k in ('model','id','mode','arm')))
    for r in comparisons:
        for key in ('primary_judge','blind_automatic_audit'):
            if r[key] is not None and type(r[key]) is not bool:
                raise ValueError('Binary annotation or unresolved required')
    origin_details = []
    for rid, origin in by_origin.items():
        key = tuple(origin[k] for k in ('model','id','mode','arm'))
        if key not in cells or cells[key] != origin:
            raise ValueError('Sample origin differs from full frozen mapping')
        user = [m for m in by_item[rid]['messages'] if m['role']=='user']
        if len(user) != 1:
            raise ValueError('Unique exact request body required')
        body = json.loads(user[0]['content'])
        answer_type = body['expected_answer_type']
        origin_details.append({**origin, **by_comparison[rid], 'answer_type': answer_type})
    grouped = []
    # Include empty condition/stratum cells to make sparse sampling visible.
    dimensions = [('condition_stratum', ('model','mode','arm','stratum')),
                  ('condition_subtype', ('model','mode','arm','stratum','evidence_type')),
                  ('condition_answer_type', ('model','mode','arm','stratum','answer_type'))]
    for grouping, keys in dimensions:
        groups = defaultdict(list)
        for r in origin_details:
            groups[tuple(r[k] for k in keys)].append(r)
        if grouping == 'condition_stratum':
            for key in product(('small','strong'),('free','json'),('p00','p11'),('answerable','refusal')):
                groups.setdefault(key, [])
        for key, records in sorted(groups.items(), key=lambda kv:repr(kv[0])):
            grouped.append({'grouping':grouping, **dict(zip(keys,key)), **describe(records)})
    paired = []
    primary = {r['request_id']:r['primary_judge'] for r in comparisons}
    cross = {r['request_id']:r['blind_automatic_audit'] for r in comparisons}
    for model, mode, stratum in product(('small','strong'),('free','json'),('answerable','refusal')):
        pairs = []
        for (m, ident, d, arm), r in cells.items():
            other = cells.get((m, ident, d, 'p11'))
            if (m,d,r['stratum'],arm) != (model,mode,stratum,'p00') or other is None:
                continue
            if other['stratum'] != stratum:
                raise ValueError('Paired stratum drift')
            if r['request_id'] in by_origin and other['request_id'] in by_origin:
                pairs.append((r['request_id'],other['request_id']))
        terms = [(rid, sign) for a,b in pairs for rid,sign in ((b,1),(a,-1))]
        pl,pu = linear_completion_bounds(terms,primary)
        cl,cu = linear_completion_bounds(terms,cross)
        n=len(pairs)
        paired.append({'model':model,'mode':mode,'stratum':stratum,'paired_questions':n,
            'identical_request_pairs':sum(a==b for a,b in pairs),
            'nonidentical_request_pairs':sum(a!=b for a,b in pairs),
            'unique_requests':len({rid for pair in pairs for rid in pair}),
            'pairs_with_unresolved_crosscheck':sum(cross[a] is None or cross[b] is None for a,b in pairs),
            'primary_p11_minus_p00_bounds':[pl/n,pu/n] if n else None,
            'crosscheck_p11_minus_p00_bounds':[cl/n,cu/n] if n else None,
            'primary_minus_crosscheck_contrast_bounds':[(pl-cu)/n,(pu-cl)/n] if n else None,
            'identification_bounds_not_ci':True})
    return {'complete':True,'posthoc':True,'model_calls':0,'human_validation':False,
        'neither_annotator_ground_truth':True,'origin_unique_requests':len(origins),
        'overall':describe(origin_details),'origin_groups':grouped,'paired_coverage':paired,
        'paired_memberships_not_independent_samples':True,
        'sampling_note':'Frozen stratified unique-request sample; origins and deduplicated cell memberships differ.',
        'condition_error_balance_validated':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample',required=True,type=Path)
    parser.add_argument('--analysis',required=True,type=Path)
    parser.add_argument('--export',required=True,type=Path)
    parser.add_argument('--destination',required=True,type=Path)
    a=parser.parse_args()
    if a.destination.exists():
        raise ValueError('New sensitivity output required')
    paths=[a.sample/'private_sample_mapping.jsonl',a.sample/'blind_audit_items.jsonl',
           a.analysis/'automatic_audit_comparisons.jsonl',a.export/'private_condition_mapping.jsonl']
    records=[read_rows(p) for p in paths]
    if [len(r) for r in records] != [100,100,100,3032]:
        raise ValueError('Exact completed frozen study required')
    report=analyze(*records)
    report['source_sha256']={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    report['analysis_code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    a.destination.mkdir(parents=True)
    (a.destination/'summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('complete','origin_unique_requests','model_calls','condition_error_balance_validated')}))


if __name__=='__main__':
    main()
