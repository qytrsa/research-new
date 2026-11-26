"""Gold-free temporal lookup control; no model or external service.

Inputs are system-visible inventory and an observed (possibly corrected) ASR
identifier. Never pass annotation gold, admissibility or intervention labels.
This helper does not measure the full ASR/correction/lookup processing clock.
"""
from datetime import datetime


def latest_lookup(sources, identity, prior_call_id, binding_field, observed_hint, answer_field):
    if not observed_hint or observed_hint == 'UNKNOWN':
        return {'abstained': True, 'reason': 'unresolved_identifier', 'predicted_entities': {}, 'cited_supports': []}
    candidates = []
    for rid, source in sources.items():
        if source.get('source_kind', 'memory') != 'memory' or source.get('identity') != identity or source.get('call_id') != prior_call_id:
            continue
        fields = source.get('entities', {})
        if fields.get(binding_field) != observed_hint or answer_field not in fields:
            continue
        timestamp = datetime.fromisoformat(source['event_time'].replace('Z', '+00:00'))
        if timestamp.tzinfo is None:
            raise ValueError('Lookup requires timezone-aware timestamps')
        candidates.append((timestamp, rid, source))
    if not candidates:
        return {'abstained': True, 'reason': 'unmatched_identifier', 'predicted_entities': {}, 'cited_supports': []}
    latest_time = max(item[0] for item in candidates)
    latest = [item for item in candidates if item[0] == latest_time]
    values = {item[2]['entities'][answer_field] for item in latest}
    if len(values) != 1:
        return {'abstained': True, 'reason': 'ambiguous_latest_value', 'predicted_entities': {}, 'cited_supports': []}
    _, rid, source = min(latest, key=lambda item: item[1])
    value = source['entities'][answer_field]
    return {'abstained': False, 'reason': 'visible_latest', 'predicted_entities': {answer_field: value},
            'cited_supports': [{'record_id': rid, 'field': answer_field, 'value': value, 'event_time': source['event_time']}]}
