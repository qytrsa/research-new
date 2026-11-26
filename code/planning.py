"""Observed pilot variance/cost gates. No synthetic precision claims."""
import math
import statistics
from collections import defaultdict
from .paired_audit import analyze,score,mean


def pilot_plan(rows,test_cases,mode='exploratory',half_width=.05,allow_fixtures=False,confirmation_procedure=None):
    if mode not in {'exploratory','confirmatory'} or half_width<=0:raise ValueError('Frozen analysis mode and positive precision required')
    analyze(rows,allow_fixtures,replicates=100)
    cells=defaultdict(dict)
    for r in rows:
        if r['case']['split']!='development':raise ValueError('Precision pilot must use development, not test')
        c=r['case']
        if c['eligible'] and c['task_type']=='prior_required':cells[c['episode_id']][c['audio'],c['history'],r['action']]=r
    groups=defaultdict(list)
    for block in cells.values():
        c=next(iter(block.values()))['case'];gains={(a,h):score(block[a,h,'correct'])['correct']-score(block[a,h,'base'])['correct'] for a in ['base','degraded'] for h in ['consistent','incorrect']}
        groups[c['group_id']].append((gains['degraded','incorrect'],gains['degraded','incorrect']-gains['degraded','consistent']-gains['base','incorrect']+gains['base','consistent']))
    required={};sd={};z=statistics.NormalDist().inv_cdf(1-.025/2) if mode=='confirmatory' else 1.96
    for i,name in enumerate(['G11','I']):
        values=[mean([x[i] for x in v]) for v in groups.values()];s=statistics.stdev(values) if len(values)>1 else None;sd[name]=s
        # Zero or tiny pilot population cannot justify a zero-sample confirmation.
        required[name]=math.ceil((z*s/half_width)**2) if s is not None and s>0 else None
    test_groups=len({c['group_id'] for c in test_cases if c['eligible'] and c['task_type']=='prior_required'})
    precision_estimated=all(n is not None for n in required.values());precision_met=precision_estimated and test_groups>=max(required.values())
    clocks=[r['processing_ms'] for r in rows if r['case']['eligible']]
    if any(t is None for t in clocks):raise ValueError('Measured full-path pilot timing required')
    expected_paths=len(test_cases)*2
    seconds=mean(clocks)*expected_paths/1000*1.25
    frozen=confirmation_procedure=='bonferroni_group_percentile_two_endpoints'
    return {'mode':mode,'scope':'software_fixture_only' if allow_fixtures else 'observed_development_pilot_planning_only','group_sd':sd,'required_group_approximation':required,
            'planned_test_groups':test_groups,'target_half_width':half_width,'precision_met':precision_met,'can_run':mode=='exploratory' or (precision_met and frozen),
            'estimated_main_seconds_with_25pct_margin':seconds,'confirmation_procedure_frozen':frozen,'submission_ready':False}


def confirmation_report(rows,procedure):
    if procedure!='bonferroni_group_percentile_two_endpoints':raise ValueError('Unknown or unfrozen claim procedure')
    analyze(rows,False,replicates=100)
    cells=defaultdict(dict)
    for r in rows:
        c=r['case']
        if c['eligible'] and c['task_type']=='prior_required':cells[c['episode_id']][c['audio'],c['history'],r['action']]=r
    groups=defaultdict(list)
    for block in cells.values():
        c=next(iter(block.values()))['case'];g={(a,h):score(block[a,h,'correct'])['correct']-score(block[a,h,'base'])['correct'] for a in ['base','degraded'] for h in ['consistent','incorrect']}
        groups[c['group_id']].append((g['degraded','incorrect'],g['degraded','incorrect']-g['degraded','consistent']-g['base','incorrect']+g['base','consistent']))
    from .paired_audit import bootstrap_groups
    intervals={name:bootstrap_groups([mean([v[i] for v in g]) for g in groups.values()],seed=42,replicates=10000,alpha=.025) for i,name in enumerate(['G11','I'])}
    return {'nominal_family_alpha':.05,'family':['G11','I'],'marginal_interval_level':.975,'method':procedure,'replicates':10000,'intervals':intervals,'bootstrap_nominal_not_finite_sample_guarantee':True,'research_claim_adjudicated':False}


def compare_adaptation(prompt,lora,allow_fixtures=False):
    analyze(prompt,allow_fixtures,replicates=100);analyze(lora,allow_fixtures,replicates=100)
    key=lambda r:(r['case']['episode_id'],r['case']['audio'],r['case']['history'],r['action'])
    a={key(r):r for r in prompt};b={key(r):r for r in lora}
    if set(a)!=set(b):raise ValueError('Prompt/LoRA paired populations differ')
    grouped=defaultdict(list)
    for k,r in a.items():
        s=b[k]
        if r['case']!=s['case'] or r['evidence_origin']!=s['evidence_origin']:raise ValueError('Adaptation comparison changed inputs/labels/origin')
        if k[-1]=='correct' and r['case']['eligible']:
            grouped[r['case']['group_id']].append(score(s)['correct']-score(r)['correct'])
    from .paired_audit import bootstrap_groups
    values=[mean(v) for v in grouped.values()]
    return {'scope':'software_fixture_only' if allow_fixtures else 'actual_paired_same_base_adapter_comparison','correction_answer_gain_lora_minus_prompt':mean(values),'group_bootstrap_95ci':bootstrap_groups(values),'groups':len(values),'same_base_identity_must_be_verified':True,'submission_ready':False}
