"""Train/dev/calibration-only selection, strong controls and separate strata."""
import copy
import random
from collections import defaultdict
from .paired_audit import score,mean,bootstrap_groups,percentile,analyze
from .dataset import validate_manifest

FEATURES=['asr_uncertainty','asr_confidence_missing','binding_unknown','history_conflict','retrieval_margin']


def scored(row):
    r=copy.deepcopy(row)
    r['action']='correct' if row['action'].endswith('correct') else 'base'
    return score(r)


def points(rows):
    pairs=defaultdict(dict)
    for r in rows:
        if r['action'] not in {'base','correct'}:continue
        c=r['case'];key=(c['episode_id'],c['audio'],c['history'])
        if r['action'] in pairs[key]:raise ValueError('Duplicate training action')
        pairs[key][r['action']]=r
    if not pairs or any(set(p)!={'base','correct'} for p in pairs.values()):raise ValueError('Complete observed pairs required')
    return list(pairs.values())


def weighted_value(values):
    groups=defaultdict(list)
    for group,value in values:groups[group].append(value)
    return mean([mean(v) for v in groups.values()])


def utility(row,cost_per_second):
    if row['processing_ms'] is None:raise ValueError('Measured full-path cost required for selector training')
    return scored(row)['correct']-cost_per_second*row['processing_ms']/1000


def decision(model,features):
    import math
    if len(features)!=len(FEATURES) or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in features):raise ValueError('Finite pre-correction features required')
    if model['kind']=='fixed':return model['action']
    if model['kind']=='random':return 'correct' if random.random()<model['probability'] else 'base'
    if model['kind']=='threshold':return 'correct' if features[0]>=model['uncertainty'] or (model['use_conflict'] and features[3]>0) else 'base'
    if model['kind']=='ridge':
        gain=model['coef'][0]+sum(w*(features[index]-mu)/sd for index,mu,sd,w in zip(model['indices'],model['means'],model['scales'],model['coef'][1:]))
        return 'correct' if gain>0 else 'base'
    raise ValueError('Unknown selection policy')


def frozen_selector(artifact,name,seed=42):
    model=artifact['policies'][name];rng=random.Random(seed)
    if model['kind']=='random':return lambda features:'correct' if rng.random()<model['probability'] else 'base'
    return lambda features:decision(model,features)


def fit_policies(train,development,calibration,cost_per_second=0.,allow_fixtures=False):
    import numpy as np
    if cost_per_second<0:raise ValueError('Nonnegative utility cost required')
    batches={'train':train,'development':development,'calibration':calibration};allcases=[];ids={};origins=set();backends=set()
    for split,rows in batches.items():
        if {r['case']['split'] for r in rows}!={split}:raise ValueError('Wrong selector fitting split; test is forbidden')
        analyze(rows,allow_fixtures,replicates=100)
        for r in rows:
            origins.add(r['evidence_origin']);backends.add(r['backend_config_id']);c=r['case'];key=(c['episode_id'],c['audio'],c['history'])
            if key not in ids:allcases.append(c);ids[key]=split
            elif ids[key]!=split:raise ValueError('Episode crosses splits')
    validate_manifest(allcases,False)
    if len(backends)!=1:raise ValueError('Frozen backend must match across fitting splits')
    runtime={__import__('json').dumps(r.get('runtime_metadata'),sort_keys=True) for rr in batches.values() for r in rr}
    if len(runtime)!=1:raise ValueError('Runtime/model versions changed across fitting splits')
    if origins!={'actual_run'} and not (allow_fixtures and origins=={'software_fixture'}):raise ValueError('Undeclared selector evidence')
    data={s:points(r) for s,r in batches.items()}
    # Only prior-required eligible training points support the primary selector.
    data={s:[p for p in pairs if p['base']['case']['eligible'] and p['base']['case']['task_type']=='prior_required'] for s,pairs in data.items()}
    if any(not v for v in data.values()):raise ValueError('Eligible paired groups required in all fitting splits')
    def value(model,pairs):
        return weighted_value([(p['base']['case']['group_id'],utility(p[decision(model,p['base']['features'])],cost_per_second)) for p in pairs])
    fixed=max(['base','correct'],key=lambda a:(value({'kind':'fixed','action':a},data['development']),a=='base'))
    policies={'base':{'kind':'fixed','action':'base'},'correct':{'kind':'fixed','action':'correct'},'development_fixed':{'kind':'fixed','action':fixed}}
    candidates=[{'kind':'threshold','uncertainty':u,'use_conflict':h} for u in [.2,.4,.6,.8] for h in [False,True]]
    policies['threshold']=max(candidates,key=lambda m:value(m,data['development']))
    groups=defaultdict(int)
    for p in data['train']:groups[p['base']['case']['group_id']]+=1
    weights=np.asarray([1/groups[p['base']['case']['group_id']] for p in data['train']],dtype=float);weights/=weights.sum()
    x=np.asarray([p['base']['features'] for p in data['train']],dtype=float)
    if x.shape[1]!=len(FEATURES) or not np.isfinite(x).all():raise ValueError('Invalid feature matrix')
    y=np.asarray([utility(p['correct'],cost_per_second)-utility(p['base'],cost_per_second) for p in data['train']])
    for name,indices in [('ridge',list(range(5))),('ridge_no_history',[0,1,2])]:
        z=x[:,indices];mu=np.average(z,axis=0,weights=weights);sd=np.sqrt(np.average((z-mu)**2,axis=0,weights=weights));sd=np.maximum(sd,1e-8)
        design=np.column_stack([np.ones(len(z)),(z-mu)/sd]);models=[]
        for alpha in [.1,1.,10.]:
            penalty=np.diag([0.]+[alpha]*len(indices));coef=np.linalg.solve(design.T@(weights[:,None]*design)+penalty,design.T@(weights*y))
            models.append({'kind':'ridge','indices':indices,'means':mu.tolist(),'scales':sd.tolist(),'coef':coef.tolist(),'alpha':alpha})
        policies[name]=max(models,key=lambda m:value(m,data['development']))
    probability=weighted_value([(p['base']['case']['group_id'],float(decision(policies['ridge'],p['base']['features'])=='correct')) for p in data['calibration']])
    policies['matched_random']={'kind':'random','probability':probability}
    return {'schema_version':1,'feature_names':FEATURES,'cost_per_second':cost_per_second,'policies':policies,'evidence_origin':next(iter(origins)),
            'fitting_splits':{s:{'groups':sorted({r['case']['group_id'] for r in rr}),'people':sorted({r['case']['identity'] for r in rr})} for s,rr in batches.items()},
            'excluded_episode_ids':sorted({c['episode_id'] for c in allcases}),
            'excluded_dependency_ids':sorted({d for c in allcases for d in c.get('dependency_ids',[])}),
            'excluded_audio_ids':sorted({c['audio_input_id'] for c in allcases}),
            'backend_config_id':next(iter(backends)),
            'runtime_metadata':train[0].get('runtime_metadata'),
            'test_used_for_fitting':False,'random_seed':42,'submission_ready':False}


def check_policy_test(artifact,cases,backend_config_id,evidence_origin):
    groups={g for s in artifact['fitting_splits'].values() for g in s['groups']};people={p for s in artifact['fitting_splits'].values() for p in s['people']}
    if any(c['split']!='test' or c['group_id'] in groups or c['identity'] in people for c in cases):raise ValueError('Frozen selector test leakage')
    if artifact.get('feature_names')!=FEATURES or backend_config_id!=artifact['backend_config_id'] or evidence_origin!=artifact['evidence_origin']:raise ValueError('Selector backend/feature/origin mismatch')
    if any(c['episode_id'] in artifact['excluded_episode_ids'] or c['audio_input_id'] in artifact['excluded_audio_ids'] or set(c.get('dependency_ids',[]))&set(artifact['excluded_dependency_ids']) for c in cases):raise ValueError('Selector episode/audio/donor/template leakage')


def summarize(rows,allow_fixtures=False,replicates=2000):
    if not rows:raise ValueError('No control outputs')
    origins={r.get('evidence_origin') for r in rows}
    if origins!={'actual_run'} and not (allow_fixtures and origins=={'software_fixture'}):raise ValueError('Fixture/actual evidence mixed')
    if len({r['case']['split'] for r in rows})!=1 or len({r['backend_config_id'] for r in rows})!=1:raise ValueError('Control table requires one split and frozen backend')
    table=defaultdict(list)
    seen=set()
    for row in rows:
        c=row['case'];name=row.get('policy') or row['action'];key=(c['episode_id'],c['audio'],c['history'],name)
        if key in seen:raise ValueError('Repeated control observation')
        seen.add(key);stratum=c['task_type'] if c['resolution_stratum']!='metadata_resolved' else 'metadata_resolved'
        if stratum=='prior_required' and not c['eligible']:stratum='excluded_prior_required'
        table[(stratum,name,c['audio'],c['history'])].append(row)
    populations=defaultdict(dict)
    for (stratum,name,a,h),items in table.items():
        population=populations[stratum].setdefault(name,set());population.update((r['case']['episode_id'],a,h) for r in items)
    for policies in populations.values():
        first=next(iter(policies.values()))
        if any(value!=first for value in policies.values()):raise ValueError('Matched control populations required; incomplete comparison')
    cells={}
    for key,items in sorted(table.items()):
        scored_items=[(r,scored(r)) for r in items];groups=defaultdict(list)
        for r,s in scored_items:groups[r['case']['group_id']].append(s)
        values=[mean([s['correct'] for s in ss]) for ss in groups.values()]
        completed=[s['processing_ms'] for _,s in scored_items if s['completed_reply'] and not s['timed_out'] and s['processing_ms'] is not None]
        stats={k:mean([mean([float(s[k]) for s in ss]) for ss in groups.values()]) for k in ['correct','entity_exact','wrong_prior_value_assertion','wrong_prior_attribution','timed_out']}
        stats.update(groups=len(groups),observations=len(items),source_grounded_ci=bootstrap_groups(values,replicates=replicates),completed_observations=len(completed),processing_p50_ms=percentile(completed,.5),processing_p95_ms=percentile(completed,.95),missing_clocks=sum(s['processing_ms'] is None for _,s in scored_items),coverage=weighted_value([(r['case']['group_id'],float(not s['abstained'] and not s['timed_out'] and s['completed_reply'])) for r,s in scored_items]))
        stats['processing_budget_correctness']={str(b):None if stats['missing_clocks'] else weighted_value([(r['case']['group_id'],s['correct']*int(not s['timed_out'] and s['processing_ms']<=b)) for r,s in scored_items]) for b in [1000,2000,4000]}
        cells['/'.join(key)]=stats
    return {'scope':'software_fixture_only' if origins=={'software_fixture'} else 'actual_offline_control_comparisons','cells':cells,'submission_ready':False,'clock_scope':'complete_waveform_to_complete_reply_text'}


def oracle_diagnostic(rows,cost_per_second=0.):
    pairs=[p for p in points(rows) if p['base']['case']['eligible'] and p['base']['case']['task_type']=='prior_required']
    if not pairs:raise ValueError('No primary oracle population')
    return {'diagnostic_only':True,'deployable':False,'observed_pair_oracle_utility':weighted_value([(p['base']['case']['group_id'],max(utility(p['base'],cost_per_second),utility(p['correct'],cost_per_second))) for p in pairs])}
