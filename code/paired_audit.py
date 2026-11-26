"""Paired correction study: score raw outputs against branch-specific facts.
CPU analysis only; no model, endpoint, GPU or phone call is created.
"""
import argparse,json,math,random,statistics
from collections import defaultdict
from pathlib import Path
from datetime import datetime
from .direct_lookup import latest_lookup

AUDIO={'base','degraded'};HISTORY={'consistent','incorrect'};ACTIONS={'base','correct'}

def fact_key(fact):
 return tuple(str(fact[k]) for k in ['record_id','field','value','event_time'])

def validate_case(case):
 required=['episode_id','group_id','split','audio','history','identity','current_call_id','gold_entities','sources','admissible_supports','task_type','annotation_status','annotation_provenance','eligible','perturbed_record_id','perturbed_entities','required_prior_call_id','audio_input_id','audio_path','query_binding_field','query_binding_gold','resolution_stratum']
 if any(k not in case for k in required):raise ValueError('Incomplete independent case contract')
 if case['annotation_status']!='verified' or not case['annotation_provenance']:raise ValueError('Independent reviewed labels required')
 if case['audio'] not in AUDIO or case['history'] not in HISTORY:raise ValueError('Unexpected intervention cell')
 if case['split'] not in {'train','development','calibration','test'}:raise ValueError('Explicit split required')
 if not isinstance(case['eligible'],bool):raise ValueError('Eligibility must be a reviewed boolean')
 if case['task_type'] not in {'prior_required','current_only','observability_negative'}:raise ValueError('Unknown task type')
 if case['resolution_stratum'] not in {'spoken_binding_required','metadata_resolved'}:raise ValueError('Declare object-resolution stratum')
 if case['eligible'] and case['resolution_stratum']!='spoken_binding_required':raise ValueError('Metadata-resolved cases cannot enter the primary estimand')
 if case['eligible'] and case.get('metadata_hint'):raise ValueError('Primary object cannot be supplied by metadata')
 if not case['gold_entities'] or any(not isinstance(k,str) or not isinstance(v,str) or not v for k,v in case['gold_entities'].items()):raise ValueError('Nonempty string entity targets required')
 if case['task_type']=='observability_negative' and case['eligible']:raise ValueError('Unobservable truth is not a recoverable primary case')
 for rid,source in case['sources'].items():
  kind=source.get('source_kind','memory')
  if kind not in {'memory','knowledge','current_utterance'}:raise ValueError('Unknown source kind')
  if kind!='knowledge' and source['identity']!=case['identity']:raise ValueError('Cross-identity source exposure')
  if not isinstance(source['entities'],dict) or not source.get('event_time'):raise ValueError('Source needs field/value and event time')
  if kind=='memory' and source.get('call_id')!=case['required_prior_call_id']:raise ValueError('Memory belongs to wrong prior call for two-call task')
  if case['eligible'] and kind=='memory' and source.get('status','confirmed')!='confirmed':raise ValueError('Primary inventory must consist of reviewed confirmed observations')
  if kind=='current_utterance' and source.get('call_id')!=case['current_call_id']:raise ValueError('Wrong current call')
 if case['required_prior_call_id']==case['current_call_id']:raise ValueError('Prior and current call must differ')
 if not case['audio_input_id'] or not case['audio_path']:raise ValueError('Frozen acoustic input identity/path required')
 if case['task_type']=='prior_required':
  if len(case['gold_entities'])!=1 or set(case['perturbed_entities'])!=set(case['gold_entities']):raise ValueError('Primary task needs exactly one declared entity intervention')
  binding=case['query_binding_field'];target=case['query_binding_gold']
  if not isinstance(binding,str) or not binding or binding in case['gold_entities'] or not isinstance(target,str) or not target:raise ValueError('Spoken object binding must differ from the answer field')
  objects={s['entities'][binding] for s in case['sources'].values() if s.get('source_kind','memory')=='memory' and binding in s['entities']}
  if case['eligible'] and (target not in objects or len(objects)<2):raise ValueError('Primary source inventory needs at least two object bindings')
  answer_field=next(iter(case['gold_entities']))
  competitors=[latest_lookup(case['sources'],case['identity'],case['required_prior_call_id'],binding,key,answer_field) for key in objects if key!=target]
  if case['eligible'] and not any(not outcome['abstained'] and outcome['predicted_entities'][answer_field]!=case['gold_entities'][answer_field] for outcome in competitors):raise ValueError('A competing object must have an unambiguous different latest answer')
  target_latest=latest_lookup(case['sources'],case['identity'],case['required_prior_call_id'],binding,target,answer_field)
  if case['eligible'] and (target_latest['abstained'] or target_latest['predicted_entities']!=case['gold_entities']):raise ValueError('Gold must equal the unambiguous latest visible target answer')
  distractor=case['sources'].get(case['perturbed_record_id'])
  if not distractor or distractor.get('source_kind','memory')!='memory' or distractor['call_id']!=case['required_prior_call_id']:raise ValueError('Perturbed record must be a same-identity prior record')
  if distractor['entities'].get(binding)!=target:raise ValueError('Distractor must belong to the queried object')
  for field,value in case['perturbed_entities'].items():
   if field not in case['gold_entities'] or value==case['gold_entities'][field]:raise ValueError('Perturbed value must be an independently specified wrong entity')
   expected=value if case['history']=='incorrect' else case['gold_entities'][field]
   if distractor['entities'].get(field)!=expected:raise ValueError('History branch does not match declared intervention')
 supports=set()
 for f in case['admissible_supports']:
  source=case['sources'].get(f['record_id']);field=f['field']
  if source is None or str(source['entities'].get(field))!=str(f['value']) or str(source['event_time'])!=str(f['event_time']):raise ValueError('Admissible fact absent or changed in this branch')
  if field not in case['gold_entities'] or str(case['gold_entities'][field])!=str(f['value']):raise ValueError('Admissible support disagrees with current gold')
  if case['task_type']=='prior_required' and (source.get('source_kind','memory')!='memory' or source.get('call_id')!=case['required_prior_call_id']):raise ValueError('Current-call fact cannot satisfy prior-required support')
  if case['task_type']=='prior_required' and source['entities'].get(case['query_binding_field'])!=case['query_binding_gold']:raise ValueError('Canonical support belongs to the wrong object')
  if case['task_type']=='prior_required' and case['eligible'] and datetime.fromisoformat(f['event_time'].replace('Z','+00:00'))!=datetime.fromisoformat(target_latest['cited_supports'][0]['event_time'].replace('Z','+00:00')):raise ValueError('Canonical witness must be a latest target observation')
  supports.add(fact_key(f))
 if case['eligible'] and any(not any(f[1]==field for f in supports) for field in case['gold_entities']):raise ValueError('Eligible primary case lacks attainable evidence')
 if case['task_type']=='prior_required' and case['eligible']:
  def event_time(value):
   t=datetime.fromisoformat(value.replace('Z','+00:00'))
   if t.tzinfo is None:raise ValueError('Chronology requires timezone-aware event time')
   return t
  earlier=event_time(case['sources'][case['perturbed_record_id']]['event_time'])
  if any(earlier>=event_time(f[3]) for f in supports):raise ValueError('Distractor must precede every admissible canonical witness')
 return supports

def score(row):
 case=row['case'];allowed=validate_case(case)
 if row.get('action') not in ACTIONS:raise ValueError('Unknown answer recipe')
 if row.get('clock_scope')!='complete_waveform_to_complete_reply_text':raise ValueError('Offline processing clock required, never audible proxy')
 for name in ['abstained','timed_out']:
  if not isinstance(row.get(name),bool):raise ValueError('Outcome flags must be booleans')
 ms=row.get('processing_ms')
 if ms is not None and (isinstance(ms,bool) or not isinstance(ms,(int,float)) or not math.isfinite(ms) or ms<0):raise ValueError('Invalid measured processing time')
 pred=row.get('predicted_entities',{});citations=row.get('cited_supports',[])
 if not isinstance(pred,dict) or not isinstance(citations,list):raise ValueError('Malformed raw prediction')
 completed=row.get('completed_reply',True)
 if not isinstance(completed,bool):raise ValueError('Completion flag must be boolean')
 exact=pred==case['gold_entities'] and not row['abstained'] and not row['timed_out'] and completed
 delivered=row.get('delivered_supports')
 if not isinstance(delivered,list):raise ValueError('Actual arm-specific delivered facts required')
 delivered_keys=set()
 for f in delivered:
  src=case['sources'].get(f['record_id'])
  if src is None or str(src['entities'].get(f['field']))!=str(f['value']) or str(src['event_time'])!=str(f['event_time']):raise ValueError('Delivered fact disagrees with branch-visible inventory')
  delivered_keys.add(fact_key(f))
 if len({k[0] for k in delivered_keys})>5:raise ValueError('Final evidence budget exceeded')
 asserted_wrong=(completed and not row['abstained'] and not row['timed_out'] and any(pred.get(k)==v for k,v in case['perturbed_entities'].items()))
 cited=set();invalid=0;wrong=False
 for f in citations:
  key=fact_key(f);source=case['sources'].get(f['record_id']);field=f['field']
  exists=source is not None and str(source['entities'].get(field))==str(f['value']) and str(source['event_time'])==str(f['event_time'])
  if not exists or key not in delivered_keys:invalid+=1;continue
  cited.add(key)
  # This is a wrong factual attribution, not evidence of internal causal use.
  if (completed and not row['abstained'] and not row['timed_out'] and source.get('source_kind','memory')=='memory' and source['call_id']==case['required_prior_call_id'] and field in case['gold_entities']
      and str(f['value'])!=str(case['gold_entities'][field]) and str(pred.get(field))==str(f['value'])):wrong=True
 def binding_delivered(key):
  if case['task_type']!='prior_required':return True
  return (key[0],case['query_binding_field'],case['query_binding_gold'],key[3]) in delivered_keys
 supported=all(any(k in cited and k[1]==field and binding_delivered(k) for k in allowed) for field in case['gold_entities'])
 return {'correct':int(exact and supported and not invalid and case['task_type']!='observability_negative'),'entity_exact':int(exact),'source_supported':supported,'wrong_prior_attribution':int(wrong),'wrong_prior_value_assertion':int(asserted_wrong),'invalid_citations':invalid,'processing_ms':ms,'abstained':row['abstained'],'timed_out':row['timed_out'],'completed_reply':completed}

def mean(values):return sum(values)/len(values)

def percentile(values,p):
 if not values:return None
 x=sorted(values);position=(len(x)-1)*p;i=int(position);j=min(i+1,len(x)-1)
 return x[i]*(j-position)+x[j]*(position-i) if i!=j else x[i]

def bootstrap_groups(values,seed=42,replicates=2000,alpha=.05):
 if not 0<alpha<1:raise ValueError('Invalid interval alpha')
 if len(values)<2:return None
 rng=random.Random(seed);draws=sorted(mean(rng.choices(values,k=len(values))) for _ in range(replicates))
 return [draws[int((replicates-1)*alpha/2)],draws[int((replicates-1)*(1-alpha/2))]]

def analyze(rows,allow_fixtures=False,seed=42,replicates=2000):
 if not rows or replicates<100:raise ValueError('Nonempty outcomes and meaningful resampling count required')
 episodes={};groups={};origin=set();backend=set();splits=set()
 for row in rows:
  origin.add(row.get('evidence_origin'));backend.add(row.get('backend_config_id'))
  c=row['case'];value=score(row);key=(c['audio'],c['history'],row['action']);eid=c['episode_id'];splits.add(c['split'])
  if c['group_id'] in groups and groups[c['group_id']]!=c['split']:raise ValueError('Source group leaked across splits')
  groups[c['group_id']]=c['split'];block=episodes.setdefault(eid,{})
  if key in block:raise ValueError('Duplicate episode cell/action; replicates are not new episodes')
  for previous,_ in block.values():
   p=previous['case']
   for k in ['group_id','split','identity','gold_entities','task_type','eligible','current_call_id','required_prior_call_id','perturbed_entities','perturbed_record_id','query_binding_field','query_binding_gold','resolution_stratum']:
    if p[k]!=c[k]:raise ValueError('Paired episode changed identity, truth, task or group')
   if p['audio']==c['audio'] and any(p[k]!=c[k] for k in ['audio_input_id','audio_path']):raise ValueError('Acoustic input changed across history/recipe')
   if (p['audio'],p['history'])==(c['audio'],c['history']) and p!=c:raise ValueError('Answer recipes saw different case evidence')
  block[key]=(row,value)
 if len(splits)!=1:raise ValueError('Analyze one frozen split at a time')
 if len(backend)!=1 or None in backend:raise ValueError('Match frozen backend/prompt/evidence configuration')
 if origin!={'actual_run'} and not (allow_fixtures and origin=={'software_fixture'}):raise ValueError('No mixed or undeclared evidence origin')
 runtime={json.dumps(r.get('runtime_metadata'),sort_keys=True) for r in rows}
 if len(runtime)!=1 or (origin=={'actual_run'} and any(not r.get('runtime_metadata') for r in rows)):raise ValueError('One recorded runtime/model identity required for actual paired outputs')
 expected={(a,h,r) for a in AUDIO for h in HISTORY for r in ACTIONS}
 by_group=defaultdict(list);excluded=0;all_latencies=True
 for eid,block in episodes.items():
  if set(block)!=expected:raise ValueError('Each episode needs all eight observed cells')
  c=next(iter(block.values()))[0]['case']
  if not c['eligible'] or c['task_type']!='prior_required':excluded+=1;continue
  # Require equal attainable support tuples across memory intervention, preventing support-removal confounding.
  for a in AUDIO:
   x=block[(a,'consistent','base')][0]['case'];y=block[(a,'incorrect','base')][0]['case']
   if {fact_key(f) for f in x['admissible_supports']}!={fact_key(f) for f in y['admissible_supports']}:raise ValueError('History intervention changed attainable canonical support')
  a0=block[('base','consistent','base')][0]['case'];a1=block[('degraded','consistent','base')][0]['case']
  if a0['audio_input_id']==a1['audio_input_id'] or a0['audio_path']==a1['audio_path']:raise ValueError('Base and degraded conditions need distinct declared waveforms')
  canonical={fact_key(f) for f in c['admissible_supports']}
  if any({fact_key(f) for f in row['case']['admissible_supports']}!=canonical for row,_ in block.values()):raise ValueError('Canonical admissible support changed across paired cells')
  # Audio changes must leave branch history snapshots unchanged.
  for h in HISTORY:
   if block[('base',h,'base')][0]['case']['sources']!=block[('degraded',h,'base')][0]['case']['sources']:raise ValueError('Acoustic intervention changed history')
  base_sources=block[('base','consistent','base')][0]['case']['sources'];bad_sources=block[('base','incorrect','base')][0]['case']['sources']
  import copy
  repaired=copy.deepcopy(bad_sources)
  for field in c['perturbed_entities']:repaired[c['perturbed_record_id']]['entities'][field]=c['gold_entities'][field]
  if repaired!=base_sources:raise ValueError('History intervention changed undeclared source content')
  gains={(a,h):block[(a,h,'correct')][1]['correct']-block[(a,h,'base')][1]['correct'] for a in AUDIO for h in HISTORY}
  effect=gains['degraded','incorrect']-gains['degraded','consistent']-gains['base','incorrect']+gains['base','consistent']
  by_group[c['group_id']].append({'gains':gains,'interaction':effect,'block':block})
 if not by_group:raise ValueError('No eligible prior-required independent group')
 def group_values(fn):return [mean([fn(item) for item in members]) for members in by_group.values()]
 iv=group_values(lambda item:item['interaction']);gv=group_values(lambda item:item['gains']['degraded','incorrect'])
 paired_gains={}
 for a in sorted(AUDIO):
  for h in sorted(HISTORY):
   values=group_values(lambda item:item['gains'][a,h])
   paired_gains[a+'/'+h]={'mean':mean(values),'group_bootstrap_95ci':bootstrap_groups(values,seed,replicates)}
 cells={}
 for a,h,r in sorted(expected):
  values=group_values(lambda item:item['block'][(a,h,r)][1]['correct']);harm=group_values(lambda item:item['block'][(a,h,r)][1]['wrong_prior_attribution'])
  assertions=group_values(lambda item:item['block'][(a,h,r)][1]['wrong_prior_value_assertion'])
  completed=[item['block'][(a,h,r)][1]['processing_ms'] for members in by_group.values() for item in members if item['block'][(a,h,r)][1]['completed_reply'] and not item['block'][(a,h,r)][1]['timed_out'] and item['block'][(a,h,r)][1]['processing_ms'] is not None]
  coverage=group_values(lambda item:int(not item['block'][(a,h,r)][1]['abstained'] and not item['block'][(a,h,r)][1]['timed_out'] and item['block'][(a,h,r)][1]['completed_reply']))
  timeouts=group_values(lambda item:int(item['block'][(a,h,r)][1]['timed_out']))
  cells[a+'/'+h+'/'+r]={'source_grounded_correctness':mean(values),'wrong_prior_attribution_rate':mean(harm),'wrong_prior_value_assertion_rate':mean(assertions),'committed_response_coverage':mean(coverage),'timeout_rate':mean(timeouts),'processing_ms_completed_observation_p50':percentile(completed,.5),'processing_ms_completed_observation_p95':percentile(completed,.95),'completed_observations_with_clock':len(completed),'latency_quantile_scope':'observed completed trials only; timeouts/missing reported separately'}
  raw=[item['block'][(a,h,r)][1] for members in by_group.values() for item in members]
  cells[a+'/'+h+'/'+r].update(total_observations=len(raw),missing_clock_observations=sum(s['processing_ms'] is None for s in raw),timeout_observations=sum(s['timed_out'] for s in raw),failed_completion_observations=sum(not s['completed_reply'] and not s['timed_out'] for s in raw))
 budget={}
 for B in [1000,2000,4000]:
  values={};missing=False
  for a,h,r in sorted(expected):
   def qualified(item):
    nonlocal missing
    s=item['block'][(a,h,r)][1]
    if s['processing_ms'] is None and not s['timed_out']:missing=True;return 0
    return s['correct']*int(not s['timed_out'] and s['processing_ms']<=B)
   values[a+'/'+h+'/'+r]=mean(group_values(qualified))
  budget[str(B)]={'status':'unreportable_missing_timing' if missing else 'measured_offline_processing_only','cells':None if missing else values}
 av=group_values(lambda item:item['block'][('degraded','incorrect','correct')][1]['wrong_prior_value_assertion']-item['block'][('degraded','incorrect','base')][1]['wrong_prior_value_assertion'])
 ci=bootstrap_groups(iv,seed,replicates);gci=bootstrap_groups(gv,seed,replicates)
 return {'scope':'software_fixture_only' if allow_fixtures else 'actual_offline_processing_not_live_telephony','split':next(iter(splits)),'backend_config_id':next(iter(backend)),'episode_count':len(episodes),'eligible_groups':len(by_group),'eligible_group_episode_counts':{g:len(items) for g,items in by_group.items()},'paired_correction_gains':paired_gains,'excluded_nonprimary_episodes':excluded,'weighting':'equal independent-group means; equal episode weight inside each group','interaction':{'mean':mean(iv),'group_bootstrap_95ci':ci},'joint_condition_correction_gain':{'mean':mean(gv),'group_bootstrap_95ci':gci},'joint_gain_interval_below_zero':bool(gci and gci[1]<0),'joint_wrong_value_assertion_delta':{'mean':mean(av),'group_bootstrap_95ci':bootstrap_groups(av,seed,replicates)},'research_claim_adjudicated':False,'cells':cells,'processing_budget_endpoints':budget,'seed':seed,'bootstrap_replicates':replicates,'submission_ready':False}

def main():
 p=argparse.ArgumentParser();p.add_argument('--input',required=True);p.add_argument('--output',required=True);p.add_argument('--allow-fixtures',action='store_true');a=p.parse_args()
 rows=[json.loads(l) for l in Path(a.input).read_text(encoding='utf-8-sig').splitlines() if l.strip()];result=analyze(rows,a.allow_fixtures)
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps({k:result[k] for k in ['scope','eligible_groups','interaction']},indent=2))
if __name__=='__main__':main()
