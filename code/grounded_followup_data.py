"""Publisher-human AE ratings and held-out AMI replay contracts; no inference."""
import argparse,collections,hashlib,json,random,re,xml.etree.ElementTree as ET,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
SEED=20261114

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
def rows(path):return [json.loads(s) for s in Path(path).read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write_rows(path,value):Path(path).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in value),encoding='utf-8')

def aggregate_ae(records):
    groups=collections.defaultdict(list)
    for r in records:
        if r['label'] not in ('equivalent','not equivalent') or r['score'] not in (0.,1.):raise ValueError('Unexpected publisher AE annotation')
        if (r['label']=='equivalent')!=(r['score']==1.):raise ValueError('Publisher AE label/score mismatch')
        key=tuple(r[k] for k in ('qid','context','reference','candidate'))
        groups[key].append(r)
    out=[]
    for key,ratings in groups.items():
        if len({r['question'] for r in ratings})!=1:raise ValueError('Inconsistent question in AE group')
        n=len(ratings);yes=sum(r['label']=='equivalent' for r in ratings)
        out.append({'sample_id':digest(key),'qid':key[0],'context':key[1],'reference':key[2],'candidate':key[3],
                    'question':ratings[0]['question'],'context_group':digest(key[1]),'n_ratings':n,'equivalent_votes':yes,
                    'gold_equivalent':None if yes*2==n else yes*2>n,'vote_fraction':yes/n,
                    'gold_indices':sorted({r['gold_index'] for r in ratings}),'ratings':ratings,
                    'label_origin':'publisher_human_answer_equivalence_ratings','candidate_is_our_model_output':False})
    return sorted(out,key=lambda x:x['sample_id'])

def select_question_groups(groups,number,role,excluded_qids=()):
    by=collections.defaultdict(list)
    for g in groups:
        if g['qid'] not in set(excluded_qids):by[g['qid']].append(g)
    qids=sorted(by,key=lambda q:digest([SEED,role,q]))
    if len(qids)<number:raise ValueError('Insufficient disjoint publisher questions')
    # Selection depends on input tuple/text and question ID, never ratings/labels.
    return [min(by[q],key=lambda x:digest([SEED,role,x['sample_id']])) for q in qids[:number]]

def prepare_ae(destination,dev_n=100,test_n=200):
    from .revision_semantic_judge import request_for
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier frozen AE contract')
    source=ROOT/'data/grounded_followup_20261114/sources/answer_equivalence'
    devraw=rows(source/'v1/ae_dev.jsonl');testraw=rows(source/'v1/ae_test.jsonl')
    dev=aggregate_ae(devraw);test=aggregate_ae(testraw)
    dev_qids={x['qid'] for x in dev}
    selected_dev=select_question_groups(dev,dev_n,'development')
    selected_test=select_question_groups(test,test_n,'test',dev_qids)
    if {x['qid'] for x in selected_dev}&{x['qid'] for x in selected_test}:raise ValueError('Development/test question overlap')
    promptpath=ROOT/'data/multisession_public/voxmem/evaluation/answerable_judge_prompt.txt'
    prompt=promptpath.read_text(encoding='utf-8')
    requests={};mapping=[]
    for g in selected_test:
        label={'expected_response':'answer','question_text':g['question'],'gold_json':json.dumps(g['reference'],ensure_ascii=False)}
        variants={'native':g['candidate'],'answer_field_json':json.dumps({'answer':g['candidate']},ensure_ascii=False)}
        for form,raw in variants.items():
            req=request_for(label,raw,{'answerable':prompt})
            requests[req['request_id']]=req
            mapping.append({'sample_id':g['sample_id'],'qid':g['qid'],'context_group':g['context_group'],'form':form,
                            'request_id':req['request_id'],'raw_candidate':raw,'context_supplied_to_judge':False})
    destination.mkdir(parents=True)
    write_rows(destination/'development_labels.jsonl',selected_dev)
    write_rows(destination/'test_labels.jsonl',selected_test)
    write_rows(destination/'blind_requests.jsonl',sorted(requests.values(),key=lambda x:x['request_id']))
    write_rows(destination/'condition_mapping.jsonl',mapping)
    contract={'frozen_before_inference':True,'seed':SEED,'publisher_commit':json.loads((source/'commit.json').read_text())['sha'],
              'publisher_rating_rows':{'development':len(devraw),'test':len(testraw)},'aggregated_tuples':{'development':len(dev),'test':len(test)},
              'all_publisher_dev_qids_excluded_from_test':True,'excluded_test_qids':len(dev_qids & {x['qid'] for x in test}),
              'selected_development':len(selected_dev),'selected_test':len(selected_test),'cells':len(mapping),'unique_requests':len(requests),
              'developer_phi_calls':0,'forms':['native','answer_field_json'],'gold_origin':'actual publisher human ratings, majority per exact question/context/reference/candidate tuple; ties unresolved',
              'selection_uses_human_label_or_model_prediction':False,'prompt_sha256':sha(promptpath),'prompts':{'answerable':prompt},
              'judge_interface':'unchanged existing request_for; context omitted; expected type/normalization null',
              'endpoint':'out-of-domain agreement with asymmetric human reference-equivalence; not free-form memory-answer accuracy',
              'wrapper_labels':'inherited answer-content labels, not direct human whole-wrapper judgments',
              'refusal_validated':False,'old_voxmem_outputs_gain_human_labels':False,'publisher_context_retained_for_audit':True,
              'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in [source/'v1/ae_dev.jsonl',source/'v1/ae_test.jsonl',promptpath]},
              'code_sha256':sha(__file__),'paid_gpu_jobs':0,'paid_api_calls':0,'no_3080':True}
    save(destination/'contract.json',contract)
    print(json.dumps({k:contract[k] for k in ['selected_development','selected_test','cells','unique_requests','excluded_test_qids']}),flush=True)
    return contract

def segment_candidate(z,meeting,agent):
    name=f'words/{meeting}.{agent}.words.xml';segname=f'segments/{meeting}.{agent}.segments.xml'
    words=list(ET.fromstring(z.read(name)));lookup={w.attrib['{http://nite.sourceforge.net/}id']:i for i,w in enumerate(words)}
    candidates=[]
    for segment in ET.fromstring(z.read(segname)):
        a=segment.attrib
        if 'transcriber_start' not in a or 'transcriber_end' not in a:continue
        begin,end=float(a['transcriber_start']),float(a['transcriber_end'])
        if begin<45 or not 4<=end-begin<=20:continue
        children=list(segment)
        if len(children)!=1:continue
        ids=re.findall(r'id\(([^)]+)\)',children[0].attrib.get('href',''))
        if not ids or any(i not in lookup for i in ids):continue
        chosen=words[lookup[ids[0]]:lookup[ids[-1]]+1]
        lexical=[w for w in chosen if w.tag=='w' and not w.attrib.get('punc')]
        if len(lexical)<8:continue
        candidates.append({'start_s':begin,'end_s':end,'reference_text':' '.join((w.text or '') for w in chosen if w.tag=='w'),
                           'words_member':name,'segments_member':segname,'annotation_ids':ids})
    if not candidates:raise ValueError('No eligible source segment: '+meeting+'/'+agent)
    return min(candidates,key=lambda x:(x['start_s'],x['end_s'],x['annotation_ids']))

def causal_targets(labels):
    previous=collections.defaultdict(list);out=[]
    for label in labels:
        old=list(previous[label['global_person_id']])
        out.append({**label,'expected_abstention':not old,'target_first_previous_turn_id':old[0] if old else None,'previous_same_person_turn_ids':old})
        previous[label['global_person_id']].append(label['turn_id'])
    return out

def prepare_ami(destination):
    destination=Path(destination)
    if destination.exists():raise FileExistsError('Preserve earlier frozen AMI contract')
    source=ROOT/'data/multisession_public/ami'
    prior=rows(ROOT/'data/multisession_public/prepared/ami_person_sessions.jsonl')
    exposed={x['global_person_id'] for x in prior};exposed_families={x['meeting_id'][:-1] for x in prior}
    meetings={m.attrib.get('observation'):m for m in ET.parse(source/'corpusResources/meetings.xml').getroot()}
    families={'development':['ES2003','TS3004'],'test':['ES2014','TS3003','TS3007']}
    people={};all_labels=[];all_inputs=[]
    with zipfile.ZipFile(source/'ami_public_manual_1.6.2.zip') as z:
        if z.testzip() is not None:raise ValueError('Publisher annotation ZIP CRC failure')
        for role,fs in families.items():
            if set(fs)&exposed_families:raise ValueError('Previously exposed meeting family')
            selected=[];role_people=set()
            for family_index,family in enumerate(fs):
                for round_index,suffix in enumerate('abcd'):
                    round_rows=[]
                    m=meetings[family+suffix]
                    if role=='test' and m.attrib.get('visibility')!='unseen':raise ValueError('Publisher test family required')
                    for speaker in m:
                        a=speaker.attrib
                        if a.get('global_name') is None:continue
                        person=a['global_name'];role_people.add(person)
                        if person in exposed:raise ValueError('Previously exposed physical person')
                        chosen=segment_candidate(z,family+suffix,a['nxt_agent'])
                        round_rows.append({**chosen,'global_person_id':person,'family':family,'stream_id':f'stream_{role}_{family_index}','source_session_id':family+suffix,
                                           'source_channel':int(a['channel']),'agent':a['nxt_agent'],'round_index':round_index,
                                           'source_url':f"https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus/{family+suffix}/audio/{family+suffix}.Headset-{a['channel']}.wav"})
                    random.Random(SEED+round_index+family_index*10+(0 if role=='development' else 100)).shuffle(round_rows)
                    selected.extend(round_rows)
            if len(selected)!=len(fs)*16 or len(role_people)!=len(fs)*4:raise ValueError('Complete four-meeting cohort required')
            people[role]=role_people
            labels=[]
            for index,r in enumerate(selected):
                turn='turn_'+('d' if role=='development' else 't')+'_'+format(index,'03d')
                labels.append({**r,'turn_id':turn,'role':role,'stream_position':index,'identity_label_origin':'publisher meetings.xml global_name',
                               'transcript_label_origin':'publisher human word/segment annotations','natural_spoken_memory_question':False})
                all_inputs.append({'turn_id':turn,'role':role,'stream_id':r['stream_id'],'stream_position':index,'audio_path':str((destination/'audio'/(turn+'.wav')).resolve())})
            all_labels.extend(causal_targets(labels))
    if people['development']&people['test']:raise ValueError('Development/test physical-person overlap')
    destination.mkdir(parents=True)
    write_rows(destination/'inputs.jsonl',all_inputs);write_rows(destination/'private_labels.jsonl',all_labels)
    contract={'frozen_before_neural_inference':True,'seed':SEED,'families':families,'people':{k:len(v) for k,v in people.items()},
              'clips':len(all_inputs),'calls_planned':len(all_inputs),'development_calls':32,'test_calls':48,
              'test_expected_absent':12,'test_expected_present':36,'role_people_disjoint':True,'prior_six_people_and_three_families_excluded':True,
              'state_scope':'reset per meeting family, 4 actual physical people per independent stream','test_empty_registry_queries':3,'test_nonempty_registry_first_observations':9,
              'selection':'first complete publisher segment after45s, duration4-20s, >=8 lexical words, one per speaker/meeting, no score/embedding/ASR filtering',
              'metadata_only_eligibility_revision':'8-12s whole-segment criterion was too restrictive; expanded before any new neural inference to preserve official unseen test families',
              'query_intent':'recover this speaker first earlier recorded utterance; fixed protocol intent, not a naturally spoken memory question',
              'query_read_only':True,'ingest_only_after_query':True,'target_is_genuinely_previously_spoken_utterance':True,
              'ground_truth':'publisher physical-person mapping and human transcript; target record mechanically derived from strict previous prefix',
              'not_human_answer_correctness_annotations':True,'setting':'AMI recorded scenario meetings with local telephone replay, not natural personal return calls',
              'source_annotation_archive_sha256':sha(source/'ami_public_manual_1.6.2.zip'),'metadata_sha256':sha(source/'corpusResources/meetings.xml'),
              'code_sha256':sha(__file__),'paid_gpu_jobs':0,'paid_api_calls':0,'no_3080':True,
              'baseline_protocol':{'eer_calibration':'all within-family genuine/impostor development-voice pairs only; minimize abs(FNR-FPR), then mean error, then prefer higher threshold',
                 'evospeakermem':{'policies':['fixed','update','gated','exemplar'],'gated_update_margin':0.091,'top_m':5,
                    'margin_origin':'paper update0.58-minus-merge0.489; same margin after development domain recalibration, not the original threshold',
                    'link_counter':'increments on every accepted history link, including gated no-update links','query_changes_state':False},
                 'controls':['fixed_hard_0.65','continuous_record_earliest_threshold_eligible'],
                 'common_writer_and_reader':'raw actual CPU ASR transcript as memory; return first earlier record from selected predicted entity, or first threshold-eligible raw record',
                 'no_gold_identity_at_inference':True,'not_original_authors_full_audioLLM_QA_system':True,
                 'order_views':[20261114,20261115,20261116],'order_views_are_not_new_calls':True}}
    save(destination/'contract.json',contract)
    print(json.dumps({k:contract[k] for k in ['people','clips','development_calls','test_calls','test_expected_absent','test_expected_present']}),flush=True)
    return contract

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['ae','ami']);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    (prepare_ae if a.kind=='ae' else prepare_ami)(a.destination)

if __name__=='__main__':main()
