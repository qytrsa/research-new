"""Automatic reference metrics, explicitly distinct from semantic judge accuracy."""
import json,math,re,string
import random
from collections import Counter,defaultdict


def words(value):
    value=str(value).lower().translate(str.maketrans('','',string.punctuation))
    return re.sub(r'\b(a|an|the)\b',' ',value).split()


def normalize(value):
    if isinstance(value,bool):return 'yes' if value else 'no'
    if isinstance(value,(dict,list)):value=json.dumps(value,ensure_ascii=False,sort_keys=True)
    return ' '.join(words(value))


def token_f1(prediction,reference):
    p=words(prediction);r=words(reference)
    if not p or not r:return float(p==r)
    hit=sum((Counter(p)&Counter(r)).values())
    return 2*hit/(len(p)+len(r))


def rouge(reference,prediction):
    # Unstemmed whitespace/punctuation-normalized ROUGE-1/2/L, named as such.
    r=words(reference);p=words(prediction)
    def f(n):
        a=Counter(tuple(r[i:i+n]) for i in range(len(r)-n+1));b=Counter(tuple(p[i:i+n]) for i in range(len(p)-n+1))
        return 2*sum((a&b).values())/max(sum(a.values())+sum(b.values()),1)
    prior=[0]*(len(p)+1)
    for x in r:
        current=[0]
        for j,y in enumerate(p,1):current.append(prior[j-1]+1 if x==y else max(prior[j],current[-1]))
        prior=current
    return {'rouge1_unstemmed_f1':f(1),'rouge2_unstemmed_f1':f(2),'rougeL_unstemmed_f1':2*prior[-1]/max(len(r)+len(p),1)}


def edit_counts(reference,hypothesis):
    def asr_words(text):return ''.join(x for x in str(text).casefold() if x.isalnum() or x.isspace()).split()
    r=asr_words(reference);h=asr_words(hypothesis)
    previous=list(range(len(h)+1))
    for i,x in enumerate(r,1):
        current=[i]
        for j,y in enumerate(h,1):current.append(min(previous[j]+1,current[-1]+1,previous[j-1]+(x!=y)))
        previous=current
    return {'word_errors':previous[-1],'reference_words':len(r),'wer':previous[-1]/max(len(r),1),'normalization':'casefold_remove_punctuation_keep_articles_numbers'}


def parse_response(raw):
    try:
        # Accept only a whole-response Markdown JSON fence. Never extract a
        # convenient object from prose, multiple blocks or a truncated answer.
        # Keep the original model text in the collection trace for auditing.
        if isinstance(raw,str):
            fenced=re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```',raw.strip(),re.DOTALL)
            if fenced:raw=fenced.group(1)
        value=json.loads(raw)
        if not isinstance(value,dict) or not isinstance(value.get('answer'),str) or not isinstance(value.get('abstained'),bool) or not isinstance(value.get('citations'),list) or any(not isinstance(x,str) for x in value['citations']):raise ValueError('Invalid response')
        if value['abstained'] and not consistent_refusal(value['answer']):raise ValueError('Contradictory abstention and concrete answer')
        return {k:value[k] for k in ['answer','abstained','citations']},None
    except (ValueError,TypeError):return {'answer':'','abstained':False,'citations':[]},'malformed_reader_output'


def consistent_refusal(text):return normalize(text) in {'','insufficient evidence','not enough information','cannot be determined','i dont know'}


def equivalent(prediction,reference,normalization=''):
    if isinstance(reference,bool):return normalize(prediction) in ({'yes','true'} if reference else {'no','false'})
    if isinstance(reference,list):
        try:value=json.loads(prediction)
        except (ValueError,TypeError):return False
        if not isinstance(value,list):return False
        a=[normalize(x) for x in value];b=[normalize(x) for x in reference]
        if 'unordered' in normalization or 'set' in normalization:a.sort();b.sort()
        return a==b
    if isinstance(reference,(int,float)) and not isinstance(reference,bool):
        try:return math.isfinite(float(prediction)) and float(prediction)==reference
        except ValueError:return False
    return normalize(prediction)==normalize(reference)


def score(c,prediction):
    gold=c['gold'];valid=not prediction.get('error');abstained=prediction.get('abstained') is True
    if abstained and not consistent_refusal(prediction.get('answer','')):valid=False
    expected=gold['expected_abstention'];text=prediction.get('answer','');references=gold['answers']
    em=float(valid and (abstained if expected else not abstained and any(equivalent(text,a,gold.get('answer_normalization','')) for a in references)))
    f1=float(valid and abstained) if expected else (max((token_f1(text,normalize(a)) for a in references),default=0.) if valid and not abstained else 0.)
    available=set(gold['evidence_ids']);selected=set(prediction.get('selected_ids',[]));ranked=set(prediction.get('ranked_ids',[]));citations=set(prediction.get('citations',[]))
    evidence=gold['evidence_available'] and bool(available) and not expected
    result={'id':c['id'],'dataset':c['dataset'],'group_id':c['group_id'],'method':prediction['method'],'diagnostic':prediction.get('diagnostic',False),
            'input_condition':gold.get('input_condition','native_declared_view'),
            'reference_em':em,'token_f1_proxy':f1,'expected_abstention':expected,'failed':not valid,'completed':valid,'abstained':abstained,
            'retrieval_id_recall':len(available&ranked)/len(available) if evidence else None,'delivered_evidence_id_recall':len(available&selected)/len(available) if evidence else None,'all_support_ids_ranked':float(available<=ranked) if evidence else None,
            'unsupported_citations':len(citations-selected),'cited_fully_delivered_evidence_em_proxy':em*float(bool(citations&available) and citations<=(selected-set(prediction.get('truncated_ids',[])))) if evidence else None,
            'all_support_fully_delivered':float(available<=(selected-set(prediction.get('truncated_ids',[])))) if evidence else None,
            'processing_ms':prediction.get('processing_ms'),'timing_scope':prediction.get('timing_scope','QA_after_frontend_not_telephone_latency')}
    if c['dataset']=='qmsum':result.update(rouge(str(references[0]),text) if valid and not abstained else {k:0. for k in ['rouge1_unstemmed_f1','rouge2_unstemmed_f1','rougeL_unstemmed_f1']})
    return result


def aggregate(cases,predictions,allow_fixtures=False,expected_methods=None):
    original=list(cases);cases={(c['dataset'],c['id']):c for c in original};seen=set();output=[]
    if len(cases)!=len(original):raise ValueError('Duplicate evaluation cases')
    for p in predictions:
        key=(p['dataset'],p['id']);identity=(*key,p['method'])
        if key not in cases or identity in seen:raise ValueError('Unknown or duplicate prediction')
        if p['method'] not in applicable_methods(cases[key]) or expected_methods is not None and p['method'] not in expected_methods:raise ValueError('Unknown, inapplicable or unplanned method')
        if p.get('evidence_origin')!='actual_run' and not (allow_fixtures and p.get('evidence_origin')=='software_fixture'):raise ValueError('Fixture outcomes forbidden in actual reports')
        seen.add(identity);output.append(score(cases[key],p))
    methods=sorted(set(expected_methods or [])|{p['method'] for p in predictions});groups=defaultdict(list)
    for method in methods:
        applicable=[c for c in cases.values() if method in applicable_methods(c)]
        absent=[c for c in applicable if (c['dataset'],c['id'],method) not in seen]
        for c in absent:output.append(score(c,{'method':method,'answer':'','abstained':False,'citations':[],'error':'missing_prediction','evidence_origin':'missing'}))
    for row in output:groups[(row['dataset'],row['method'],'refusal' if row['expected_abstention'] else 'answerable')].append(row)
    def average(values):return sum(values)/len(values) if values else None
    reports=[]
    for (dataset,method,stratum),items in sorted(groups.items()):
        metrics={key:average([x[key] for x in items if x.get(key) is not None]) for key in ['reference_em','token_f1_proxy','retrieval_id_recall','delivered_evidence_id_recall','all_support_ids_ranked','cited_fully_delivered_evidence_em_proxy','all_support_fully_delivered','rouge1_unstemmed_f1','rouge2_unstemmed_f1','rougeL_unstemmed_f1']}
        reports.append({'dataset':dataset,'method':method,'stratum':stratum,'n':len(items),'source_groups':len({x['group_id'] for x in items}),'failures':sum(x['failed'] for x in items),**metrics})
    comparisons=[]
    for dataset in sorted({r['dataset'] for r in output}):
        for refusal in [False,True]:
            subset=[r for r in output if r['dataset']==dataset and r['expected_abstention']==refusal and not r['diagnostic']]
            names={r['method'] for r in subset};pairs=[(m,'bm25') for m in sorted(names-{'bm25'})]
            pairs += [(a,b) for a,b in [('lora_bm25','prompt_bm25'),('lora_speaker','prompt_speaker')] if a in names and b in names]
            for method,baseline in pairs:
                base={r['id']:r for r in subset if r['method']==baseline}
                delta={}
                for r in subset:
                    if r['method']==method and r['id'] in base:delta.setdefault(r['group_id'],[]).append(r['token_f1_proxy']-base[r['id']]['token_f1_proxy'])
                means=[sum(v)/len(v) for v in delta.values()]
                if not means:continue
                interval=None
                if len(means)>1:
                    rng=random.Random(42);samples=sorted(sum(rng.choice(means) for _ in means)/len(means) for _ in range(1000));interval=[samples[24],samples[974]]
                comparisons.append({'dataset':dataset,'stratum':'refusal' if refusal else 'answerable','method':method,'baseline':baseline,'declared_groups':len(means),'group_equal_mean_delta':sum(means)/len(means),'descriptive_group_bootstrap_95':interval,'confirmatory':False})
    return {'scope':'software_fixture_only' if allow_fixtures else 'native_public_benchmark_automatic_metrics','metrics_are_official_semantic_judge_accuracy':False,'reports':reports,'paired_comparisons':comparisons,'per_item':output,'missing_predictions_retained':True,'paid_external_judges':0,'group_interval_limit':'Declared family/meeting groups; shared public histories and people may remain correlated','metric_definitions':{'reference_em':'normalized exact match for answerable; schema-consistent abstention for refusal','delivered_evidence_id_recall':'session/turn IDs present, not proof of semantic support visibility','all_support_fully_delivered':'all annotated source records delivered without prefix truncation'}}


def applicable_methods(c):
    base={'bm25','recent','full_budget','no_history','evidence_oracle'}
    return base|{'prompt_bm25','lora_bm25','speaker_bm25','prompt_speaker','lora_speaker','reference_ceiling'} if c['dataset']=='voxmem' else base
