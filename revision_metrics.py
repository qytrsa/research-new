"""Conservative secondary typed-answer checks; never rewrites primary scores.

Whole JSON only, optional whole JSON fence. Non-equivalent free text is
unresolved rather than declared wrong. Bounds always retain the full population.
"""
import argparse
from collections import defaultdict
from decimal import Decimal,InvalidOperation
import json
import re
from pathlib import Path
from .io_utils import rows,save,write_rows
from .public_metrics import parse_response

VERSION='typed_reference_bounds_v1'
SOURCE_METHODS=('bm25','prompt_bm25','speaker_bm25','prompt_speaker','lora_bm25','lora_speaker','no_history','recent','full_budget','query_only_correction','retrieval_only_correction','speaker_ranking_only','speaker_presentation_only')
REFUSALS={'','insufficient evidence','not enough information','cannot be determined','i dont know',"i don't know"}

def clean(text):
    return ' '.join(str(text).casefold().strip().rstrip('.!?').split())

def whole_json(raw):
    if not isinstance(raw,str) or not raw.strip():return None,'empty_output'
    fenced=re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```',raw.strip(),re.DOTALL)
    text=fenced.group(1) if fenced else raw.strip()
    def unique(pairs):
        out={}
        for key,value in pairs:
            if key in out:raise ValueError('duplicate key')
            out[key]=value
        return out
    try:value=json.loads(text,object_pairs_hook=unique,parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except (ValueError,TypeError):return None,'not_whole_unambiguous_json'
    if not isinstance(value,dict) or 'answer' not in value:return None,'missing_answer_object'
    if 'abstained' in value and not isinstance(value['abstained'],bool):return None,'ambiguous_abstention_field'
    return value,None

def reference(label):
    if 'reference' in label:return label['reference']
    text=label['gold_json']
    try:return json.loads(text)
    except (ValueError,TypeError):return text

def boolean(value):
    if isinstance(value,bool):return value
    if isinstance(value,str) and clean(value) in {'yes','true','no','false'}:return clean(value) in {'yes','true'}
    return None

def number(value):
    if isinstance(value,bool) or not isinstance(value,(int,float,str,Decimal)):return None
    text=str(value).strip()
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',text):return None
    try:out=Decimal(text)
    except InvalidOperation:return None
    return out if out.is_finite() else None

def typed_check(raw,label,*,path_error=None):
    """A positive/negative certificate or unresolved [0,1], not an LLM judge."""
    def result(value,reason):
        return {'evaluator':VERSION,'resolved':value is not None,'correct_lower':float(value or 0),
                'correct_upper':1.0 if value is None else float(value),'reason':reason}
    if path_error and not raw:return result(False,'empty_failed_path')
    obj,error=whole_json(raw)
    if error:return result(False,'empty_no_committed_answer') if error=='empty_output' else result(None,error)
    ans=obj['answer'];abstained=obj.get('abstained',False)
    refusal=isinstance(ans,str) and clean(ans) in REFUSALS
    if abstained:
        if not refusal:return result(None,'contradictory_abstention_and_answer')
        return result(bool(label.get('expected_abstention',label.get('expected_response')!='answer')),'explicit_consistent_declared_abstention')
    expected=label.get('expected_abstention',label.get('expected_response')!='answer')
    if expected:
        return result(None,'undeclared_or_ambiguous_refusal') if refusal else result(False,'explicit_answer_not_declared_refusal')
    if refusal:return result(False,'no_committed_answer_to_answerable_question')
    ref=reference(label);kind=label.get('answer_type')
    if label.get('closed_answer_vocabulary'):
        return result(isinstance(ans,str) and ans==ref,'controlled_exact_code_target')
    if kind=='yes_no' or isinstance(ref,bool):
        a,b=boolean(ans),boolean(ref)
        return result(None,'not_a_single_boolean_answer') if a is None or b is None else result(a==b,'typed_boolean_comparison')
    if kind=='number' or isinstance(ref,(int,float)) and not isinstance(ref,bool):
        a,b=number(ans),number(ref)
        return result(None,'not_a_single_numeric_answer') if a is None or b is None else result(a==b,'typed_numeric_comparison')
    if isinstance(ref,list):
        if isinstance(ans,str):
            try:ans=json.loads(ans)
            except ValueError:return result(None,'not_an_explicit_list')
        if not isinstance(ans,list):return result(None,'not_an_explicit_list')
        # Closed numeric/Boolean lists can be compared, including order; relative
        # identity strings and synonyms deliberately remain unresolved.
        if all(isinstance(x,(bool,int,float)) for x in ref) and all(isinstance(x,(bool,int,float)) for x in ans):
            def same(a,b):
                if isinstance(a,bool) or isinstance(b,bool):return type(a)==type(b) and a==b
                return number(a)==number(b)
            return result(len(ans)==len(ref) and all(same(a,b) for a,b in zip(ans,ref)),'closed_primitive_list_comparison')
        if all(type(a)==type(b) and a==b for a,b in zip(ans,ref)) and len(ans)==len(ref):return result(True,'exact_typed_list_reference')
        return result(None,'list_semantic_equivalence_unverified')
    if isinstance(ans,str) and isinstance(ref,str) and clean(ans)==clean(ref):return result(True,'exact_text_reference_certificate')
    return result(None,'free_text_equivalence_unverified')

def bounds(checks):
    n=len(checks)
    return {'n':n,'resolved':sum(x['resolved'] for x in checks),'unresolved':sum(not x['resolved'] for x in checks),
            'correct_lower':sum(x['correct_lower'] for x in checks)/n if n else None,
            'correct_upper':sum(x['correct_upper'] for x in checks)/n if n else None}

def paired_bounds(first,second):
    if set(first)!=set(second) or not first:raise ValueError('Exact paired population required')
    n=len(first)
    return {'n':n,'delta_lower':sum(second[i]['correct_lower']-first[i]['correct_upper'] for i in first)/n,
            'delta_upper':sum(second[i]['correct_upper']-first[i]['correct_lower'] for i in first)/n,
            'both_resolved':sum(first[i]['resolved'] and second[i]['resolved'] for i in first),
            'interpretation':'Full-denominator identification bounds, not confidence intervals; unresolved responses stay in population'}

def probe_score(raw,label):
    """Controlled-code task: literal code AND one correct returned record ID."""
    prediction,error=parse_response(raw)
    structural=strict_schema_valid(raw)
    valid=error is None and structural
    code=bool(valid and not prediction['abstained'] and prediction['answer']==label['reference'])
    record=bool(valid and prediction['citations']==[label['target_record_id']])
    return {'schema_valid':structural,'frozen_proxy_valid':error is None,'code_em':float(code),'record_em':float(record),
            'joint_code_record_em':float(code and record),'metric':'literal_program_code_and_returned_record_v1'}

def strict_schema_valid(raw):
    """Exact advertised three-field JSON shape, separate from refusal semantics."""
    if not isinstance(raw,str) or raw.strip().startswith('```'):return False
    obj,error=whole_json(raw)
    return bool(error is None and set(obj)=={'answer','abstained','citations'} and isinstance(obj['answer'],str)
                and isinstance(obj['abstained'],bool) and isinstance(obj['citations'],list)
                and all(isinstance(x,str) for x in obj['citations']))

def raw_reader(pred):
    trace=[x for x in pred.get('trace',[]) if x.get('role')=='reader']
    if len(trace)>1:raise ValueError('Ambiguous reader events')
    return trace[0].get('raw') if trace else pred.get('raw')

def evaluate(predictions,labels,methods=None):
    methods=tuple(SOURCE_METHODS if methods is None else methods)
    if not methods or len(set(methods))!=len(methods):raise ValueError('Explicit unique method population required')
    by_label={x.get('item_id',x.get('id')):x for x in labels}
    if len(by_label)!=len(labels):raise ValueError('Duplicate labels')
    seen=set();out=[]
    for p in predictions:
        if p.get('dataset')!='voxmem' or p['method'] not in methods:continue
        key=(p['id'],p['method'])
        if key in seen:raise ValueError('Duplicate predictions')
        seen.add(key);label=by_label[p['id']]
        check=typed_check(raw_reader(p),label,path_error=p.get('error'))
        out.append({'id':p['id'],'method':p['method'],'evidence_type':label['evidence_type'],
                    'answer_type':label.get('answer_type'),'stratum':'refusal' if label['expected_response']!='answer' else 'answerable',
                    **check})
    for method in methods:
        actual={identifier for identifier,m in seen if m==method}
        if actual!=set(by_label):raise ValueError('Missing/foreign question IDs for declared method '+method)
    groups=defaultdict(list)
    for r in out:
        for sub in ['all',r['evidence_type']]:groups[(r['method'],r['stratum'],sub)].append(r)
    levels=[{'method':m,'stratum':s,'subset':t,**bounds(v)} for (m,s,t),v in sorted(groups.items())]
    pairs=[]
    available={x['method'] for x in out}
    for a,b in [('bm25','speaker_bm25'),('prompt_bm25','prompt_speaker'),('prompt_speaker','lora_speaker')]:
        if not {a,b}<=available:continue
        for stratum in ['answerable','refusal']:
            for sub in ['all','speaker_information','speech_semantics']:
                f={r['id']:r for r in groups[(a,stratum,sub)]};t={r['id']:r for r in groups[(b,stratum,sub)]}
                if f or t:pairs.append({'first':a,'second':b,'stratum':stratum,'subset':sub,**paired_bounds(f,t)})
    return out,{'evaluator':VERSION,'scope':'secondary_typed_reference_agreement_and_declared_refusal_bounds',
                'primary_scores_modified':False,'semantic_judge_called':False,
                'not_official_semantic_accuracy':True,'posthoc_on_original_exposed_questions':True,
                'levels':levels,'paired_bounds':pairs}

def main():
    p=argparse.ArgumentParser();p.add_argument('--labels',type=Path,required=True);p.add_argument('--predictions',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise ValueError('Use new secondary-result destination')
    preds=[r for path in a.predictions for r in rows(path)]
    details,report=evaluate(preds,rows(a.labels));a.output.mkdir(parents=True)
    write_rows(a.output/'typed_checks.jsonl',details);save(a.output/'summary.json',report)
    print(json.dumps({'outputs':len(details),'levels':len(report['levels']),'pairs':len(report['paired_bounds']),'primary_modified':False}))

if __name__=='__main__':main()
