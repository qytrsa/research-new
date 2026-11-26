"""New corrected-query factorial inputs, with gold confined to diagnostic arms."""
import argparse,copy,json,random,re
from pathlib import Path
from .io_utils import load,save,rows,write_rows
from .public_data import visible,signature
from .public_collection import choose,pack,reader_messages
from .public_ablation import FrozenFrontend,TokenBudget,correction_text
from .public_audio import render_frontend
from .public_jobs import frontend_identity,selected_cases

ARMS=('p00','p10','p01','p11','p_shuffle','p_rename','p_no_history')
TAG=re.compile(r'^(SPEAKER_\d+):',re.M)

class CommonBudget:
    def __init__(self,backends):self.backends=backends
    def input_tokens(self,m):return max(b.input_tokens(m) for b in self.backends)
    def text_tokens(self,t):return self.backends[0].text_tokens(t)
    def trim_text(self,t,n):return self.backends[0].trim_text(t,n)

def mutate_tags(documents,query_speaker,kind,seed):
    docs=copy.deepcopy(documents)
    original=[m.group(1) for d in docs for m in TAG.finditer(d['text'])]
    inventory=sorted(set(original+([query_speaker] if query_speaker else [])))
    if kind=='rename':
        mapping=dict(zip(inventory,list(reversed(inventory))))
        new=[mapping[x] for x in original];query_speaker=mapping.get(query_speaker,query_speaker)
    elif kind=='shuffle':
        new=list(original);random.Random(seed).shuffle(new)
        # Preserve counts but ensure a nontrivial permutation when multiple
        # labels exist; it is still not guaranteed to break every true identity.
        if new==original and len(set(new))>1:new=new[1:]+new[:1]
        indices=[i for i,d in enumerate(docs) for _ in TAG.finditer(d['text'])]
        def linked(tags):return {indices[j] for j,t in enumerate(tags) if t==query_speaker}
        feasible=False
        q_positions=[j for j,t in enumerate(original) if t==query_speaker]
        unlinked_positions=[j for j,t in enumerate(original) if indices[j] not in linked(original)]
        if q_positions and unlinked_positions:
            feasible=True
            if linked(original)==linked(new):
                new=list(original);a=q_positions[0];b=unlinked_positions[0];new[a],new[b]=new[b],new[a]
        for doc_index in sorted(linked(original)):
            q=[j for j,t in enumerate(original) if indices[j]==doc_index and t==query_speaker]
            other=[j for j,t in enumerate(original) if indices[j]!=doc_index and t!=query_speaker]
            if len(other)>=len(q):
                feasible=True
                if linked(original)==linked(new):
                    new=list(original)
                    for a,b in zip(q,other):new[a],new[b]=new[b],new[a]
                break
    else:raise ValueError('Unknown cue intervention')
    iterator=iter(new)
    for d in docs:
        d['text']=TAG.sub(lambda m:next(iterator)+':',d['text'])
        d['speaker_tags']=sorted(set(TAG.findall(d['text'])))
    report={'tag_occurrences':len(original),'changed_history_occurrences':sum(a!=b for a,b in zip(original,new)),
            'relation_preserving':kind=='rename','histogram_preserved':sorted(original)==sorted(new)}
    if kind=='shuffle':report.update(query_link_membership_change_feasible=feasible,query_link_membership_changed=linked(original)!=linked(new))
    return docs,query_speaker,report

def input_row(identifier,dataset,arm,documents,selected_ids,query,timestamp,speaker,backend,budget,diagnostic=False):
    by={d['id']:d for d in documents}
    if len(by)!=len(documents) or any(i not in by for i in selected_ids):raise ValueError('Foreign/duplicate records')
    evidence,truncated=pack([by[i] for i in selected_ids],query,timestamp,speaker,backend,budget)
    messages=reader_messages(query,timestamp,speaker,evidence)
    return {'id':identifier,'dataset':dataset,'arm':arm,'diagnostic':diagnostic,'messages':messages,
            'ranked_ids':selected_ids,'selected_ids':[d['id'] for d in evidence],'truncated_ids':truncated,
            'query_speaker':speaker,'selected_query_link_ids':[d['id'] for d in evidence if speaker and speaker in d.get('speaker_tags',[])],
            'max_model_input_tokens':backend.input_tokens(messages),'query':query}

def operational_rows(identifier,neutral,tagged,query,backend,config,seed):
    """Deliberately accepts no case/gold object or reference labels."""
    n=neutral['documents'];s=tagged['documents'];sp=tagged['query_speaker'];stamp=neutral['query_timestamp'];k=config['retrieval_k']
    nr=[d['id'] for d in choose(n,query,'bm25',k)]
    sr=[d['id'] for d in choose(s,query,'speaker_bm25',k,sp,config['speaker_boost'])]
    definitions=[('p00',n,nr,None),('p10',n,sr,None),('p01',s,nr,sp),('p11',s,sr,sp)]
    control={}
    for kind in ['shuffle','rename']:
        docs,q,report=mutate_tags(s,sp,kind,seed)
        ordered=[d['id'] for d in choose(docs,query,'speaker_bm25',k,q,config['speaker_boost'])]
        definitions.append(('p_'+kind,docs,ordered,q));control[kind]=report
    definitions.append(('p_no_history',n,[],None))
    out=[input_row(identifier,'voxmem',arm,docs,ids,query,stamp,q,backend,config['max_input_tokens']) for arm,docs,ids,q in definitions]
    return out,control

def prepare_vox(base_config,destination,models):
    config=load(base_config);dest=Path(destination)
    if dest.exists():raise ValueError('New preparation directory required')
    frontend=FrozenFrontend(Path(config['results_root'])/'frontend_cache',frontend_identity(config))
    original={r['id']:r for r in rows(Path(config['results_root'])/'public_main/predictions.jsonl') if r['dataset']=='voxmem' and r['method']=='prompt_bm25'}
    cases=sorted((c for c in selected_cases(config) if c['dataset']=='voxmem'),key=lambda c:c['id'])
    if len(cases)!=379 or set(original)!={c['id'] for c in cases}:raise ValueError('Complete original frozen379 required')
    budgets=[TokenBudget(m['model_path']) for m in models];backend=CommonBudget(budgets)
    outputs=[];labels=[];controls=[]
    for i,c in enumerate(cases):
        view=visible(c);neutral=render_frontend(view,frontend,.65,speakers=False);tagged=render_frontend(view,frontend,.65,speakers=True)
        if neutral['frontend_errors'] or tagged['frontend_errors']:raise ValueError('Original acquisitions must be available, no silentcase omission')
        query=correction_text(original[c['id']])
        if not query:raise ValueError('Original shared question rewrite absent')
        ordinary,control=operational_rows(c['id'],neutral,tagged,query,backend,config,42+i)
        outputs.extend(ordinary);controls.append({'id':c['id'],**control})
        # Only after normal inputs are complete do we access ground truth.
        gold=c['gold'];labels.append({'id':c['id'],'item_id':c['id'],'dataset':'voxmem','group_id':c['group_id'],
                                      'reference':gold['answers'][0],'answers':gold['answers'],'expected_abstention':gold['expected_abstention'],
                                      'evidence_ids':gold['evidence_ids'],'evidence_type':gold['evidence_type'],
                                      'answer_type':gold['answer_type'],'answer_normalization':gold['answer_normalization'],
                                      'memory_operation':gold['memory_operation'],'label_origin':'publisher_annotations'})
        if not gold['expected_abstention']:
            selected=[d['id'] for d in tagged['documents'] if d['id'] in gold['evidence_ids']]
            outputs.append(input_row(c['id'],'voxmem','oracle_evidence_asr',tagged['documents'],selected,query,tagged['query_timestamp'],tagged['query_speaker'],backend,config['max_input_tokens'],True))
            refs=render_frontend(view,frontend,.65,reference=gold['reference_documents'],speakers=True)
            outputs.append(input_row(c['id'],'voxmem','oracle_evidence_reference',refs['documents'],selected,gold['reference_query'],refs['query_timestamp'],refs['query_speaker'],backend,config['max_input_tokens'],True))
        if (i+1)%50==0:print(json.dumps({'CPU_prepared_vox':i+1}),flush=True)
    if len(outputs)!=379*7+321*2:raise ValueError('Wrong expected arm/eligibility population')
    for r in outputs:
        for m,b in zip(models,budgets):
            if b.input_tokens(r['messages'])>config['max_input_tokens']:raise ValueError('Common content overflows a reader')
    dest.mkdir(parents=True)
    write_rows(dest/'inputs.jsonl',outputs);write_rows(dest/'labels.jsonl',labels);write_rows(dest/'cue_checks.jsonl',controls)
    contract={'version':'corrected_query_revision_v1','cases':379,'answerable':321,'refusal':58,'inputs':len(outputs),
              'models':models,'base_config':config,'common_actual_content_for_readers':True,'input_budget':config['max_input_tokens'],
              'fixed_question':'one saved original prompt_bm25 rewrite per question for all ordinary arms',
              'diagnostics_use_gold':True,'ordinary_arms_use_gold':False,'all_new_corners_required':True,
              'old_failed_replay_gate_not_reversed':True,'input_signature':signature(outputs),'label_signature':signature(labels),
              'case_ids':[c['id'] for c in cases],'answerable_ids':[c['id'] for c in cases if not c['gold']['expected_abstention']],
              'probe_ids':[c['id'] for c in cases[::47]][:8],'modes':['free','json'],'expected_generations_per_model':len(outputs)*2,
              'status':'CPU_prepared_not_model_generated'}
    save(dest/'contract.json',contract);return contract

def main():
    p=argparse.ArgumentParser();p.add_argument('--base-config',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--model-spec',type=Path,required=True);a=p.parse_args()
    print(json.dumps(prepare_vox(a.base_config,a.destination,load(a.model_spec)['models'])))

if __name__=='__main__':main()
