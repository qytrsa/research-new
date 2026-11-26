"""Export manuscript tables only from complete, reconciled actual follow-up results."""
import argparse,json
from pathlib import Path
from .grounded_followup_data import save,sha

NAMES={'fixed_hard_065':'Fixed0.65','evo_calibrated_fixed':'Evo-fixed',
       'evo_update':'Evo-update','evo_gated':'Evo-gated','evo_top5':'Evo-top5',
       'continuous_record_earliest':'Record-earliest'}

def pct(x):return f'{100*x:.2f}'
def table(caption,label,columns,header,body,wide=False):
    kind='longtable' if wide else 'tabular'
    rows='\n'.join(' & '.join(str(v) for v in row)+r' \\' for row in body)
    core='\\begin{'+kind+'}{'+columns+'}\n\\toprule\n'+' & '.join(header)+r' \\'+'\n\\midrule\n'+rows+'\n\\bottomrule\n\\end{'+kind+'}\n'
    if wide:return '\\paragraph{'+caption+'}\n{\\small\n'+core+'}\n'
    return '\\begin{table}[t]\n\\centering\n\\small\n'+core+'\\caption{'+caption+'}\n\\label{'+label+'}\n\\end{table}\n'

def run(ae,audio,live,reconciled,paper):
    paths={'ae':Path(ae)/'summary.json','audio':Path(audio)/'summary.json',
           'live':Path(live)/'complete.json','reconciled':Path(reconciled)/'summary.json'}
    data={k:json.loads(p.read_text(encoding='utf-8')) for k,p in paths.items()}
    if not all(v['complete'] for v in data.values()):raise ValueError('No partial or planned results in manuscript tables')
    e,d,l,r=(data[k] for k in ['ae','audio','live','reconciled'])
    if l['actual_live_calls']!=80 or r['test_shadow_cells_reconciled']!=288:raise ValueError('Complete actual80 live study required')
    if not r['reply_verification_outcomes_reconciled'] or not r['all_reported_successful_replies_pass_post_request_waveform_reverification']:raise ValueError('Actual post-request reply-outcome revalidation required')
    primary=d['primary_test'];record=next(x for x in primary if x['method']=='continuous_record_earliest')
    if record['exact_target_or_refusal_correct']!=r['test_exact_target_or_refusal_correct']:raise ValueError('Primary physical/replay result mismatch')
    if len(primary)!=6 or any(x['cases']!=48 or x['present']!=36 or x['absent']!=12 for x in primary):raise ValueError('Frozen held-out comparison population mismatch')
    out=Path(paper)/'tables';out.mkdir(exist_ok=True)
    produced={}
    def emit(name,text):
        path=out/name
        if path.exists():raise FileExistsError('Preserve earlier manuscript exports')
        path.write_text(text,encoding='utf-8');produced[str(path)]=sha(path)
    human=[]
    for name,v in [('Native Phi',e['conditions']['native']),('JSON answer field',e['conditions']['answer_field_json']),
                   ('Dev-calibrated token-F1',e['metric_controls']['dev_selected_token_f1']),('Exact match',e['metric_controls']['exact_match'])]:
        human.append([name,f"{v['correct_agreement_count']}/{e['human_majority_resolved']}",pct(v['balanced_agreement_full_denominator']),pct(v['sensitivity_full_denominator']),pct(v['specificity_full_denominator'])])
    emit('grounded_human.tex',table('Agreement with publisher-human majority labels on200 selected AnswerEquivalence tuples;199 are resolved and one tied tuple is retained separately. Sensitivity, specificity and balanced agreement are percentages. JSON inherits answer-content labels and is a format diagnostic, not independent whole-response human assessment.',
          'tab:grounded-human','lrrrr',['Evaluator','Agree','Balanced','Sens.','Spec.'],human))
    body=[]
    for x in primary:
        body.append([NAMES[x['method']],f"{x['exact_target_or_refusal_correct']}/48",f"{x['returning_exact_target_correct']}/36",f"{12-x['first_observation_false_authorizations']}/12",x['wrong_person_access_all_cases'],x['returning_rejections'],pct(x['returned_earlier_text_wer_including_rejection_deletions'])])
    emit('grounded_ami_primary.tex',table('Held-out AMI fixed-intent memory replay:48 source turns from12 people in three meeting families. Joint counts correct earliest-record selections and correct first-observation refusals; wrong-person access and rejected returns are separate errors. Selected-caption WER includes rejection deletions. Six policies share actual CPU frontend outputs; only Record-earliest replies are physically attempted. Delivery failures are reported separately.',
          'tab:grounded-ami','lrrrrrr',['Policy','Joint','Return','Refuse','Wrong','Reject',r'WER(\%)'],body))
    for role in ['development','test']:
        body=[]
        for x in d['all_role_order_summaries']:
            if x['role']!=role:continue
            body.append([x['order_seed'],NAMES[x['method']],x['exact_target_or_refusal_correct'],x['returning_exact_target_correct'],x['first_observation_false_authorizations'],x['same_person_wrong_time'],x['wrong_person_access_all_cases'],x['returning_rejections']])
        emit('grounded_orders_'+role+'.tex',table(role.capitalize()+' policy outcomes under three dependent cached within-meeting orders. These are neither additional subjects nor additional physical calls.','', 'rlrrrrrr',
             ['Order','Policy','Joint','Return','False auth.','Wrong time','Wrong user','Reject'],body,True))
    body=[]
    for x in primary:
        p=x['partition']
        body.append([NAMES[x['method']],pct(p['b3_precision']) if p['applicable'] else '--',pct(p['b3_recall']) if p['applicable'] else '--',pct(p['b3_f1']) if p['applicable'] else '--',pct(p['fragmentation_macro_people']) if p['applicable'] else '--',p['predicted_entities'] if p['applicable'] else '--',p['contaminated_entities'] if p['applicable'] else '--'])
    emit('grounded_partitions.tex',table('Canonical held-out entity partitions. B-cubed scores and fragmentation are percentages; record-based retrieval has no discrete entity partition.',
         'tab:grounded-partitions','lrrrrrr',['Policy','B3-P','B3-R','B3-F1','Fragment.','Entities','Contam.'],body))
    emit('grounded_delivery.tex',table('Physical primary-policy response outcomes. Eventual source capture allows at most three pre-neural transport invocations per case; first-invocation results and all retries remain separate. Failed reply gates remain failures. Waveform receipt does not establish semantic correctness or device-audible timing.',
        'tab:grounded-delivery','lr',['Endpoint','Count'],[
         ['Source-valid CPU-processed cases',f"{l['actual_live_calls']}/80"],
         ['Transport invocations, including retries',r['transport_invocations']],
         ['First-invocation source-valid cases',f"{r['first_invocation_source_valid_cases']}/80"],
         ['First-invocation verified generated replies',f"{r['first_invocation_verified_replies']}/80"],
         ['Verified generated replies, all roles',f"{r['verified_client_replies']}/80"],
         ['Failed reply gates, all roles',f"{r['failed_client_replies']}/80"],
         ['Verified generated replies, test',f"{r['test_verified_client_replies']}/48"],
         ['Test correct-record caption/refusal delivered',f"{r['test_correct_record_caption_or_refusal_delivered']}/48"],
         ['Correct test record but empty caption',r['test_source_record_correct_but_caption_empty']]]))
    save(Path(paper)/'GROUNDED_TABLES_MANIFEST.json',{'complete':True,'actual_results_only':True,'sources':{k:{'path':str(p),'sha256':sha(p)} for k,p in paths.items()},
        'code_sha256':sha(__file__),'produced':produced,'main_table_counts_are_not_open_qa_semantic_accuracy':True,'new_model_calls':0})
    print(json.dumps({'complete':True,'actual_tables_written':len(produced)}))

def main():
    p=argparse.ArgumentParser()
    for name in ['ae','audio','live','reconciled','paper']:p.add_argument('--'+name,required=True)
    a=p.parse_args();run(a.ae,a.audio,a.live,a.reconciled,a.paper)
if __name__=='__main__':main()
