"""Explicit terminal-allocation reconciliation, retaining every original receipt.

This closes unused internal reservations under the already user-confirmed
tariff; it never claims a cash refund or verified provider invoice.
"""
import copy,math

def close_terminal_reservations(state,site,raw_sacct,queue_empty):
    if not queue_empty:raise ValueError('Existing queue must be empty before explicit closure')
    if (state.get('limit_cny'),state.get('cny_per_gpu_hour'),site.get('cny_per_gpu_hour'),site.get('billing_quantum_seconds'),site.get('other_costs_cny'))!=(200.,6.5,6.5,3600,0):raise ValueError('Exact confirmed budget/tariff required')
    if site.get('additional_fees_verified') is not True:raise ValueError('No-extra-fee confirmation required')
    if any(j.get('status') not in {'accounted','rejected_no_allocation'} for j in state['jobs']):raise ValueError('Every old attempt must be terminal/accounted')
    data={}
    for line in raw_sacct.splitlines():
        if not line.strip():continue
        fields=line.strip().split('|')
        if len(fields)!=5 or fields[0] in data:raise ValueError('Unique exact raw allocation records required')
        data[fields[0]]=fields
    expected={j['slurm_id'].split(';')[0] for j in state['jobs'] if j.get('slurm_id')}
    if set(data)!=expected:raise ValueError('Receipt population mismatch')
    out=copy.deepcopy(state);changes=[]
    for j in out['jobs']:
        old=j['reserved_cny']
        if isinstance(old,bool) or not isinstance(old,(int,float)) or not math.isfinite(old) or old<0:raise ValueError('Bad prior reservation')
        if not j.get('slurm_id'):
            if j.get('status')!='rejected_no_allocation' or old!=0 or not j.get('reservation_reconciliation'):raise ValueError('Only previously proven zero-allocation rejection allowed')
            continue
        raw=data[j['slurm_id'].split(';')[0]];r=j['scheduler_receipt']
        if raw[1] not in {'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY'}:raise ValueError('Nonterminal allocation')
        if [r['state'],r['exit_code'],str(r['elapsed_seconds']),r['allocated_resources']]!=raw[1:]:raise ValueError('Stored/fresh scheduler receipts differ')
        tres=dict(part.split('=',1) for part in raw[4].split(','))
        if tres.get('gres/gpu')!='1':raise ValueError('Only actual one-GPU allocations in this ledger')
        seconds=int(raw[3])
        if seconds<=0 or seconds>j['reserved_gpu_seconds']:raise ValueError('Allocation duration exceeds original bound')
        cost=math.ceil(seconds/3600)*6.5
        if cost>old:raise ValueError('Cannot reduce a reservation below actual bound')
        if 'terminal_closure_20261113' in j:
            if j['reserved_cny']!=j['terminal_closure_20261113']['closed_bound_cny']:raise ValueError('Closure modified')
            continue
        j['terminal_closure_20261113']={'previous_reserved_cny':old,'closed_bound_cny':cost,'released_unused_internal_reservation_cny':old-cost,'elapsed_seconds':seconds,'source':'Fresh terminal sacct plus user-confirmed6.5/whole-card-hour/no-extra-fees','cash_refund_claimed':False,'platform_invoice_verified':False}
        j['reserved_cny']=cost;changes.append({'job':j['slurm_id'],**j['terminal_closure_20261113']})
    total=sum(j['reserved_cny'] for j in out['jobs'])
    if total>200:raise ValueError('Budget exceeded')
    return out,{'previous_reserved_cny':sum(j['reserved_cny'] for j in state['jobs']),'closed_terminal_bound_cny':total,'maximum_remaining_under_user_cap_cny':200-total,'changes':changes,'cash_refund_claimed':False,'invoice_verified':False,'no_new_job_submitted':True}
