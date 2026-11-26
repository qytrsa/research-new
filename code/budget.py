"""One shared conservative ledger for old/new BSCC jobs, never automatic refunds."""
import math
import os
import subprocess
import sys
from pathlib import Path
from .io_utils import load,save

LIMIT=200.;GPU_CAP=178.75;RATE=6.5
STAGES={'smoke':1800,'pilot':9000,'main':43200,'lora_smoke':1200,'lora':7200,'controls':14400,'lora_eval':3600,'replication':7200}
STAGES.update({'public_smoke':1800,'public_pilot':1800,'public_asr':14400,'public_main':21600,'public_controls':21600,'public_diagnostics':10800,'public_lora_smoke':1200,'public_lora':5400,'public_lora_eval':10800})
STAGES['public_judge']=3600


def stage_seconds(stage,config):
    overrides=config.get('stage_walltime_seconds',{})
    if overrides and config.get('cost_protocol') not in {'forced_full_context_v2','forced_full_context_batch_v3'}:raise ValueError('Walltime overrides require an explicit measured cost protocol')
    if any(k not in STAGES or not k.startswith('public_') or isinstance(v,bool) or not isinstance(v,int) or not 60<=v<=43200 for k,v in overrides.items()):raise ValueError('Invalid public stage walltime')
    return overrides.get(stage,STAGES[stage])


def gpu_ceiling(site):
    cap=site.get('gpu_reserved_cap_cny',GPU_CAP)
    if isinstance(cap,bool) or not isinstance(cap,(int,float)) or not math.isfinite(cap) or not 0<cap<=LIMIT:raise ValueError('GPU ceiling exceeds authorized total')
    if cap>GPU_CAP and (site.get('additional_fees_verified') is not True or not site.get('gpu_budget_release_source')):raise ValueError('Fee verification and user budget provenance required to release the fee buffer')
    fees=site.get('other_costs_cny')
    if isinstance(fees,bool) or not isinstance(fees,(int,float)) or not math.isfinite(fees) or fees<0:raise ValueError('Verified finite other fees required')
    return min(cap,LIMIT-fees)


def authorize(state,site,seconds):
    if seconds<=0 or not math.isfinite(seconds):raise ValueError('Finite positive walltime required')
    if site.get('cny_per_gpu_hour')!=RATE or state.get('limit_cny',LIMIT)!=LIMIT:raise ValueError('Reverify tariff and total limit')
    if not all(site.get(k) is True for k in ['cluster_verified','gres_verified','environment_verified','balance_verified','additional_fees_verified']):raise ValueError('Actual site, fee and balance verification required')
    if site.get('cluster')!='BSCC-N32-H' or site.get('partition')!='gpu' or not site.get('scheduler_cluster'):raise ValueError('Wrong BSCC cluster or unverified scheduler name')
    if not site.get('checked_at') or not site.get('evidence_file'):raise ValueError('Site verification provenance missing')
    fees=site.get('other_costs_cny');balance=site.get('available_balance_cny')
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 for x in [fees,balance]):raise ValueError('Finite actual balance/other charges required')
    if any(j.get('status') in {'submitting','submitted','ambiguous'} for j in state.get('jobs',[])):raise ValueError('Account prior outstanding job first; no duplicate submission')
    quantum=site.get('billing_quantum_seconds')
    if isinstance(quantum,bool) or not isinstance(quantum,(int,float)) or not math.isfinite(quantum) or quantum<=0:raise ValueError('Actual billing quantum must be verified')
    amounts=[j['reserved_cny'] for j in state.get('jobs',[])]
    if any(not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 for x in amounts):raise ValueError('Invalid reserved job charge')
    used=sum(amounts);cost=math.ceil(seconds/quantum)*quantum/3600*RATE
    if used+cost>gpu_ceiling(site)+1e-9 or used+cost+fees>LIMIT+1e-9 or cost>balance:raise ValueError('200 CNY total / verified GPU ceiling or verified balance exceeded')
    return cost


def render(stage,config_path,root,resume=False,checkpoint=None):
    import shlex
    root=Path(root);config_file=root/config_path
    seconds=stage_seconds(stage,load(config_file) if config_file.exists() else {})
    site_path=root/'.local/bscc_site_verified.json'
    profile=load(site_path).get('execution_profile') if site_path.exists() else None
    if profile not in {None,'bscc_aarch64_cuda126'}:raise ValueError('Unsupported verified execution profile')
    cpus=32 if profile else 4
    lines=['#!/bin/bash','#SBATCH --partition=gpu','#SBATCH --nodes=1','#SBATCH --ntasks=1','#SBATCH --gres=gpu:1',f'#SBATCH --cpus-per-task={cpus}','#SBATCH --mem=48G',
           f'#SBATCH --time={seconds//3600:02d}:{seconds%3600//60:02d}:{seconds%60:02d}',f'#SBATCH --job-name=np27_{stage}',
           '#SBATCH --output=results/bscc/neurips-%j.log','set -euo pipefail','cd "${SLURM_SUBMIT_DIR:?}"',
           'export SPEECHLAB_COMPUTE_TARGET=bscc_a100','export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1','export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4',
           'PYTHON="$PWD/.venvs/neurips/bin/python"','test -x "$PYTHON"',
           '"$PYTHON" -m neurips_20261111.code.'+('public_cli' if stage.startswith('public_') else 'cli')+' campaign --config '+shlex.quote(str(config_path))+' --stage '+stage+' --execute'+(' --resume' if resume else '')+(' --checkpoint '+shlex.quote(str(checkpoint)) if checkpoint else '')]
    if profile:
        lines=[line for line in lines if not line.startswith(('#SBATCH --cpus-per-task=','#SBATCH --mem='))]
        lines.insert(6,'#SBATCH --qos=gpugpu')
        marker='PYTHON="$PWD/.venvs/neurips/bin/python"'
        lines.insert(lines.index(marker),'source "$PWD/.local/arm_runtime.sh"')
    path=root/'neurips_20261111/deploy'/f'{stage}.sbatch';path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',encoding='utf8',newline='\n') as f:f.write('\n'.join(lines)+'\n')
    return path


def submit(stage,config_path,root,execute=False,resume=False,checkpoint=None):
    import getpass
    if not execute:raise PermissionError('Explicit submit execution required')
    if sys.platform!='linux' or getpass.getuser()!='scx8072' or os.environ.get('SLURM_JOB_ID'):raise PermissionError('Submit from verified scx8072 login node only')
    root=Path(root);policy=load(root/'.aris/resource_policy.json')
    if policy.get('gpu_execution')!='released_by_user' or policy.get('authorized_targets',{}).get('bscc_a100') is not True:raise PermissionError('User deployment hold remains active')
    import fcntl
    folder=root/'results/bscc';folder.mkdir(parents=True,exist_ok=True)
    with (folder/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        site=load(root/'.local/bscc_site_verified.json');path=folder/'budget.json';state=load(path) if path.exists() else {'limit_cny':LIMIT,'cny_per_gpu_hour':RATE,'jobs':[]}
        if stage.startswith('public_'):from .public_jobs import validate_job_inputs
        else:from .preflight import validate_job_inputs
        validate_job_inputs(load(root/config_path),stage,resume,checkpoint)
        seconds=stage_seconds(stage,load(root/config_path));cost=authorize(state,site,seconds)
        if stage not in {'smoke','public_smoke'}:
            smoke_path=folder/('public_smoke.json' if stage.startswith('public_') else 'neurips_smoke.json')
            smoke=load(smoke_path) if smoke_path.exists() else {}
            if smoke.get('actual_run') is not True or smoke.get('passed') is not True:raise ValueError('Actual new-protocol A100 smoke required')
            if stage.startswith('public_') and smoke.get('config')!=load(root/config_path):raise ValueError('Actual smoke must match this exact public configuration')
        script=render(stage,config_path,root,resume,checkpoint);job={'stage':'neurips_'+stage,'resume':resume,'checkpoint':checkpoint,'reserved_cny':cost,'reserved_gpu_seconds':seconds,'status':'submitting'};state['jobs'].append(job);save(path,state)
        try:
            p=subprocess.run(['sbatch','--parsable','--clusters='+site['scheduler_cluster'],str(script)],cwd=root,capture_output=True,text=True)
        except Exception:
            job['status']='ambiguous';save(path,state);raise
        job.update(status='submitted' if p.returncode==0 else 'ambiguous',stdout=p.stdout,stderr=p.stderr,returncode=p.returncode)
        if p.returncode==0:job['slurm_id']=p.stdout.strip()
        save(path,state)
        if p.returncode:raise RuntimeError('Ambiguous submission; inspect scheduler before any retry')
        return job


def account(root,slurm_id,receipt):
    """Keep full reservation, even on failure; scheduler receipt required."""
    root=Path(root)
    if receipt.get('job_id')!=slurm_id or receipt.get('state') not in {'COMPLETED','FAILED','TIMEOUT','CANCELLED','OUT_OF_MEMORY'} or not receipt.get('evidence_file'):raise ValueError('Terminal scheduler accounting evidence required')
    import fcntl
    path=root/'results/bscc/budget.json'
    with (path.parent/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=load(path);matches=[j for j in state['jobs'] if j.get('slurm_id')==slurm_id]
        if len(matches)!=1:raise ValueError('Unique submitted job not found')
        matches[0].update(status='accounted',scheduler_receipt=receipt);save(path,state)
    return matches[0]
