"""Explicit serial A100 submission through the existing shared budget ledger."""
import argparse,datetime,getpass,json,os,shlex,subprocess,sys
from pathlib import Path
from .io_utils import load,save
from .budget import authorize,account

def capture(args):
    p=subprocess.run(args,check=True,text=True,capture_output=True)
    return p.stdout

def close_old(root):
    import fcntl
    from .revision_budget import close_terminal_reservations
    folder=root/'results/bscc';path=folder/'budget.json'
    with (folder/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=load(path);site=load(root/'.local/bscc_site_verified.json')
        if any(j.get('stage','').startswith('revision_') for j in state['jobs']):raise ValueError('Historical closure only before first revision allocation')
        queue=capture(['squeue','-h','-u','scx8072','-o','%i'])
        ids=','.join(j['slurm_id'].split(';')[0] for j in state['jobs'] if j.get('slurm_id'))
        receipt=capture(['sacct','-X','-n','-P','-j',ids,'--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'])
        revised,report=close_terminal_reservations(state,site,receipt,not queue.strip())
        backup=folder/'budget_before_revision_closure_20261113.json'
        if backup.exists():raise ValueError('Closure backup already exists; inspect prior report rather than redoing')
        save(backup,state);(folder/'revision_historical_terminal_sacct_20261113.txt').write_text(receipt,encoding='utf-8')
        save(path,revised);save(folder/'revision_historical_closure_20261113.json',report)
        return report

def render(config_path,stage,seconds):
    lines=['#!/bin/bash','#SBATCH --partition=gpu','#SBATCH --nodes=1','#SBATCH --ntasks=1','#SBATCH --gres=gpu:1','#SBATCH --qos=gpugpu',
        '#SBATCH --time='+f'{seconds//3600:02}:{seconds%3600//60:02}:{seconds%60:02}',
        '#SBATCH --job-name=revision_'+stage,'#SBATCH --output=results/bscc/revision-%j.log',
        'set -euo pipefail','cd "${SLURM_SUBMIT_DIR:?}"','source "$PWD/.local/arm_runtime.sh"',
        'export SPEECHLAB_COMPUTE_TARGET=bscc_a100','export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false',
        'export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 CUBLAS_WORKSPACE_CONFIG=:4096:8','export PYTHONPATH="$PWD/.local/readiness_revision_deps:$PWD"',
        '"$PWD/.venvs/neurips/bin/python" -u -m neurips_20261111.code.revision_job run --config '+shlex.quote(config_path)+' --stage '+shlex.quote(stage)]
    return '\n'.join(lines)+'\n'

def submit(root,config_path,stage):
    import fcntl
    if sys.platform!='linux' or getpass.getuser()!='scx8072' or os.environ.get('SLURM_JOB_ID'):raise PermissionError('Submit only from verified scx8072 login')
    policy=load(root/'.aris/resource_policy.json')
    if policy.get('gpu_execution')!='released_by_user' or policy.get('authorized_targets',{}).get('bscc_a100') is not True:raise PermissionError('Explicit user A100 release required')
    c=load(root/config_path);seconds=c['stage_seconds'][stage]
    if stage not in {'smoke','small','strong_pilot','strong','adaptation'} or seconds!={'smoke':3600,'small':7200,'strong_pilot':3600,'strong':10800,'adaptation':7200}[stage]:raise ValueError('Undeclared stage/hard limit')
    # CPU prepared inputs and source validation are required before any paid allocation.
    load(root/c['source']/'SOURCE_VALIDATION.json');load(root/c['prepared_vox']/'contract.json')
    if stage!='smoke':
        smoke=load(root/c['output']/'smoke_complete.json')
        if smoke.get('passed') is not True or smoke.get('config')!=c:raise ValueError('Matching actual smoke required')
        if stage=='small' and smoke['small_reader_projected_seconds']>seconds*.85:raise ValueError('Measured small-reader timing does not fit hard wall limit')
        if stage=='adaptation' and smoke['adaptation_projected_seconds']>seconds*.85:raise ValueError('Measured three-seed adaptation timing does not fit hard wall limit')
    if stage in {'strong_pilot','strong'}:
        m=next(x for x in c['models'] if x['key']=='strong')
        if load(root/m['model_path']/'TRANSFER_VERIFIED.json').get('all_remote_verified') is not True:raise ValueError('Verified complete strong-reader transfer required')
        if stage=='strong' and load(root/c['output']/'strong_pilot_complete.json')['projected_all_seconds_with_25pct_margin']>seconds*.90:raise ValueError('Measured strong-reader timing does not fit hard wall limit')
    folder=root/'results/bscc';state_path=folder/'budget.json'
    with (folder/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=load(state_path);site=load(root/'.local/bscc_site_verified.json')
        if any(j.get('stage')=='revision_'+stage for j in state['jobs']):raise ValueError('Stage already attempted; no automatic duplicate/retry')
        if stage in {'strong','strong_pilot'} and any(j.get('stage')=='revision_strong_combined' for j in state['jobs']):raise ValueError('Combined strong attempt already exists')
        if capture(['squeue','-h','-u','scx8072','-o','%i']).strip():raise ValueError('Existing queue must finish before serial revision job')
        cost=authorize(state,site,seconds)
        script=folder/('revision_'+stage+'.sbatch');script.write_text(render(config_path,stage,seconds),encoding='utf-8')
        job={'stage':'revision_'+stage,'reserved_gpu_seconds':seconds,'reserved_cny':cost,'status':'submitting','config':config_path,'submitted_at':datetime.datetime.now(datetime.timezone.utc).isoformat()}
        state['jobs'].append(job);save(state_path,state)
        try:p=subprocess.run(['sbatch','--parsable','--clusters='+site['scheduler_cluster'],str(script)],capture_output=True,text=True,cwd=root,env={k:v for k,v in os.environ.items() if k!='CUDA_VISIBLE_DEVICES'})
        except Exception:
            job['status']='ambiguous';save(state_path,state);raise
        job.update(status='submitted' if p.returncode==0 else 'ambiguous',stdout=p.stdout,stderr=p.stderr,returncode=p.returncode)
        if p.returncode==0:job['slurm_id']=p.stdout.strip()
        save(state_path,state)
        if p.returncode:raise RuntimeError('Inspect ambiguous scheduler attempt; never automatically retry')
        return job

def terminal_account(root,job_id):
    raw=capture(['sacct','-X','-n','-P','-j',job_id.split(';')[0],'--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES']).strip()
    fields=raw.split('|')
    if len(fields)!=5 or fields[0]!=job_id.split(';')[0]:raise ValueError('Unique scheduler allocation receipt required')
    evidence=root/'results/bscc'/('revision_'+fields[0]+'_terminal.txt');evidence.write_text(raw+'\n',encoding='utf-8')
    receipt={'job_id':job_id,'state':fields[1],'exit_code':fields[2],'elapsed_seconds':int(fields[3]),'allocated_resources':fields[4],'evidence_file':str(evidence.relative_to(root))}
    return account(root,job_id,receipt)

def kernel_witness(dest):
    from .runtime import require_a100
    require_a100('.aris/resource_policy.json')
    import torch,random,numpy as np
    random.seed(42);np.random.seed(42);torch.manual_seed(42)
    if torch.cuda.device_count()!=1 or 'A100' not in torch.cuda.get_device_name():raise PermissionError('A100 only')
    a=torch.arange(64,dtype=torch.float32,device='cuda').reshape(8,8);b=a@a.T;torch.cuda.synchronize()
    if not torch.allclose(b.cpu(),a.cpu()@a.cpu().T):raise RuntimeError('Same-job CUDA kernel mismatch')
    report={'actual_run':True,'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'cuda':torch.version.cuda,'job_id':os.environ['SLURM_JOB_ID'],'kernel_passed':True,'seed':42}
    save(Path(dest)/'kernel_witness.json',report);return report

def reader_projection(report,prepared):
    # Pilot repeats all its preselected cohorts; production repeats those same
    # cohorts once, rather than multiplying replay time by population ratio.
    return report['model_load_seconds']+report['first_pass_seconds']/report['expected_per_mode']*load(Path(prepared)/'contract.json')['inputs']+report['replay_seconds']

def run(c,stage):
    from .revision_reader import execute
    output=Path(c['output']);kernel_witness(output/('adaptation_kernel' if stage=='adaptation' else stage))
    if stage=='smoke':
        from .revision_acquire import acquire
        from .revision_probe import prepare
        from .revision_adaptation import run as adapt
        acquire(c,c['source'],c['acquisitions'],'.aris/resource_policy.json')
        prepare(c['source'],c['acquisitions'],c['prepared_probe'],c['models'])
        reports=[]
        for name,key in [('vox',c['prepared_vox']),('probe',c['prepared_probe'])]:
            reports.append(execute(c,key,output/('pilot_small_'+name),'small','.aris/resource_policy.json',True))
        timing=adapt(c,c['acquisitions'],output/'adaptation_pilot','.aris/resource_policy.json',seeds=(42,),steps=2)
        projection=sum(reader_projection(r,p) for r,p in zip(reports,[c['prepared_vox'],c['prepared_probe']]))*1.25
        # Six CE evaluations/fit, at most two dev-generation candidates/fit;
        # include all heldout generation and seed42's extra exposed Vox QA.
        adapt_seconds=3*(300*timing['optimization_seconds_per_step']+6*timing['development_ce_seconds']+4*timing['model_load_seconds']+(2*128+256)*timing['generation_seconds_per_example'])
        vox_reader_seconds=reports[0]['first_pass_seconds']/reports[0]['expected_per_mode']*1516/2
        adapt_seconds=(adapt_seconds+(379+128+256)*timing['generation_seconds_per_example']+2*timing['model_load_seconds']+vox_reader_seconds)*1.25
        save(output/'smoke_complete.json',{'passed':True,'actual_run':True,'config':c,'reports':reports,'small_reader_projected_seconds':projection,'adaptation_projected_seconds':adapt_seconds,'adaptation_pilot':timing,'projection_factor':1.25,'no_score_based_population_selection':True})
    elif stage=='strong_pilot':
        pilots=[]
        for name,prepared in [('vox',c['prepared_vox']),('probe',c['prepared_probe'])]:pilots.append(execute(c,prepared,output/('pilot_strong_'+name),'strong','.aris/resource_policy.json',True))
        projected=sum(reader_projection(r,p) for r,p in zip(pilots,[c['prepared_vox'],c['prepared_probe']]))*1.25
        save(output/'strong_pilot_complete.json',{'actual_run':True,'pilots':pilots,'projected_all_seconds_with_25pct_margin':projected,'config':c})
    elif stage in {'small','strong'}:
        for name,prepared in [('vox',c['prepared_vox']),('probe',c['prepared_probe'])]:execute(c,prepared,output/(stage+'_'+name),stage,'.aris/resource_policy.json')
    elif stage=='adaptation':
        from .revision_adaptation import run as adapt
        adapt(c,c['acquisitions'],output/'adaptation','.aris/resource_policy.json')
    else:raise ValueError('Unknown stage')

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['close','submit','account','run']);p.add_argument('--config',default='neurips_20261111/configs/readiness_revision_20261113.json');p.add_argument('--stage',choices=['smoke','small','strong_pilot','strong','adaptation']);p.add_argument('--job-id');a=p.parse_args();root=Path.cwd()
    if a.action=='close':result=close_old(root)
    elif a.action=='submit':result=submit(root,a.config,a.stage)
    elif a.action=='account':result=terminal_account(root,a.job_id)
    else:result=run(load(a.config),a.stage)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
