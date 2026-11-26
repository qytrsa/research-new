"""Timed native-reader profile within the original shared200CNY reservation."""
import argparse,getpass,json,os,subprocess,sys,time
from pathlib import Path
from .io_utils import load,save
from .budget import authorize
from .revision_job import capture,kernel_witness,reader_projection,render

def adaptation_projection(root,c):
    """Use actual free-reader timing for an exclusively free-reader diagnostic."""
    from .io_utils import rows
    anchor=root/c['smoke_anchor'];smoke=load(anchor/'smoke_complete.json');timing=smoke['adaptation_pilot']
    complete=load(anchor/'pilot_small_vox/complete.json');preds=rows(anchor/'pilot_small_vox/predictions.jsonl')
    free=[r for r in preds if r['mode']=='free']
    if complete.get('actual_run') is not True or complete['counts']!={'free':72,'json':72} or len(free)!=72 or len({(r['id'],r['arm']) for r in free})!=72 or any(r.get('origin')!='actual_run' for r in free):raise ValueError('Complete actual original pilot timing required')
    free_seconds=sum(r['batch_seconds']/r['batch_size'] for r in free)
    fit=3*(300*timing['optimization_seconds_per_step']+6*timing['development_ce_seconds']+4*timing['model_load_seconds']+512*timing['generation_seconds_per_example'])
    total=(fit+(379+384)*timing['generation_seconds_per_example']+2*timing['model_load_seconds']+1516*free_seconds/72)*1.25
    return {'projected_seconds_with_margin':total,'margin':.25,'free_qa_pilot_seconds':free_seconds,'source_pilot_outputs':72,'all_1516_QA_retained':True,'old_mixed_mode_projection_seconds':smoke['adaptation_projected_seconds'],'timing_only_not_outcome_based':True}

def submit(root,config_path,stage):
    import fcntl
    if sys.platform!='linux' or getpass.getuser()!='scx8072' or os.environ.get('SLURM_JOB_ID'):raise PermissionError('Verified BSCC login only')
    c=load(root/config_path)
    if c.get('reader_execution_profile')!='native_xgrammar_batch8_v1':raise ValueError('Explicit new reader profile required')
    policy=load(root/'.aris/resource_policy.json')
    if policy.get('gpu_execution')!='released_by_user' or policy.get('authorized_targets',{}).get('bscc_a100') is not True:raise PermissionError('User A100 release required')
    anchor=load(root/c['smoke_anchor']/'smoke_complete.json')
    if anchor.get('passed') is not True or anchor.get('actual_run') is not True or anchor.get('config')!=load(root/c['anchor_config']):raise ValueError('Actual original source/LoRA smoke required')
    cpu=load(root/c['fast_cpu_receipt'])
    if cpu.get('passed') is not True or cpu.get('profile')!=c['reader_execution_profile'] or cpu.get('mask_backend')!='torch_native':raise ValueError('Native CPU grammar preparation required')
    from .io_utils import rows
    from .revision_reader import validate_inputs
    for prepared in [c['prepared_vox'],c['prepared_probe']]:
        folder=root/prepared;labels=rows(folder/'labels.jsonl');by_label={r['id']:r for r in labels}
        if len(by_label)!=len(labels):raise ValueError('Duplicate prepared labels')
        validate_inputs(rows(folder/'inputs.jsonl'),load(folder/'contract.json'),by_label)
    if stage not in {'small','strong_pilot','strong','small_full','strong_combined','adaptation'}:raise ValueError('Only declared revision stages')
    seconds={'small':7200,'strong_pilot':3600,'strong':10800,'small_full':10800,'strong_combined':10800,'adaptation':10800}[stage]
    if stage in {'strong_pilot','strong','strong_combined'}:
        m=next(m for m in c['models'] if m['key']=='strong')
        if load(root/m['model_path']/'TRANSFER_VERIFIED.json').get('all_remote_verified') is not True:raise ValueError('Complete strong-reader assets required')
    if stage=='strong':
        pilot=load(root/c['output']/'strong_pilot_complete.json')
        if pilot.get('config')!=c or pilot.get('actual_run') is not True or pilot['projected_seconds_with_margin']>seconds*.95:raise ValueError('Measured new-profile strongpilot does not fit')
    if stage=='small_full':
        pilot=load(root/c['output']/'small_pilot_complete.json');gate=load(root/c['output']/'small_full_timing_gate.json')
        if pilot.get('actual_run') is not True or pilot.get('config')!=c or gate.get('passed') is not False or pilot['projected_seconds_with_margin']>seconds*.90:raise ValueError('Preserved full-candidate pilot does not fit revised3h envelope')
    if stage=='adaptation':
        if adaptation_projection(root,c)['projected_seconds_with_margin']>seconds*.85:raise ValueError('Three complete fits and all baselines do not fit3h')
    folder=root/'results/bscc';path=folder/'budget.json'
    with (folder/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=load(path);site=load(root/'.local/bscc_site_verified.json')
        if any(j.get('stage')=='revision_'+stage for j in state['jobs']):raise ValueError('No duplicate/retry stage')
        if stage=='strong_combined' and any(j.get('stage') in {'revision_strong','revision_strong_pilot'} for j in state['jobs']):raise ValueError('Combined strong stage cannot duplicate separate attempts')
        if stage in {'strong','strong_pilot'} and any(j.get('stage')=='revision_strong_combined' for j in state['jobs']):raise ValueError('Separate strong stages cannot duplicate combined attempt')
        if stage=='small_full' and (not any(j.get('stage')=='revision_small' and j.get('status')=='accounted' and j.get('scheduler_receipt',{}).get('state')=='FAILED' for j in state['jobs']) or any(j.get('stage')=='revision_small_full' for j in state['jobs'])):raise ValueError('Explicit accounted timing-stop transition required')
        targets=[]
        if stage in {'small','small_full'}:targets += [root/c['output']/('small_'+n) for n in ['vox','probe']]
        if stage=='small':targets += [root/c['output']/('pilot_small_'+n) for n in ['vox','probe']]
        if stage in {'strong','strong_combined'}:targets += [root/c['output']/('strong_'+n) for n in ['vox','probe']]
        if stage in {'strong_pilot','strong_combined'}:targets += [root/c['output']/('pilot_strong_'+n) for n in ['vox','probe']]
        if stage=='adaptation':targets.append(root/load(root/c['anchor_config'])['output']/'adaptation')
        if any(p.exists() for p in targets):raise ValueError('Stage output already exists; no implicit overwrite/resume')
        if capture(['squeue','-h','-u','scx8072','-o','%i']).strip():raise ValueError('Serial jobs only')
        cost=authorize(state,site,seconds)
        script=folder/('revision_fast_'+stage+'.sbatch')
        body=render(config_path,stage,seconds).replace('-m neurips_20261111.code.revision_job run','-m neurips_20261111.code.revision_fast_job run')
        if stage!='adaptation':body=body.replace('export PYTHONPATH="$PWD/.local/readiness_revision_deps:$PWD"','export PYTHONPATH="$PWD/.local/readiness_fast_deps:$PWD/.local/readiness_revision_deps:$PWD"')
        script.write_text(body,encoding='utf-8')
        job={'stage':'revision_'+stage,'reader_execution_profile':'original_free_batch4_transcript_lora' if stage=='adaptation' else c['reader_execution_profile'],'status':'submitting','reserved_gpu_seconds':seconds,'reserved_cny':cost,'config':config_path}
        state['jobs'].append(job);save(path,state)
        try:p=subprocess.run(['sbatch','--parsable','--clusters='+site['scheduler_cluster'],str(script)],cwd=root,capture_output=True,text=True,env={k:v for k,v in os.environ.items() if k!='CUDA_VISIBLE_DEVICES'})
        except Exception:
            job['status']='ambiguous';save(path,state);raise
        job.update(status='submitted' if p.returncode==0 else 'ambiguous',stdout=p.stdout,stderr=p.stderr,returncode=p.returncode)
        if p.returncode==0:job['slurm_id']=p.stdout.strip()
        save(path,state)
        if p.returncode:raise RuntimeError('Ambiguous submission must be inspected; no automatic retry')
        return job

def run(c,stage):
    started=time.perf_counter();output=Path(c['output']);kernel_witness(output/stage)
    if stage=='adaptation':
        timing=adaptation_projection(Path.cwd(),c);save(output/'adaptation_refined_timing_gate.json',timing)
        from .revision_adaptation import run as adapt
        base=load(c['anchor_config'])
        return adapt(base,c['acquisitions'],Path(base['output'])/'adaptation','.aris/resource_policy.json')
    from .revision_reader_fast import execute
    pairs=[('vox',c['prepared_vox']),('probe',c['prepared_probe'])]
    if stage in {'small','strong_pilot','strong_combined'}:
        model='small' if stage=='small' else 'strong';reports=[]
        for name,prepared in pairs:reports.append(execute(c,prepared,output/('pilot_'+model+'_'+name),model,'.aris/resource_policy.json',True))
        projected=1.25*sum(reader_projection(r,p) for r,(_,p) in zip(reports,pairs))
        info={'actual_run':True,'config':c,'reports':reports,'projected_seconds_with_margin':projected,'projection_margin':.25}
        save(output/(model+'_pilot_complete.json'),info)
        if stage=='strong_pilot':return info
        remaining=(10800 if stage=='strong_combined' else 7200)-(time.perf_counter()-started)-45
        save(output/('strong_combined_timing_gate.json' if stage=='strong_combined' else 'small_full_timing_gate.json'),{'projected_seconds_with_margin':projected,'remaining_hardwall_seconds':remaining,'passed':projected<=remaining*.95})
        if projected>remaining*.95:raise RuntimeError('Whole new-profile population does not fit; preserve pilots, do not run partialmain')
    if stage=='small_full':
        pilot=load(output/'small_pilot_complete.json');remaining=10800-(time.perf_counter()-started)-45
        if pilot['projected_seconds_with_margin']>remaining*.95:raise RuntimeError('Preserved full-population estimate does not fit revisedwalltime')
    model={'small_full':'small','strong_combined':'strong'}.get(stage,stage)
    if model not in {'small','strong'}:raise ValueError('Unknown full reader stage')
    for name,prepared in pairs:execute(c,prepared,output/(model+'_'+name),model,'.aris/resource_policy.json')
    save(output/(stage+'_stage_complete.json'),{'actual_run':True,'stage':stage,'config':c})

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','run']);p.add_argument('--config',required=True);p.add_argument('--stage',choices=['small','strong_pilot','strong','small_full','strong_combined','adaptation'],required=True);a=p.parse_args()
    result=submit(Path.cwd(),a.config,a.stage) if a.action=='submit' else run(load(a.config),a.stage)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
