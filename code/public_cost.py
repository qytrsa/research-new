"""Full-context synthetic timing, without labels or held-out model outcomes."""
import math
import os
import time
from .budget import GPU_CAP,LIMIT,RATE,stage_seconds

PROTOCOL='forced_full_context_v2'
BATCH_PROTOCOL='forced_full_context_batch_v3'
RUN_STAGES=('public_asr','public_main','public_controls','public_lora_smoke','public_lora','public_lora_eval')


def generation_witness(generator,config):
    protocol=config.get('cost_protocol')
    if protocol not in {PROTOCOL,BATCH_PROTOCOL} or not config.get('use_kv_cache'):raise ValueError('Explicit cached timing protocol required')
    batch=config.get('inference_batch_size',1) if protocol==BATCH_PROTOCOL else 1
    if protocol==BATCH_PROTOCOL and batch!=8:raise ValueError('Frozen v3 reader batch size must be8')
    limit=config['max_input_tokens']
    def messages(n):
        return [{'role':'system','content':'Synthetic compute timing only. Continue the repeated text.'},
                {'role':'user','content':'timing '*n}]
    low=0;high=limit*2
    while low<high:
        mid=(low+high+1)//2
        if generator.input_tokens(messages(mid))<=limit:low=mid
        else:high=mid-1
    prompt=messages(low);length=generator.input_tokens(prompt)
    if not limit-8<=length<=limit:raise ValueError('Synthetic prompt did not fill the context budget')
    samples=[]
    for kind,tokens in [('reader',config.get('reader_max_tokens',192)),('corrector',config.get('correction_max_tokens',128)),('correction_eval',256)]:
        for repeat in range(3):
            generator.sync();started=time.perf_counter()
            size=batch if kind=='reader' else 1
            if size>1:generator.inner.generate_batch([prompt]*size,tokens,'cost_witness',force_max_tokens=True)
            else:generator.inner.generate(prompt,tokens,'cost_witness',force_max_tokens=True)
            generator.sync()
            elapsed=(time.perf_counter()-started)*1000
            actual=generator.inner.last_batch_generation if size>1 else generator.inner.last_generation
            if actual['input_tokens']!=([length]*size if size>1 else length) or actual['output_tokens']!=tokens:raise ValueError('Forced-length cost witness stopped early')
            samples.append({'kind':kind,'repeat':repeat,'input_tokens':length,'output_tokens':tokens,'elapsed_ms':elapsed,'batch_size':size})
    return {'protocol':protocol,'evidence_origin':'actual_run','slurm_job_id':os.environ['SLURM_JOB_ID'],
            'synthetic_only':True,'labels_used':False,'use_kv_cache':True,'context_limit':limit,
            'reader_tokens':config.get('reader_max_tokens',192),'corrector_tokens':config.get('correction_max_tokens',128),
            'samples':samples}


def plan(config,observed,acquisition,counts,witness,reserved_cny,gpu_cap=GPU_CAP):
    protocol=config.get('cost_protocol')
    if protocol not in {PROTOCOL,BATCH_PROTOCOL} or not config.get('use_kv_cache'):raise ValueError('Explicit measured timing protocol required')
    batch=config.get('inference_batch_size',1) if protocol==BATCH_PROTOCOL else 1
    if protocol==BATCH_PROTOCOL and batch!=8:raise ValueError('Frozen v3 batch size required')
    if not observed or any(r.get('evidence_origin')!='actual_run' for r in observed):raise ValueError('Actual development QA required')
    if not any(not r.get('error') for r in observed):raise ValueError('No successful actual development QA')
    if not acquisition or any(r.get('origin')!='actual_run' or r.get('split')!='development' for r in acquisition):raise ValueError('Development-only actual acquisition required')
    if witness.get('protocol')!=protocol or witness.get('evidence_origin')!='actual_run' or witness.get('synthetic_only') is not True or witness.get('labels_used') is not False or witness.get('use_kv_cache') is not True or not witness.get('slurm_job_id'):raise ValueError('Actual synthetic forced-length timing required')
    if witness.get('context_limit')!=config['max_input_tokens'] or witness.get('reader_tokens')!=config.get('reader_max_tokens',192) or witness.get('corrector_tokens')!=config.get('correction_max_tokens',128):raise ValueError('Timing configuration differs')
    maxima={}
    for kind,tokens in [('reader',config.get('reader_max_tokens',192)),('corrector',config.get('correction_max_tokens',128)),('correction_eval',256)]:
        samples=[s for s in witness['samples'] if s['kind']==kind]
        if len(samples)!=3 or {s['repeat'] for s in samples}!={0,1,2}:raise ValueError('Three timing repeats required')
        size=batch if kind=='reader' else 1
        if any(s.get('batch_size',1)!=size or s['output_tokens']!=tokens or not config['max_input_tokens']-8<=s['input_tokens']<=config['max_input_tokens'] or not math.isfinite(s['elapsed_ms']) or s['elapsed_ms']<=0 for s in samples):raise ValueError('Incomplete forced-length timing')
        maxima[kind]=max(s['elapsed_ms'] for s in samples)/size/1000*1.25
    audio=[r['acquisition_ms'] for r in acquisition if not r.get('error')]
    if not audio or any(not math.isfinite(v) or v<0 for v in audio):raise ValueError('Successful finite ASR timing required')
    if any(isinstance(v,bool) or not isinstance(v,int) or v<0 for v in counts.values()):raise ValueError('Nonnegative integer workload counts required')
    if not math.isfinite(reserved_cny) or reserved_cny<0:raise ValueError('Actual retained ledger total required')
    # One actual worst full-context/forced-output call for every planned call.
    # No extrapolation from short answers, and no reduction based on test success.
    overhead=120
    estimates={'public_asr':max(audio)/1000*1.25*counts['unique_audio']+overhead,
               'public_main':maxima['reader']*counts['main_paths']+maxima['corrector']*counts['main_correction_paths']+overhead,
               'public_controls':maxima['reader']*counts['control_paths']+overhead,
               'public_lora_smoke':stage_seconds('public_lora_smoke',config),
               'public_lora':stage_seconds('public_lora',config),
               'public_lora_eval':maxima['reader']*counts['lora_qa_paths']+maxima['corrector']*counts['lora_qa_paths']+maxima['correction_eval']*counts['correction_eval_paths']+overhead}
    planned={s:stage_seconds(s,config) for s in RUN_STAGES}
    remaining_cost=sum(math.ceil(v/3600)*RATE for v in planned.values())
    fits={s:estimates[s]<=planned[s] for s in RUN_STAGES}
    if isinstance(gpu_cap,bool) or not isinstance(gpu_cap,(int,float)) or not math.isfinite(gpu_cap) or not 0<gpu_cap<=LIMIT:raise ValueError('Invalid verified GPU cap')
    budget_fits=reserved_cny+remaining_cost<=gpu_cap
    return {'config':config,'selection_source':'AMI development, QMSum development and label-free synthetic timing only',
            'protocol':protocol,'stage_estimates_seconds':estimates,'stage_walltime_seconds':planned,'stage_fits':fits,
            'can_run':all(fits.values()) and budget_fits,'test_used_for_tuning':False,'timing_witness':witness,
            'reserved_cny_before_remaining_stages':reserved_cny,'remaining_worst_case_reserved_cny':remaining_cost,
            'budget_fits':budget_fits,'verified_gpu_cap_cny':gpu_cap,'counts':counts,'margin':1.25,'startup_finalize_seconds_per_stage':overhead,
            'timing_bound_is_planning_estimate_not_finish_guarantee':True}
