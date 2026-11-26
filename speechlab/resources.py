"""Execution hold shared by every new model/network/call entry point."""
import json
import os
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
POLICY=PROJECT/'.aris'/'resource_policy.json'


def execution_status():
    if not POLICY.is_file():return {'allowed':False,'reason':'missing resource policy'}
    data=json.loads(POLICY.read_text(encoding='utf-8-sig'))
    target=os.environ.get('SPEECHLAB_COMPUTE_TARGET')
    if target=='bscc_a100':
        allowed=(data.get('gpu_execution')=='released_by_user'
                 and data.get('authorized_targets',{}).get(target) is True
                 and bool(os.environ.get('SLURM_JOB_ID'))
                 and os.environ.get('SLURM_JOB_PARTITION')=='gpu')
        return {'allowed':allowed,'reason':'authorized BSCC Slurm allocation' if allowed else 'BSCC allocation required; execution paused',
                'target':target,'policy':str(POLICY)}
    return {'allowed':False,
            'reason':data.get('gpu_execution','missing release'),'policy':str(POLICY)}


def require_execution(execute=True):
    state=execution_status()
    if not execute or not state['allowed']:
        raise SystemExit('Execution paused/deferred by user; no model, endpoint, listener or phone call started.')
    return state
