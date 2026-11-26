"""One supplemental Slurm allocation, using the existing single-GPU ledger."""
import argparse
import getpass
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from .io_utils import load, save
from .budget import authorize, account, gpu_ceiling
from .public_ablation import validate_prepared, digest

STAGE = 'neurips_public_mechanism_ablation_v1'
TERMINAL = {'COMPLETED', 'FAILED', 'TIMEOUT', 'CANCELLED', 'OUT_OF_MEMORY'}


def cost_plan(contract, pilot, validation_seconds=0.):
    witness = pilot['timing_witness']
    if not pilot['can_run'] or pilot['config'] != contract['config']:
        raise ValueError('Exact accepted original timing plan required')
    if witness.get('evidence_origin') != 'actual_run' or witness.get('synthetic_only') is not True or witness.get('labels_used') is not False:
        raise ValueError('Measured label-free timing witness required')
    samples = [r for r in witness['samples'] if r['kind'] == 'reader']
    if len(samples) != 3 or {r['repeat'] for r in samples} != {0, 1, 2}:
        raise ValueError('Three actual timing repeats required')
    for row in samples:
        if (row['batch_size'], row['output_tokens']) != (8, 192) or not 8184 <= row['input_tokens'] <= 8192:
            raise ValueError('Forced full-context batch8/192 timing required')
        if not math.isfinite(row['elapsed_ms']) or row['elapsed_ms'] <= 0:
            raise ValueError('Invalid actual timing')
    batches = math.ceil(contract['outputs'] / 8) + 4  #32 original-corner probes
    if not math.isfinite(validation_seconds) or validation_seconds < 0:
        raise ValueError('Actual finite CPU validation time required')
    estimate = batches * max(r['elapsed_ms'] for r in samples) / 1000 * 1.25 + 120 + validation_seconds * 1.25
    if estimate > 3600:
        raise ValueError('Ablation timing estimate exceeds one billed hour')
    return {'actual_pilot_job': witness['slurm_job_id'], 'batches_including_32_anchors': batches,
            'estimated_seconds_with_25percent_and_120s': estimate,
            'hard_seconds': 3600, 'extra_reserved_cny': 6.5,
            'observed_cpu_validation_seconds': validation_seconds,
            'estimate_not_finish_guarantee': True, 'no_new_training_or_corrector_calls': True}


def original_complete(root, contract):
    status = load(root / 'results/deployment/live_status.json')
    if status.get('pipeline_state') != 'complete':
        raise PermissionError('Wait for the existing main/controls/LoRA pipeline')
    config = contract['config']
    config_root = root / config['results_root']
    for stage in ['public_main', 'public_controls', 'public_lora_eval']:
        if not (config_root / stage / 'complete.json').exists():
            raise ValueError('Original stage missing completion: ' + stage)
        if load(config_root / stage / 'contract.json')['config'] != config:
            raise ValueError('Original producer config changed')
    if not (config_root / 'operational_comparison.json').exists():
        raise ValueError('Original population finalization must finish first')


def submit(destination):
    if sys.platform != 'linux' or getpass.getuser() != 'scx8072' or os.environ.get('SLURM_JOB_ID'):
        raise PermissionError('Submit only from verified scx8072 login node')
    root = Path.cwd()
    destination = Path(destination)
    contract, _ = validate_prepared(destination)
    original_complete(root, contract)
    policy = load(root / '.aris/resource_policy.json')
    if policy.get('gpu_execution') != 'released_by_user' or policy.get('authorized_targets', {}).get('bscc_a100') is not True:
        raise PermissionError('BSCC A100 release required')
    smoke = load(root / 'results/bscc/public_smoke.json')
    if smoke.get('actual_run') is not True or smoke.get('passed') is not True or smoke['config'] != contract['config']:
        raise ValueError('Original exact base/runtime smoke required')
    acceptance = load(destination / 'cpu_validation_acceptance.json')
    if acceptance.get('cpu_only') is not True or acceptance['prepared_sha256'] != digest(destination / 'prepared.json'):
        raise ValueError('Measured native CPU validation for this manifest required')
    plan = cost_plan(contract, load(root / contract['config']['results_root'] / 'pilot_plan.json'),
                     acceptance['validation_seconds'])
    import fcntl
    folder = root / 'results/bscc'
    with (folder / 'submission.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(folder / 'budget.json')
        site = load(root / '.local/bscc_site_verified.json')
        if any(j['stage'] == STAGE for j in state['jobs']):
            raise ValueError('Supplement already attempted; no automatic retry')
        cost = authorize(state, site, 3600)
        if cost != 6.5 or sum(j['reserved_cny'] for j in state['jobs']) + cost > 195:
            raise ValueError('One-card-hour total budget gate failed')
        script = root / 'neurips_20261111/deploy/public_mechanism_ablation_v1.sbatch'
        lines = ['#!/bin/bash', '#SBATCH --partition=gpu', '#SBATCH --nodes=1',
                 '#SBATCH --ntasks=1', '#SBATCH --gres=gpu:1', '#SBATCH --qos=gpugpu',
                 '#SBATCH --time=01:00:00', '#SBATCH --job-name=np27_ablation_v1',
                 '#SBATCH --output=results/bscc/ablation-%j.log', 'set -euo pipefail',
                 'cd "${SLURM_SUBMIT_DIR:?}"',
                 'export SPEECHLAB_COMPUTE_TARGET=bscc_a100',
                 'export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1',
                 'source "$PWD/.local/arm_runtime.sh"',
                 '"$PWD/.venvs/neurips/bin/python" -u -m neurips_20261111.code.public_ablation generate --output '
                 + shlex.quote(str(destination)) + ' --expected-prepared-sha256 '
                 + shlex.quote(digest(destination / 'prepared.json'))]
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text('\n'.join(lines) + '\n', encoding='utf8')
        job = {'stage': STAGE, 'status': 'submitting', 'reserved_cny': cost,
               'reserved_gpu_seconds': 3600, 'resume': False, 'checkpoint': None,
               'prepared_path': str(destination / 'prepared.json'),
               'prepared_sha256': digest(destination / 'prepared.json'),
               'cost_plan': plan, 'no_automatic_retry': True}
        state['jobs'].append(job)
        save(folder / 'budget.json', state)
        try:
            process = subprocess.run(['sbatch', '--parsable', '--clusters=' + site['scheduler_cluster'], str(script)],
                                     capture_output=True, text=True, cwd=root)
        except BaseException:
            job['status'] = 'ambiguous'
            save(folder / 'budget.json', state)
            raise
        job.update(stdout=process.stdout, stderr=process.stderr, returncode=process.returncode,
                   status='submitted' if process.returncode == 0 else 'ambiguous')
        if process.returncode == 0:
            job['slurm_id'] = process.stdout.strip()
        save(folder / 'budget.json', state)
        save(destination / 'submission.json', job)
        if process.returncode or not re.fullmatch(r'\d+;' + re.escape(site['scheduler_cluster']), job.get('slurm_id', '')):
            raise RuntimeError('Ambiguous submission; inspect actual scheduler before any retry')
    return job


def monitor(destination):
    root = Path.cwd()
    destination = Path(destination)
    job = load(destination / 'submission.json')
    site = load(root / '.local/bscc_site_verified.json')
    stored = job['slurm_id']
    number = stored.split(';')[0]
    if not number.isdecimal():
        raise ValueError('Unambiguous job number required')
    while True:
        raw = subprocess.check_output(['sacct', '-M', site['scheduler_cluster'], '-X', '-j', number,
                 '--parsable2', '--noheader', '--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'], text=True)
        records = [r.split('|') for r in raw.splitlines() if r.split('|')[0] == number]
        if len(records) > 1:
            raise ValueError('Nonunique accounting allocation')
        state = records[0][1].split()[0].rstrip('+') if records else 'AWAITING_ACCOUNTING'
        status = {'slurm_id': stored, 'state': state,
                  'outputs': sum(1 for _ in (destination / 'actual_run/items').glob('*.json')),
                  'target': 1516, 'reserved_total_cny': sum(j['reserved_cny'] for j in load(root / 'results/bscc/budget.json')['jobs'])}
        save(destination / 'live_status.json', status)
        print(__import__('json').dumps(status), flush=True)
        if state in TERMINAL:
            row = records[0]
            evidence = root / 'results/bscc' / ('sacct-' + number + '.txt')
            evidence.write_text(raw, encoding='utf8')
            receipt = {'job_id': stored, 'state': state, 'exit_code': row[2], 'elapsed_seconds': row[3],
                       'allocated_resources': row[4], 'evidence_file': str(evidence.relative_to(root))}
            account(root, stored, receipt)
            save(destination / 'scheduler_receipt.json', receipt)
            if state != 'COMPLETED' or row[2] != '0:0':
                raise RuntimeError('Supplemental job failed; retained reservation, no automatic retry')
            complete = load(destination / 'actual_run/complete.json')
            if complete['slurm_job_id'] != number or complete['outputs'] != 1516:
                raise ValueError('Actual completed full-population supplement required')
            return receipt
        if state in {'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'REVOKED'}:
            raise RuntimeError('Unhandled terminal state; preserve actual accounting evidence')
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['cost', 'submit', 'monitor'])
    parser.add_argument('--output', default='results/public_ablation_v1')
    args = parser.parse_args()
    if args.command == 'cost':
        if os.environ.get('SLURM_JOB_ID'):
            raise PermissionError('Cost/validation measurement must precede a paid allocation')
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
        began = time.perf_counter()
        contract, _ = validate_prepared(args.output)
        seconds = time.perf_counter() - began
        result = cost_plan(contract, load(Path(contract['config']['results_root']) / 'pilot_plan.json'), seconds)
        save(Path(args.output) / 'cpu_validation_acceptance.json', {
            'prepared_sha256': digest(Path(args.output) / 'prepared.json'),
            'cpu_only': True, 'validation_seconds': seconds, 'cost_plan': result})
    elif args.command == 'submit':
        result = submit(args.output)
    else:
        result = monitor(args.output)
    print(__import__('json').dumps(result, indent=2))


if __name__ == '__main__':
    main()
