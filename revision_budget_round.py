"""Explicit closed-allocation accounting rounds; never automatic cash refunds."""
import argparse,json
from pathlib import Path
from .io_utils import load,save
from .revision_budget import close_terminal_reservations
from .revision_job import capture

def close(root,name):
    import fcntl
    folder=root/'results/bscc';path=folder/'budget.json'
    if name not in {'small_timing_gate','strong_combined_result','small_full_result','reader_results','final_revision'}:raise ValueError('Named reviewable accounting round required')
    with (folder/'submission.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);state=load(path);site=load(root/'.local/bscc_site_verified.json')
        backup=folder/('budget_before_'+name+'_20261113.json')
        original=load(backup) if backup.exists() else state
        queue=capture(['squeue','-h','-u','scx8072','-o','%i'])
        ids=','.join(j['slurm_id'].split(';')[0] for j in state['jobs'] if j.get('slurm_id'))
        raw=capture(['sacct','-X','-n','-P','-j',ids,'--format=JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES'])
        revised,report=close_terminal_reservations(original,site,raw,not queue.strip())
        if state!=original and state!=revised:raise ValueError('Live ledger differs from this saved accounting round')
        if not backup.exists():save(backup,original)
        raw_path=folder/(name+'_fresh_sacct_20261113.txt');report_path=folder/(name+'_closure_20261113.json')
        if raw_path.exists() and raw_path.read_text(encoding='utf-8')!=raw:raise ValueError('Saved/fresh receipts differ')
        if not raw_path.exists():raw_path.write_text(raw,encoding='utf-8')
        if report_path.exists() and load(report_path)!=report:raise ValueError('Saved closure report differs')
        if not report_path.exists():save(report_path,report)
        # Spendable state is committed LAST, after all evidence. Retry accepts
        # only exact old/new state and cannot apply the same release twice.
        if state!=revised:save(path,revised)
        return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--round',dest='name',required=True);a=p.parse_args();print(json.dumps(close(Path.cwd(),a.name)))
if __name__=='__main__':main()
