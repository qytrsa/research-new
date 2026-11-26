"""Actual frozen CPU judge calls on publisher-human-rated AE candidates."""
import argparse,json,time
from pathlib import Path
from .grounded_followup_data import rows,save,sha
from .revision_semantic_judge_v2 import CpuOllamaV2

MODEL='phi4-mini:3.8b'
DIGEST='78fad5d182a7c33065e153a5f8ba210754207ba9d91973f57dffa7f487363753'

def run(prepared,destination,resume=False):
    prepared=Path(prepared);destination=Path(destination)
    contract=json.loads((prepared/'contract.json').read_text(encoding='utf-8'))
    if contract['selected_test']!=200 or contract['cells']!=400:raise ValueError('Frozen200 test/400 presentations required')
    if destination.exists() and not resume:raise FileExistsError('Existing actual judge outputs must be preserved')
    destination.mkdir(parents=True,exist_ok=True);items=destination/'items';items.mkdir(exist_ok=True)
    requests=rows(prepared/'blind_requests.jsonl')
    if len(requests)!=contract['unique_requests'] or len({r['request_id'] for r in requests})!=len(requests):raise ValueError('Request population drift')
    backend=CpuOllamaV2(MODEL,DIGEST)
    save(destination/'backend.json',{'model':MODEL,'digest':DIGEST,'version':backend.version,'model_metadata':backend.metadata,
         'num_gpu':0,'old_user_service_11434_untouched':True,'endpoint':'http://127.0.0.1:11435',
         'input_contract_sha256':sha(prepared/'contract.json'),'requests_sha256':sha(prepared/'blind_requests.jsonl'),
         'code_sha256':sha(__file__),'ground_truth':'publisher human labels are evaluator-only, never in requests'})
    started=time.monotonic()
    for i,request in enumerate(requests):
        rid=request['request_id'];path=items/(rid+'.json');marker=items/(rid+'.started.json')
        if path.exists():
            if not resume:raise FileExistsError('Actual result already exists')
            old=json.loads(path.read_text())
            if old['request_id']!=rid or old['model_digest']!=DIGEST or not old['hardware_ok']:raise ValueError('Unsafe/foreign prior result')
            continue
        if marker.exists():raise RuntimeError('Ambiguous earlier model call; inspect rather than retry')
        save(marker,{'request_id':rid,'started_at_unix':time.time(),'source':'frozen blind request','num_gpu':0})
        try:result=backend.generate(request)
        except Exception as exc:
            save(path,{'request_id':rid,'model_digest':DIGEST,'hardware_ok':False,'correct':None,'error_type':type(exc).__name__,
                       'reply_received_by_wrapper':False,'not_retried':True})
            raise
        save(path,result)
        if not result['hardware_ok']:raise RuntimeError('CPU placement verification failed; do not continue')
        if (i+1)%10==0:print(json.dumps({'actual_ae_requests_completed':i+1,'planned':len(requests)}),flush=True)
    actual=[json.loads((items/(r['request_id']+'.json')).read_text()) for r in requests]
    report={'complete':True,'completed_requests':len(actual),'unique_requests':len(requests),'presentation_cells':contract['cells'],
            'unresolved_model_verdicts':sum(r['correct'] is None for r in actual),'all_cpu_receipts_valid':all(r['hardware_ok'] for r in actual),
            'per_request_elapsed_seconds_sum':sum(r.get('elapsed_seconds',0) for r in actual),'this_invocation_seconds':time.monotonic()-started,
            'model_calls_are_predictions_not_gold':True,'new_paid_gpu_jobs':0,'new_paid_api_calls':0,'no_3080':True}
    save(destination/'complete.json',report);print(json.dumps(report),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.prepared,a.destination,a.resume)

if __name__=='__main__':main()
