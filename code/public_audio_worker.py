"""CPU-only Parquet byte extraction in a process without ML/CUDA libraries."""
import argparse,base64,hashlib,json,os,sys
from .public_audio import AudioStore


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',required=True);args=parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='-1' or os.environ.get('SPEECHLAB_ISOLATE_PARQUET')!='0':raise PermissionError('Audio worker must have GPU access disabled and recursion blocked')
    import pyarrow
    pyarrow.set_cpu_count(1);pyarrow.set_io_thread_count(1)
    store=AudioStore(args.root,isolate_parquet=False)
    for line in sys.stdin:
        request=None
        try:
            request=json.loads(line);raw=store.bytes(request['reference'])
            assert 'torch' not in sys.modules,'ML libraries must stay outside the Parquet worker'
            reply={'id':request['id'],'ok':True,'bytes_b64':base64.b64encode(raw).decode('ascii'),'sha256':hashlib.sha256(raw).hexdigest(),'cpu_only':True}
        except Exception as exc:reply={'id':request.get('id') if isinstance(request,dict) else None,'ok':False,'error':type(exc).__name__+': '+str(exc)}
        print(json.dumps(reply,ensure_ascii=True),flush=True)


if __name__=='__main__':main()
