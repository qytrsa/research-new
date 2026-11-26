"""Complete CPU verification. No GPU visibility, network, pretrained models or jobs."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
import importlib.util
import importlib.metadata
import io
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[2]
ROOT=PROJECT/'neurips_20261111'


def main():
    if any(importlib.util.find_spec(n) is None for n in ['torch','transformers','peft','numpy']):
        local=ROOT/'.venv-local'/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        if local.exists() and local.resolve()!=Path(sys.executable).resolve():
            raise SystemExit(subprocess.call([str(local),'-m','neurips_20261111.code.verify_local'],cwd=PROJECT,env=os.environ.copy()))
        raise SystemExit('Install project CPU test dependencies; no skipped neural verification is accepted.')
    directory=ROOT/'results/test_tmp';directory.mkdir(parents=True,exist_ok=True);tempfile.tempdir=str(directory)
    os.environ['TEMP']=str(directory);os.environ['TMP']=str(directory)
    log_path=ROOT/'implement-stage/LOCAL_VERIFICATION.log'
    stream=log_path.open('w',encoding='utf8',buffering=1);suite=unittest.TestSuite()
    for folder in [PROJECT/'tests',ROOT/'tests']:
        suite.addTests(unittest.TestLoader().discover(str(folder)))
    class Result(unittest.TextTestResult):
        def __init__(self,*a,**k):super().__init__(*a,**k);self.successes=[]
        def addSuccess(self,test):self.successes.append(test.id());super().addSuccess(test)
    import faulthandler
    faulthandler.dump_traceback_later(90,repeat=True)
    print('Running complete CPU suite; live log: '+str(log_path),flush=True)
    start=time.perf_counter();result=unittest.TextTestRunner(stream=stream,verbosity=2,resultclass=Result).run(suite)
    faulthandler.cancel_dump_traceback_later();stream.close()
    neural=any('test_real_peft_cpu_training_checkpoint_and_resume_parity' in name for name in result.successes)
    public_neural=any('test_real_public_transcript_peft_cpu_checkpoint_reload_and_resume' in name for name in result.successes)
    passed=result.wasSuccessful() and not result.skipped and neural and public_neural
    from .io_utils import save
    report={'passed':passed,'tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'skipped':len(result.skipped),'real_tiny_cpu_peft_training_reload_resume_passed':neural,'public_transcript_tiny_cpu_peft_training_reload_resume_passed':public_neural,
            'python':sys.executable,'versions':{n:importlib.metadata.version(n) for n in ['torch','transformers','peft','numpy']},'elapsed_seconds':time.perf_counter()-start,
            'gpu_visible':False,'new_gpu_hours':0,'real_pretrained_speech_experiments':0,'remote_jobs_submitted':0,'submission_ready':False,
            'scope':'CPU software tests, including real PEFT on tiny random Qwen2; not real speech effectiveness',
            'successes':result.successes,'issues':[(t.id(),error[-1500:]) for t,error in result.failures+result.errors]}
    save(ROOT/'implement-stage/LOCAL_VERIFICATION.json',report)
    print(json.dumps({k:v for k,v in report.items() if k not in {'successes','issues'}},indent=2))
    if not passed:print(log_path.read_text(encoding='utf8')[-6000:]);raise SystemExit(1)


if __name__=='__main__':main()
