"""Actual CPU-only ECAPA extraction on the frozen128 publisher recordings."""
import argparse,hashlib,json,math,os,time
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def local_runtime(destination):
    """Stage an explicit no-op for SpeechBrain's optional custom-module lookup.

    SpeechBrain1.0.3 ignores ValueError for an absent optional custom.py, but
    COPY on a fully local model instead raises FileNotFoundError. The pinned
    ECAPA YAML uses only built-in classes. This project-owned empty module
    preserves that intended no-custom-code behavior without editing weights,
    patching the installed library, or permitting a network fetch.
    """
    runtime=destination/'speaker_runtime';runtime.mkdir()
    shim=runtime/'custom.py'
    shim.write_text('# Project-owned empty optional-module compatibility file.\n'
                    '# Not a file from the pretrained model publisher.\n',encoding='utf-8')
    return runtime,sha(shim)


def build(destination):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='-1':raise PermissionError('Explicit CPU visibility mask required')
    if os.environ.get('HF_HUB_OFFLINE')!='1':raise PermissionError('No model downloads at inference')
    import torch
    import torchaudio
    import speechbrain
    from speechbrain.inference.speaker import SpeakerRecognition
    from speechbrain.utils.fetching import LocalStrategy
    if torch.__version__!='2.6.0+cpu' or torchaudio.__version__!='2.6.0+cpu' or torch.version.cuda is not None:
        raise RuntimeError('Exact pinned CPU-only Torch/torchaudio required')
    torch.set_num_threads(2);torch.manual_seed(42)
    folder=Path('models/ecapa-voxceleb').resolve()
    files=['hyperparams.yaml','embedding_model.ckpt','mean_var_norm_emb.ckpt','classifier.ckpt','label_encoder.txt']
    weights={name:sha(folder/name) for name in files}
    runtime,shim_sha=local_runtime(destination)
    metadata={'torch':torch.__version__,'torchaudio':torchaudio.__version__,'speechbrain':speechbrain.__version__,
              'torch_cuda_build':torch.version.cuda,'device':'cpu','threads':2,'seed':42,
              'weights':weights,'weights_revision':read('neurips_20261111/configs/public_batched_v3.json')['speaker_revision'],
              'encoder_uses_gold_speaker_or_transcript':False,'code_sha256':sha(__file__),
              'project_empty_optional_custom_module_sha256':shim_sha,'publisher_weights_modified':False}
    save(destination/'backend.json',metadata)
    model=SpeakerRecognition.from_hparams(source=str(folder),savedir=str(runtime),
        overrides={'pretrained_path':str(folder)},run_opts={'device':'cpu'},local_strategy=LocalStrategy.COPY)
    if any(p.device.type!='cpu' for p in model.parameters()):raise PermissionError('NonCPU parameter found')
    model.eval()
    return model,torch,metadata


def encode(model,torch,path):
    import soundfile as sf
    wave,rate=sf.read(path,dtype='float32')
    if rate!=16000 or wave.ndim!=1:raise ValueError('Verified source16k mono only')
    with torch.inference_mode():vector=model.encode_batch(torch.from_numpy(wave).unsqueeze(0))
    if vector.device.type!='cpu':raise PermissionError('Encoder output is notCPU')
    out=vector.reshape(-1).tolist()
    if len(out)!=192 or any(not math.isfinite(x) for x in out) or sum(x*x for x in out)<=0:
        raise ValueError('Invalid actual192-dimensional ECAPA output')
    return out


def run(action,source,destination):
    destination=Path(destination)
    if destination.exists():raise ValueError('New CPU extraction/witness destination required')
    destination.mkdir(parents=True)
    model,torch,backend=build(destination)
    if action=='witness':
        path=Path('models/ecapa-voxceleb/example1.wav')
        first=encode(model,torch,path);second=encode(model,torch,path)
        if first!=second:raise RuntimeError('CPU seeded witness repeated vectors differ')
        report={'witness':'ACTUAL_CPU_ECAPA_192','device':'cpu','shape':[192],'finite':True,'repeated_vector_equal':True,
                'source_audio_sha256':sha(path),'vector_sha256':hashlib.sha256(json.dumps(first).encode()).hexdigest(),
                'software_witness_not_research_accuracy':True,'gpu_used':False}
        save(destination/'witness.json',report);print(json.dumps(report),flush=True);return report
    source=Path(source);validation=read(source/'source_validation.json')
    if validation.get('complete_archive_md5_verified') is not True or validation.get('source_clips')!=128:
        raise ValueError('Complete verified frozen source required')
    rows=[json.loads(s) for s in (source/'source_audio.jsonl').read_text(encoding='utf-8').splitlines() if s]
    if len(rows)!=128 or len({r['id'] for r in rows})!=128 or sha(source/'source_audio.jsonl')!=validation['source_audio_sha256']:
        raise ValueError('Actual128 source population changed')
    output=[];started=time.monotonic()
    for i,r in enumerate(rows):
        path=Path(r['path'])
        if sha(path)!=r['audio_sha256']:raise ValueError('Source waveform hash drift')
        began=time.perf_counter();vector=encode(model,torch,path)
        result={'id':r['id'],'audio_sha256':r['audio_sha256'],'embedding':vector,'origin':'actual_cpu_ecapa',
                'device':'cpu','seconds':time.perf_counter()-began}
        save(destination/(r['id']+'.json'),result);output.append(result)
        if (i+1)%8==0:print(json.dumps({'actual_cpu_embeddings':i+1,'planned':128}),flush=True)
    with (destination/'embeddings.jsonl').open('w',encoding='utf-8') as stream:
        for r in output:stream.write(json.dumps(r,ensure_ascii=False)+'\n')
    report={'complete':True,'clips':128,'device':'cpu','gpu_used':False,'seconds':time.monotonic()-started,
            'embeddings_sha256':sha(destination/'embeddings.jsonl'),'source_validation_sha256':sha(source/'source_validation.json'),
            'source_audio_sha256':sha(source/'source_audio.jsonl'),'backend_sha256':sha(destination/'backend.json')}
    save(destination/'complete.json',report);print(json.dumps(report),flush=True);return report


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['witness','acquire']);p.add_argument('--source');p.add_argument('--destination',required=True);a=p.parse_args()
    run(a.action,a.source,a.destination)


if __name__=='__main__':main()
