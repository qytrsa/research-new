"""Acquire actual ASR and ECAPA on newly prepared publisher recordings."""
import argparse,json
from pathlib import Path
from .io_utils import load,save,rows,write_rows
from .public_audio import AcquisitionBackend,Frontend,AudioStore
from .public_jobs import frontend_identity
from .public_metrics import edit_counts

def acquire(config,source,destination,policy,limit=None):
    source=Path(source);dest=Path(destination)
    if dest.exists():raise ValueError('New acquisition destination required')
    audio=rows(source/'source_audio.jsonl')
    if limit is not None:audio=audio[:limit]
    dest.mkdir(parents=True)
    base=load(config['base_config']);base={**base,'results_root':str(dest),'speaker_enabled':True}
    backend=AcquisitionBackend(base,policy)
    frontend=Frontend(backend,AudioStore(Path.cwd()),dest/'frontend_cache',frontend_identity(base))
    acquired=[]
    for i,r in enumerate(audio):
        a,_=frontend.acquire(r['audio_reference'],r['audio_info'])
        if a['error'] or not a.get('embedding'):raise RuntimeError('Failed source acquisition: '+str(a['error']))
        acquired.append({'id':r['id'],'audio_sha256':a['audio_sha256'],'asr_text':a['asr']['text'],'embedding':a['embedding'],
                         'origin':a['origin'],'asr_revision':base['asr_revision'],'acquisition_ms':a['acquisition_ms']})
        if (i+1)%20==0:print(json.dumps({'new_source_acquired':i+1,'total':len(audio)}),flush=True)
    write_rows(dest/'acquisitions.jsonl',acquired)
    if limit is None:
        by={a['id']:a for a in acquired}
        for split in ['train','development','test']:
            pairs=[]
            for r in rows(source/('correction_'+split+'.jsonl')):
                a=by[r['id']]
                pairs.append({**r,'split':split,'task':'librispeech_transcript_postcorrection_v1','source_dataset':'LibriSpeech',
                    'person_id':r['speaker_id'],'source_session_id':r['speaker_id']+'/'+r['chapter_id'],
                    'asr_text':a['asr_text'],'asr_revision':a['asr_revision'],'audio_sha256':a['audio_sha256'],
                    'origin':'actual_run','label_type':'publisher_human_reference_actual_asr',
                    'raw_error_counts':edit_counts(r['reference_text'],a['asr_text'])})
            write_rows(dest/('pairs_'+split+'.jsonl'),pairs)
        from .revision_adaptation import audit_pairs
        audit=audit_pairs(*[rows(dest/('pairs_'+s+'.jsonl')) for s in ['train','development','test']])
        save(dest/'split_audit.json',audit)
    report={'actual_run':True,'source_audio':len(audio),'pilot':limit is not None,'all_acquisitions_succeeded':True}
    save(dest/'complete.json',report);return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--source',required=True);p.add_argument('--destination',required=True);p.add_argument('--limit',type=int);a=p.parse_args()
    print(json.dumps(acquire(load(a.config),a.source,a.destination,'.aris/resource_policy.json',a.limit)))
if __name__=='__main__':main()
