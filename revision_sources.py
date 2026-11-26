"""Prepare real source speech and explicitly program-specified binding probes."""
import argparse,hashlib,json,random
from collections import defaultdict
from pathlib import Path
from .io_utils import save,write_rows

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def inventory(source,subset):
    import soundfile as sf
    out=[]
    for t in sorted((source/'LibriSpeech'/subset).rglob('*.trans.txt')):
        for line in t.read_text(encoding='utf-8').splitlines():
            ident,text=line.split(' ',1);audio=t.parent/(ident+'.flac')
            if not audio.is_file():raise ValueError('Publisher audio/transcript missing')
            inf=sf.info(audio);words=len(text.split())
            if inf.samplerate!=16000 or inf.channels!=1:raise ValueError('Expected official16kmono source')
            if 8<=words<=64 and 3<=inf.duration<=15:
                speaker,chapter,_=ident.split('-')
                out.append({'id':ident,'speaker_id':speaker,'chapter_id':chapter,'source_split':subset,
                            'reference_text':text,'source_path':audio,'duration_seconds':inf.duration})
    return out

def balanced(items,n,seed):
    groups=defaultdict(list)
    for x in items:groups[x['speaker_id']].append(x)
    rng=random.Random(seed)
    for group in groups.values():rng.shuffle(group)
    order=sorted(groups);rng.shuffle(order);result=[];offset=0
    while len(result)<n:
        available=False
        for speaker in order:
            if offset<len(groups[speaker]):result.append(groups[speaker][offset]);available=True
            if len(result)==n:break
        if not available:raise ValueError('Insufficient predeclared eligible source population')
        offset+=1
    return result

def probe_specs(items,role,seed):
    by=defaultdict(lambda:defaultdict(list))
    for x in items:by[x['speaker_id']][x['chapter_id']].append(x)
    eligible=sorted(s for s,chapters in by.items() if len(chapters)>=2)
    if len(eligible)<8:raise ValueError('At least8cross-chapter speakers required')
    rng=random.Random(seed);rng.shuffle(eligible)
    eligible=eligible[:40] if role=='test' else eligible[:8]
    out=[];audio={}
    for person in eligible:
        chapters=sorted(by[person])
        for direction in [0,1]:
            query=by[person][chapters[direction]][0]
            target=by[person][chapters[1-direction]][0]
            others=rng.sample([s for s in sorted(by) if s!=person],7)
            records=[target]+[by[s][sorted(by[s])[0]][0] for s in others]
            target_position=len(out)%8
            rng.shuffle(records)
            records.remove(target);records.insert(target_position,target)
            codes=[]
            while len(codes)<8:
                code='FACT_'+format(rng.getrandbits(32),'08X')
                if code not in codes:codes.append(code)
            refs=[{'record_id':'memory_'+str(i),'audio_id':x['id'],'source_speaker_id':x['speaker_id'],
                   'code':codes[i],'reference_text':x['reference_text']} for i,x in enumerate(records)]
            for x in records+[query]:audio[x['id']]=x
            out.append({'id':'lsprobe_'+role+'_'+str(len(out)).zfill(4),'role':role,'query_audio_id':query['id'],
                        'query_source_speaker_id':person,'query_chapter_id':query['chapter_id'],'records':refs,
                        'target_record_id':'memory_'+str(target_position),'reference':codes[target_position],
                        'label_origin':'program_assigned_code_with_publisher_speaker_identity',
                        'natural_spoken_fact':False})
    return out,audio,{'source_speakers_with_two_chapters':sum(len(x)>=2 for x in by.values()),'selected_speakers':len(eligible),'cases':len(out),'role':role}

def prepare(source,dest,project):
    import soundfile as sf
    import numpy as np
    if dest.exists():raise ValueError('New data destination required')
    corpora={s:inventory(source,s) for s in ['dev-clean','dev-other','test-other']}
    speaker_sets={s:{x['speaker_id'] for x in xs} for s,xs in corpora.items()}
    for a,b in [('dev-clean','dev-other'),('dev-clean','test-other'),('dev-other','test-other')]:
        if speaker_sets[a]&speaker_sets[b]:raise ValueError('Speaker overlap across project roles')
    selected={role:balanced(corpora[s],n,42) for role,s,n in [('train','dev-clean',512),('development','dev-other',128),('test','test-other',256)]}
    probe_test,audio_test,probe_report=probe_specs(corpora['test-other'],'test',314159)
    probe_dev,audio_dev,dev_report=probe_specs(corpora['dev-other'],'development',271828)
    all_audio={x['id']:x for xs in selected.values() for x in xs};all_audio.update(audio_test);all_audio.update(audio_dev)
    dest.mkdir(parents=True);(dest/'audio').mkdir()
    materialized=[]
    for i,x in enumerate(sorted(all_audio.values(),key=lambda x:x['id'])):
        target=dest/'audio'/(x['id']+'.wav')
        wave,rate=sf.read(x['source_path'],dtype='int16');sf.write(target,wave,rate,subtype='PCM_16')
        check,check_rate=sf.read(target,dtype='int16')
        if rate!=check_rate or not np.array_equal(wave,check):raise ValueError('Lossless source conversion failed')
        x['audio_reference']={'path':target.relative_to(project).as_posix()}
        x['audio_info']={'sha256':digest(target),'duration_seconds':x['duration_seconds'],'sample_rate':rate}
        materialized.append({**{k:v for k,v in x.items() if k!='source_path'},'source_flac_sha256':digest(x['source_path']),'source_filename':x['source_path'].name})
        if (i+1)%100==0:print(json.dumps({'CPU_source_materialized':i+1,'total':len(all_audio)}),flush=True)
    for role,xs in selected.items():
        write_rows(dest/('correction_'+role+'.jsonl'),[{k:v for k,v in x.items() if k!='source_path'} for x in xs])
    write_rows(dest/'source_audio.jsonl',materialized)
    write_rows(dest/'probe_test.jsonl',probe_test);write_rows(dest/'probe_development.jsonl',probe_dev)
    receipts={s:json.loads((source/(s+'.EXTRACTED_VERIFIED.json')).read_text(encoding='utf-8')) for s in corpora}
    report={'source':'officialOpenSLR12LibriSpeech','correction_project_roles':{k:len(v) for k,v in selected.items()},
            'source_speakers':{k:len(v) for k,v in speaker_sets.items()},'role_speaker_disjoint':True,
            'audio_files':len(materialized),'probe':probe_report,'probe_development':dev_report,'source_archive_receipts':receipts,
            'probe_codes_are_program_assigned_not_previously_spoken_facts':True,'probe_query_is_identity_clip_plus_text_instruction_not_natural_spoken_question':True,
            'probe_and_correction_test_share_some_source_audio_not_independent_replications':True,
            'training_uses_official_dev_clean_as_project_train':True,'no_model_execution':True,'all_wav_decodes_pcm_equal_source':True,
            'prior_source_reference':'https://www.openslr.org/12','speaker_pretraining_contamination_not_excluded':True}
    save(dest/'SOURCE_VALIDATION.json',report);print(json.dumps(report))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--destination',type=Path,required=True);a=p.parse_args()
    project=Path(__file__).resolve().parents[2]
    dest=(project/a.destination).resolve()
    if project not in dest.parents:raise ValueError('Destination inside project required')
    prepare(a.source,dest,project)

if __name__=='__main__':main()
