"""Prospective independent-reading open-set probe with publisher identities.

Metadata selection is frozen before any new acoustic embeddings or outcomes.
The source is read speech, and assigned codes are experimental metadata: this
is never a dataset of naturally spoken personal facts or real phone calls.
"""
import argparse
from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import random
import re
import tarfile
import urllib.request

from .io_utils import rows, save, load, write_rows

ARCHIVE_URL = 'https://openslr.magicdatatech.com/resources/12/train-clean-100.tar.gz'
ARCHIVE_MD5 = '2a93770f6d5c6c964bc36631d331a522'
SEED = 20261114


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def chapter_metadata(path):
    out = {}
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith(';'):
            continue
        fields = [s.strip() for s in line.split('|')]
        out[fields[0]] = {'speaker_id': fields[1], 'subset': fields[3], 'book_id': fields[5]}
    return out


def freeze(destination, metadata='data/librispeech/LibriSpeech/CHAPTERS.TXT', prior_paths=None):
    destination = Path(destination)
    if destination.exists():
        raise ValueError('Use a new prospective source destination')
    prior_paths = prior_paths or ['data/readiness_revision_20261113_v2/source_audio.jsonl', 'data/neurips_controls/librispeech_test_clean.jsonl']
    chapters = chapter_metadata(metadata)
    prior = [r for path in prior_paths for r in rows(path)]
    prior_chapters = {r.get('chapter_id', r['id'].split('-')[1]) for r in prior}
    prior_books = {chapters[c]['book_id'] for c in prior_chapters}
    prior_speakers = {r['speaker_id'] for r in prior}
    by_speaker = defaultdict(list)
    for cid, chapter in chapters.items():
        if chapter['subset'] == 'train-clean-100' and chapter['speaker_id'] not in prior_speakers and chapter['book_id'] not in prior_books:
            by_speaker[chapter['speaker_id']].append(cid)
    eligible = sorted(s for s, c in by_speaker.items() if len(c) >= 2)
    rng = random.Random(SEED)
    rng.shuffle(eligible)
    calibration, test, cal_books = [], [], set()
    for speaker in eligible[:16]:
        chosen = sorted(by_speaker[speaker], key=int)[:2]
        books = {chapters[c]['book_id'] for c in chosen}
        calibration.append({'speaker_id': speaker, 'chapter_ids': chosen, 'book_ids': sorted(books), 'role': 'calibration'})
        cal_books.update(books)
    for speaker in eligible[16:]:
        chosen = sorted(by_speaker[speaker], key=int)[:2]
        books = {chapters[c]['book_id'] for c in chosen}
        if books & cal_books:
            continue
        test.append({'speaker_id': speaker, 'chapter_ids': chosen, 'book_ids': sorted(books), 'role': 'test'})
        if len(test) == 48:
            break
    if len(calibration) != 16 or len(test) != 48:
        raise ValueError('Insufficient frozen speaker/book-disjoint population; no automatic shrink')
    selected = calibration + test
    assert len({r['speaker_id'] for r in selected}) == 64
    assert not ({b for r in test for b in r['book_ids']} & cal_books)
    assert not ({b for r in selected for b in r['book_ids']} & prior_books)
    destination.mkdir(parents=True)
    plan = {'status': 'metadata_frozen_audio_pending', 'seed': SEED, 'source_split': 'publisher_train-clean-100_used_as_project_probe',
            'archive_url': ARCHIVE_URL, 'archive_md5': ARCHIVE_MD5, 'selected': selected,
            'calibration_speakers': 16, 'test_speakers': 48, 'expected_clips': 128,
            'expected_calibration_cases': 64, 'expected_test_cases': 192,
            'expected_present_absent_test': [96, 96], 'candidate_count': 8,
            'audio_eligibility': {'min_seconds': 3, 'max_seconds': 15, 'min_reference_words': 8, 'max_reference_words': 64,
                                  'rule': 'first eligible source-ID among first10 duration-eligible clips per frozen chapter'},
            'prior_source_sha256': {str(p): sha(p) for p in prior_paths},
            'metadata_sha256': sha(metadata), 'prior_speakers': sorted(prior_speakers), 'prior_book_ids': sorted(prior_books),
            'selection_uses_model_outcomes': False, 'new_embeddings_seen': False, 'natural_spoken_facts': False,
            'official_train_split_not_unseen_pretraining_claim': True, 'code_sha256': sha(__file__)}
    save(destination / 'frozen_selection.json', plan)
    return plan


class HashReader:
    def __init__(self, stream, output):
        self.stream, self.output = stream, output
        self.md5, self.sha256 = hashlib.md5(), hashlib.sha256()
        self.bytes, self.last = 0, 0

    def read(self, size=-1):
        data = self.stream.read(size)
        self.md5.update(data);self.sha256.update(data);self.bytes += len(data)
        if self.bytes - self.last >= 256 * 1024 * 1024:
            self.last = self.bytes
            save(self.output / 'stream_progress.json', {'compressed_bytes_read': self.bytes, 'full_archive_verified': False})
            print(json.dumps({'compressed_bytes_read': self.bytes}), flush=True)
        return data


def acquire(destination):
    import soundfile as sf
    destination = Path(destination)
    plan = load(destination / 'frozen_selection.json')
    if (destination / 'source_validation.json').exists() or (destination / 'stream_started.json').exists():
        raise ValueError('Existing acquisition attempt; preserve it, no silent retry')
    selected = {r['speaker_id']: r for r in plan['selected']}
    wanted = {(s, c) for s, r in selected.items() for c in r['chapter_ids']}
    raw_dir = destination / 'downloaded_candidates';raw_dir.mkdir()
    save(destination / 'stream_started.json', {'archive_url': plan['archive_url'], 'expected_md5': plan['archive_md5'], 'gpu_used': False})
    clips = defaultdict(list);transcripts = {}
    # Never extracts archive paths. Only strict numeric filenames enter our new folder.
    with urllib.request.urlopen(plan['archive_url'], timeout=90) as response:
        stream = HashReader(response, destination)
        with tarfile.open(fileobj=stream, mode='r|gz') as archive:
            for member in archive:
                match = re.fullmatch(r'LibriSpeech/train-clean-100/(\d+)/(\d+)/(\d+-\d+(?:-\d+\.flac|\.trans\.txt))', member.name)
                if not match or not member.isfile():
                    continue
                speaker, chapter, name = match.groups()
                if (speaker, chapter) not in wanted:
                    continue
                if name.endswith('.trans.txt'):
                    text = archive.extractfile(member).read().decode('utf-8')
                    for line in text.splitlines():
                        ident, reference = line.split(' ', 1);transcripts[ident] = reference
                    (raw_dir / name).write_text(text, encoding='utf-8')
                elif len(clips[speaker, chapter]) < 10:
                    data = archive.extractfile(member).read()
                    info = sf.info(io.BytesIO(data))
                    if info.samplerate == 16000 and info.channels == 1 and 3 <= info.duration <= 15:
                        path = raw_dir / name;path.write_bytes(data)
                        clips[speaker, chapter].append({'id': name[:-5], 'flac_path': path, 'duration': info.duration})
        # tar iteration can stop before compressed EOF; drain it for the official archive checksum.
        while stream.read(1024 * 1024):
            pass
    if stream.md5.hexdigest() != plan['archive_md5']:
        raise ValueError('Complete official archive MD5 mismatch; candidates are not accepted')
    prior = [r for path in plan['prior_source_sha256'] for r in rows(path)]
    prior_audio = {r.get('audio_info', {}).get('sha256') for r in prior}
    prior_references = {' '.join(str(r.get('reference_text', r.get('reference', ''))).casefold().split()) for r in prior}
    audio_dir = destination / 'audio';audio_dir.mkdir()
    final = []
    chapters = chapter_metadata('data/librispeech/LibriSpeech/CHAPTERS.TXT')
    for speaker, chapter in sorted(wanted):
        eligible = [r for r in clips[speaker, chapter] if r['id'] in transcripts and 8 <= len(transcripts[r['id']].split()) <= 64]
        if not eligible:
            raise ValueError('Frozen chapter has no eligible candidate; do not change selection using outcomes')
        item = min(eligible, key=lambda r: r['id'])
        reference = transcripts[item['id']]
        if ' '.join(reference.casefold().split()) in prior_references:
            raise ValueError('Exact full reference overlaps prior project source')
        wave, rate = sf.read(item['flac_path'], dtype='int16')
        target = audio_dir / (item['id'] + '.wav');sf.write(target, wave, rate, subtype='PCM_16')
        decoded, rate2 = sf.read(target, dtype='int16')
        import numpy as np
        if rate2 != rate or not np.array_equal(wave, decoded):
            raise ValueError('Lossless PCM conversion failed')
        wav_sha = sha(target)
        if wav_sha in prior_audio:
            raise ValueError('Audio hash overlaps prior experiment')
        final.append({'id': item['id'], 'speaker_id': speaker, 'chapter_id': chapter,
                      'book_id': chapters[chapter]['book_id'],
                      'role': selected[speaker]['role'], 'reference_text': reference,
                      'path': target.as_posix(), 'audio_sha256': wav_sha, 'source_flac_sha256': sha(item['flac_path']),
                      'duration_seconds': len(wave) / rate, 'sample_rate': rate,
                      'label_origin': 'publisher_speaker_and_book_reference', 'natural_call': False})
    if len(final) != 128:
        raise ValueError('Incomplete source population')
    write_rows(destination / 'source_audio.jsonl', final)
    report = {'complete_archive_md5_verified': True, 'archive_md5': stream.md5.hexdigest(),
              'archive_sha256': stream.sha256.hexdigest(), 'compressed_bytes': stream.bytes,
              'source_clips': len(final), 'calibration_speakers': 16, 'test_speakers': 48,
              'prior_speaker_overlap': 0, 'prior_book_overlap': 0, 'prior_audio_overlap': 0,
              'prior_exact_full_reference_overlap': 0, 'calibration_test_speaker_overlap': 0,
              'calibration_test_book_overlap': 0, 'new_model_inference_performed': False,
              'natural_calls_or_memory_facts': False, 'pretraining_contamination_excluded': False,
              'source_audio_sha256': sha(destination / 'source_audio.jsonl'), 'frozen_selection_sha256': sha(destination / 'frozen_selection.json')}
    save(destination / 'source_validation.json', report)
    return report


def main():
    p = argparse.ArgumentParser();p.add_argument('action', choices=['freeze', 'acquire']);p.add_argument('--destination', required=True)
    args = p.parse_args();report = freeze(args.destination) if args.action == 'freeze' else acquire(args.destination)
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
