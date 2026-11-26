"""Small atomic JSON helpers shared by collection, selection and training."""
import json
import os
from pathlib import Path


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    # JSONL records are LF-delimited. str.splitlines() also splits U+0085,
    # U+2028 and U+2029, which are legal unescaped characters inside JSON strings.
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8-sig').split('\n') if line.strip()]


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + '.tmp')
    staging.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf8')
    os.replace(staging, path)


def write_rows(path, values):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.with_name(path.name + '.tmp')
    staging.write_text(''.join(json.dumps(v, ensure_ascii=False, allow_nan=False)+'\n' for v in values), encoding='utf8')
    os.replace(staging, path)
