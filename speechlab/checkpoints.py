"""Recoverable checkpoint publication, with interrupted writes kept out of final paths."""
import json,shutil
from pathlib import Path


def atomic_checkpoint(folder,writer):
    folder=Path(folder).resolve();temporary=folder.with_name(folder.name+'.partial')
    if folder.exists():raise ValueError('Complete checkpoint already exists: '+str(folder))
    if temporary.exists():
        if temporary.parent!=folder.parent or temporary.name!=folder.name+'.partial':raise ValueError('Invalid checkpoint temporary path')
        if temporary.is_symlink():raise ValueError('Unexpected checkpoint symlink')
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    writer(temporary)
    (temporary/'complete.json').write_text(json.dumps({'checkpoint_complete':True}),encoding='utf-8')
    temporary.replace(folder)
    return folder
