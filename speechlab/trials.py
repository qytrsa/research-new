from contextlib import closing
"""Explicit ledger for the 64 scripted and 16 real-human calls."""
import json,sqlite3,time
from pathlib import Path
from .records import write_json


class TrialLedger:
    def __init__(self,path,schedule=None):
        Path(path).parent.mkdir(parents=True,exist_ok=True);self.path=str(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS trials (id TEXT PRIMARY KEY, spec TEXT, state TEXT, sip_call_id TEXT, call_uuid TEXT, result TEXT)')
            if schedule:
                for row in schedule:
                    previous=db.execute('SELECT spec FROM trials WHERE id=?',(row['trial_id'],)).fetchone()
                    text=json.dumps(row,sort_keys=True)
                    if previous and previous[0]!=text:raise ValueError('Schedule changed for existing trial')
                    db.execute('INSERT OR IGNORE INTO trials VALUES(?,?,?,NULL,NULL,NULL)',(row['trial_id'],text,'pending'))
    def get(self,trial_id):
        with closing(sqlite3.connect(self.path)) as db, db:row=db.execute('SELECT spec,state,sip_call_id,call_uuid,result FROM trials WHERE id=?',(trial_id,)).fetchone()
        if not row:raise ValueError('Unknown scheduled trial')
        return {**{k:v for k,v in json.loads(row[0]).items() if k not in {'completed','status'}},'completed':row[1]=='completed','state':row[1],'sip_call_id':row[2],'call_uuid':row[3],'result':json.loads(row[4]) if row[4] else None}
    def reserve(self,trial_id,sip_call_id):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE');row=db.execute('SELECT spec,state FROM trials WHERE id=?',(trial_id,)).fetchone()
            if not row or row[1]!='pending':raise ValueError('Trial not pending; no implicit retry of a real call')
            spec=json.loads(row[0])
            if spec['call_number']==2:
                prior=db.execute('SELECT state FROM trials WHERE id=?',(trial_id.rsplit('call',1)[0]+'call1',)).fetchone()
                if not prior or prior[0]!='completed':raise ValueError('First call must complete before second call')
            db.execute('UPDATE trials SET state=?,sip_call_id=? WHERE id=?',('reserved',sip_call_id,trial_id))
    def bind(self,trial_id,sip_call_id,call_uuid):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute('BEGIN IMMEDIATE');row=db.execute('SELECT state,sip_call_id,call_uuid FROM trials WHERE id=?',(trial_id,)).fetchone()
            if not row or row[0]!='reserved' or row[1]!=sip_call_id:raise ValueError('Unreserved/mismatched media session')
            if row[2] and row[2]!=call_uuid:raise ValueError('Trial already bound to another channel')
            db.execute('UPDATE trials SET call_uuid=?,state=? WHERE id=?',(call_uuid,'active',trial_id))
        return self.get(trial_id)
    def finish(self,trial_id,result,success):
        with closing(sqlite3.connect(self.path)) as db, db:
            row=db.execute('SELECT state,call_uuid FROM trials WHERE id=?',(trial_id,)).fetchone()
            if not row or row[0] not in {'reserved','active'}:raise ValueError('Trial is not active')
            if success and (row[0]!='active' or not row[1] or not result.get('exchange_completed')):raise ValueError('Completed trial requires bound AI media and a completed exchange')
            db.execute('UPDATE trials SET state=?,result=? WHERE id=?',('completed' if success else 'failed',json.dumps(result,ensure_ascii=False),trial_id))
    def export(self):
        with closing(sqlite3.connect(self.path)) as db, db:ids=[r[0] for r in db.execute('SELECT id FROM trials ORDER BY id')]
        return [self.get(x) for x in ids]
