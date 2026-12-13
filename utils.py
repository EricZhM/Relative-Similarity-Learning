"""Small file helpers shared by the command, trainer and evaluator."""
import csv
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def read_json(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix(path.suffix+'.pending')
    pending.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')
    pending.replace(path)

def write_csv(path,rows):
    if not rows:return
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    pending=path.with_suffix('.pending')
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with pending.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        w.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rows)
    pending.replace(path)

def acquire_lock(path):
    handle=Path(path).open('a+b');handle.seek(0)
    if os.name=='nt':
        import msvcrt
        if Path(path).stat().st_size==0:handle.write(b'0');handle.flush();handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
    else:
        import fcntl
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return handle
