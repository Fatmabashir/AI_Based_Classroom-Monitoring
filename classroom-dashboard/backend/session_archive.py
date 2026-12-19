"""Session-scoped storage; cleanup never touches files outside session root."""
import csv
import json
import os
import shutil
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SESSIONS = ROOT / 'reports' / 'sessions'
RETENTION = timedelta(days=7)
_lock = threading.RLock()
_active = None

def now():
    return datetime.now(timezone.utc)

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    os.replace(temp, path)

def start(course, topic):
    global _active
    with _lock:
        if _active:
            raise RuntimeError('A session is already active')
        session_id = now().strftime('%Y%m%dT%H%M%SZ') + '-' + uuid.uuid4().hex[:8]
        folder = SESSIONS / session_id
        (folder / 'snapshots').mkdir(parents=True)
        data = {'id':session_id,'course':course,'topic':topic,'started_at':now().isoformat(),
                'ended_at':None,'expires_at':None,'status':'running','speech_events':[],
                'visual_events':[],'teacher_analytics':{},'visual_counts':{}}
        atomic_json(folder/'session.json',data)
        _active = session_id
        return data

def active_id():
    with _lock: return _active

def folder_for(session_id):
    if not session_id or not isinstance(session_id,str) or '/' in session_id or '\\' in session_id or '..' in session_id:
        raise ValueError('Invalid session ID')
    folder = SESSIONS / session_id
    if not folder.is_dir(): raise FileNotFoundError(session_id)
    return folder

def get(session_id):
    with _lock:
        return json.loads((folder_for(session_id)/'session.json').read_text(encoding='utf-8'))

def append_speech(event):
    with _lock:
        if not _active:return
        data=get(_active);data['speech_events'].append(dict(event))
        atomic_json(folder_for(_active)/'session.json',data)

def append_visual(event):
    with _lock:
        if not _active:return
        data=get(_active);data['visual_events'].append(dict(event))
        atomic_json(folder_for(_active)/'session.json',data)

def finalize(speech_events, counts):
    global _active
    with _lock:
        if not _active:raise RuntimeError('No active session')
        data=get(_active)
        data['speech_events']=list(speech_events)
        data['visual_counts']=dict(counts)
        data['ended_at']=now().isoformat()
        data['expires_at']=(now()+RETENTION).isoformat()
        data['status']='completed'
        instructor=[e for e in data['speech_events'] if str(e.get('Speaker','')).lower()=='instructor']
        def tally(key):
            result={}
            for e in instructor:
                val=str(e.get(key,'UNKNOWN'));result[val]=result.get(val,0)+1
            return result
        data['teacher_analytics']={'instructor_segments':len(instructor),
                                   'topic_categories':tally('Topic'), 'safety_categories':tally('Safety'),
                                   'note':'These are transcript-based indicators, not validated teaching-quality scores.'}
        folder=folder_for(_active)
        atomic_json(folder/'session.json',data)
        for name,rows in [('speech_report.csv',data['speech_events']),('visual_report.csv',data['visual_events'])]:
            keys=list(dict.fromkeys(k for row in rows for k in row)) or ['Timestamp','Event']
            with (folder/name).open('w',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=keys,extrasaction='ignore');writer.writeheader();writer.writerows(rows)
        (folder/'summary.txt').write_text('Course: '+data['course']+'\nTopic: '+data['topic']+'\nSpeech segments: '+str(len(data['speech_events']))+'\nVisual events: '+str(len(data['visual_events']))+'\n',encoding='utf-8')
        _active=None
        return data

def list_sessions():
    cleanup()
    with _lock:
        output=[]
        for p in sorted(SESSIONS.glob('*/session.json'),reverse=True):
            try:
                x=json.loads(p.read_text(encoding='utf-8'))
                if x.get('status')=='completed':
                    output.append({k:x.get(k) for k in ('id','course','topic','started_at','ended_at','expires_at','status')})
            except (OSError,ValueError):pass
        return output

def cleanup():
    with _lock:
        SESSIONS.mkdir(parents=True,exist_ok=True)
        for p in SESSIONS.iterdir():
            if not p.is_dir() or p.name==_active:continue
            manifest=p/'session.json'
            if not manifest.is_file():continue
            try:
                x=json.loads(manifest.read_text(encoding='utf-8'))
                if x.get('status')!='completed' or not x.get('expires_at'):continue
                expires=datetime.fromisoformat(x['expires_at'])
                if expires.tzinfo is None:continue
                if now()>=expires:shutil.rmtree(p)
            except (ValueError,OSError,KeyError):continue


def abort():
    global _active
    with _lock:
        if _active:
            folder=folder_for(_active)
            shutil.rmtree(folder,ignore_errors=True)
            _active=None
