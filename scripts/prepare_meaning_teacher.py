"""One temporary GPU inference session; fixed teacher, no training or test scoring."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
import zipfile

REMOTE=Path('/content/embeded_meaning_teacher')
MARKER='EMBEDED_TEACHER='


def digest(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,value):
    p=Path(p);q=p.with_suffix('.json.part');q.write_text(json.dumps(value,indent=2)+'\n');q.replace(p)


def remote_action():
    req=json.loads(os.environ['EMBEDED_TEACHER_ACTION']);op=req['action']
    if op=='launch':
        if REMOTE.exists(): raise ValueError('Teacher preparation already exists')
        source=REMOTE.parent/'embeded_meaning_teacher_source.zip'
        if digest(source)!=req['source_sha256']: raise ValueError('Source hash mismatch')
        with zipfile.ZipFile(source) as z:
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()): raise ValueError('Unsafe source')
            z.extractall(REMOTE)
        m=json.loads((REMOTE/'source_manifest.json').read_text())
        for n,h in m.items():
            if digest(REMOTE/n)!=h: raise ValueError('Teacher source changed')
        info=json.loads((REMOTE/'input.json').read_text())
        with (REMOTE/'teacher.pt').open('xb') as out:
            for chunk in info['chunks']:
                if not re.fullmatch(r'teacher\.part\d{4}',chunk['name']): raise ValueError('Unsafe chunk')
                p=REMOTE.parent/chunk['name']
                if digest(p)!=chunk['sha256'] or p.stat().st_size!=chunk['bytes']: raise ValueError('Teacher chunk changed')
                with p.open('rb') as f: shutil.copyfileobj(f,out)
        if digest(REMOTE/'teacher.pt')!=info['teacher_sha256']: raise ValueError('Teacher weights changed')
        with (REMOTE/'setup.log').open('x') as log:
            subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.46.3'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
        env=os.environ.copy();env.pop('EMBEDED_TEACHER_ACTION',None)
        with (REMOTE/'job.log').open('x') as log:
            p=subprocess.Popen([sys.executable,'-u',str(REMOTE/'scripts/prepare_meaning_teacher.py'),'--worker'],cwd=REMOTE,
                stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
        save(REMOTE/'launch.json',{'pid':p.pid})
        print(MARKER+json.dumps({'launched':True,'pid':p.pid}),flush=True);return
    if op!='snapshot': raise ValueError('Unexpected teacher operation')
    p=REMOTE/'status.json';s=json.loads(p.read_text()) if p.exists() else {'status':'starting'}
    pid=json.loads((REMOTE/'launch.json').read_text())['pid']
    try: alive=Path(f'/proc/{pid}/stat').read_text().split(')',1)[1].split()[0]!='Z'
    except OSError: alive=False
    text=(REMOTE/'job.log').read_text()[-32768:]
    steps=re.findall(r'encoded (\d+)/(\d+)',text)
    print(MARKER+json.dumps({'job':s,'alive':alive,'encoded':list(map(int,steps[-1])) if steps else None}),flush=True)


def worker():
    sys.path.insert(0,str(REMOTE))
    save(REMOTE/'status.json',{'status':'loading_teacher'})
    try:
        import numpy as np
        import torch
        from transformers import AutoConfig,AutoModel,AutoTokenizer
        from embeded.encoder import encode_texts
        if not torch.cuda.is_available(): raise ValueError('CUDA unavailable')
        # Full trained state includes every model tensor; no base-weight download needed.
        config=AutoConfig.from_pretrained(REMOTE/'base')
        model=AutoModel.from_config(config)
        ck=torch.load(REMOTE/'teacher.pt',map_location='cpu',weights_only=False)
        if ck['step']!=4000: raise ValueError('Incomplete teacher')
        model.load_state_dict(ck['model'],strict=True);model=model.to('cuda');model.eval()
        tok=AutoTokenizer.from_pretrained(REMOTE/'base')
        texts=[json.loads(line)['text'] for line in (REMOTE/'fragments.jsonl').read_text().splitlines() if line.strip()]
        info=json.loads((REMOTE/'input.json').read_text())
        save(REMOTE/'status.json',{'status':'encoding_teacher','n':len(texts),'gpu':torch.cuda.get_device_name()})
        vectors=encode_texts(model,tok,texts,max_len=512,device='cuda',batch_size=16,amp_dtype='float32',progress_every=256)
        if vectors.shape!=(8063,768) or not np.isfinite(vectors).all(): raise ValueError('Invalid embeddings')
        np.save(REMOTE/'teacher_embeddings.npy',vectors,allow_pickle=False)
        receipt={**{k:info[k] for k in ('teacher_sha256','fragments_sha256','encoder_sha256')},
            'embedding_sha256':digest(REMOTE/'teacher_embeddings.npy'),'embedding_bytes':(REMOTE/'teacher_embeddings.npy').stat().st_size,
            'device':'cuda','amp_dtype':'float32','max_len':512,'step':ck['step'],'fingerprint':ck['fingerprint']}
        save(REMOTE/'receipt.json',receipt);save(REMOTE/'status.json',{'status':'complete','receipt_sha256':digest(REMOTE/'receipt.json')})
    except BaseException as exc:
        save(REMOTE/'status.json',{'status':'failed','error_type':type(exc).__name__});raise


def packet(session,action,**extra):
    from scripts.labelled_recovery import cli
    text=cli(['exec','--session',session,'--file',str(Path(__file__).resolve()),'--env',
        'EMBEDED_TEACHER_ACTION='+json.dumps({'action':action,**extra}),'--timeout','300' if action=='launch' else '30'],
        timeout=330 if action=='launch' else 60)
    for line in reversed(text.splitlines()):
        if line.startswith(MARKER): return json.loads(line[len(MARKER):])
    raise RuntimeError('No teacher status packet')


def control(dest, *, preallocated=False):
    from scripts.labelled_recovery import cli,download
    repo=Path(__file__).resolve().parents[1];dest=Path(dest).resolve()
    if dest.exists(): raise ValueError('Teacher preparation exists; preserve it')
    sessions=cli(['sessions'],timeout=45)
    if preallocated:
        if 'embeded-c1-filter-teacher13' not in sessions: raise ValueError('Requested preallocated teacher session missing')
    elif 'No active sessions found on server.' not in sessions: raise ValueError('Existing runtime')
    teacher=repo/'embeded/artifacts/labelled_seed13_recovery_v1/runs/C1_13'
    if digest(teacher/'backup_manifest.json')!=json.loads((teacher/'local_backup_verified.json').read_text())['manifest_sha256']:
        raise ValueError('Unverified teacher backup')
    manifest=json.loads((teacher/'backup_manifest.json').read_text())['files']['checkpoint.pt']
    if digest(teacher/'checkpoint.pt')!=manifest['sha256']: raise ValueError('Teacher checkpoint changed')
    dest.mkdir(parents=True);session='embeded-c1-filter-teacher13'
    state={'status':'allocating','session':session,'pid':os.getpid(),'allocated':False}
    save(dest/'status.json',state)
    files={n:(repo/n).read_bytes() for n in ('embeded/__init__.py','embeded/encoder.py','embeded/settings.py','scripts/prepare_meaning_teacher.py')}
    frags=repo/'embeded/artifacts/filter_sweep_v1/shared/fragments.jsonl';files['fragments.jsonl']=frags.read_bytes()
    for p in (repo/'embeded/artifacts/phase6_local_assets/base').iterdir():
        if p.name in ('config.json','merges.txt','vocab.json','special_tokens_map.json','tokenizer_config.json'):
            files['base/'+p.name]=p.read_bytes()
    parts=dest/'upload_parts';parts.mkdir()
    chunks=[]
    with (teacher/'checkpoint.pt').open('rb') as stream:
        for i,c in enumerate(manifest['chunks']):
            p=parts/f'teacher.part{i:04d}';p.write_bytes(stream.read(c['bytes']))
            chunks.append({'name':p.name,'sha256':c['sha256'],'bytes':c['bytes'],'local':str(p)})
    for c in chunks:
        if digest(c['local'])!=c['sha256']: raise ValueError('Local teacher part changed')
    files['input.json']=json.dumps({'chunks':[{k:v for k,v in c.items() if k!='local'} for c in chunks],
        'teacher_sha256':manifest['sha256'],'fragments_sha256':digest(frags),'encoder_sha256':digest(repo/'embeded/encoder.py')}).encode()
    source=dest/'source.zip'
    with zipfile.ZipFile(source,'x',zipfile.ZIP_DEFLATED) as z:
        for n,b in files.items(): z.writestr(n,b)
        z.writestr('source_manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    try:
        if not preallocated:
            result=cli(['new','--session',session,'--gpu','T4'],timeout=540)
            if 'Session READY.' not in result: raise RuntimeError('Allocation not confirmed')
        state.update(allocated=True,status='uploading_teacher');save(dest/'status.json',state)
        cli(['upload','--session',session,str(source),'/content/embeded_meaning_teacher_source.zip'],timeout=240)
        for i,c in enumerate(chunks):
            cli(['upload','--session',session,c['local'],'/content/'+c['name']],timeout=240)
            state.update(uploaded_parts=i+1,total_parts=len(chunks));save(dest/'status.json',state)
            print('Teacher upload',i+1,'/',len(chunks),flush=True)
        packet(session,'launch',source_sha256=digest(source));state['worker_launched']=True
        failures=0
        while True:
            try: snap=packet(session,'snapshot')
            except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
                failures+=1;state.update(status='connection_error',error_type=type(exc).__name__,connection_failures=failures);save(dest/'status.json',state)
                if failures>=5: raise RuntimeError('Five teacher status failures; preserve runtime, no automatic rerun') from exc
                time.sleep(15);continue
            failures=0
            state.update(status=snap['job']['status'],remote=snap,connection_failures=0);save(dest/'status.json',state)
            if snap['job']['status']=='complete':
                download(session,str(REMOTE/'receipt.json'),dest/'receipt.json',snap['job']['receipt_sha256'])
                info=json.loads((dest/'receipt.json').read_text())
                download(session,str(REMOTE/'teacher_embeddings.npy'),dest/'teacher_embeddings.npy',info['embedding_sha256'],info['embedding_bytes'])
                cli(['stop','--session',session],timeout=90)
                state.update(status='complete',allocated=False,runtime_released=True);save(dest/'status.json',state);return
            if snap['job']['status']=='failed' or not snap['alive']: raise RuntimeError('Teacher inference failed')
            time.sleep(15)
    except BaseException as exc:
        state.update(status='needs_attention',error_type=type(exc).__name__);save(dest/'status.json',state)
        if state.get('allocated') and not state.get('worker_launched'):
            try:
                cli(['stop','--session',session],timeout=90);state.update(allocated=False,runtime_released=True);save(dest/'status.json',state)
            except Exception: pass
        raise


if __name__=='__main__':
    if os.environ.get('EMBEDED_TEACHER_ACTION'): remote_action()
    elif '--worker' in sys.argv: worker()
    else: control(Path(sys.argv[1]))
