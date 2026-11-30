"""Durable 12-run contamination campaign: one T4/job, verified backup before release."""
from __future__ import annotations
import argparse
import fcntl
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

REMOTE=Path('/content/embeded_contamination')
MARKER='EMBEDED_CONTAMINATION='


def helpers():
    from scripts.labelled_recovery import cli,digest,save,copy_run
    return cli,digest,save,copy_run


def stamp(): return time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())


def experiment(root):
    path=Path(root)/'protocol.json'
    version=json.loads(path.read_text()).get('experiment') if path.exists() else None
    if version=='meaning-filter-v1':
        from embeded import meaning_filter as module
    elif version=='contamination-methods-v2':
        from embeded import contamination_methods as module
    else:
        from embeded import contamination as module
    return module


def config_name(module,cfg):
    return module.config_name(cfg) if hasattr(module,'config_name') else f"noise{cfg['dose']:02d}"


def environment():
    result=os.environ.copy();result.pop('EMBEDED_CONTAMINATION_ACTION',None)
    result.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
    return result


def make_bundle(root):
    C=experiment(root)
    _,digest,_,_=helpers()
    C.verify(root)
    repo=Path(__file__).resolve().parents[1]
    old=repo/'embeded/artifacts/filter_sweep_v1/execution/source.zip'
    if digest(old)!='88d876277ef477d94b8b195f1f6595f4d5b860a376077104ed443ff1dfa7ff8e':
        raise ValueError('Original source bundle changed')
    with zipfile.ZipFile(old) as z:
        files={n:z.read(n) for n in z.namelist() if n.endswith('.py') or n.startswith('embeded/fixtures/')}
    for name in ('embeded/train.py','embeded/encoder.py','embeded/settings.py'):
        if files[name]!=(repo/name).read_bytes(): raise ValueError('Historical training source drift: '+name)
    for name in ('embeded/contamination.py','embeded/contamination_methods.py','scripts/run_contamination_campaign.py',
                 'embeded/tests/test_contamination.py','embeded/tests/test_contamination_campaign.py'):
        files[name]=(repo/name).read_bytes()
    if C.VERSION=='meaning-filter-v1':
        for name in ('embeded/meaning_filter.py','embeded/tests/test_meaning_filter.py','scripts/prepare_meaning_teacher.py'):
            files[name]=(repo/name).read_bytes()
    frozen=json.loads((root/'freeze.json').read_text())
    for name in (*frozen['sha256'],'freeze.json'):
        files['inputs/'+name]=(root/name).read_bytes()
    if (root/'recovery_scope.json').exists():
        files['inputs/recovery_scope.json']=(root/'recovery_scope.json').read_bytes()
    manifest={n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
    dest=root/'execution_source.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
        for n,b in files.items(): z.writestr(n,b)
        z.writestr('contamination_source_manifest.json',json.dumps({'sha256':manifest}))
    return dest


def remote_packet():
    request=json.loads(os.environ['EMBEDED_CONTAMINATION_ACTION'])
    operation=request['action']
    if not re.fullmatch(r'(?:(?:(random|bm25|semantic)_)?noise(00|10|20|40)_seed(13|14|15)|(bm25|semantic)_c1filter_seed13)',request['id']):
        raise ValueError('Unapproved run identity')
    if operation=='prepare':
        archive=Path('/content/embeded_contamination_source.zip')
        if hashlib.sha256(archive.read_bytes()).hexdigest()!=request['bundle_sha256']:
            raise ValueError('Wrong uploaded bundle')
        if REMOTE.exists():
            receipt=REMOTE/'prepared.json'
            if receipt.exists():
                value=json.loads(receipt.read_text())
                if value['id']==request['id'] and value['bundle_sha256']==request['bundle_sha256']:
                    print(MARKER+json.dumps(value),flush=True);return
            raise ValueError('Incomplete/foreign preparation; inspect before retrying')
        with zipfile.ZipFile(archive) as z:
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()):
                raise ValueError('Unsafe source member')
            z.extractall(REMOTE)
        manifest=json.loads((REMOTE/'contamination_source_manifest.json').read_text())
        for name,sha in manifest['sha256'].items():
            if hashlib.sha256((REMOTE/name).read_bytes()).hexdigest()!=sha:
                raise ValueError('Remote source/input hash mismatch')
        sys.path.insert(0,str(REMOTE))
        C=experiment(REMOTE/'inputs')
        C.link_data(REMOTE/'inputs');protocol=C.verify(REMOTE/'inputs')
        if request['id'] not in {c['id'] for c in protocol['plan']}: raise ValueError('Wrong plan')
        require_remote_recovery_run(REMOTE/'inputs',request['id'])
        with (REMOTE/'setup.log').open('x') as log:
            subprocess.run([sys.executable,'-m','pip','install','-q','transformers==4.46.3',
                'rank-bm25==0.2.2','pytest==8.3.2'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
            subprocess.run([sys.executable,'-m','pytest','-q','embeded/tests/test_contamination.py',
                'embeded/tests/test_contamination_campaign.py'],cwd=REMOTE,stdout=log,
                stderr=subprocess.STDOUT,check=True,timeout=90,env=environment())
            if C.VERSION=='meaning-filter-v1':
                subprocess.run([sys.executable,'-m','pytest','-q','embeded/tests/test_meaning_filter.py'],
                    cwd=REMOTE,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=90,env=environment())
            probe=subprocess.run([sys.executable,'-c',
                'import torch,json; assert torch.cuda.is_available(); print(json.dumps({"gpu":torch.cuda.get_device_name(),"cuda_probe":torch.ones(1,device="cuda").sum().item(),"torch":torch.__version__}))'],
                capture_output=True,text=True,check=True,timeout=60)
        from scripts.labelled_recovery import save
        value={'id':request['id'],'bundle_sha256':request['bundle_sha256'],'runtime':json.loads(probe.stdout),'prepared_utc':stamp()}
        save(REMOTE/'prepared.json',value);print(MARKER+json.dumps(value),flush=True);return
    sys.path.insert(0,str(REMOTE))
    C=experiment(REMOTE/'inputs')
    _,digest,save,_=helpers()
    cfg=next(c for c in C.plan() if c['id']==request['id'])
    if operation=='start':
        prepared=json.loads((REMOTE/'prepared.json').read_text())
        if prepared['id']!=cfg['id']: raise ValueError('Prepared run mismatch')
        if not (REMOTE/'launch.json').exists():
            with (REMOTE/'job.log').open('x') as log:
                process=subprocess.Popen([sys.executable,'-u','-m','scripts.run_contamination_campaign',
                    '--worker','--id',cfg['id']],cwd=REMOTE,stdout=log,stderr=subprocess.STDOUT,
                    env=environment(),start_new_session=True)
            save(REMOTE/'launch.json',{'pid':process.pid,'config':cfg,'started_utc':stamp()})
        launch=json.loads((REMOTE/'launch.json').read_text())
        if launch['config']!=cfg: raise ValueError('Runtime already belongs to another run')
        print(MARKER+json.dumps({'launched':True,'config':cfg}),flush=True);return
    status=json.loads((REMOTE/'job_status.json').read_text())
    if operation=='ack':
        out=REMOTE/'inputs/configs'/config_name(C,cfg)/'runs'/f"C1_{cfg['seed']}"
        if status['status']!='awaiting_local_backup' or status['config']!=cfg or digest(out/'backup_manifest.json')!=request['sha256']:
            raise ValueError('Backup acknowledgment mismatch')
        save(out/'local_backup_verified.json',{'manifest_sha256':request['sha256']})
    elif operation!='snapshot': raise ValueError('Unapproved action')
    launch=json.loads((REMOTE/'launch.json').read_text())
    try: alive=Path(f"/proc/{launch['pid']}/stat").read_text().split(')',1)[1].split()[0]!='Z'
    except OSError: alive=False
    with (REMOTE/'job.log').open('rb') as f:
        f.seek(0,2);f.seek(max(0,f.tell()-32768));tail=f.read().decode(errors='replace')
    steps=re.findall(r'C1 seed=(13|14|15) epoch \d+ step (\d+)/(\d+) loss ([\d.eE+-]+)',tail)
    progress={'seed':int(steps[-1][0]),'step':int(steps[-1][1]),'total':int(steps[-1][2]),'loss':float(steps[-1][3])} if steps else None
    print(MARKER+json.dumps({'job':status,'process_alive':alive,'progress':progress,'checked_utc':stamp()}),flush=True)


def worker(identifier):
    C=experiment(REMOTE/'inputs')
    require_remote_recovery_run(REMOTE/'inputs',identifier)
    from scripts.run_labelled_campaign import prepare_base,backup_manifest,backup_acknowledged
    _,digest,save,_=helpers()
    cfg=next(c for c in C.plan() if c['id']==identifier)
    state={'status':'preparing_base','config':cfg,'started_utc':stamp()}
    def write(**updates):
        state.update(updates,updated_utc=stamp());save(REMOTE/'job_status.json',state)
    write()
    try:
        prepare_base(REMOTE/'base_assets')
        write(status='training')
        _,out,metrics=C.run_one(REMOTE/'inputs',identifier,REMOTE/'base_assets')
        sha=digest(backup_manifest(out));write(status='awaiting_local_backup',manifest_sha256=sha,test_f1=metrics['test_f1'])
        while not backup_acknowledged(out,sha): time.sleep(5)
        write(status='complete')
    except BaseException as exc:
        write(status='failed',error_type=type(exc).__name__);raise


def packet(session,cfg,action='snapshot',**extra):
    cli,_,_,_=helpers()
    long=action=='prepare'
    output=cli(['exec','--session',session,'--file',str(Path(__file__).resolve()),
        '--env','EMBEDED_CONTAMINATION_ACTION='+json.dumps({'action':action,'id':cfg['id'],**extra}),
        '--timeout','300' if long else '30'],timeout=330 if long else 60)
    for line in reversed(output.splitlines()):
        if line.startswith(MARKER): return json.loads(line[len(MARKER):])
    raise RuntimeError('No contamination response; arbitrary CLI output withheld')


def capacity(root,remaining):
    if shutil.disk_usage(root).free<(remaining+1)*500*1024**2+1024**3:
        raise RuntimeError('Insufficient verified backup capacity; no outputs deleted')


def verify_recovery_scope(root,completed,module):
    path=Path(root)/'recovery_scope.json'
    if not path.exists(): return
    _,digest,_,_=helpers();scope=json.loads(path.read_text())
    if (module.VERSION!='meaning-filter-v1' or scope['allowed_new_runs']!=['semantic_c1filter_seed13']
            or scope['freeze_sha256']!=digest(Path(root)/'freeze.json')):
        raise ValueError('Unapproved meaning-filter recovery scope')
    preserved=[r for r in completed if r['id']=='bm25_c1filter_seed13']
    if len(preserved)!=1 or preserved[0]['manifest_sha256']!=scope['preserved_bm25_manifest_sha256']:
        raise ValueError('Verified BM25 must be preserved, never retrained')
    pending={c['id'] for c in module.plan()}-{r['id'] for r in completed}
    if not pending<=set(scope['allowed_new_runs']): raise ValueError('Recovery would train an unauthorized model')


def require_remote_recovery_run(root,identifier):
    path=Path(root)/'recovery_scope.json'
    if not path.exists(): return
    scope=json.loads(path.read_text())
    if (scope['allowed_new_runs']!=['semantic_c1filter_seed13'] or identifier not in scope['allowed_new_runs']
            or hashlib.sha256((Path(root)/'freeze.json').read_bytes()).hexdigest()!=scope['freeze_sha256']):
        raise ValueError('Only frozen Semantic seed13 may train during recovery')


def finalize(root,state):
    C=experiment(root)
    _,digest,save,_=helpers()
    if [r['id'] for r in state['completed']]!=[c['id'] for c in C.plan()]: raise ValueError(f'Not all {len(C.plan())} backups complete')
    records=[]
    for cfg in C.plan():
        folder=root/'results'/cfg['id']/'runs'/f"C1_{cfg['seed']}"
        manifest=folder/'backup_manifest.json';ack=json.loads((folder/'local_backup_verified.json').read_text())
        if digest(manifest)!=ack['manifest_sha256']: raise ValueError('Backup receipt changed')
        for name,entry in json.loads(manifest.read_text())['files'].items():
            if digest(folder/name)!=entry['sha256']: raise ValueError('Final backed-up output changed')
        records.append({'config':cfg,'metrics':json.loads((folder/'eval_metrics.json').read_text()),
            'adopted_from':state.get('adoptions',{}).get(cfg['id'])})
    save(root/'results.json',{'experiment':C.VERSION,'runs':records,'freeze_sha256':digest(root/'freeze.json'),
        'note':('Frozen C1 teacher; original supplies; BM25 and semantic seed13 only; no test-selected filter' if C.VERSION=='meaning-filter-v1'
                else 'Fixed nested corruption draw; see frozen protocol for method and seed denominators; no dose chosen on test')})


def control(root):
    C=experiment(root)
    cli,digest,save,copy_run=helpers()
    lock=(root/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    C.verify(root);path=root/'campaign_status.json';state=json.loads(path.read_text())
    if state['status']!='launch_requested': raise ValueError('Campaign already started; inspect before continuation')
    verify_recovery_scope(root,state['completed'],C)
    if digest(root/'execution_source.zip')!=state['bundle_sha256']: raise ValueError('Source bundle changed')
    state['pid']=os.getpid()
    def write(**updates):
        state.update(updates,updated_utc=stamp());save(path,state)
    try:
        for cfg in C.plan():
            if any(r['id']==cfg['id'] for r in state['completed']): continue
            capacity(root,len(C.plan())-len(state['completed']))
            session=('embeded-meaning-' if C.VERSION=='meaning-filter-v1' else 'embeded-contam-')+cfg['id']
            write(status='allocating',current=cfg,session=session,allocated=False,start_requested=False)
            result=cli(['new','--session',session,'--gpu','T4'],timeout=540)
            if 'Session READY.' not in result: raise RuntimeError('Allocation not confirmed')
            write(allocated=True,status='uploading_source')
            cli(['upload','--session',session,str(root/'execution_source.zip'),'/content/embeded_contamination_source.zip'],timeout=240)
            write(status='preparing_runtime')
            runtime=packet(session,cfg,'prepare',bundle_sha256=state['bundle_sha256'])
            write(runtime=runtime,start_requested=True)
            packet(session,cfg,'start');write(status='running',remote_started=True)
            failures=0
            while True:
                try: snapshot=packet(session,cfg)
                except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
                    failures+=1;write(status='connection_error',connection_failures=failures,error_type=type(exc).__name__)
                    if failures>=5: raise RuntimeError('Five connection failures; no automatic retraining') from exc
                    time.sleep(30);continue
                failures=0;job=snapshot['job'];state.pop('error_type',None)
                write(status=job['status'],remote=snapshot,connection_failures=0)
                if job['status']=='awaiting_local_backup':
                    write(status='downloading')
                    remote=str(REMOTE/'inputs/configs'/config_name(C,cfg)/'runs'/f"C1_{cfg['seed']}")
                    local=root/'results'/cfg['id']/'runs'/f"C1_{cfg['seed']}"
                    for attempt in range(3):
                        try:
                            metrics=copy_run(session,remote,local,job['manifest_sha256']);break
                        except (OSError,RuntimeError,subprocess.TimeoutExpired):
                            if attempt==2: raise
                            time.sleep(10)
                    write(backup_verified=True,test_f1=metrics['test_f1'])
                    packet(session,cfg,'ack',sha256=job['manifest_sha256'])
                elif job['status']=='complete':
                    if not state.get('backup_verified'): raise ValueError('No verified backup; do not release')
                    write(status='releasing_runtime');cli(['stop','--session',session],timeout=90)
                    state['completed'].append({**cfg,'test_f1':state['test_f1'],'manifest_sha256':job['manifest_sha256']})
                    print('VERIFIED',C.VERSION,cfg['id'],'test F1',state['test_f1'],flush=True)
                    for key in ('current','session','allocated','start_requested','remote_started','remote',
                                'runtime','backup_verified','test_f1','error_type'): state.pop(key,None)
                    write(status='between_runs');break
                elif job['status']=='failed' or not snapshot['process_alive']:
                    raise RuntimeError('Remote worker stopped; preserve evidence, do not automatically rerun')
                time.sleep(30)
        finalize(root,state)
        write(status='complete',current=None,allocated=False,runtime_released=True,finished_utc=stamp())
    except BaseException as exc:
        write(status='needs_attention',error_type=type(exc).__name__)
        if state.get('allocated') and not state.get('start_requested'):
            try:
                cli(['stop','--session',state['session']],timeout=90)
                write(allocated=False,pretraining_runtime_released=True)
            except Exception: pass
        print('Campaign paused:',type(exc).__name__,'No automatic rerun or deletion.',flush=True);raise


def watch(root):
    while True:
        s=json.loads((root/'campaign_status.json').read_text())
        if s['status']=='complete' and s.get('runtime_released'): return
        time.sleep(5)


def launch(root):
    C=experiment(root)
    cli,digest,save,_=helpers()
    if (root/'campaign_status.json').exists(): raise ValueError('Campaign exists; do not duplicate')
    C.verify(root);capacity(root,len(C.plan()))
    if 'No active sessions found on server.' not in cli(['sessions'],timeout=45):
        raise ValueError('Active runtime exists; inspect before allocating')
    bundle=make_bundle(root)
    adopted=json.loads((root/'adopted_runs.json').read_text()) if (root/'adopted_runs.json').exists() else {'completed':[],'adoptions':{}}
    if any(r['id'] not in {c['id'] for c in C.plan()} for r in adopted['completed']): raise ValueError('Foreign adoption')
    for row in adopted['completed']:
        cfg=next(c for c in C.plan() if c['id']==row['id']);folder=root/'results'/cfg['id']/'runs'/f"C1_{cfg['seed']}"
        manifest=folder/'backup_manifest.json'
        if digest(manifest)!=row['manifest_sha256']: raise ValueError('Adoption manifest mismatch')
        for name,item in json.loads(manifest.read_text())['files'].items():
            if digest(folder/name)!=item['sha256']: raise ValueError('Adopted output changed')
    verify_recovery_scope(root,adopted['completed'],C)
    save(root/'campaign_status.json',{'experiment':C.VERSION,'status':'launch_requested','planned':C.plan(),
        'completed':adopted['completed'],'adoptions':adopted['adoptions'],
        'bundle_sha256':digest(bundle),'freeze_sha256':digest(root/'freeze.json'),'started_utc':stamp()})
    repo=Path(__file__).resolve().parents[1]
    with (root/'keep_awake.log').open('a') as log:
        guard=subprocess.Popen(['systemd-inhibit','--no-ask-password','--what=sleep:idle:handle-lid-switch',
            '--mode=block','--who=EmbedEd contamination','--why=Protect contamination training and checkpoint backups',
            sys.executable,'-u','-m','scripts.run_contamination_campaign','--root',str(root),'--watch-awake'],
            cwd=repo,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    time.sleep(.4)
    active=json.loads(subprocess.run(['systemd-inhibit','--list','--no-pager','--json=short'],
        capture_output=True,text=True,check=True,timeout=10).stdout)
    if guard.poll() is not None or not any(v['who']=='EmbedEd contamination' for v in active):
        raise RuntimeError('Sleep guard did not start; no GPU allocated')
    with (root/'controller.log').open('a') as log:
        process=subprocess.Popen([sys.executable,'-u','-m','scripts.run_contamination_campaign',
            '--root',str(root),'--control'],cwd=repo,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt={'controller_pid':process.pid,'inhibitor_pid':guard.pid,'started_utc':stamp(),'planned_runs':len(C.plan()),
        'new_training_runs':len(C.plan())-len(adopted['completed']),
        'seeds':sorted({c['seed'] for c in C.plan()}),'experiment':C.VERSION,
        'doses':sorted({c['dose'] for c in C.plan() if 'dose' in c})}
    save(root/'launch_receipt.json',receipt);print(json.dumps(receipt),flush=True)


def console(root):
    while True:
        os.system('clear');s=json.loads((root/'campaign_status.json').read_text())
        print('EmbedEd |',s['experiment'])
        print('Status:',s['status'],'| updated:',s.get('updated_utc',s['started_utc']))
        print('Verified backups:',len(s['completed']),'/',len(s['planned']),'| Current:',s.get('current'))
        print('Progress:',s.get('remote',{}).get('progress'))
        for r in s['completed']: print(r['id'],'test F1:',r['test_f1'],'saved locally')
        print('Read-only console. Closing it does not stop training.')
        if s['status'] in ('complete','needs_attention'): return
        time.sleep(30)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('embeded/artifacts/contamination_v1'))
    g=p.add_mutually_exclusive_group(required=True)
    for name in ('launch','control','worker','watch-awake','console'): g.add_argument('--'+name,action='store_true')
    p.add_argument('--id');a=p.parse_args();root=a.root.resolve()
    if a.worker: worker(a.id)
    elif a.launch: launch(root)
    elif a.control: control(root)
    elif a.watch_awake: watch(root)
    else: console(root)


if __name__=='__main__':
    if os.environ.get('EMBEDED_CONTAMINATION_ACTION'): remote_packet()
    else: main()
