"""Three seed-13 Java250 runs, isolated worker, local backup gate, read-only console."""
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

REMOTE = Path('/content/embeded_java250')
MARKER = 'EMBEDED_JAVA250='
CHUNK = 32 * 1024**2


def recovery_conditions(scope):
    if scope.get('allowed_conditions')!=['C3'] or scope.get('seed')!=13:
        raise ValueError('Only missing Semantic seed13 is authorized for recovery')
    return ['C3']


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def helpers():
    from scripts.labelled_recovery import cli, digest, save, download, copy_run
    return cli, digest, save, download, copy_run


def child_env():
    env = os.environ.copy()
    env.pop('EMBEDED_JAVA250_ACTION', None)
    env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
    return env


def make_bundle(root):
    from embeded.java250 import verify_dataset
    _, digest, _, _, _ = helpers()
    verify_dataset(root/'inputs')
    repo = Path(__file__).resolve().parents[1]
    base = repo/'embeded/artifacts/filter_sweep_v1/execution/source.zip'
    if digest(base) != '88d876277ef477d94b8b195f1f6595f4d5b860a376077104ed443ff1dfa7ff8e':
        raise ValueError('Historical source bundle changed')
    with zipfile.ZipFile(base) as archive:
        files = {n: archive.read(n) for n in archive.namelist()
                 if n.endswith('.py') or n.startswith('embeded/fixtures/')}
    for name in ('embeded/train.py', 'embeded/encoder.py', 'embeded/settings.py',
                 'embeded/mining/bm25_index.py', 'embeded/mining/semantic_index.py'):
        if files[name] != (repo/name).read_bytes():
            raise ValueError('Original training/mining implementation drift: ' + name)
    for name in ('embeded/java250.py','scripts/run_java250_campaign.py',
                 'embeded/tests/test_java250.py','embeded/tests/test_java250_campaign.py'):
        files[name] = (repo/name).read_bytes()
    for path in (root/'inputs').iterdir():
        if not path.is_file():
            raise ValueError('Unexpected input directory before launch')
        files['inputs/'+path.name] = path.read_bytes()
    if (root/'recovery_scope.json').exists():
        files['recovery_scope.json']=(root/'recovery_scope.json').read_bytes()
    hashes = {n:hashlib.sha256(b).hexdigest() for n,b in files.items()}
    bundle = root/'execution_source.zip'
    with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED) as archive:
        for n,b in files.items():
            archive.writestr(n,b)
        archive.writestr('java250_source_manifest.json',json.dumps({'sha256':hashes}))
    return bundle


def remote_packet():
    request = json.loads(os.environ['EMBEDED_JAVA250_ACTION'])
    operation = request['action']
    if operation == 'assemble_upload':
        destination=Path('/content/embeded_java250_source.zip')
        if destination.exists() or not 1<=len(request['chunks'])<=32:
            raise ValueError('Existing source archive or invalid transfer plan')
        with destination.open('xb') as out:
            for chunk in request['chunks']:
                if not re.fullmatch(r'embeded_java250_source\.part\d{4}',chunk['name']):
                    raise ValueError('Unsafe upload chunk name')
                p=Path('/content')/chunk['name']
                if p.stat().st_size!=chunk['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=chunk['sha256']:
                    raise ValueError('Uploaded chunk hash mismatch')
                with p.open('rb') as source:
                    shutil.copyfileobj(source,out)
        if hashlib.sha256(destination.read_bytes()).hexdigest()!=request['sha256']:
            raise ValueError('Assembled source archive hash mismatch')
        print(MARKER+json.dumps({'assembled':True,'sha256':request['sha256']}),flush=True)
        return
    if operation == 'launch':
        archive = Path('/content/embeded_java250_source.zip')
        actual = hashlib.sha256(archive.read_bytes()).hexdigest()
        if actual != request['bundle_sha256'] or REMOTE.exists():
            raise ValueError('Wrong bundle or runtime already has an experiment; inspect, do not overwrite')
        with zipfile.ZipFile(archive) as z:
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()):
                raise ValueError('Unsafe source member')
            z.extractall(REMOTE)
        manifest=json.loads((REMOTE/'java250_source_manifest.json').read_text())
        for n,sha in manifest['sha256'].items():
            if hashlib.sha256((REMOTE/n).read_bytes()).hexdigest()!=sha:
                raise ValueError('Source identity mismatch')
        sys.path.insert(0,str(REMOTE))
        with (REMOTE/'setup.log').open('x') as log:
            subprocess.run([sys.executable,'-m','pip','install','-q',
                'transformers==4.46.3','rank-bm25==0.2.2','pytest==8.3.2'],stdout=log,
                stderr=subprocess.STDOUT,check=True,timeout=180)
            subprocess.run([sys.executable,'-m','pytest','-q','embeded/tests/test_java250.py',
                'embeded/tests/test_java250_campaign.py'],cwd=REMOTE,stdout=log,
                stderr=subprocess.STDOUT,check=True,timeout=120,env=child_env())
            subprocess.run([sys.executable,'-c',
                'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name()); print(torch.ones(1,device="cuda").sum().item())'],
                stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
        from scripts.labelled_recovery import save
        with (REMOTE/'job.log').open('x') as log:
            p=subprocess.Popen([sys.executable,'-u','-m','scripts.run_java250_campaign','--worker'],
                cwd=REMOTE,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=child_env())
        save(REMOTE/'launch.json',{'pid':p.pid,'bundle_sha256':actual,'started_utc':stamp()})
        print(MARKER+json.dumps({'launched':True,'pid':p.pid,'source_verified':True}),flush=True)
        return
    sys.path.insert(0,str(REMOTE))
    from scripts.labelled_recovery import save
    status=json.loads((REMOTE/'job_status.json').read_text())
    if operation=='inputs_ack':
        if status['status']!='awaiting_input_backup' or status['input_manifest_sha256']!=request['sha256']:
            raise ValueError('Input backup acknowledgment mismatch')
        save(REMOTE/'inputs_backup_ack.json',{'sha256':request['sha256']})
    elif operation=='run_ack':
        if status['status']!='awaiting_local_backup' or status['current']!=request['condition'] or status['manifest_sha256']!=request['sha256']:
            raise ValueError('Run backup acknowledgment mismatch')
        save(REMOTE/'inputs/runs'/f"{request['condition']}_13"/'local_backup_verified.json',{'manifest_sha256':request['sha256']})
    elif operation!='snapshot':
        raise ValueError('Unapproved remote action')
    launch=json.loads((REMOTE/'launch.json').read_text())
    try:
        alive=Path(f"/proc/{launch['pid']}/stat").read_text().split(')',1)[1].split()[0]!='Z'
    except OSError:
        alive=False
    with (REMOTE/'job.log').open('rb') as f:
        f.seek(0,2); f.seek(max(0,f.tell()-32768)); tail=f.read().decode(errors='replace')
    steps=re.findall(r'C[123] seed=13 epoch \d+ step (\d+)/(\d+) loss ([\d.eE+-]+)',tail)
    encoded=re.findall(r'encoded (\d+)/(\d+)',tail)
    print(MARKER+json.dumps({'job':status,'process_alive':alive,'checked_utc':stamp(),
        'progress':{'step':int(steps[-1][0]),'total':int(steps[-1][1]),'loss':float(steps[-1][2])} if steps else None,
        'encoded':{'done':int(encoded[-1][0]),'total':int(encoded[-1][1])} if encoded else None}),flush=True)


def pack_inputs():
    _, digest, save, _, _=helpers()
    folder=REMOTE/'input_backup'; folder.mkdir()
    archive=folder/'inputs.zip'
    files={p.name:{'sha256':digest(p),'bytes':p.stat().st_size} for p in (REMOTE/'inputs').iterdir() if p.is_file()}
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for name in files:
            z.write(REMOTE/'inputs'/name,'inputs/'+name)
    chunks=[]
    with archive.open('rb') as f:
        while block:=f.read(CHUNK):
            p=folder/f'inputs.zip.{len(chunks):04d}'
            with p.open('xb') as output:
                output.write(block)
            chunks.append({'name':p.name,'bytes':p.stat().st_size,'sha256':digest(p)})
    save(folder/'manifest.json',{'files':files,'sha256':digest(archive),'bytes':archive.stat().st_size,'chunks':chunks})
    return digest(folder/'manifest.json')


def worker():
    from embeded.java250 import NAMES, VERSION
    from scripts.run_labelled_campaign import prepare_base, backup_manifest, backup_acknowledged
    _,digest,save,_,_=helpers()
    state={'experiment':VERSION,'status':'preparing_base','completed':[],'started_utc':stamp()}
    def write(**updates):
        state.update(updates,updated_utc=stamp()); save(REMOTE/'job_status.json',state)
    write()
    try:
        prepare_base(REMOTE/'base_assets')
        scope_path=REMOTE/'recovery_scope.json'
        if scope_path.exists():
            from embeded.java250 import verify_mining
            scope=json.loads(scope_path.read_text())
            recovery_conditions(scope)
            if digest(REMOTE/'inputs/mining_freeze.json')!=scope['mining_freeze_sha256']:
                raise ValueError('Recovery mining inputs changed')
            verify_mining(REMOTE/'inputs')
            conditions=['C3']
            write(status='verified_recovery_inputs',recovery_scope=scope)
        else:
            write(status='encoding_and_mining')
            subprocess.run([sys.executable,'-u','-m','embeded.java250','--action','mine','--root',str(REMOTE),
                '--base-assets',str(REMOTE/'base_assets')],check=True,env=child_env())
            manifest_sha=pack_inputs()
            write(status='awaiting_input_backup',input_manifest_sha256=manifest_sha)
            while True:
                ack=REMOTE/'inputs_backup_ack.json'
                if ack.exists() and json.loads(ack.read_text()).get('sha256')==manifest_sha:
                    break
                time.sleep(5)
            conditions=list(NAMES)
        for condition in conditions:
            write(status='training',current=condition)
            subprocess.run([sys.executable,'-u','-m','embeded.java250','--action','train','--root',str(REMOTE),
                '--base-assets',str(REMOTE/'base_assets'),'--condition',condition],check=True,env=child_env())
            out=REMOTE/'inputs/runs'/f'{condition}_13'
            result=json.loads((out/'eval_metrics.json').read_text())
            sha=digest(backup_manifest(out))
            write(status='awaiting_local_backup',manifest_sha256=sha,test_f1=result['test_f1'])
            while not backup_acknowledged(out,sha):
                time.sleep(5)
            state['completed'].append({'condition':condition,'seed':13,'test_f1':result['test_f1'],'manifest_sha256':sha})
            write()
        write(status='evaluating_untuned_reference',current=None)
        subprocess.run([sys.executable,'-u','-m','embeded.java250','--action','reference','--root',str(REMOTE),
            '--base-assets',str(REMOTE/'base_assets')],check=True,env=child_env())
        reference={p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in (REMOTE/'reference').iterdir() if p.is_file()}
        write(status='complete',current=None,reference_files=reference,finished_utc=stamp())
    except BaseException as exc:
        write(status='failed',error_type=type(exc).__name__)
        raise


def packet(session, action='snapshot', **extra):
    cli,_,_,_,_=helpers()
    long=action=='launch'
    output=cli(['exec','--session',session,'--file',str(Path(__file__).resolve()),
        '--env','EMBEDED_JAVA250_ACTION='+json.dumps({'action':action,**extra}),
        '--timeout','300' if long else '30'],timeout=330 if long else 60)
    for line in reversed(output.splitlines()):
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER):])
    raise RuntimeError('No Java250 response; raw CLI output withheld')


def capacity(root, remaining):
    # Three ~476 MiB weights, one checkpoint's assembly scratch, 512 MiB reserve.
    required=(remaining+1)*500*1024**2+512*1024**2
    if shutil.disk_usage(root).free<required:
        raise RuntimeError('Insufficient safe local backup capacity; no files deleted')


def upload_bundle(session,root):
    cli,digest,_,_,_=helpers()
    source=root/'execution_source.zip'
    if not (root/'recovery_scope.json').exists():
        cli(['upload','--session',session,str(source),'/content/embeded_java250_source.zip'],timeout=240)
        return
    folder=root/'upload_parts';folder.mkdir(exist_ok=True);chunks=[]
    with source.open('rb') as stream:
        while block:=stream.read(CHUNK):
            name=f'embeded_java250_source.part{len(chunks):04d}'
            part=folder/name
            sha=hashlib.sha256(block).hexdigest()
            if part.exists():
                if digest(part)!=sha: raise ValueError('Existing upload chunk differs; preserve it')
            else:
                with part.open('xb') as out: out.write(block)
            cli(['upload','--session',session,str(part),'/content/'+name],timeout=240)
            chunks.append({'name':name,'bytes':len(block),'sha256':sha})
    result=packet(session,'assemble_upload',chunks=chunks,sha256=digest(source))
    if result.get('assembled') is not True: raise ValueError('Source assembly not confirmed')


def recover_inputs(session, root, manifest_sha):
    from embeded.java250 import verify_mining
    _,digest,save,download,_=helpers()
    dest=root/'input_backup'; dest.mkdir(exist_ok=True)
    remote=str(REMOTE/'input_backup')
    download(session,remote+'/manifest.json',dest/'manifest.json',manifest_sha)
    manifest=json.loads((dest/'manifest.json').read_text())
    archive=dest/'inputs.zip'
    if not archive.exists():
        assembled=dest/'inputs.zip.assembling'
        with assembled.open('wb') as output:
            for chunk in manifest['chunks']:
                name=chunk['name']
                if Path(name).name!=name:
                    raise ValueError('Unsafe transfer chunk')
                part=dest/name
                download(session,remote+'/'+name,part,chunk['sha256'],chunk['bytes'])
                with part.open('rb') as f:
                    shutil.copyfileobj(f,output)
        if digest(assembled)!=manifest['sha256'] or assembled.stat().st_size!=manifest['bytes']:
            raise ValueError('Input archive verification failed')
        assembled.replace(archive)
        for chunk in manifest['chunks']:
            (dest/chunk['name']).unlink()  # verified temporary transfer pieces only
    if digest(archive)!=manifest['sha256']:
        raise ValueError('Existing input archive changed')
    prepared=root/'prepared'
    with zipfile.ZipFile(archive) as z:
        expected={'inputs/'+n for n in manifest['files']}
        if set(z.namelist())!=expected or any(Path(n).name!=n for n in manifest['files']):
            raise ValueError('Unexpected input archive members')
        for name,entry in manifest['files'].items():
            path=prepared/'inputs'/name
            if path.exists():
                if digest(path)!=entry['sha256']:
                    raise ValueError('Existing prepared input differs; preserve it')
                continue
            path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('xb') as out,z.open('inputs/'+name) as source:
                shutil.copyfileobj(source,out)
            if digest(path)!=entry['sha256'] or path.stat().st_size!=entry['bytes']:
                raise ValueError('Prepared file verification failed')
    if digest(prepared/'inputs/dataset_freeze.json')!=digest(root/'inputs/dataset_freeze.json'):
        raise ValueError('Worker used different dataset inputs')
    verify_mining(prepared/'inputs')
    save(dest/'local_backup_verified.json',{'manifest_sha256':manifest_sha})


def control(root):
    cli,digest,save,download,copy_run=helpers()
    lock=(root/'controller.lock').open('a'); fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    path=root/'campaign_status.json'; state=json.loads(path.read_text())
    if state['status']!='launch_requested':
        raise ValueError('Controller already started; inspect before resuming')
    state['pid']=os.getpid()
    def write(**updates):
        state.update(updates,updated_utc=stamp()); save(path,state)
    try:
        capacity(root,3)
        write(status='allocating')
        out=cli(['new','--session',state['session'],'--gpu','T4'],timeout=540)
        if 'Session READY.' not in out:
            raise RuntimeError('Allocation did not confirm readiness')
        write(allocated=True,status='uploading_source')
        upload_bundle(state['session'],root)
        write(status='preparing_runtime')
        launch=packet(state['session'],'launch',bundle_sha256=state['bundle_sha256'])
        write(remote_launched=True,launch=launch)
        failures=0
        while True:
            try:
                snapshot=packet(state['session'])
            except (OSError,RuntimeError,subprocess.TimeoutExpired) as exc:
                failures+=1; write(status='connection_error',connection_failures=failures,error_type=type(exc).__name__)
                if failures>=5:
                    raise RuntimeError('Five connection failures; do not automatically retrain') from exc
                time.sleep(30); continue
            failures=0; job=snapshot['job']; write(status=job['status'],remote=snapshot,connection_failures=0)
            if job['status']=='awaiting_input_backup':
                write(status='backing_up_inputs')
                recover_inputs(state['session'],root,job['input_manifest_sha256'])
                capacity(root,3)
                packet(state['session'],'inputs_ack',sha256=job['input_manifest_sha256'])
                write(inputs_locally_verified=True)
            elif job['status']=='awaiting_local_backup':
                c=job['current']; write(status='downloading',current=c)
                if c not in ('C1','C2','C3'):
                    raise ValueError('Unapproved condition')
                local=root/'runs'/f'{c}_13'
                metrics=copy_run(state['session'],str(REMOTE/'inputs/runs'/f'{c}_13'),local,job['manifest_sha256'])
                if not any(v['condition']==c for v in state['completed']):
                    state['completed'].append({'condition':c,'seed':13,'test_f1':metrics['test_f1'],
                        'manifest_sha256':job['manifest_sha256']})
                write()
                capacity(root,3-len(state['completed']))
                packet(state['session'],'run_ack',condition=c,sha256=job['manifest_sha256'])
                print('VERIFIED JAVA250',c,'seed 13','test F1',metrics['test_f1'],flush=True)
            elif job['status']=='complete':
                if {v['condition'] for v in state['completed']}!={'C1','C2','C3'} or len(state['completed'])!=3:
                    raise ValueError('Missing verified trained backups; do not release runtime')
                ref=root/'reference'; ref.mkdir(exist_ok=True)
                for name,entry in job['reference_files'].items():
                    if Path(name).name!=name:
                        raise ValueError('Unsafe reference filename')
                    download(state['session'],str(REMOTE/'reference'/name),ref/name,entry['sha256'],entry['bytes'])
                save(root/'results.json',{'experiment':'java250-v1','trained':state['completed'],
                    'untuned_reference':json.loads((ref/'eval_metrics.json').read_text()),
                    'dataset_freeze_sha256':digest(root/'inputs/dataset_freeze.json'),
                    'note':'seed 13 only, balanced problem-based task; not directly comparable to BCB F1'})
                cli(['stop','--session',state['session']],timeout=90)
                write(status='complete',current=None,allocated=False,runtime_released=True,finished_utc=stamp())
                return
            elif job['status']=='failed' or not snapshot['process_alive']:
                raise RuntimeError('Remote worker stopped; preserve evidence, no automatic rerun')
            time.sleep(30)
    except BaseException as exc:
        write(status='needs_attention',error_type=type(exc).__name__)
        if state.get('allocated') and not state.get('remote_launched'):
            try:
                cli(['stop','--session',state['session']],timeout=90)
                write(allocated=False,pretraining_runtime_released=True)
            except Exception:
                pass
        print('Java250 paused:',type(exc).__name__,'No output deletion or automatic retraining.',flush=True)
        raise


def watch_awake(root):
    while True:
        state=json.loads((root/'campaign_status.json').read_text())
        if state['status']=='complete' and state.get('runtime_released'):
            return
        time.sleep(5)


def launch(root):
    cli,digest,save,_,_=helpers()
    if (root/'campaign_status.json').exists():
        raise ValueError('Campaign already exists; inspect instead of launching twice')
    if 'No active sessions found on server.' not in cli(['sessions'],timeout=45):
        raise ValueError('Other runtime exists; inspect before allocating')
    capacity(root,3)
    bundle=make_bundle(root)
    scope=json.loads((root/'recovery_scope.json').read_text()) if (root/'recovery_scope.json').exists() else None
    completed=[]
    if scope:
        recovery_conditions(scope)
        completed=scope['preserved_completed']
        if len(completed)!=2 or {v['condition'] for v in completed}!={'C1','C2'}:
            raise ValueError('Recovery must preserve both completed models')
        for row in completed:
            folder=root/'runs'/f"{row['condition']}_13";manifest=folder/'backup_manifest.json'
            if digest(manifest)!=row['manifest_sha256']: raise ValueError('Preserved manifest mismatch')
            for name,entry in json.loads(manifest.read_text())['files'].items():
                if digest(folder/name)!=entry['sha256']: raise ValueError('Preserved output changed')
    save(root/'campaign_status.json',{'experiment':'java250-v1','status':'launch_requested','completed':completed,
        'planned':[{'condition':c,'seed':13} for c in ('C1','C2','C3')],
        'session':'embeded-java250-semantic13-recovery' if scope else 'embeded-java250-seed13-v1',
        'bundle_sha256':digest(bundle),'started_utc':stamp(),'recovery':bool(scope),
        'inputs_locally_verified':bool(scope)})
    with (root/'keep_awake.log').open('a') as log:
        inhibitor=subprocess.Popen(['systemd-inhibit','--no-ask-password','--what=sleep:idle:handle-lid-switch',
            '--mode=block','--who=EmbedEd Java250','--why=Protect Java250 training and verified checkpoint backups',
            sys.executable,'-u','-m','scripts.run_java250_campaign','--root',str(root),'--watch-awake'],
            cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    time.sleep(.4)
    check=subprocess.run(['systemd-inhibit','--list','--no-pager','--json=short'],capture_output=True,text=True,check=True,timeout=10)
    active=[v for v in json.loads(check.stdout) if v.get('who')=='EmbedEd Java250']
    if inhibitor.poll() is not None or not active:
        raise RuntimeError('Sleep/lid inhibitor failed; no GPU allocated')
    with (root/'controller.log').open('a') as log:
        process=subprocess.Popen([sys.executable,'-u','-m','scripts.run_java250_campaign','--root',str(root),'--control'],
            cwd=Path(__file__).resolve().parents[1],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    receipt={'controller_pid':process.pid,'inhibitor_pid':inhibitor.pid,'started_utc':stamp(),
        'planned_training_runs':1 if scope else 3,'seed':13,'inhibitors':active}
    save(root/'launch_receipt.json',receipt)
    print(json.dumps(receipt),flush=True)


def console(root):
    while True:
        os.system('clear')
        state=json.loads((root/'campaign_status.json').read_text())
        print('EmbedEd | Java250 | Random / BM25 / Semantic | seed 13 only')
        print('Status:',state['status'],'| updated:',state.get('updated_utc',state['started_utc']))
        print('Verified trained backups:',len(state['completed']),'/ 3')
        r=state.get('remote',{}); print('Current:',r.get('job',{}).get('current'))
        print('Training:',r.get('progress'),'| Encoding:',r.get('encoded'))
        for row in state['completed']:
            print(row['condition'],'test F1:',row['test_f1'],'checkpoint saved locally')
        print('Read-only monitor. Closing this console does not stop the controller.')
        if state['status'] in ('complete','needs_attention'):
            return
        time.sleep(30)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root',type=Path,default=Path('embeded/artifacts/java250_v1'))
    modes=ap.add_mutually_exclusive_group(required=True)
    for flag in ('launch','control','worker','watch-awake','console'):
        modes.add_argument('--'+flag,action='store_true')
    args=ap.parse_args(); root=args.root.resolve()
    if args.worker: worker()
    elif args.launch: launch(root)
    elif args.control: control(root)
    elif args.watch_awake: watch_awake(root)
    else: console(root)


if __name__=='__main__':
    if os.environ.get('EMBEDED_JAVA250_ACTION'):
        remote_packet()
    else:
        main()
