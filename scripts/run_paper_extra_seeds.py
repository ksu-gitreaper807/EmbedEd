"""Run the 30 authorized seed extensions on Colab with per-run verified backups."""
from collections import defaultdict
from pathlib import Path
import argparse
import calendar
import fcntl
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
import zipfile

# Colab executes control packets in a notebook cell without __file__.
ROOT = Path(__file__).resolve().parents[1] if '__file__' in globals() else Path.cwd()
ARTIFACTS = ROOT / 'embeded/artifacts'
OUT = ARTIFACTS / 'paper_extra_seeds_v1'
RECOVERY = ARTIFACTS / 'meaning_filter_semantic13_recovery_v2/campaign_status.json'
CONTAMINATION = ARTIFACTS / 'contamination_methods_v2'
JAVA = ARTIFACTS / 'java250_semantic13_recovery_v1'
REMOTE = Path('/content/embeded_paper_extra_seeds')
MARKER = 'EMBEDED_EXTRA_SEEDS='
REQUEST = 'EMBEDED_EXTRA_SEEDS_REQUEST'
CHUNK = 32 * 1024**2
SOURCE_SHA = '88d876277ef477d94b8b195f1f6595f4d5b860a376077104ed443ff1dfa7ff8e'
HF_REPO = 'Kusshal/Embed'
HF_TOKEN_FILE = REMOTE / '.checkpoint_upload_token'
GPU_RETRY_SECONDS = 10 * 60


def jobs():
    from embeded import contamination_methods as contamination
    java = [{'id': f'java250_{slot}_seed{seed}', 'family': 'java250',
             'slot': slot, 'seed': seed}
            for seed in (14, 15) for slot in ('C1', 'C2', 'C3')]
    noise = [{**config, 'id': config['id'].removesuffix('13') + str(seed),
              'family': 'contamination', 'seed': seed}
             for seed in (14, 15) for config in contamination.plan()]
    return java + noise


def source_bundle():
    from embeded import contamination_methods, java250
    from scripts.labelled_recovery import digest, save

    source = ARTIFACTS / 'filter_sweep_v1/execution/source.zip'
    if digest(source) != SOURCE_SHA:
        raise ValueError('Historical trainer bundle has changed')
    contamination_methods.verify(CONTAMINATION)
    java250.verify_mining(JAVA / 'inputs')
    frozen_contamination = json.loads((CONTAMINATION / 'freeze.json').read_text())['sha256']
    frozen_contamination['freeze.json'] = digest(CONTAMINATION / 'freeze.json')
    frozen_java = {}
    for name in ('dataset_freeze.json', 'mining_freeze.json'):
        freeze_path = JAVA / 'inputs' / name
        frozen_java.update(json.loads(freeze_path.read_text())['sha256'])
        frozen_java[name] = digest(freeze_path)
    with zipfile.ZipFile(source) as archive:
        historical = {n: archive.read(n) for n in archive.namelist() if n.endswith('.py')}
    for name in ('embeded/train.py', 'embeded/encoder.py', 'embeded/settings.py', 'embeded/evaluate.py'):
        if historical[name] != (ROOT / name).read_bytes():
            raise ValueError('Trainer or evaluator drift: ' + name)
    sources = {str(p.relative_to(ROOT)): p for p in (ROOT / 'embeded').rglob('*.py')
               if 'tests' not in p.relative_to(ROOT).parts and 'artifacts' not in p.relative_to(ROOT).parts}
    for name in ('demo/prepare_compare.py', 'scripts/phase5_snapshot.py', 'scripts/phase5_report.py',
                 'scripts/run_labelled_campaign.py',
                 'scripts/labelled_recovery.py', 'scripts/run_paper_extra_seeds.py'):
        sources[name] = ROOT / name
    frozen = (('contamination', CONTAMINATION, frozen_contamination),
              ('java250', JAVA / 'inputs', frozen_java))
    for family, folder, manifest in frozen:
        for name, expected in manifest.items():
            path = folder / name
            if digest(path) != expected:
                raise ValueError('Frozen input changed: ' + name)
            sources[f'inputs/{family}/{name}'] = path
    inventory = {name: digest(path) for name, path in sources.items()}
    bundle = OUT / 'source.zip'
    part = bundle.with_suffix('.zip.part')
    with zipfile.ZipFile(part, 'w', zipfile.ZIP_DEFLATED) as archive:
        for name, path in sources.items():
            archive.write(path, name)
        archive.writestr('source_sha256.json', json.dumps(inventory))
    part.replace(bundle)
    save(OUT / 'plan.json', {'jobs': jobs(), 'input_sha256': inventory, 'bundle_sha256': digest(bundle),
                             'protocol': 'Original splits, mined triples and contamination draw. Change the optimizer seed to 14 or 15.'})
    return bundle


def job_folder(job):
    if job['family'] == 'java250':
        root = REMOTE / 'inputs/java250'
    else:
        from embeded.contamination_methods import config_name
        root = REMOTE / 'inputs/contamination/configs' / config_name(job)
    return root / 'runs' / f"{job['slot']}_{job['seed']}"


def mirror_checkpoint(folder, run_id):
    """Send only the model to the owner's HF dataset, keyed by its SHA-256."""
    from huggingface_hub import HfApi
    from scripts.labelled_recovery import digest

    checkpoint = folder / 'checkpoint.pt'
    sha = digest(checkpoint)
    path = f'paper_backups/extra_seeds_v1/{run_id}/{sha}/checkpoint.pt'
    token = HF_TOKEN_FILE.read_text().strip()
    api = HfApi(token=token)
    commit = api.upload_file(path_or_fileobj=str(checkpoint), path_in_repo=path,
                             repo_id=HF_REPO, repo_type='dataset',
                             commit_message=f'Backup checkpoint {run_id}')
    revision = commit.oid
    remote_file, = api.get_paths_info(HF_REPO, [path], repo_type='dataset', revision=revision)
    if remote_file.size != checkpoint.stat().st_size or not remote_file.lfs or remote_file.lfs.sha256 != sha:
        raise ValueError('Hugging Face checkpoint did not verify')
    print(MARKER + json.dumps({'repo': HF_REPO, 'revision': revision, 'path': path,
                               'sha256': sha}), flush=True)


def worker(run_id):
    from scripts.labelled_recovery import digest, save
    from scripts.run_labelled_campaign import backup_manifest
    import torch

    job = next(job for job in jobs() if job['id'] == run_id)
    state = REMOTE / 'status' / f'{run_id}.json'
    save(state, {'status': 'training', 'pid': os.getpid()})
    try:
        if job['family'] == 'java250':
            from embeded.java250 import train_one
            folder, metrics = train_one(REMOTE / 'inputs/java250', REMOTE / 'base_assets',
                                        job['slot'], seed=job['seed'])
        else:
            from embeded import contamination_methods as methods
            from embeded.contamination import run_one
            inputs = REMOTE / 'inputs/contamination'

            def verify_extension(root):
                protocol = methods.verify(root)
                return {**protocol, 'seeds': [job['seed']], 'plan': [job]}

            _, folder, metrics = run_one(inputs, run_id, REMOTE / 'base_assets',
                verify_fn=verify_extension, version=methods.VERSION, folder_fn=methods.config_name)
        save(folder / 'runtime.json', {'gpu': torch.cuda.get_device_name(), 'torch': torch.__version__,
                                      'seed': job['seed'], 'job': run_id})
        if HF_TOKEN_FILE.is_file():
            save(state, {'status': 'uploading_checkpoint_to_hf', 'pid': os.getpid(),
                         'test_f1': metrics['test_f1']})
            try:
                upload = subprocess.run([sys.executable, '-m', 'scripts.run_paper_extra_seeds',
                                         '--mirror', run_id], cwd=REMOTE, capture_output=True,
                                        text=True, check=True, timeout=600)
                line = next(line for line in upload.stdout.splitlines() if line.startswith(MARKER))
                save(folder / 'hf_checkpoint.json', json.loads(line[len(MARKER):]))
            except (OSError, subprocess.SubprocessError, StopIteration, ValueError) as exc:
                save(folder / 'hf_upload_status.json', {'status': 'failed', 'error_type': type(exc).__name__})
        sha = digest(backup_manifest(folder))
        result = {'status': 'awaiting_backup', 'folder': str(folder), 'manifest_sha256': sha,
                  'test_f1': metrics['test_f1']}
        if (folder / 'hf_checkpoint.json').is_file():
            result['hf_checkpoint'] = json.loads((folder / 'hf_checkpoint.json').read_text())
        save(state, result)
    except BaseException as exc:
        save(state, {'status': 'failed', 'error_type': type(exc).__name__})
        raise


def remote_packet():
    import importlib

    request = json.loads(os.environ[REQUEST])
    action = request['action']
    sys.path.insert(0, str(REMOTE))
    importlib.invalidate_caches()
    if action == 'probe_gpu':
        import torch
        gpu = torch.cuda.get_device_properties(0)
        result = {'name': gpu.name, 'memory_bytes': gpu.total_memory}
    elif action == 'seal_hf_token':
        HF_TOKEN_FILE.chmod(0o600)
        result = {'sealed': True}
    elif action == 'remove_hf_token':
        HF_TOKEN_FILE.unlink(missing_ok=True)
        result = {'removed': True}
    elif action == 'setup':
        import hashlib
        import torch

        ready = REMOTE / 'ready.json'
        if ready.exists():
            result = json.loads(ready.read_text())
            if result['bundle_sha256'] != request['sha256'] or request['gpu'] not in result['gpu']:
                raise ValueError('Runtime already belongs to a different campaign')
        else:
            REMOTE.mkdir(exist_ok=True)
            bundle = REMOTE / 'source.zip'
            with bundle.open('wb') as stream:
                for index, expected in enumerate(request['chunks']):
                    path = Path(f'/content/embeded_extra_seeds.part{index:04d}')
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() != expected:
                        raise ValueError('Uploaded chunk hash mismatch')
                    stream.write(data)
            if hashlib.sha256(bundle.read_bytes()).hexdigest() != request['sha256']:
                raise ValueError('Uploaded source hash mismatch')
            with zipfile.ZipFile(bundle) as archive:
                if any(Path(n).is_absolute() or '..' in Path(n).parts for n in archive.namelist()):
                    raise ValueError('Invalid source member')
                archive.extractall(REMOTE)
            importlib.invalidate_caches()
            from scripts.labelled_recovery import digest, save
            from scripts.run_labelled_campaign import prepare_base
            from embeded.contamination_methods import link_data
            for name, sha in json.loads((REMOTE / 'source_sha256.json').read_text()).items():
                if digest(REMOTE / name) != sha:
                    raise ValueError('Extracted input did not verify')
            gpu_name = torch.cuda.get_device_name()
            if request['gpu'] not in gpu_name:
                raise ValueError('Unexpected GPU assigned')
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
                            'transformers==4.46.3', 'rank-bm25==0.2.2'], check=True)
            link_data(REMOTE / 'inputs/contamination')
            prepare_base(REMOTE / 'base_assets')
            result = {'gpu': gpu_name, 'torch': torch.__version__, 'bundle_sha256': request['sha256']}
            save(ready, result)
    else:
        from scripts.labelled_recovery import digest, save
        job = next(job for job in jobs() if job['id'] == request['id'])
        path = REMOTE / 'status' / f"{job['id']}.json"
        launch = path.with_suffix('.launch.json')
        path.parent.mkdir(exist_ok=True)
        folder = job_folder(job)
        if action == 'start':
            if not launch.exists() and not path.exists():
                env = os.environ.copy()
                env.pop(REQUEST, None)
                env.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false')
                with path.with_suffix('.log').open('ab') as log:
                    process = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.run_paper_extra_seeds',
                                                '--worker', job['id']], cwd=REMOTE, env=env,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                save(launch, {'pid': process.pid})
            result = json.loads(launch.read_text())
        elif action == 'snapshot':
            result = json.loads(path.read_text()) if path.exists() else {'status': 'starting'}
            if result['status'] in ('starting', 'training', 'uploading_checkpoint_to_hf'):
                pid = json.loads(launch.read_text())['pid']
                result['process_alive'] = alive(pid)
                if (folder / 'train_log.jsonl').is_file():
                    with (folder / 'train_log.jsonl').open('rb') as stream:
                        stream.seek(0, 2)
                        stream.seek(max(0, stream.tell() - 2048))
                        for line in reversed(stream.read().splitlines()):
                            try:
                                row = json.loads(line)
                                result['progress'] = {'step': row['step'], 'total': 4000, 'loss': row['loss']}
                                break
                            except (ValueError, KeyError):
                                continue
        elif action == 'ack':
            manifest = folder / 'backup_manifest.json'
            if digest(manifest) != request['sha256']:
                raise ValueError('Wrong backup acknowledgment')
            # Drop only transient remote chunks after the local copy is verified.
            parts = folder / 'backup_parts'
            if parts.exists():
                shutil.rmtree(parts)
            result = {'acknowledged': True}
        else:
            raise ValueError('Unknown action')
    print(MARKER + json.dumps(result), flush=True)


def alive(pid):
    try:
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[0] != 'Z'
    except OSError:
        return False


def usage():
    from scripts.labelled_recovery import cli
    response = cli(['usage'], timeout=45)
    fields = {}
    for key, expression in {'balance': r'Current balance:\s*([\d.]+)',
                            'rate': r'Usage rate:\s*([\d.]+)'}.items():
        result = re.search(expression, response)
        if not result:
            raise ValueError('Could not read Colab usage')
        fields[key] = float(result.group(1))
    return fields


def download_mirrored_checkpoint(session, snapshot, folder, run_id):
    from huggingface_hub import hf_hub_download
    from scripts.labelled_recovery import digest, download

    mirror = snapshot['hf_checkpoint']
    expected_path = f"paper_backups/extra_seeds_v1/{run_id}/{mirror['sha256']}/checkpoint.pt"
    if mirror['repo'] != HF_REPO or mirror['path'] != expected_path:
        raise ValueError('Unexpected checkpoint mirror')
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / 'backup_manifest.json'
    download(session, snapshot['folder'] + '/backup_manifest.json', manifest, snapshot['manifest_sha256'])
    entry = json.loads(manifest.read_text())['files']['checkpoint.pt']
    if entry['sha256'] != mirror['sha256']:
        raise ValueError('Mirror does not match the backup manifest')
    destination = folder / 'checkpoint.pt'
    if destination.exists():
        if digest(destination) != entry['sha256']:
            raise ValueError('Existing checkpoint hash mismatch')
        return
    cache = OUT / 'hf_cache'
    cached = Path(hf_hub_download(HF_REPO, expected_path, repo_type='dataset',
                                  revision=mirror['revision'], cache_dir=cache))
    if cached.stat().st_size != entry['bytes'] or digest(cached) != entry['sha256']:
        raise ValueError('Hugging Face download mismatch')
    os.link(cached.resolve(), destination)


def verify_hf_backup(session, snapshot, folder, run_id):
    from huggingface_hub import HfApi
    from scripts.labelled_recovery import download, safe_name, save

    mirror = snapshot.get('hf_checkpoint')
    if not mirror:
        raise ValueError('Checkpoint mirror missing; preserve the Colab runtime')
    expected_path = f"paper_backups/extra_seeds_v1/{run_id}/{mirror['sha256']}/checkpoint.pt"
    if mirror['repo'] != HF_REPO or mirror['path'] != expected_path:
        raise ValueError('Unexpected checkpoint mirror')
    folder.mkdir(parents=True, exist_ok=True)
    remote = snapshot['folder']
    manifest = folder / 'backup_manifest.json'
    download(session, remote + '/backup_manifest.json', manifest, snapshot['manifest_sha256'])
    backup = json.loads(manifest.read_text())
    if backup['run'] != folder.name:
        raise ValueError('Wrong backup run')
    files = backup['files']
    entry = files['checkpoint.pt']
    info, = HfApi(token=False).get_paths_info(
        HF_REPO, [expected_path], repo_type='dataset', revision=mirror['revision'])
    if (info.path != expected_path or info.size != entry['bytes'] or not info.lfs
            or info.lfs.sha256 != entry['sha256'] or mirror['sha256'] != entry['sha256']):
        raise ValueError('Hugging Face checkpoint differs from the backup manifest')
    # Retain small replay files before the Colab runtime is released.
    for name, row in files.items():
        if name == 'checkpoint.pt':
            continue
        if len(safe_name(name).parts) != 1 or row.get('chunks'):
            raise ValueError('Unexpected replay metadata file')
        download(session, remote + '/' + name, folder / name, row['sha256'], row['bytes'])
    save(folder / 'hf_backup_verified.json', {'checkpoint': mirror,
         'manifest_sha256': snapshot['manifest_sha256'], 'bytes': entry['bytes']})
    return json.loads((folder / 'eval_metrics.json').read_text())


def collect_deferred_checkpoints():
    from scripts.labelled_recovery import digest, save

    state = json.loads((OUT / 'campaign_status.json').read_text())
    if state['status'] != 'complete' or not state['runtime_released']:
        raise ValueError('Wait for the campaign to finish before downloading the checkpoints')
    for row in state['completed']:
        folder = OUT / 'results' / row['id'] / f"{row['slot']}_{row['seed']}"
        path = folder / 'hf_backup_verified.json'
        if not path.is_file():
            continue
        receipt = json.loads(path.read_text())
        manifest_sha = receipt['manifest_sha256']
        if manifest_sha != row['manifest_sha256'] or digest(folder / 'backup_manifest.json') != manifest_sha:
            raise ValueError('Backup manifest changed for ' + row['id'])
        download_mirrored_checkpoint(None, {'folder': '', 'manifest_sha256': manifest_sha,
                                     'hf_checkpoint': receipt['checkpoint']}, folder, row['id'])
        save(folder / 'local_backup_verified.json', {'manifest_sha256': manifest_sha})
        print('Local checkpoint verified:', row['id'], flush=True)


def results_summary(completed):
    from scripts.labelled_recovery import save
    values = defaultdict(dict)
    for row in completed:
        group = row['id'].rsplit('_seed', 1)[0]
        values[group][row['seed']] = row['test_f1']
    for group, scores in values.items():
        if group.startswith('java250_'):
            source = JAVA / 'runs' / f"{group.split('_')[1]}_13"
        else:
            source = CONTAMINATION / 'results' / (group + '_seed13') / 'runs/C1_13'
        scores[13] = json.loads((source / 'eval_metrics.json').read_text())['test_f1']
    save(OUT / 'results.json', {group: {'scores': scores, 'mean': statistics.mean(scores.values()),
                                        'sample_sd': statistics.stdev(scores.values())}
                                for group, scores in sorted(values.items())})


def lane_queue(inventory, moves, lane, lanes):
    assigned = [inventory[key] for key, owner in moves.items() if owner == lane + 1]
    return assigned + [job for job in list(inventory.values())[lane::lanes] if job['id'] not in moves]


def claim_next_job(inventory, lane, lanes, state, update):
    """Pick the next job and publish its reservation under the ownership lock."""
    from scripts.labelled_recovery import save

    redistribution = OUT / 'redistribution.json'
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        moves = json.loads(redistribution.read_text()) if redistribution.exists() else {}
        queue = list(inventory.values()) if lane is None else lane_queue(inventory, moves, lane, lanes)
        completed = {row['id'] for row in state['completed']}
        pending = [job for job in queue if job['id'] not in completed]
        reserved = state.get('in_flight') or state.get('queue_claim')
        if state.get('in_flight') and not any(job['id'] == reserved for job in pending):
            raise ValueError('In-flight job is missing from its lane queue')
        job = next((job for job in pending if job['id'] == reserved), pending[0] if pending else None)
        if job is None and lane is not None and state.get('runtime_ready') and state.get('session'):
            donors = []
            for donor in range(lanes):
                if donor == lane:
                    continue
                path = OUT / f'campaign_status_lane{donor+1}.json'
                other = json.loads(path.read_text()) if path.exists() else {}
                running = bool(other.get('pid') and alive(other['pid']))
                if running and not other.get('queue_protocol'):
                    continue  # A controller launched before this change still has a static queue.
                protected = {row['id'] for row in other.get('completed', [])}
                protected.add(other.get('in_flight'))
                if running or other.get('session') or other.get('candidate_session'):
                    protected.update((other.get('current'), other.get('queue_claim')))
                available = [job for job in lane_queue(inventory, moves, donor, lanes)
                             if job['id'] not in protected]
                if available:
                    donors.append((not other.get('session'), len(available), donor, available[-1]))
            if donors:
                _, _, donor, job = max(donors, key=lambda entry: entry[:2])
                moves[job['id']] = lane + 1
                save(redistribution, moves)
                queue.append(job)
                print(f"GPU {lane+1} claimed {job['id']} from GPU {donor+1}", flush=True)
        update(total=len(queue), current=job['id'] if job else None,
               queue_claim=job['id'] if job else None, remote={} if job else state.get('remote', {}))
        return job


def control(gpu='A100', lane=None, lanes=1, initial_gpu=None):
    from scripts.labelled_recovery import cli, digest, save

    OUT.mkdir(parents=True, exist_ok=True)
    label = '' if lane is None else f'_lane{lane+1}'
    inventory = {job['id']: job for job in jobs()}
    priority = ('A100', 'L4', 'T4')
    suffix = label.replace('_', '-')
    own_sessions = {f'embeded-paper-extra-{accelerator.lower()}{suffix}' for accelerator in priority}
    allowed_sessions = (own_sessions if lane is None else
                        {f'embeded-paper-extra-{accelerator.lower()}-lane{i+1}'
                         for accelerator in priority for i in range(lanes)})

    def active_sessions():
        output = cli(['sessions'], timeout=45)
        if 'No active sessions found on server.' in output:
            return set()
        names = set(re.findall(r'^\[([^\]]+)\].*Hardware:', output, re.MULTILINE))
        if not names:
            raise RuntimeError('Could not identify active Colab sessions')
        return names

    with (OUT / f'controller{label}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state_path = OUT / f'campaign_status{label}.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {'completed': []}
        if state.get('status') == 'complete':
            return
        state.update(pid=os.getpid(), queue_protocol=1)

        def update(**fields):
            state.update(fields, updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
            save(state_path, state)

        def request(action, *, attempts=1, session=None, **fields):
            timeout = 300 if action == 'setup' else 30
            for attempt in range(attempts):
                try:
                    stdout = cli(['exec', '--session', session or state['session'], '--file', str(Path(__file__).resolve()),
                                  '--env', REQUEST + '=' + json.dumps({'action': action, **fields}),
                                  '--timeout', str(timeout)], timeout=timeout+30)
                    for line in reversed(stdout.splitlines()):
                        if line.startswith(MARKER):
                            return json.loads(line[len(MARKER):])
                    raise RuntimeError('Missing campaign response')
                except (RuntimeError, OSError, subprocess.TimeoutExpired):
                    if attempt + 1 == attempts:
                        raise
                    time.sleep(12)

        def release():
            update(status='releasing_runtime')
            if state.get('hf_mirror_enabled'):
                try:
                    request('remove_hf_token')
                except (RuntimeError, OSError, subprocess.TimeoutExpired):
                    pass  # Releasing the dedicated runtime also destroys this file.
            cli(['stop', '--session', state['session']], timeout=90)
            update(session=None, runtime_ready=False, hf_mirror_enabled=False, inputs_uploaded=False)

        def setup_runtime(bundle):
            from huggingface_hub import get_token
            import tempfile
            import hashlib

            with bundle.open('rb') as stream:
                chunks = [hashlib.sha256(block).hexdigest()
                          for block in iter(lambda: stream.read(CHUNK), b'')]
            update(status='preparing_runtime')
            runtime = request('setup', sha256=digest(bundle), chunks=chunks, gpu=state['gpu'])
            token = get_token()
            hf_enabled = False
            if token:
                try:
                    with tempfile.NamedTemporaryFile(mode='w', prefix='embeded-hf-') as secret:
                        secret.write(token)
                        secret.flush()
                        cli(['upload', '--session', state['session'], secret.name,
                             str(HF_TOKEN_FILE)], timeout=60)
                    hf_enabled = request('seal_hf_token')['sealed']
                except (RuntimeError, OSError, subprocess.TimeoutExpired):
                    hf_enabled = False
            update(status='ready', runtime=runtime, runtime_ready=True, hf_mirror_enabled=hf_enabled, **usage())

        def request_runtime(accelerator):
            session = f'embeded-paper-extra-{accelerator.lower()}{suffix}'
            active = active_sessions()
            if active - allowed_sessions or session in active:
                raise RuntimeError('Unexpected active runtime before GPU request')
            update(status='requesting_gpu', requested_gpu=accelerator, candidate_session=session)
            try:
                output = cli(['new', '--session', session, '--gpu', accelerator], timeout=540)
                if 'Session READY.' not in output:
                    raise RuntimeError(f'{accelerator} allocation did not confirm readiness')
            except (RuntimeError, subprocess.TimeoutExpired):
                active = active_sessions()
                if session in active or active - allowed_sessions:
                    raise
                update(candidate_session=None, last_refused_gpu=accelerator)
                return None
            try:
                assigned = request('probe_gpu', attempts=3, session=session)
                gib = assigned['memory_bytes'] / 1024**3
                memory_range = {'A100': (38, 42), 'L4': (21, 25), 'T4': (13, 17)}[accelerator]
                if accelerator not in assigned['name'] or not memory_range[0] <= gib <= memory_range[1]:
                    raise ValueError(f'Colab assigned a GPU outside the requested {accelerator} configuration')
            except (KeyError, ValueError, RuntimeError, OSError, subprocess.TimeoutExpired):
                cli(['stop', '--session', session], timeout=90)
                update(candidate_session=None, last_refused_gpu=accelerator)
                return None
            return session, assigned

        def select_runtime(bundle):
            nonlocal initial_gpu
            # Session hardware is fixed and was verified before training. Keep
            # a ready fallback until Colab grants a better runtime.
            current_gpu = state.get('gpu') if state.get('runtime_ready') and state.get('session') else None
            choices = (initial_gpu,) if initial_gpu and not current_gpu else priority
            initial_gpu = None
            for accelerator in choices:
                if accelerator == current_gpu:
                    update(status='ready', requested_gpu=None)
                    return
                selected = request_runtime(accelerator)
                if selected is None:
                    continue
                session, assigned = selected
                if state.get('session'):
                    release()
                update(session=session, gpu=accelerator, assigned_gpu=assigned, requested_gpu=None,
                       candidate_session=None, runtime_ready=False, status='uploading_inputs')
                upload_inputs(bundle, session)
                return
            raise RuntimeError('Colab assigned no A100, L4, or T4')

        def upload_inputs(bundle, session):
            with bundle.open('rb') as stream:
                index = 0
                while block := stream.read(CHUNK):
                    parts = OUT / ('upload' + label)
                    parts.mkdir(exist_ok=True)
                    chunk = parts / f'embeded_extra_seeds.part{index:04d}'
                    chunk.write_bytes(block)
                    cli(['upload', '--session', session, str(chunk), '/content/' + chunk.name], timeout=240)
                    chunk.unlink()
                    index += 1
            update(inputs_uploaded=True)
            setup_runtime(bundle)

        try:
            plan_path = OUT / 'plan.json'
            if plan_path.exists():
                bundle = OUT / 'source.zip'
                plan = json.loads(plan_path.read_text())
                if plan['jobs'] != jobs() or digest(bundle) != plan['bundle_sha256']:
                    raise ValueError('Frozen campaign plan or bundle changed')
            else:
                update(status='verifying_inputs')
                bundle = source_bundle()
            update(status='waiting_for_semantic_runtime', error_type=None)
            while True:
                recovery = json.loads(RECOVERY.read_text())
                if recovery['status'] in ('complete', 'needs_attention'):
                    break
                update(semantic_status=recovery['status'])
                time.sleep(20)
            if not state.get('session') and active_sessions() - (allowed_sessions - own_sessions):
                raise RuntimeError('Existing Colab runtime still active')
            while job := claim_next_job(inventory, lane, lanes, state, update):
                key = job['id']
                started = time.monotonic()
                update(**usage())
                if state.get('session') and not state.get('runtime_ready') and state.get('inputs_uploaded'):
                    setup_runtime(bundle)
                if not state.get('in_flight') and (not state.get('session') or state.get('runtime_ready')):
                    select_runtime(bundle)
                if not state.get('runtime_ready'):
                    raise RuntimeError('Runtime setup incomplete. Inspect before starting.')
                update(status='training', in_flight=key)
                request('start', id=key, attempts=3)
                while True:
                    snapshot = request('snapshot', id=key, attempts=5)
                    update(status=snapshot['status'], remote=snapshot)
                    if snapshot['status']=='awaiting_backup':
                        break
                    if snapshot['status']=='failed' or snapshot.get('process_alive') is False:
                        raise RuntimeError('Remote worker exited. Preserve its files.')
                    time.sleep(20)
                update(status='verifying_hf_checkpoint')
                local = OUT / 'results' / key / f"{job['slot']}_{job['seed']}"
                for attempt in range(3):
                    try:
                        metrics = verify_hf_backup(state['session'], snapshot, local, key)
                        break
                    except Exception:
                        if attempt == 2:
                            raise
                        time.sleep(10)
                request('ack', id=key, sha256=snapshot['manifest_sha256'], attempts=3)
                state['completed'].append({**job, 'test_f1':metrics['test_f1'], 'gpu':state['runtime']['gpu'],
                                           'elapsed_seconds':round(time.monotonic()-started, 1),
                                           'checkpoint_backup':'hf_verified',
                                           'manifest_sha256':snapshot['manifest_sha256']})
                update(status='between_runs', in_flight=None, queue_claim=None)
                if lane is None:
                    results_summary(state['completed'])
            if state.get('session'):
                release()
            update(status='complete', runtime_released=True, current=None)
        except BaseException as exc:
            update(status='needs_attention', error_type=type(exc).__name__)
            raise


def parallel_control(gpu, lanes, lane_gpus=None):
    from scripts.labelled_recovery import cli, save

    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (OUT/'plan.json').is_file():
            source_bundle()
        sessions = cli(['sessions'], timeout=45)
        if 'No active sessions found on server.' not in sessions:
            active = set(re.findall(r'^\[([^\]]+)\].*Hardware:', sessions, re.MULTILINE))
            owned = set()
            for lane in range(lanes):
                path = OUT/f'campaign_status_lane{lane+1}.json'
                if path.is_file():
                    state = json.loads(path.read_text())
                    owned.update(state[key] for key in ('session', 'candidate_session') if state.get(key))
            if not active or active - owned:
                raise RuntimeError('Existing Colab runtime outside the priority campaign')
        gpus = lane_gpus or [gpu] * lanes
        def launch_lane(lane):
            with (OUT/f'lane{lane+1}.log').open('ab') as log:
                return subprocess.Popen(
                    [sys.executable, '-u', '-m', 'scripts.run_paper_extra_seeds',
                     '--gpu', gpus[lane], '--lanes', str(lanes), '--lane', str(lane)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        workers = []
        for lane in range(lanes):
            path = OUT/f'campaign_status_lane{lane+1}.json'
            existing = json.loads(path.read_text()) if path.exists() else {}
            waiting_for_capacity = (existing.get('status') == 'needs_attention'
                                    and existing.get('last_refused_gpu') == 'T4'
                                    and not any(existing.get(key) for key in
                                                ('session', 'candidate_session', 'in_flight')))
            if (existing.get('status') in ('complete', 'remaining_runs_moved_to_a100')
                    or waiting_for_capacity or (existing.get('pid') and alive(existing['pid']))):
                workers.append(None)
            else:
                workers.append(launch_lane(lane))
        inventory = {job['id']: job for job in jobs()}
        while True:
            states = []
            redistribution = OUT / 'redistribution.json'
            moves = json.loads(redistribution.read_text()) if redistribution.exists() else {}
            for lane, worker_process in enumerate(workers):
                path = OUT/f'campaign_status_lane{lane+1}.json'
                row = json.loads(path.read_text()) if path.exists() else {'status': 'starting', 'completed': []}
                row['total'] = len(lane_queue(inventory, moves, lane, lanes))
                if row.get('pid') and alive(row['pid']):
                    exit_code = None
                else:
                    exit_code = worker_process.poll() if worker_process is not None else 0
                if (exit_code is not None and len(row['completed']) == row['total']
                        and not any(row.get(key) for key in ('session', 'candidate_session', 'in_flight'))):
                    row = {**row, 'status': 'complete', 'current': None, 'runtime_released': True}
                if (exit_code is not None and row.get('status') == 'needs_attention'
                        and not row.get('session') and not row.get('candidate_session')
                        and not row.get('in_flight') and row.get('last_refused_gpu') == 'T4'
                        and len(row['completed']) < row.get('total', 0)):
                    failed_at = calendar.timegm(time.strptime(row['updated_utc'], '%Y-%m-%dT%H:%M:%SZ'))
                    retry_at = failed_at + GPU_RETRY_SECONDS
                    if time.time() >= retry_at:
                        workers[lane] = launch_lane(lane)
                    else:
                        row = {**row, 'status': 'waiting_for_gpu_retry',
                               'next_retry_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(retry_at))}
                    exit_code = None
                states.append({**row, 'lane': lane+1, 'exit_code': exit_code})
            completed = [item for row in states for item in row['completed']]
            all_verified = ({row['id'] for row in completed} == {job['id'] for job in jobs()}
                            and all(row['status'] in ('complete', 'remaining_runs_moved_to_a100') for row in states))
            all_exited = all(row['exit_code'] is not None for row in states)
            current = next((row for row in states if row.get('current') and row['exit_code'] is None), {})
            state = {'status': 'complete' if all_verified else 'needs_attention' if all_exited else 'parallel_campaign',
                     'pid': os.getpid(), 'total': len(jobs()), 'completed': completed, 'gpu': '/'.join(dict.fromkeys(gpus)),
                     'current': current.get('current'), 'remote': current.get('remote', {}),
                     'lanes': states, 'runtime_released': all_verified,
                     'updated_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
            save(OUT/'campaign_status.json', state)
            if completed:
                results_summary(completed)
            if all_exited:
                return
            time.sleep(10)


if __name__ == '__main__':
    if REQUEST in os.environ:
        remote_packet()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--gpu', choices=('A100', 'L4', 'T4'), default='A100')
        parser.add_argument('--lanes', type=int, choices=(1, 2, 3), default=1)
        parser.add_argument('--lane', type=int, choices=(0, 1, 2))
        parser.add_argument('--lane-gpus', nargs='+', choices=('A100', 'L4', 'T4'))
        parser.add_argument('--initial-gpu', choices=('A100', 'L4', 'T4'))
        operation = parser.add_mutually_exclusive_group()
        operation.add_argument('--worker')
        operation.add_argument('--mirror')
        operation.add_argument('--collect-deferred', action='store_true')
        args = parser.parse_args()
        if args.collect_deferred:
            collect_deferred_checkpoints()
        elif args.worker:
            worker(args.worker)
        elif args.mirror:
            job = next(job for job in jobs() if job['id'] == args.mirror)
            mirror_checkpoint(job_folder(job), args.mirror)
        elif args.lane is not None:
            if not 0 <= args.lane < args.lanes:
                parser.error('Lane falls outside the configured group')
            control(args.gpu, lane=args.lane, lanes=args.lanes, initial_gpu=args.initial_gpu)
        elif args.lanes > 1:
            if args.lane_gpus and len(args.lane_gpus) != args.lanes:
                parser.error('Provide one GPU type for each lane')
            parallel_control(args.gpu, args.lanes, args.lane_gpus)
        else:
            control(args.gpu)
