"""Durable 27-job seed-13 sweep: one T4/run, verified local backup, validation-only selection."""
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

REMOTE = Path('/content/embeded_filter_sweep')
MARKER = 'EMBEDED_FILTER_SWEEP='

if not os.environ.get('EMBEDED_FILTER_PACKET'):
    from embeded import filter_sweep as F
    from scripts.labelled_recovery import cli, copy_run


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def child_environment():
    env = os.environ.copy()
    env.pop('EMBEDED_FILTER_PACKET', None)
    return env


def stamp():
    return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())


def make_bundle(root, repo):
    """Explicit source/input whitelist; no checkpoints, credentials or unrelated edits."""
    F.verify(root)
    old = repo / 'embeded/artifacts/labelled_only_execution/labelled_only_seed13_pilot.zip'
    if digest(old) != 'bca8ff7bc3474c3d67036f6fdb88090b5f40a3db8877d01bd6bdeaacf19db77e':
        raise ValueError('Original source bundle changed')
    with zipfile.ZipFile(old) as z:
        files = {n: z.read(n) for n in z.namelist()
                 if (n.endswith('.py') or n.startswith('embeded/fixtures/'))
                 and not n.startswith('embeded/artifacts/')}
    for name in ('embeded/filter_sweep.py', 'scripts/run_filter_sweep.py',
                 'scripts/run_labelled_campaign.py', 'scripts/labelled_recovery.py',
                 'embeded/tests/test_filter_sweep.py', 'embeded/tests/test_filter_sweep_runner.py'):
        files[name] = (repo / name).read_bytes()
    freeze = json.loads((root / 'freeze.json').read_text())
    for name in [*freeze['sha256'], 'freeze.json']:
        files['inputs/' + name] = (root / name).read_bytes()
    hashes = {n: hashlib.sha256(data).hexdigest() for n, data in files.items()}
    execution = root / 'execution'
    execution.mkdir(exist_ok=True)
    bundle = execution / 'source.zip'
    if bundle.exists():
        raise ValueError('Source bundle exists; preserve it and use --resume')
    with zipfile.ZipFile(bundle, 'x', zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
        z.writestr('source_manifest.json', json.dumps({'sha256': hashes}, indent=2))
    return bundle


def remote_packet():
    global F
    request = json.loads(os.environ['EMBEDED_FILTER_PACKET'])
    matched = re.fullmatch(r'(random|bm25|semantic)_j(30|40|50)_h(00|10|20)', request['config'])
    if matched is None:
        raise ValueError('Unapproved filter configuration')
    strategy, cutoff, skip = matched.groups()
    cfg = {'id': request['config'], 'strategy': strategy,
           'slot': {'random': 'C1', 'bm25': 'C2', 'semantic': 'C3'}[strategy],
           'cutoff': int(cutoff) / 100, 'skip': int(skip), 'seed': 13}
    operation = request['action']
    if operation == 'prepare':
        receipt = REMOTE / 'prepared.json'
        if REMOTE.exists():
            if receipt.exists():
                previous = json.loads(receipt.read_text())
                if previous['bundle_sha256'] != request['bundle_sha256']:
                    raise ValueError('Existing VM uses another source bundle')
                print(MARKER + json.dumps(previous), flush=True)
                return
            raise ValueError('Incomplete remote preparation; investigate before retrying')
        archive = Path('/content/filter_sweep_source.zip')
        if digest(archive) != request['bundle_sha256']:
            raise ValueError('Uploaded bundle hash mismatch')
        REMOTE.mkdir()
        with zipfile.ZipFile(archive) as z:
            if any(Path(n).is_absolute() or '..' in Path(n).parts for n in z.namelist()):
                raise ValueError('Unsafe bundle member')
            z.extractall(REMOTE)
        source = json.loads((REMOTE / 'source_manifest.json').read_text())
        for name, sha in source['sha256'].items():
            if digest(REMOTE / name) != sha:
                raise ValueError('Remote source/input hash mismatch')
        sys.path.insert(0, str(REMOTE))
        from embeded import filter_sweep as F
        for setting in F.grid():
            folder = REMOTE / 'inputs/configs' / setting['id']
            for name in F.DATA_FILES:
                (folder / name).symlink_to('../../shared/' + name)
        F.verify(REMOTE / 'inputs')
        p = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q',
            'transformers==4.46.3', 'rank-bm25==0.2.2', 'pytest==8.3.2'], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError('Dependency setup failed')
        probe = subprocess.run([sys.executable, '-c',
            "import torch,json; assert torch.cuda.is_available(); "
            "print(json.dumps({'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,"
            "'cuda_tensor_probe':torch.ones(1,device='cuda').sum().item()}))"],
            capture_output=True, text=True, check=True)
        tests = subprocess.run([sys.executable, '-m', 'pytest', '-q', 'embeded/tests/test_filter_sweep.py',
                                'embeded/tests/test_filter_sweep_runner.py'],
                               cwd=REMOTE, capture_output=True, text=True, env=child_environment())
        if tests.returncode:
            raise RuntimeError('Remote filter-sweep tests failed')
        result = {'bundle_sha256': request['bundle_sha256'], 'runtime': json.loads(probe.stdout),
                  'tests': tests.stdout.strip(), 'prepared_utc': stamp()}
        F.save(receipt, result)
        print(MARKER + json.dumps(result), flush=True)
        return
    sys.path.insert(0, str(REMOTE))
    from embeded import filter_sweep as F
    if operation == 'start':
        receipt = REMOTE / 'launch.json'
        if not receipt.exists():
            with (REMOTE / 'job.log').open('x') as log:
                process = subprocess.Popen([sys.executable, '-u', '-m', 'scripts.run_filter_sweep',
                    '--worker', '--config', cfg['id']], cwd=REMOTE, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True, env=child_environment())
            F.save(receipt, {'pid': process.pid, 'config': cfg, 'started_utc': stamp()})
        elif json.loads(receipt.read_text())['config'] != cfg:
            raise ValueError('VM already assigned to another run')
    elif operation == 'ack':
        status = json.loads((REMOTE / 'job_status.json').read_text())
        folder = REMOTE / 'inputs/configs' / cfg['id'] / 'runs' / f"{cfg['slot']}_13"
        if (status['status'] != 'awaiting_local_backup' or status['config'] != cfg
                or digest(folder / 'backup_manifest.json') != request['manifest_sha256']):
            raise ValueError('Backup acknowledgement does not match this job')
        F.save(folder / 'local_backup_verified.json', {'manifest_sha256': request['manifest_sha256']})
    elif operation != 'snapshot':
        raise ValueError('Unexpected remote action')
    status_path = REMOTE / 'job_status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {'status': 'starting', 'config': cfg}
    launch = json.loads((REMOTE / 'launch.json').read_text())
    try:
        alive = Path(f"/proc/{launch['pid']}/stat").read_text().split(')', 1)[1].split()[0] != 'Z'
    except OSError:
        alive = False
    tail = ''
    log = REMOTE / 'job.log'
    if log.exists():
        with log.open('rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 65536))
            tail = f.read().decode(errors='replace')
    steps = re.findall(r'C[123] seed=13 epoch \d+ step (\d+)/(\d+) loss ([\d.eE+-]+)', tail)
    print(MARKER + json.dumps({'job': status, 'process_alive': alive,
          'progress': {'step': int(steps[-1][0]), 'total': int(steps[-1][1]), 'loss': float(steps[-1][2])}
          if steps else None, 'checked_utc': stamp()}), flush=True)


def worker(config):
    from scripts.run_labelled_campaign import prepare_base, backup_manifest, backup_acknowledged
    cfg = next(c for c in F.grid() if c['id'] == config)
    status = {'status': 'preparing_base', 'config': cfg, 'started_utc': stamp()}
    path = REMOTE / 'job_status.json'
    def save():
        status['updated_utc'] = stamp()
        F.save(path, status)
    save()
    try:
        prepare_base(REMOTE / 'base_assets')
        status['status'] = 'training'
        save()
        _, out, metrics = F.run_one(REMOTE / 'inputs', config, REMOTE / 'base_assets')
        manifest = backup_manifest(out)
        sha = digest(manifest)
        status.update(status='awaiting_local_backup', manifest_sha256=sha,
                      valid_f1=metrics['valid']['f1'])
        save()
        while not backup_acknowledged(out, sha):
            time.sleep(5)
        status['status'] = 'complete'
        save()
    except BaseException as exc:
        status.update(status='failed', error_type=type(exc).__name__)
        save()
        raise


def packet(session, cfg, operation='snapshot', **extra):
    request = {'config': cfg['id'], 'action': operation, **extra}
    output = cli(['exec', '--session', session, '--file', str(Path(__file__).resolve()),
                  '--env', 'EMBEDED_FILTER_PACKET=' + json.dumps(request),
                  '--timeout', '300' if operation == 'prepare' else '30'],
                 timeout=330 if operation == 'prepare' else 60)
    for line in reversed(output.splitlines()):
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER):])
    raise RuntimeError('No valid sweep response; raw CLI output withheld')


def finalize(root, configs):
    """Freeze validation-only selection before computing any test metric."""
    from embeded.evaluate import precision_recall_f1, map_at_r
    import numpy as np
    rows = []
    for cfg in configs:
        folder = root / 'results' / cfg['id'] / 'runs' / f"{cfg['slot']}_13"
        ack = json.loads((folder / 'local_backup_verified.json').read_text())
        manifest = folder / 'backup_manifest.json'
        if digest(manifest) != ack['manifest_sha256']:
            raise ValueError('Local backup receipt changed')
        validation_path = folder / 'validation_summary.json'
        frozen = json.loads(manifest.read_text())['files']['validation_summary.json']['sha256']
        if digest(validation_path) != frozen:
            raise ValueError('Validation summary changed after backup')
        rows.append({'config': cfg, 'validation': json.loads(validation_path.read_text()),
                     'validation_sha256': frozen, 'manifest_sha256': ack['manifest_sha256']})
    winners = F.choose_winners(rows)
    lock = {'experiment': F.VERSION, 'selected_on': 'validation_only', 'winners': winners,
            'validation_rows': rows, 'locked_utc': stamp()}
    lock_path = root / 'winner_lock.json'
    if lock_path.exists():
        previous = json.loads(lock_path.read_text())
        if previous['winners'] != winners or previous['validation_rows'] != rows:
            raise ValueError('Existing winner lock differs; never overwrite selection')
    else:
        with lock_path.open('x') as f:
            json.dump(lock, f, indent=2)
    # It is now safe to form/report held-out test metrics. No model/settings selection follows.
    results = []
    for row in rows:
        cfg = row['config']
        folder = root / 'results' / cfg['id'] / 'runs' / f"{cfg['slot']}_13"
        manifest = json.loads((folder / 'backup_manifest.json').read_text())
        pred_path = folder / 'predictions.npz'
        if digest(pred_path) != manifest['files']['predictions.npz']['sha256']:
            raise ValueError('Prediction backup changed')
        with np.load(pred_path, allow_pickle=False) as pred:
            threshold = float(pred['threshold'])
            if threshold != row['validation']['threshold']:
                raise ValueError('Threshold differs from validation record')
            test = precision_recall_f1(pred['test_scores'], pred['test_labels'], threshold)
            mapr = map_at_r(pred['test_scores'], pred['test_labels'])
        results.append({'config': cfg, 'valid': row['validation'], 'test': test,
                        'test_map_at_r': mapr, 'validation_selected': cfg['id'] == winners[cfg['strategy']]})
    F.save(root / 'results.json', {'experiment': F.VERSION, 'winner_lock_sha256': digest(lock_path), 'results': results})
    lines = ['# Seed-13 filter sweep', '', 'All 27 models trained at seed 13. Settings selected on validation only.',
             'Original mining pools; no seed-14/15 runs. Test metrics formed only after winner lock.', '',
             '| Strategy | Jaccard cutoff | Head skip | Validation F1 | Test F1 | Selected |',
             '|---|---:|---:|---:|---:|---|']
    for r in results:
        c = r['config']
        lines.append(f"| {c['strategy']} | {c['cutoff']:.2f} | {c['skip']} | {r['valid']['valid']['f1']:.4f} | {r['test']['f1']:.4f} | {'yes' if r['validation_selected'] else ''} |")
    (root / 'results.md').write_text('\n'.join(lines) + '\n')


def control(root, resume=False):
    repo = Path(__file__).resolve().parents[1]
    root = Path(root).resolve()
    protocol = F.verify(root)
    lock = (root / 'controller.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit('Another controller owns this sweep; do not duplicate GPU jobs')
    status_path = root / 'campaign_status.json'
    if status_path.exists():
        if not resume:
            raise SystemExit('Campaign status exists; inspect and explicitly --resume')
        state = json.loads(status_path.read_text())
        if state['freeze_sha256'] != digest(root / 'freeze.json'):
            raise ValueError('Freeze changed since campaign launch')
        bundle = root / 'execution/source.zip'
        if digest(bundle) != state['bundle_sha256']:
            raise ValueError('Source bundle changed since campaign launch')
    else:
        bundle = make_bundle(root, repo)
        state = {'experiment': F.VERSION, 'status': 'starting', 'planned': protocol['configs'],
                 'completed': [], 'freeze_sha256': digest(root / 'freeze.json'),
                 'bundle_sha256': digest(bundle), 'started_utc': stamp()}
    state['pid'] = os.getpid()
    def save():
        state['updated_utc'] = stamp()
        F.save(status_path, state)
    save()
    try:
        for cfg in protocol['configs']:
            if any(r['id'] == cfg['id'] for r in state['completed']):
                continue
            current = state.get('current')
            if current and current['id'] != cfg['id']:
                raise ValueError('Pending session belongs to another configuration')
            session = state.get('session') or 'embeded-fs-' + cfg['id'] + '-13'
            state.update(current=cfg, session=session)
            if not state.get('remote_started'):
                if shutil.disk_usage(root).free < 2 * 1024**3:
                    raise RuntimeError('Less than 2 GiB free; paused without deleting any outputs')
                state['status'] = 'allocating'
                save()
                if not state.get('allocated'):
                    output = cli(['new', '--session', session, '--gpu', 'T4'], timeout=540)
                    if 'Session READY.' not in output:
                        raise RuntimeError('T4 allocation did not confirm readiness')
                    state['allocated'] = True
                    save()
                cli(['upload', '--session', session, str(bundle), '/content/filter_sweep_source.zip'], timeout=240)
                state['status'] = 'preparing_runtime'
                save()
                runtime = packet(session, cfg, 'prepare', bundle_sha256=state['bundle_sha256'])
                state['runtime'] = runtime
                state['start_requested'] = True
                save()
                for attempt in range(3):
                    try:
                        packet(session, cfg, 'start')
                        break
                    except (OSError, RuntimeError, subprocess.TimeoutExpired):
                        if attempt == 2:
                            raise
                        time.sleep(5)
                state.update(remote_started=True, status='running')
                save()
            failures = 0
            while True:
                try:
                    snapshot = packet(session, cfg)
                except (RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
                    failures += 1
                    state.update(status='connection_error', connection_failures=failures, error_type=type(exc).__name__)
                    save()
                    if failures >= 5:
                        raise RuntimeError('Five consecutive connection failures; no automatic retraining') from exc
                    time.sleep(30)
                    continue
                failures = 0
                job = snapshot['job']
                state.update(status=job['status'], remote=snapshot, connection_failures=0)
                save()
                if job['status'] == 'awaiting_local_backup':
                    state['status'] = 'downloading'
                    save()
                    remote_folder = str(REMOTE / 'inputs/configs' / cfg['id'] / 'runs' / f"{cfg['slot']}_13")
                    local_folder = root / 'results' / cfg['id'] / 'runs' / f"{cfg['slot']}_13"
                    for attempt in range(3):
                        try:
                            metrics = copy_run(session, remote_folder, local_folder, job['manifest_sha256'])
                            break
                        except (OSError, RuntimeError, subprocess.TimeoutExpired):
                            if attempt == 2:
                                raise
                            time.sleep(10)
                    state['backup_verified'] = True
                    state['valid_f1'] = metrics['valid']['f1']
                    save()
                    packet(session, cfg, 'ack', manifest_sha256=job['manifest_sha256'])
                elif job['status'] == 'complete':
                    if not state.get('backup_verified'):
                        raise ValueError('Remote completion without verified local backup; do not release')
                    state['status'] = 'releasing_runtime'
                    save()
                    cli(['stop', '--session', session], timeout=90)
                    state['completed'].append({'id': cfg['id'], 'valid_f1': state['valid_f1'],
                                                'manifest_sha256': job['manifest_sha256']})
                    print('VERIFIED COMPLETE', cfg['id'], 'validation F1', state['valid_f1'], flush=True)
                    for key in ('session', 'current', 'allocated', 'remote_started', 'start_requested', 'backup_verified',
                                'valid_f1', 'runtime', 'remote', 'error_type'):
                        state.pop(key, None)
                    state['status'] = 'between_runs'
                    save()
                    break
                elif job['status'] == 'failed' or not snapshot['process_alive']:
                    raise RuntimeError('Remote job stopped; saved outputs preserved; no automatic retraining')
                time.sleep(30)
        state['status'] = 'validation_selection'
        save()
        finalize(root, protocol['configs'])
        state.update(status='complete', finished_utc=stamp())
        save()
        print('All 27 runs locally verified; validation winner lock and final tables saved.', flush=True)
    except BaseException as exc:
        state.update(status='needs_attention', error_type=type(exc).__name__)
        if state.get('allocated') and not state.get('start_requested'):
            # No training was requested: only our already-local source/base cache is on this VM.
            try:
                cli(['stop', '--session', state['session']], timeout=90)
                state['allocated'] = False
                state['pretraining_runtime_released'] = True
            except (OSError, RuntimeError, subprocess.TimeoutExpired):
                state['pretraining_runtime_released'] = False
        save()
        print('Campaign paused:', type(exc).__name__, 'No automatic retraining or output deletion.', flush=True)
        raise


def console(root):
    while True:
        try:
            state = json.loads((root / 'campaign_status.json').read_text())
            print('\033[2J\033[H', end='')
            print('EmbedEd | original-pool filter sweep | seed 13 only')
            print('Status:', state['status'], '| checked:', state.get('updated_utc'))
            print('Locally verified:', len(state['completed']), '/ 27')
            cfg = state.get('current')
            if cfg:
                print('Current:', cfg['strategy'], '| cutoff:', cfg['cutoff'], '| skip:', cfg['skip'])
            progress = (state.get('remote') or {}).get('progress')
            if progress:
                print('Training:', progress['step'], '/', progress['total'], '| loss:', progress['loss'])
            if cfg and state['status'] == 'downloading':
                folder = root / 'results' / cfg['id'] / 'runs' / f"{cfg['slot']}_13"
                manifest_path = folder / 'backup_manifest.json'
                if manifest_path.exists():
                    manifest = json.loads(manifest_path.read_text())
                    checkpoint = manifest['files']['checkpoint.pt']
                    received = sum(row['bytes'] for row in checkpoint.get('chunks', [])
                                   if (folder / row['path']).is_file())
                    if (folder / 'checkpoint.pt').exists():
                        received = checkpoint['bytes']
                    print(f"Checkpoint transfer: {received / 1024**2:.1f}/{checkpoint['bytes'] / 1024**2:.1f} MiB")
            for r in state['completed'][-9:]:
                print(r['id'], '| validation F1:', r['valid_f1'], '| checkpoint saved locally')
            print('Test metrics withheld until validation winner selection is locked.')
            print('Closing this console does NOT stop the independent controller.')
            sys.stdout.flush()
            if state['status'] in ('complete', 'needs_attention'):
                return
        except (OSError, ValueError):
            print('Waiting for sweep controller status...')
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('embeded/artifacts/filter_sweep_v1'))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--console', action='store_true')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--config')
    a = parser.parse_args()
    if a.worker:
        worker(a.config)
    elif a.console:
        console(a.root)
    else:
        control(a.root, a.resume)


if __name__ == '__main__':
    if os.environ.get('EMBEDED_FILTER_PACKET'):
        remote_packet()
    else:
        main()
