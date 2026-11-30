"""Detached local backup supervisor; console can close without stopping this process.

The remote campaign waits at each completed run until this process has downloaded
and SHA-256 verified every output, including its checkpoint. No training restarts.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

MARKER = 'EMBEDED_RECOVERY='


def planned_runs(campaign):
    runs = campaign.get('planned', [])
    identifiers = [f"{r['slot']}_{r['seed']}" for r in runs]
    if not runs or len(set(identifiers)) != len(identifiers):
        raise ValueError('Missing or duplicate recovery plan')
    if any(r['slot'] not in ('C1', 'C2', 'C3') or r['seed'] not in (13, 14, 15) for r in runs):
        raise ValueError('Unexpected recovery run')
    return identifiers


def all_backed_up(campaign, backups):
    expected = set(planned_runs(campaign))
    identifiers = [r['run'] for r in backups]
    return len(identifiers) == len(expected) and set(identifiers) == expected


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, record):
    path = Path(path)
    part = path.with_suffix(path.suffix + '.part')
    part.write_text(json.dumps(record, indent=2) + '\n')
    part.replace(path)


def remote_action():
    """Executed through Colab CLI; actions are fixed and paths are constrained."""
    cfg = json.loads(os.environ['EMBEDED_RECOVERY_ACTION'])
    root = Path(cfg['root'])
    if root not in (Path('/content/embeded_labelled_recovery'),
                    Path('/content/embeded_labelled_seed13_recovery'),
                    Path('/content/embeded_labelled_semantic13_recovery')):
        raise ValueError('Unexpected recovery root')
    run_root = root / 'embeded/artifacts/labelled_only_v1'
    status_path = run_root / 'campaign_status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {'status': 'starting'}
    if cfg['action'] == 'ack':
        run = cfg['run']
        current = status.get('current') or {}
        if (run not in planned_runs(status) or status.get('status') != 'awaiting_local_backup'
                or run != f"{current.get('slot')}_{current.get('seed')}"):
            raise ValueError('Unexpected run')
        folder = run_root / 'runs' / run
        if digest(folder / 'backup_manifest.json') != cfg['sha256']:
            raise ValueError('Manifest changed before acknowledgement')
        save(folder / 'local_backup_verified.json', {'manifest_sha256': cfg['sha256']})
    launch = json.loads((root / 'launch_receipt.json').read_text())
    try:
        alive = Path(f"/proc/{launch['pid']}/stat").read_text().split(')', 1)[1].split()[0] != 'Z'
    except OSError:
        alive = False
    log = root / 'campaign.log'
    tail = ''
    if log.exists():
        with log.open('rb') as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 12000))
            tail = f.read().decode(errors='replace')
    print(MARKER + json.dumps({'campaign': status, 'process_alive': alive, 'log_tail': tail}), flush=True)


def cli(args, timeout=120):
    # Never echo arbitrary tool errors: proxy URLs may contain credentials.
    result = subprocess.run(['colab', *args], capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        raise RuntimeError('Colab request failed; raw output withheld')
    return result.stdout


def action(session, root, operation='snapshot', **extra):
    cfg = {'root': root, 'action': operation, **extra}
    text = cli(['exec', '--session', session, '--file', str(Path(__file__).resolve()),
                '--env', 'EMBEDED_RECOVERY_ACTION=' + json.dumps(cfg), '--timeout', '30'], timeout=60)
    for line in reversed(text.splitlines()):
        if line.startswith(MARKER):
            return json.loads(line[len(MARKER):])
    raise RuntimeError('No valid recovery snapshot returned')


def download(session, remote, local, expected=None, size=None):
    local = Path(local)
    if local.exists():
        if expected is not None and digest(local) == expected and (size is None or local.stat().st_size == size):
            return
        raise ValueError('Existing backup does not match expected hash; preserve and investigate')
    part = local.with_suffix(local.suffix + '.download')
    cli(['download', '--session', session, remote, str(part)], timeout=240)
    if not part.is_file() or (size is not None and part.stat().st_size != size):
        raise ValueError('Backup size mismatch')
    if expected is not None and digest(part) != expected:
        raise ValueError('Backup SHA-256 mismatch')
    part.replace(local)


def safe_name(name):
    p = Path(name)
    if p.is_absolute() or '..' in p.parts or not p.parts:
        raise ValueError('Unsafe backup path')
    return p


def copy_run(session, remote_folder, local_folder, manifest_sha):
    local_folder = Path(local_folder)
    local_folder.mkdir(parents=True, exist_ok=True)
    manifest_path = local_folder / 'backup_manifest.json'
    download(session, remote_folder + '/backup_manifest.json', manifest_path, manifest_sha)
    manifest = json.loads(manifest_path.read_text())
    if manifest['run'] != local_folder.name:
        raise ValueError('Wrong backup run identity')
    for required in ('checkpoint.pt', 'metrics.json', 'eval_metrics.json', 'predictions.npz'):
        if required not in manifest['files']:
            raise ValueError('Missing required backup file')
    for name, row in manifest['files'].items():
        if len(safe_name(name).parts) != 1:
            raise ValueError('Output name must be a basename')
        dest = local_folder / name
        if not row.get('chunks'):
            download(session, remote_folder + '/' + name, dest, row['sha256'], row['bytes'])
        elif not dest.exists():
            part = dest.with_suffix(dest.suffix + '.assembling')
            with part.open('wb') as assembled:
                for chunk in row['chunks']:
                    rel = safe_name(chunk['path'])
                    chunk_dest = local_folder / rel
                    chunk_dest.parent.mkdir(exist_ok=True)
                    download(session, remote_folder + '/' + str(rel), chunk_dest,
                             chunk['sha256'], chunk['bytes'])
                    with chunk_dest.open('rb') as stream:
                        while block := stream.read(1024 * 1024):
                            assembled.write(block)
            if part.stat().st_size != row['bytes'] or digest(part) != row['sha256']:
                raise ValueError('Assembled checkpoint mismatch')
            part.replace(dest)
            # Verified temporary transfer chunks, not user data or final outputs.
            for chunk in row['chunks']:
                (local_folder / safe_name(chunk['path'])).unlink()
        if dest.stat().st_size != row['bytes'] or digest(dest) != row['sha256']:
            raise ValueError('Final backup verification failed')
    save(local_folder / 'local_backup_verified.json', {'manifest_sha256': manifest_sha})
    return json.loads((local_folder / 'eval_metrics.json').read_text())


def supervise(args):
    args.out.mkdir(parents=True, exist_ok=True)
    state_path = args.out / 'supervisor_status.json'
    if state_path.exists():
        raise SystemExit('Supervisor status exists; do not create a duplicate supervisor')
    state = {'pid': os.getpid(), 'session': args.session, 'status': 'starting', 'backed_up': []}
    failures = 0
    while True:
        try:
            snapshot = action(args.session, args.root)
            campaign = snapshot['campaign']
            state.update(status=campaign['status'], remote=snapshot, connection_failures=0,
                         planned=campaign.get('planned', []))
            failures = 0
            if campaign['status'] == 'awaiting_local_backup':
                run = campaign['current']
                run_id = f"{run['slot']}_{run['seed']}"
                state.update(status='downloading', current=run_id)
                save(state_path, state)
                metrics = copy_run(args.session, args.root + '/embeded/artifacts/labelled_only_v1/runs/' + run_id,
                                   args.out / 'runs' / run_id, campaign['backup_manifest_sha256'])
                if not any(r['run'] == run_id for r in state['backed_up']):
                    state['backed_up'].append({'run': run_id, 'test_f1': metrics['test_f1'],
                        'manifest_sha256': campaign['backup_manifest_sha256']})
                save(state_path, state)
                action(args.session, args.root, 'ack', run=run_id, sha256=campaign['backup_manifest_sha256'])
                print('Verified local backup:', run_id, 'F1', metrics['test_f1'], flush=True)
            elif campaign['status'] == 'complete':
                if not all_backed_up(campaign, state['backed_up']):
                    raise ValueError('Cannot finish: not all planned runs locally backed up')
                save(state_path, state)
                print('All planned runs complete and locally backed up.', flush=True)
                if getattr(args, 'release_on_complete', False):
                    try:
                        cli(['stop', '--session', args.session], timeout=60)
                        state['runtime_stop_requested'] = True
                    except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                        state['runtime_stop_requested'] = False
                        state['runtime_stop_error_type'] = type(exc).__name__
                        print('Backups complete, but runtime release request failed.', flush=True)
                    save(state_path, state)
                return
            elif campaign['status'] == 'failed' or not snapshot['process_alive']:
                state['status'] = 'failed'
                save(state_path, state)
                print('Remote campaign stopped. No automatic retraining.', flush=True)
                return
        except (OSError, RuntimeError, ValueError, KeyError, subprocess.TimeoutExpired) as exc:
            failures += 1
            state.update(status='connection_or_backup_error', error_type=type(exc).__name__, connection_failures=failures)
            print('Backup/status request failed:', type(exc).__name__, '(no next run authorized)', flush=True)
        state['updated_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        save(state_path, state)
        time.sleep(30)


def console(folder):
    while True:
        try:
            state = json.loads((folder / 'supervisor_status.json').read_text())
            print('\033[2J\033[H', end='')
            planned = state.get('planned') or (state.get('remote') or {}).get('campaign', {}).get('planned', [])
            seeds = ', '.join(str(s) for s in sorted({r['seed'] for r in planned})) or 'starting'
            print('EmbedEd recovery | seeds', seeds, '|', state['status'])
            print('Checked:', state.get('updated_utc', 'starting'))
            print('Backed up:', len(state.get('backed_up', [])), '/', len(planned))
            for row in state.get('backed_up', []):
                print(row['run'], 'F1:', row['test_f1'], '| verified locally')
            print((state.get('remote') or {}).get('log_tail', '')[-3500:])
            print('\nClosing this console does NOT stop training or backups.')
            if state['status'] in ('complete', 'failed'):
                return
        except (OSError, ValueError):
            print('Waiting for local supervisor status...')
        time.sleep(30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', default='embeded-labelled-recovery')
    parser.add_argument('--root', default='/content/embeded_labelled_recovery')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--console', action='store_true')
    parser.add_argument('--release-on-complete', action='store_true',
                        help='Release this dedicated session only after every planned backup verifies')
    args = parser.parse_args()
    console(args.out) if args.console else supervise(args)


if __name__ == '__main__':
    if os.environ.get('EMBEDED_RECOVERY_ACTION'):
        remote_action()
    else:
        main()
