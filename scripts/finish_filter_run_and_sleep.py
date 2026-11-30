"""Finish one already-running sweep job, verify backup/release, then suspend locally."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import time

from scripts import run_filter_sweep as R
from scripts.labelled_recovery import digest, save


class CurrentRunFinished(Exception):
    pass


def scoped_cli(original, session, args, timeout=120):
    if args[0] == 'new':
        # The original controller reaches this only after backup + ack + VM release.
        raise CurrentRunFinished('Owner requested no further training allocations')
    if args[0] == 'stop':
        assert args == ['stop', '--session', session], 'Do not release another runtime'
    return original(args, timeout=timeout)


def verified_target(root, state, intent):
    cfg = intent['config']
    matches = [r for r in state['completed'] if r['id'] == cfg['id']]
    assert len(matches) == 1, 'Current run is not recorded complete'
    folder = root / 'results' / cfg['id'] / 'runs' / f"{cfg['slot']}_13"
    manifest = folder / 'backup_manifest.json'
    sha = matches[0]['manifest_sha256']
    assert digest(manifest) == sha
    assert json.loads((folder / 'local_backup_verified.json').read_text())['manifest_sha256'] == sha
    files = json.loads(manifest.read_text())['files']
    for name in ('checkpoint.pt', 'predictions.npz', 'validation_summary.json'):
        assert name in files
    for name, entry in files.items():
        assert Path(name).name == name
        p = folder / name
        assert p.stat().st_size == entry['bytes'] and digest(p) == entry['sha256']
    return matches[0]


def finish(root):
    root = root.resolve()
    intent_path = root / 'sleep_after_current.json'
    intent = json.loads(intent_path.read_text())
    state_path = root / 'campaign_status.json'
    state = json.loads(state_path.read_text())
    assert intent['status'] == 'armed'
    assert state['current'] == intent['config'] and state['session'] == intent['session']
    assert state['remote_started'], 'Only finish an existing running job; never allocate a new one'
    original_cli = R.cli
    R.cli = lambda args, timeout=120: scoped_cli(original_cli, intent['session'], args, timeout)
    try:
        try:
            R.control(root, resume=True)
            raise RuntimeError('Expected stop at next allocation; refusing unexpected suspend')
        except CurrentRunFinished:
            pass
        finally:
            R.cli = original_cli
        state = json.loads(state_path.read_text())
        result = verified_target(root, state, intent)
        sessions = original_cli(['sessions'], timeout=60)
        assert intent['session'] not in sessions, 'Target runtime still listed; do not suspend'
        current_intent = json.loads(intent_path.read_text())
        assert current_intent['status'] == 'armed', 'Sleep request was cancelled or changed'
        save(root / 'sleep_after_current_boundary.json', state)
        for key in ('current', 'session', 'remote', 'runtime', 'start_requested', 'remote_started',
                    'error_type', 'backup_verified', 'valid_f1', 'pretraining_runtime_released'):
            state.pop(key, None)
        state.update(status='stopped_by_user', allocated=False, runtime_released=True,
                     controller_alive=False, no_automatic_resume=True,
                     stopped_utc=R.stamp(), updated_utc=R.stamp(),
                     stop_reason='Owner requested sleep after current run and verified backup')
        save(state_path, state)
        intent.update(status='backup_verified_runtime_released', result=result,
                      completed_count=len(state['completed']), ready_to_sleep_utc=R.stamp())
        save(intent_path, intent)
        # The existing keep-awake watcher releases its lock only on the safe state above.
        for _ in range(20):
            p = subprocess.run(['systemd-inhibit', '--list', '--no-pager', '--json=short'],
                               capture_output=True, text=True, check=True, timeout=10)
            active = [r for r in json.loads(p.stdout) if r.get('who') == 'EmbedEd filter sweep']
            if not active:
                break
            time.sleep(1)
        assert not active, 'Training sleep inhibitor still active; do not force sleep'
        # Cancellation can arrive after backup/release while the inhibitor is exiting.
        assert json.loads(intent_path.read_text())['status'] == 'backup_verified_runtime_released'
        can = subprocess.run(['busctl', 'call', 'org.freedesktop.login1', '/org/freedesktop/login1',
            'org.freedesktop.login1.Manager', 'CanSuspend'], capture_output=True, text=True,
            check=True, timeout=10)
        assert can.stdout.strip() == 's "yes"', 'Suspend is not available without user action'
        intent.update(status='suspend_requested', suspend_requested_utc=R.stamp())
        save(intent_path, intent)
        subprocess.run(['notify-send', 'EmbedEd', 'Current model backed up. Colab released. Suspending now.'],
                       capture_output=True, timeout=10, check=False)
        result = subprocess.run(['systemctl', '--no-ask-password', 'suspend'],
                                capture_output=True, text=True, timeout=60)
        if result.returncode:
            raise RuntimeError('Suspend command failed; model remains saved and runtime released')
        intent.update(status='suspend_command_returned', returned_utc=R.stamp())
        save(intent_path, intent)
    except Exception as exc:
        # On failure retain remote outputs, keep sleep inhibition, and never allocate/retrain.
        latest = json.loads(intent_path.read_text())
        latest.update(status='needs_attention', error_type=type(exc).__name__, updated_utc=R.stamp())
        save(intent_path, latest)
        print('Finish-and-sleep needs attention:', type(exc).__name__, flush=True)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    finish(parser.parse_args().root)
