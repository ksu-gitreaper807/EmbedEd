import json
from pathlib import Path
import shutil
import sys

import pytest

from scripts import labelled_recovery as local
from scripts import run_labelled_campaign as remote


def completed_run(tmp_path):
    folder = tmp_path / 'remote' / 'C1_14'
    folder.mkdir(parents=True)
    for name, content in {'checkpoint.pt': b'checkpoint' * 30,
                          'metrics.json': b'{"steps":4000}',
                          'eval_metrics.json': b'{"test_f1":0.89}',
                          'predictions.npz': b'predictions'}.items():
        (folder / name).write_bytes(content)
    return folder


def test_missing_required_output_prevents_backup_manifest(tmp_path):
    with pytest.raises(ValueError, match='missing required'):
        remote.backup_manifest(tmp_path)


def test_chunks_roundtrip_and_hash_bound_ack(tmp_path, monkeypatch):
    folder = completed_run(tmp_path)
    monkeypatch.setattr(remote, 'BACKUP_CHUNK_BYTES', 64)
    manifest = remote.backup_manifest(folder)
    sha = local.digest(manifest)
    assert not remote.backup_acknowledged(folder, sha)
    (folder / 'local_backup_verified.json').write_text(json.dumps({'manifest_sha256': 'wrong'}))
    assert not remote.backup_acknowledged(folder, sha)

    def transfer(session, source, destination, expected=None, size=None):
        source, destination = Path(source), Path(destination)
        assert local.digest(source) == expected
        if size is not None:
            assert source.stat().st_size == size
        shutil.copy2(source, destination)

    monkeypatch.setattr(local, 'download', transfer)
    dest = tmp_path / 'local' / 'C1_14'
    metrics = local.copy_run('fake', str(folder), dest, sha)
    assert metrics['test_f1'] == .89
    assert local.digest(dest / 'checkpoint.pt') == local.digest(folder / 'checkpoint.pt')
    assert not list((dest / 'backup_parts').iterdir())
    shutil.copy2(dest / 'local_backup_verified.json', folder / 'local_backup_verified.json')
    assert remote.backup_acknowledged(folder, sha)


def test_corrupted_download_is_not_accepted(tmp_path, monkeypatch):
    def fake_cli(args, timeout=120):
        Path(args[-1]).write_bytes(b'corrupt')
    monkeypatch.setattr(local, 'cli', fake_cli)
    target = tmp_path / 'checkpoint.pt'
    with pytest.raises(ValueError, match='SHA-256'):
        local.download('fake', '/remote/checkpoint.pt', target, expected='not-matching', size=7)
    assert not target.exists()


def test_unsafe_manifest_paths_rejected():
    for name in ('../checkpoint.pt', '/root/checkpoint.pt', 'a/../../b'):
        with pytest.raises(ValueError, match='Unsafe'):
            local.safe_name(name)


@pytest.mark.parametrize('seeds', [(13,), (14, 15)])
def test_completion_requires_exact_planned_backups(seeds):
    campaign = {'planned': [{'slot': c, 'seed': s} for s in seeds for c in ('C1', 'C2', 'C3')]}
    identifiers = local.planned_runs(campaign)
    backups = [{'run': name} for name in identifiers]
    assert local.all_backed_up(campaign, backups)
    assert not local.all_backed_up(campaign, backups[:-1])
    assert not local.all_backed_up(campaign, backups + [backups[0]])
    assert not local.all_backed_up(campaign, backups[:-1] + [{'run': 'C1_99'}])


def test_recovery_plan_rejects_duplicates_unknown_runs_and_empty():
    for runs in ([], [{'slot': 'C4', 'seed': 13}], [{'slot': 'C1', 'seed': 99}],
                 [{'slot': 'C1', 'seed': 13}] * 2):
        with pytest.raises(ValueError):
            local.planned_runs({'planned': runs})


def test_campaign_waits_for_backup_before_next_training(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(remote, 'verify', lambda root: None)
    monkeypatch.setattr(remote, 'require_hardness_gate', lambda *args: None)
    monkeypatch.setattr(sys, 'argv', ['campaign', '--root', str(tmp_path),
        '--base-assets', str(tmp_path), '--seeds', '14', '--require-local-backup'])

    def train(command, check):
        slot = command[command.index('--condition') + 1]
        events.append(('train', slot))
        folder = tmp_path / 'runs' / (slot + '_14')
        folder.mkdir(parents=True)
        for name, data in {'checkpoint.pt': b'weights', 'metrics.json': b'{}',
                           'eval_metrics.json': b'{"test_f1":0.9}', 'predictions.npz': b'scores'}.items():
            (folder / name).write_bytes(data)

    def wait(seconds):
        status = json.loads((tmp_path / 'campaign_status.json').read_text())
        assert status['status'] == 'awaiting_local_backup'
        slot = status['current']['slot']
        events.append(('backup_ack', slot))
        folder = tmp_path / 'runs' / (slot + '_14')
        local.save(folder / 'local_backup_verified.json', {
            'manifest_sha256': local.digest(folder / 'backup_manifest.json')})

    monkeypatch.setattr(remote.subprocess, 'run', train)
    monkeypatch.setattr(remote.time, 'sleep', wait)
    remote.main()
    assert events == [('train', 'C1'), ('backup_ack', 'C1'), ('train', 'C2'),
                      ('backup_ack', 'C2'), ('train', 'C3'), ('backup_ack', 'C3')]
    status = json.loads((tmp_path / 'campaign_status.json').read_text())
    assert status['status'] == 'complete'
    assert all(row['local_backup_verified'] for row in status['completed'])


def test_single_condition_does_not_authorize_or_train_other_slots(tmp_path, monkeypatch):
    authorized, trained = [], []
    monkeypatch.setattr(remote, 'verify', lambda root: None)
    monkeypatch.setattr(remote, 'require_hardness_gate', lambda root, slot, seed: authorized.append((slot, seed)))
    monkeypatch.setattr(sys, 'argv', ['campaign', '--root', str(tmp_path),
        '--base-assets', str(tmp_path), '--seeds', '13', '--conditions', 'C3', 'C3'])

    def train(command, check):
        slot = command[command.index('--condition') + 1]
        trained.append(slot)
        folder = tmp_path / 'runs' / (slot + '_13')
        folder.mkdir(parents=True)
        (folder / 'eval_metrics.json').write_text('{"test_f1":0.9}')
    monkeypatch.setattr(remote.subprocess, 'run', train)
    remote.main()
    status = json.loads((tmp_path / 'campaign_status.json').read_text())
    assert authorized == [('C3', 13)]
    assert trained == ['C3']
    assert [(r['slot'], r['seed']) for r in status['planned']] == [('C3', 13)]
    assert status['status'] == 'complete'


def test_release_happens_only_after_single_run_local_backup(tmp_path, monkeypatch):
    from argparse import Namespace
    events = []
    run = {'slot': 'C3', 'seed': 13}
    waiting = {'status': 'awaiting_local_backup', 'planned': [run], 'current': run,
               'backup_manifest_sha256': 'verified-manifest'}
    complete = {'status': 'complete', 'planned': [run], 'current': None}
    snapshots = iter([{'campaign': waiting, 'process_alive': True},
                      {'campaign': complete, 'process_alive': False}])
    def action(*args, **kwargs):
        if len(args) > 2 and args[2] == 'ack':
            events.append('ack')
            return {}
        return next(snapshots)
    def copy(*args):
        events.append('verified-copy')
        return {'test_f1': .9}
    def cli(command, timeout):
        assert events == ['verified-copy', 'ack']
        state = json.loads((tmp_path / 'supervisor_status.json').read_text())
        assert state['status'] == 'complete'
        assert state['backed_up'][0]['run'] == 'C3_13'
        events.append('stop')
    monkeypatch.setattr(local, 'action', action)
    monkeypatch.setattr(local, 'copy_run', copy)
    monkeypatch.setattr(local, 'cli', cli)
    monkeypatch.setattr(local.time, 'sleep', lambda n: None)
    local.supervise(Namespace(out=tmp_path, session='test', root='/test', release_on_complete=True))
    assert events == ['verified-copy', 'ack', 'stop']
