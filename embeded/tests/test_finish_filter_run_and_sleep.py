import json
from types import SimpleNamespace

import pytest

from scripts import finish_filter_run_and_sleep as S


def test_next_allocation_is_blocked_before_any_external_call():
    calls = []
    with pytest.raises(S.CurrentRunFinished):
        S.scoped_cli(lambda *a, **k: calls.append(a), 'target', ['new', '--session', 'next'])
    assert not calls


def test_wrong_runtime_cannot_be_stopped():
    with pytest.raises(AssertionError):
        S.scoped_cli(lambda *a, **k: pytest.fail('Should not call CLI'),
                     'target', ['stop', '--session', 'unrelated'])


def test_backup_must_be_recorded_complete_before_sleep(tmp_path):
    with pytest.raises(AssertionError, match='not recorded complete'):
        S.verified_target(tmp_path, {'completed': []}, {'config': {'id': 'semantic_j40_h10'}})


def test_checkpoint_hash_mismatch_blocks_sleep(tmp_path):
    cfg = {'id': 'semantic_j40_h10', 'slot': 'C3'}
    folder = tmp_path / 'results' / cfg['id'] / 'runs/C3_13'
    folder.mkdir(parents=True)
    files = {}
    for name in ('checkpoint.pt', 'predictions.npz', 'validation_summary.json'):
        p = folder / name
        p.write_bytes(b'unit-test')
        files[name] = {'bytes': p.stat().st_size, 'sha256': S.digest(p)}
    S.save(folder / 'backup_manifest.json', {'files': files})
    sha = S.digest(folder / 'backup_manifest.json')
    S.save(folder / 'local_backup_verified.json', {'manifest_sha256': sha})
    state = {'completed': [{'id': cfg['id'], 'manifest_sha256': sha}]}
    assert S.verified_target(tmp_path, state, {'config': cfg}) == state['completed'][0]
    (folder / 'checkpoint.pt').write_bytes(b'bad')
    with pytest.raises(AssertionError):
        S.verified_target(tmp_path, state, {'config': cfg})


def test_sleep_only_after_current_backup_and_runtime_release(tmp_path, monkeypatch):
    cfg = {'id': 'semantic_j40_h10', 'slot': 'C3'}
    intent = {'status': 'armed', 'config': cfg, 'session': 'target'}
    state = {'current': cfg, 'session': 'target', 'remote_started': True, 'completed': []}
    S.save(tmp_path / 'sleep_after_current.json', intent)
    S.save(tmp_path / 'campaign_status.json', state)
    events = []
    def cli(args, timeout=120):
        events.append(args[0])
        return ''
    def control(root, resume):
        assert resume
        state['completed'].append({'id': cfg['id'], 'manifest_sha256': 'mock-verified'})
        S.save(root / 'campaign_status.json', state)
        S.R.cli(['stop', '--session', 'target'])
        S.R.cli(['new', '--session', 'must-not-start'])
    def run(args, **kwargs):
        if args[0] == 'systemd-inhibit':
            return SimpleNamespace(stdout='[]', returncode=0)
        if args[0] == 'busctl':
            return SimpleNamespace(stdout='s "yes"', returncode=0)
        if args[0] == 'systemctl':
            assert 'stop' in events and 'new' not in events
            assert json.loads((tmp_path / 'campaign_status.json').read_text())['runtime_released']
            events.append('suspend')
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(S.R, 'cli', cli)
    monkeypatch.setattr(S.R, 'control', control)
    monkeypatch.setattr(S, 'verified_target', lambda *a: state['completed'][0])
    monkeypatch.setattr(S.subprocess, 'run', run)
    S.finish(tmp_path)
    assert events == ['stop', 'sessions', 'suspend']
    assert json.loads((tmp_path / 'campaign_status.json').read_text())['status'] == 'stopped_by_user'


def test_transfer_failure_never_suspends(tmp_path, monkeypatch):
    cfg = {'id': 'semantic_j40_h10'}
    S.save(tmp_path / 'sleep_after_current.json', {'status': 'armed', 'config': cfg, 'session': 'target'})
    S.save(tmp_path / 'campaign_status.json', {'current': cfg, 'session': 'target', 'remote_started': True})
    def fail(*a, **k):
        raise RuntimeError('Simulated transfer failure')
    monkeypatch.setattr(S.R, 'control', fail)
    monkeypatch.setattr(S.subprocess, 'run', lambda *a, **k: pytest.fail('Must not suspend'))
    with pytest.raises(RuntimeError):
        S.finish(tmp_path)
    assert json.loads((tmp_path / 'sleep_after_current.json').read_text())['status'] == 'needs_attention'
