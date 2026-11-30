import json
from pathlib import Path

import numpy as np
import pytest

from embeded import filter_sweep as F, evaluate as EV
from scripts import run_filter_sweep as R


def test_remote_control_environment_cannot_recurse_into_worker(monkeypatch):
    monkeypatch.setenv('EMBEDED_FILTER_PACKET', '{"action":"start"}')
    assert 'EMBEDED_FILTER_PACKET' not in R.child_environment()
    assert 'EMBEDED_FILTER_PACKET' in R.os.environ


def test_only_preparation_gets_longer_transport_wait(monkeypatch):
    calls = []
    def cli(args, timeout):
        calls.append((args, timeout))
        return R.MARKER + '{}'
    monkeypatch.setattr(R, 'cli', cli)
    for operation, remote_wait, local_wait in (('prepare', '300', 330),
                                               ('snapshot', '30', 60), ('ack', '30', 60)):
        assert R.packet('unit-test-session', F.grid()[0], operation) == {}
        args, timeout = calls[-1]
        assert args[args.index('--timeout') + 1] == remote_wait
        assert timeout == local_wait


def test_finalize_locks_validation_before_any_test_metric(tmp_path, monkeypatch):
    configs = F.grid()
    for cfg in configs:
        folder = tmp_path / 'results' / cfg['id'] / 'runs' / f"{cfg['slot']}_13"
        folder.mkdir(parents=True)
        F.save(folder / 'validation_summary.json', {'threshold': .5,
            'valid': {'tp': 2, 'fp': 0, 'fn': 0, 'f1': 1.0}, 'valid_map_at_r': 1.0})
        np.savez_compressed(folder / 'predictions.npz', threshold=np.float64(.5),
                            test_scores=np.array([.9, .1, .8], dtype=np.float32),
                            test_labels=np.array([1, 0, 1], dtype=np.int8))
        F.save(folder / 'backup_manifest.json', {'files': {
            n: {'sha256': R.digest(folder / n)} for n in ('validation_summary.json', 'predictions.npz')}})
        F.save(folder / 'local_backup_verified.json', {'manifest_sha256': R.digest(folder / 'backup_manifest.json')})
    original = EV.precision_recall_f1
    calls = []
    def test_metric(*args):
        assert (tmp_path / 'winner_lock.json').is_file()
        calls.append(1)
        return original(*args)
    monkeypatch.setattr(EV, 'precision_recall_f1', test_metric)
    R.finalize(tmp_path, configs)
    lock = json.loads((tmp_path / 'winner_lock.json').read_text())
    assert lock['winners'] == {s: s + '_j30_h00' for s in F.STRATEGIES}
    assert len(calls) == 27
    assert len(json.loads((tmp_path / 'results.json').read_text())['results']) == 27


def test_all_27_jobs_back_up_before_release_and_next_allocation(tmp_path, monkeypatch):
    configs = F.grid()
    (tmp_path / 'freeze.json').write_text('{}')
    bundle = tmp_path / 'source.zip'
    bundle.write_bytes(b'unit test source, never uploaded')
    monkeypatch.setattr(F, 'verify', lambda root: {'configs': configs})
    monkeypatch.setattr(R, 'make_bundle', lambda root, repo: bundle)
    monkeypatch.setattr(R.time, 'sleep', lambda seconds: None)
    events, acknowledged = [], set()
    current = {'cfg': None}
    def cli(args, timeout):
        operation = args[0]
        if operation == 'new':
            if events:
                assert events[-1][0] == 'stop'
            events.append(('new', args[2]))
            return '[colab] Session READY.'
        if operation == 'stop':
            assert events[-1][0] == 'ack'
            state = json.loads((tmp_path / 'campaign_status.json').read_text())
            assert state['backup_verified'] is True
            events.append(('stop', args[2]))
        return ''
    def packet(session, cfg, operation='snapshot', **kwargs):
        current['cfg'] = cfg
        if operation == 'prepare':
            return {'runtime': {'gpu': 'T4'}}
        if operation == 'start':
            return {}
        if operation == 'ack':
            assert events[-1] == ('copy', cfg['id'])
            events.append(('ack', cfg['id']))
            acknowledged.add(cfg['id'])
        return {'job': {'status': 'complete' if cfg['id'] in acknowledged else 'awaiting_local_backup',
                        'manifest_sha256': 'unit-test-manifest'}, 'process_alive': True}
    def copy_run(session, remote, folder, sha):
        cfg = current['cfg']
        events.append(('copy', cfg['id']))
        return {'valid': {'f1': .8}}
    monkeypatch.setattr(R, 'cli', cli)
    monkeypatch.setattr(R, 'packet', packet)
    monkeypatch.setattr(R, 'copy_run', copy_run)
    monkeypatch.setattr(R, 'finalize', lambda root, configs: None)
    R.control(tmp_path)
    state = json.loads((tmp_path / 'campaign_status.json').read_text())
    assert state['status'] == 'complete'
    assert len(state['completed']) == 27
    assert {r['seed'] for r in state['planned']} == {13}
    assert [e[0] for e in events] == ['new', 'copy', 'ack', 'stop'] * 27


def test_failed_allocation_pauses_without_retraining(tmp_path, monkeypatch):
    (tmp_path / 'freeze.json').write_text('{}')
    bundle = tmp_path / 'source.zip'
    bundle.write_bytes(b'unit test')
    monkeypatch.setattr(F, 'verify', lambda root: {'configs': F.grid()})
    monkeypatch.setattr(R, 'make_bundle', lambda *args: bundle)
    calls = []
    def fail(args, timeout):
        calls.append(args[0])
        raise RuntimeError('Simulated allocation failure')
    monkeypatch.setattr(R, 'cli', fail)
    with pytest.raises(RuntimeError):
        R.control(tmp_path)
    state = json.loads((tmp_path / 'campaign_status.json').read_text())
    assert state['status'] == 'needs_attention'
    assert not state['completed']
    assert calls == ['new']


def test_remote_packet_rejects_path_injection_before_importing_repo(monkeypatch):
    monkeypatch.setenv('EMBEDED_FILTER_PACKET', '{"config":"../../bad","action":"prepare"}')
    with pytest.raises(ValueError, match='Unapproved'):
        R.remote_packet()
