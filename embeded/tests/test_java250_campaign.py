import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_java250_campaign as R


def test_child_cannot_reenter_control_packet(monkeypatch):
    monkeypatch.setenv('EMBEDED_JAVA250_ACTION','{"action":"launch"}')
    assert 'EMBEDED_JAVA250_ACTION' not in R.child_env()
    assert R.child_env()['OPENBLAS_NUM_THREADS']=='1'


def test_only_launch_has_long_transport_budget(monkeypatch):
    calls=[]
    def cli(args,timeout):
        calls.append((args,timeout)); return R.MARKER+'{}'
    monkeypatch.setattr(R,'helpers',lambda:(cli,None,None,None,None))
    for action in ('launch','snapshot','inputs_ack','run_ack'):
        R.packet('fake',action)
        args,timeout=calls[-1]
        assert timeout==(330 if action=='launch' else 60)
        assert args[args.index('--timeout')+1]==('300' if action=='launch' else '30')


def setup_control(tmp_path,monkeypatch,fail_copy=False,omit_last=False):
    from scripts.labelled_recovery import save
    events=[]
    save(tmp_path/'campaign_status.json',{'status':'launch_requested','session':'fake',
        'completed':[],'bundle_sha256':'fake'})
    monkeypatch.setattr(R.time,'sleep',lambda *a:None)
    monkeypatch.setattr(R,'capacity',lambda *a:None)
    monkeypatch.setattr(R,'recover_inputs',lambda *a:events.append('inputs_copied'))
    jobs=[{'status':'awaiting_input_backup','input_manifest_sha256':'inputs'}]
    jobs.extend({'status':'awaiting_local_backup','current':c,'manifest_sha256':c} for c in
                (['C1','C2'] if omit_last else ['C1','C2','C3']))
    jobs.append({'status':'complete','reference_files':{'eval_metrics.json':{'sha256':'ref','bytes':1}}})
    jobs=iter(jobs)
    def cli(args,timeout):
        events.append(args[0])
        return 'Session READY.' if args[0]=='new' else ''
    def packet(session,action='snapshot',**extra):
        if action=='snapshot':
            return {'job':next(jobs),'process_alive':True}
        events.append((action,extra))
        return {'launched':True}
    def copy(session,remote,local,sha):
        events.append(('copy',sha))
        if fail_copy:
            raise RuntimeError('simulated transfer failure')
        return {'test_f1':.5}
    def download(session,remote,local,sha,size):
        events.append('reference_copied')
        local.write_text(json.dumps({'test_f1':.5}))
    monkeypatch.setattr(R,'packet',packet)
    monkeypatch.setattr(R,'helpers',lambda:(cli,lambda p:'fake',save,download,copy))
    return events


def test_input_and_each_model_backup_before_ack_and_stop(tmp_path,monkeypatch):
    events=setup_control(tmp_path,monkeypatch)
    R.control(tmp_path)
    state=json.loads((tmp_path/'campaign_status.json').read_text())
    assert state['status']=='complete' and state['runtime_released']
    assert len(state['completed'])==3
    assert events.index('inputs_copied')<next(i for i,v in enumerate(events) if isinstance(v,tuple) and v[0]=='inputs_ack')
    for c in ('C1','C2','C3'):
        copied=events.index(('copy',c))
        ack=next(i for i,v in enumerate(events) if isinstance(v,tuple) and v[0]=='run_ack' and v[1]['condition']==c)
        assert copied<ack<events.index('stop')
    assert events.index('reference_copied')<events.index('stop')
    assert events.count('new')==1


def test_failed_backup_keeps_runtime_and_does_not_ack_or_retrain(tmp_path,monkeypatch):
    events=setup_control(tmp_path,monkeypatch,fail_copy=True)
    with pytest.raises(RuntimeError,match='transfer failure'):
        R.control(tmp_path)
    state=json.loads((tmp_path/'campaign_status.json').read_text())
    assert state['status']=='needs_attention'
    assert 'stop' not in events and events.count('new')==1
    assert not any(isinstance(v,tuple) and v[0]=='run_ack' for v in events)


def test_missing_final_backup_cannot_release_runtime(tmp_path,monkeypatch):
    events=setup_control(tmp_path,monkeypatch,omit_last=True)
    with pytest.raises(ValueError,match='Missing verified'):
        R.control(tmp_path)
    assert 'stop' not in events
    assert json.loads((tmp_path/'campaign_status.json').read_text())['status']=='needs_attention'


def test_ack_rejects_wrong_condition_before_writing(tmp_path,monkeypatch):
    from scripts.labelled_recovery import save
    monkeypatch.setattr(R,'REMOTE',tmp_path)
    save(tmp_path/'job_status.json',{'status':'awaiting_local_backup','current':'C1','manifest_sha256':'C1'})
    monkeypatch.setenv('EMBEDED_JAVA250_ACTION',json.dumps({'action':'run_ack','condition':'C2','sha256':'C1'}))
    with pytest.raises(ValueError,match='acknowledgment mismatch'):
        R.remote_packet()
    assert not (tmp_path/'inputs/runs/C2_13/local_backup_verified.json').exists()


def test_low_disk_blocks_before_allocating(tmp_path,monkeypatch):
    monkeypatch.setattr(R.shutil,'disk_usage',lambda p:SimpleNamespace(free=1024))
    with pytest.raises(RuntimeError,match='capacity'):
        R.capacity(tmp_path,3)


def test_existing_campaign_cannot_launch_twice(tmp_path):
    (tmp_path/'campaign_status.json').write_text('{}')
    with pytest.raises(ValueError,match='already exists'):
        R.launch(tmp_path)


def test_recovery_can_only_train_missing_semantic_seed13():
    assert R.recovery_conditions({'allowed_conditions':['C3'],'seed':13})==['C3']
    for scope in ({'allowed_conditions':['C1','C2','C3'],'seed':13},
                  {'allowed_conditions':['C3'],'seed':14}, {'allowed_conditions':['C2'],'seed':13}):
        with pytest.raises(ValueError,match='Semantic seed13'):
            R.recovery_conditions(scope)


def test_recovery_upload_is_chunked_and_hash_bound(tmp_path,monkeypatch):
    from scripts.labelled_recovery import digest
    (tmp_path/'recovery_scope.json').write_text('{}')
    (tmp_path/'execution_source.zip').write_bytes(b'0123456789')
    monkeypatch.setattr(R,'CHUNK',4)
    uploaded=[]
    def cli(args,timeout): uploaded.append(args)
    monkeypatch.setattr(R,'helpers',lambda:(cli,digest,None,None,None))
    def packet(session,action,**kw):
        assert action=='assemble_upload'
        assert [v['bytes'] for v in kw['chunks']]==[4,4,2]
        assert kw['sha256']==digest(tmp_path/'execution_source.zip')
        return {'assembled':True}
    monkeypatch.setattr(R,'packet',packet)
    R.upload_bundle('fake',tmp_path)
    assert len(uploaded)==3
