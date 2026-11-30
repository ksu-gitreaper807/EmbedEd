import json
from types import SimpleNamespace

import pytest

from embeded import contamination as C
from scripts import run_contamination_campaign as R


def test_control_environment_does_not_recurse(monkeypatch):
    monkeypatch.setenv('EMBEDED_CONTAMINATION_ACTION','{"action":"start"}')
    assert 'EMBEDED_CONTAMINATION_ACTION' not in R.environment()


def test_timeout_scope_and_actual_training_seed(monkeypatch):
    calls=[]
    def cli(args,timeout): calls.append((args,timeout));return R.MARKER+'{}'
    monkeypatch.setattr(R,'helpers',lambda:(cli,None,None,None))
    cfg=C.plan()[5]
    assert cfg['seed']==14
    for op in ('prepare','start','snapshot','ack'):
        R.packet('fake',cfg,op)
        args,timeout=calls[-1]
        assert timeout==(330 if op=='prepare' else 60)
        assert args[args.index('--timeout')+1]==('300' if op=='prepare' else '30')
        assert json.loads(args[args.index('--env')+1].split('=',1)[1])['id']==cfg['id']


def setup_controller(tmp_path,monkeypatch,fail=False):
    from scripts.labelled_recovery import save
    events=[];current={}
    save(tmp_path/'campaign_status.json',{'status':'launch_requested','completed':[],'bundle_sha256':'fake'})
    monkeypatch.setattr(C,'verify',lambda *a:{'plan':C.plan()})
    monkeypatch.setattr(R,'capacity',lambda *a:None)
    monkeypatch.setattr(R.time,'sleep',lambda *a:None)
    monkeypatch.setattr(R,'finalize',lambda *a:events.append('finalize'))
    def cli(args,timeout):
        if args[0]=='new':
            if events: assert events[-1][0]=='stop'
            current.update(session=args[2],snap=0)
        if args[0]=='stop': assert events[-1][0]=='ack'
        events.append((args[0],args[2] if len(args)>2 else None))
        return 'Session READY.' if args[0]=='new' else ''
    def packet(session,cfg,action='snapshot',**extra):
        if action=='snapshot':
            current['snap']+=1
            return {'job':{'status':'awaiting_local_backup' if current['snap']==1 else 'complete',
                'config':cfg,'manifest_sha256':cfg['id']},'process_alive':True}
        if action=='ack':
            assert events[-1]==('copy',cfg['id'])
            events.append(('ack',cfg['id']))
        return {'ready':True}
    def copy(session,remote,local,sha):
        events.append(('copy',sha))
        if fail: raise RuntimeError('simulated backup failure')
        assert f"C1_{current['session'].split('seed')[-1]}" in str(local)
        return {'test_f1':.5}
    monkeypatch.setattr(R,'packet',packet)
    monkeypatch.setattr(R,'helpers',lambda:(cli,lambda p:'fake',save,copy))
    return events


def test_all_twelve_backup_before_ack_release_and_next_allocation(tmp_path,monkeypatch):
    events=setup_controller(tmp_path,monkeypatch)
    R.control(tmp_path)
    state=json.loads((tmp_path/'campaign_status.json').read_text())
    assert state['status']=='complete' and state['runtime_released']
    assert [r['id'] for r in state['completed']]==[r['id'] for r in C.plan()]
    assert sum(v[0]=='new' for v in events if isinstance(v,tuple))==12
    assert sum(v[0]=='stop' for v in events if isinstance(v,tuple))==12
    assert events[-1]=='finalize'


def test_failed_transfer_never_ack_release_or_start_next(tmp_path,monkeypatch):
    events=setup_controller(tmp_path,monkeypatch,fail=True)
    with pytest.raises(RuntimeError,match='backup failure'): R.control(tmp_path)
    assert not any(v[0] in ('ack','stop') for v in events)
    assert sum(v[0]=='new' for v in events)==1
    assert json.loads((tmp_path/'campaign_status.json').read_text())['status']=='needs_attention'


def test_low_space_blocks_allocation(tmp_path,monkeypatch):
    monkeypatch.setattr(R.shutil,'disk_usage',lambda p:SimpleNamespace(free=1024))
    with pytest.raises(RuntimeError,match='capacity'): R.capacity(tmp_path,12)


def test_duplicate_launch_refused_before_allocating(tmp_path):
    (tmp_path/'campaign_status.json').write_text('{}')
    with pytest.raises(ValueError,match='exists'): R.launch(tmp_path)


def test_finalization_requires_all_twelve(tmp_path):
    with pytest.raises(ValueError,match='12 backups'): R.finalize(tmp_path,{'completed':[]})


def test_remote_ack_wrong_config_rejected(tmp_path,monkeypatch):
    from scripts.labelled_recovery import save
    monkeypatch.setattr(R,'REMOTE',tmp_path)
    cfg=C.plan()[0]
    save(tmp_path/'job_status.json',{'status':'awaiting_local_backup','config':C.plan()[1]})
    monkeypatch.setenv('EMBEDED_CONTAMINATION_ACTION',json.dumps({'action':'ack','id':cfg['id'],'sha256':'fake'}))
    with pytest.raises(ValueError,match='acknowledgment'): R.remote_packet()


def test_cross_method_plan_is_twelve_models_at_seed13_only():
    from embeded import contamination_methods as M
    p=M.plan()
    assert len(p)==len({r['id'] for r in p})==12
    assert {r['seed'] for r in p}=={13}
    assert {(r['method'],r['dose']) for r in p}=={(m,d) for m in M.METHODS for d in M.DOSES}


def test_runner_routes_versions_without_breaking_old_worker(tmp_path):
    from embeded import contamination_methods as M
    assert R.experiment(tmp_path) is C
    (tmp_path/'protocol.json').write_text(json.dumps({'experiment':M.VERSION}))
    assert R.experiment(tmp_path) is M
    assert R.config_name(C,C.plan()[0])=='noise00'
    assert R.config_name(M,M.plan()[4])=='bm25_noise00'
