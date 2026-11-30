import json
import numpy as np
import pytest

from embeded import meaning_filter as M
from scripts import run_contamination_campaign as R


def vectors():
    # anchor / positive / above threshold / legal / exact threshold / legal
    return np.array([[1,0],[1,0],[.9,.1],[.2,.8],[.5,.5],[-.1,.9]],dtype=np.float32)


def test_filter_rejects_equal_cutoff_known_clones_and_self_and_reports_padding():
    chosen,stats=M.select_negatives(0,1,[0,1,2,4,3],list(range(6)),{1},vectors(),.5,k=2)
    assert chosen==[3,5]
    assert stats['ranked_teacher_rejected']==2
    assert stats['padding_selected']==1


def test_no_relaxation_when_supply_short():
    with pytest.raises(ValueError,match='no cutoff relaxation'):
        M.select_negatives(0,1,[2,4],[0,1,2,4],{1},vectors(),.5,k=2)


def test_candidates_must_belong_to_corpus_and_unique():
    chosen,_=M.select_negatives(0,1,[3,3,5],[5],set(),vectors(),.5,k=1)
    assert chosen==[5]


def test_known_clone_excluded_even_with_low_teacher_score():
    chosen,_=M.select_negatives(0,1,[3,5],[3,5],{3},vectors(),.5,k=1)
    assert chosen==[5]


def test_nonfinite_threshold_rejected():
    with pytest.raises(ValueError,match='Nonfinite'):
        M.select_negatives(0,1,[],[],set(),vectors(),float('nan'))


def test_exact_two_run_scope_and_routing(tmp_path):
    assert [r['id'] for r in M.plan()]==['bm25_c1filter_seed13','semantic_c1filter_seed13']
    assert {r['seed'] for r in M.plan()}=={13}
    (tmp_path/'protocol.json').write_text(json.dumps({'experiment':M.VERSION}))
    assert R.experiment(tmp_path) is M


def test_meaning_controller_backup_gate_and_only_two_runs(tmp_path,monkeypatch):
    from embeded.tests.test_contamination_campaign import setup_controller
    events=setup_controller(tmp_path,monkeypatch)
    monkeypatch.setattr(R,'experiment',lambda root:M)
    monkeypatch.setattr(M,'verify',lambda root:{'plan':M.plan()})
    R.control(tmp_path)
    state=json.loads((tmp_path/'campaign_status.json').read_text())
    assert state['status']=='complete' and state['runtime_released']
    assert len(state['completed'])==2
    assert sum(v[0]=='new' for v in events if isinstance(v,tuple))==2


def test_meaning_failed_backup_keeps_runtime_and_does_not_start_second(tmp_path,monkeypatch):
    from embeded.tests.test_contamination_campaign import setup_controller
    events=setup_controller(tmp_path,monkeypatch,fail=True)
    monkeypatch.setattr(R,'experiment',lambda root:M)
    monkeypatch.setattr(M,'verify',lambda root:{'plan':M.plan()})
    with pytest.raises(RuntimeError,match='backup failure'):
        R.control(tmp_path)
    assert not any(v[0] in ('ack','stop') for v in events)


def test_teacher_source_hash_checked_before_extracting(tmp_path,monkeypatch):
    from scripts import prepare_meaning_teacher as T
    monkeypatch.setattr(T,'REMOTE',tmp_path/'remote')
    (tmp_path/'embeded_meaning_teacher_source.zip').write_bytes(b'wrong archive')
    monkeypatch.setenv('EMBEDED_TEACHER_ACTION',json.dumps({'action':'launch','source_sha256':'wrong'}))
    with pytest.raises(ValueError,match='Source hash'):
        T.remote_action()
    assert not (tmp_path/'remote').exists()


def test_teacher_weight_chunk_hash_checked_before_execution(tmp_path,monkeypatch):
    import hashlib
    import zipfile
    from scripts import prepare_meaning_teacher as T
    monkeypatch.setattr(T,'REMOTE',tmp_path/'remote')
    files={'input.json':json.dumps({'teacher_sha256':'unused',
           'chunks':[{'name':'teacher.part0000','sha256':'wrong','bytes':3}]}).encode()}
    archive=tmp_path/'embeded_meaning_teacher_source.zip'
    with zipfile.ZipFile(archive,'x') as z:
        for n,b in files.items(): z.writestr(n,b)
        z.writestr('source_manifest.json',json.dumps({n:hashlib.sha256(b).hexdigest() for n,b in files.items()}))
    (tmp_path/'teacher.part0000').write_bytes(b'abc')
    monkeypatch.setenv('EMBEDED_TEACHER_ACTION',json.dumps({'action':'launch','source_sha256':T.digest(archive)}))
    monkeypatch.setattr(T.subprocess,'run',lambda *a,**k:pytest.fail('Must not execute corrupt checkpoint'))
    with pytest.raises(ValueError,match='Teacher chunk changed'):
        T.remote_action()


def test_teacher_cannot_reuse_missing_preallocated_session(tmp_path,monkeypatch):
    from scripts import prepare_meaning_teacher as T
    from scripts import labelled_recovery as L
    calls=[]
    def cli(args,timeout):
        calls.append(args)
        return 'No active sessions found on server.'
    monkeypatch.setattr(L,'cli',cli)
    with pytest.raises(ValueError,match='preallocated teacher session missing'):
        T.control(tmp_path/'new_cache',preallocated=True)
    assert calls==[['sessions']]


def test_semantic_recovery_cannot_retrain_bm25(tmp_path,monkeypatch):
    from scripts.labelled_recovery import save
    monkeypatch.setattr(R,'helpers',lambda:(None,lambda p:'frozen',None,None))
    save(tmp_path/'recovery_scope.json',{'allowed_new_runs':['semantic_c1filter_seed13'],
        'freeze_sha256':'frozen','preserved_bm25_manifest_sha256':'saved'})
    with pytest.raises(ValueError,match='BM25 must be preserved'):
        R.verify_recovery_scope(tmp_path,[],M)
    R.verify_recovery_scope(tmp_path,[{'id':'bm25_c1filter_seed13','manifest_sha256':'saved'}],M)
    with pytest.raises(ValueError,match='scope'):
        R.verify_recovery_scope(tmp_path,[{'id':'bm25_c1filter_seed13','manifest_sha256':'saved'}],R.experiment(tmp_path))


def test_remote_recovery_rejects_bm25_and_changed_freeze(tmp_path):
    import hashlib
    (tmp_path/'freeze.json').write_bytes(b'frozen')
    (tmp_path/'recovery_scope.json').write_text(json.dumps({'allowed_new_runs':['semantic_c1filter_seed13'],
        'freeze_sha256':hashlib.sha256(b'frozen').hexdigest()}))
    R.require_remote_recovery_run(tmp_path,'semantic_c1filter_seed13')
    with pytest.raises(ValueError,match='Only frozen Semantic'):
        R.require_remote_recovery_run(tmp_path,'bm25_c1filter_seed13')
    (tmp_path/'freeze.json').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Only frozen Semantic'):
        R.require_remote_recovery_run(tmp_path,'semantic_c1filter_seed13')
