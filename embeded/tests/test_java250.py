import hashlib
import io
import json
import tarfile

import numpy as np
import pytest

from embeded import java250 as J


def program(problem, submission, text):
    return {'problem_id': problem, 'submission_id': submission, 'text': text,
            'normalized_sha256': J.normalized_hash(text)}


def test_normalization_preserves_literals_identifiers_and_token_boundaries():
    h = J.normalized_hash
    assert h('int a=1; // hello\n') == h(' /* hi */ int  a = 1 ;')
    assert h('int a=1;') != h('int a=2;')
    assert h('int a;') != h('inta;')
    assert h('String x="//not comment";') != h('String x="";')
    assert h('int a;') != h('int b;')


def test_cross_problem_duplicates_removed_and_within_problem_keeps_lowest_id():
    values = [program('p1','s2','int a=1;'), program('p1','s1','int a = 1;'),
              program('p2','s3','int b=2;'), program('p3','s4','int b = 2;')]
    kept, removed = J.deduplicate(values)
    assert [(p['problem_id'],p['submission_id']) for p in kept] == [('p1','s1')]
    assert len(removed) == 3
    assert sum(p['reason']=='same_normalized_program_across_problems' for p in removed)==2


def test_problem_split_is_disjoint_reproducible_and_not_training_seed():
    ids = [f'p{i:05d}' for i in range(250)]
    splits = J.problem_splits(ids)
    assert splits == J.problem_splits(reversed(ids))
    assert {k:len(v) for k,v in splits.items()} == {'train':125,'valid':62,'test':63}
    assert len(set(sum(splits.values(), []))) == 250
    assert J.SPLIT_SEED != J.SEED


def test_anchor_stream_is_balanced_unique_and_positive_only():
    groups = {f'p{i}':list(range(i*20,(i+1)*20)) for i in range(125)}
    rows = J.anchor_stream(groups)
    assert rows == J.anchor_stream(groups)
    assert len(rows)==len({a for a,_ in rows})==1600
    assert all(a!=p and a//20==p//20 for a,p in rows)


def test_eval_pairs_are_unique_balanced_problem_labels():
    groups={'p1':list(range(30)),'p2':list(range(30,60)),'p3':list(range(60,90))}
    rows=J.evaluation_pairs(groups, count=200)
    assert rows==J.evaluation_pairs(groups,count=200)
    assert len(rows)==len({(a,b) for a,b,_ in rows})==200
    assert sum(y for _,_,y in rows)==100
    assert all(a<b and y==int(a//30==b//30) for a,b,y in rows)


def test_eval_fails_instead_of_silently_repeating_pairs():
    with pytest.raises(ValueError):
        J.evaluation_pairs({'p1':[0,1],'p2':[2,3]},count=100)


def test_sparse_bm25_matches_original_scores_and_tie_breaks():
    from embeded.mining.bm25_index import BM25Index
    texts=['public int add(int a,int b){return a+b;}',
           'public int add(int x,int y){return x+y;}',
           'String read(){return "x";}', 'void empty(){}',
           'int max(int a,int b){return Math.max(a,b);}', 'void empty(){}']
    original, sparse=BM25Index(texts),J.TrainingBM25(texts)
    for i in range(len(texts)):
        a=original.topk_candidates(i,list(range(len(texts))),5)
        b=sparse.topk_candidates(i,list(range(len(texts))),5)
        assert [p[0] for p in a]==[p[0] for p in b]
        np.testing.assert_allclose([p[1] for p in a],[p[1] for p in b],atol=1e-12,rtol=1e-12)


def test_source_tar_cannot_extract_traversal(tmp_path):
    path=tmp_path/'bad.tar.gz'
    with tarfile.open(path,'w:gz') as tar:
        item=tarfile.TarInfo('../escape.java'); item.size=1
        tar.addfile(item,io.BytesIO(b'x'))
    with pytest.raises(ValueError,match='Unexpected'):
        J.read_archive(path)
    assert not (tmp_path.parent/'escape.java').exists()


def test_foreign_training_seed_protocol_rejected(tmp_path):
    J.save(tmp_path/'dataset_protocol.json',{'training_seeds':[14], 'training_recipe':J.RECIPE,
        'conditions':J.NAMES,'eval_pairs_per_split':J.EVAL_PAIRS})
    names=('fragments.jsonl','anchor_stream.json','pairs_train.tsv','pairs_valid.tsv','pairs_test.tsv',
           'deduplication.json','precleanup_token_profile.json','truncation_profile.json')
    for name in names:
        (tmp_path/name).write_text('{}')
    J.save(tmp_path/'dataset_freeze.json',{'experiment':J.VERSION,
        'sha256':{p.name:J.digest(p) for p in tmp_path.iterdir()}})
    with pytest.raises(ValueError,match='approved pilot'):
        J.verify_dataset(tmp_path)


def test_evaluation_uses_validation_threshold_and_persists_replay(tmp_path,monkeypatch):
    from embeded import settings as S, evaluate as EV
    monkeypatch.setattr(S,'ARTIFACTS',tmp_path)
    (tmp_path/'fragments.jsonl').write_text(''.join(json.dumps({'idx':i,'text':str(i)})+'\n' for i in range(4)))
    (tmp_path/'pairs_valid.tsv').write_text('0 1 1\n0 2 0\n1 2 1\n2 3 0\n')
    (tmp_path/'pairs_test.tsv').write_text('0 1 1\n0 2 0\n1 2 0\n2 3 1\n')
    monkeypatch.setattr(EV,'default_embed_fn',lambda *a,**k:(lambda texts:np.eye(4), 'test','fake'))
    scores=iter([np.array([.9,.9,.8,.1],dtype=np.float32),np.array([.9,.7,.8,.2],dtype=np.float32)])
    monkeypatch.setattr(EV,'pair_cosines',lambda *a:next(scores))
    out=tmp_path/'out'; out.mkdir()
    m=J.evaluate('C1',out)
    assert m['threshold']==float(np.float32(.8))
    assert m['test_f1']==.5
    with np.load(out/'predictions.npz') as saved:
        assert float(saved['threshold'])==m['threshold']
        assert saved['threshold'].dtype==np.float64
        assert EV.precision_recall_f1(saved['test_scores'],saved['test_labels'],float(saved['threshold']))['f1']==.5


def test_recipe_matches_historical_training_settings():
    from embeded import settings as S
    for name,expected in J.RECIPE.items():
        assert getattr(S,name)==expected


def test_token_profile_identifies_cross_problem_prefix_collisions():
    class Tokenizer:
        sep_token_id=2
        def __call__(self,texts,**kwargs):
            return {'input_ids':[[0]+[7]*600+[2] for _ in texts]}
    programs=[{'idx':0,'text':'long a','problem_id':'p1','split':'train'},
              {'idx':1,'text':'long b','problem_id':'p2','split':'test'}]
    profile=J.token_profile(programs,Tokenizer())
    assert profile['identical_tokenized_input_groups_spanning_splits']==1
    assert profile['cross_problem_identical_tokenized_input_ids']==[0,1]
    assert profile['splits']['train']['fraction_truncated']==1
