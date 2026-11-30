import json
import random

import numpy as np
import pytest

from embeded import contamination as C


def test_plan_has_exactly_twelve_approved_runs():
    rows=C.plan()
    assert len(rows)==len({r['id'] for r in rows})==12
    assert {(r['dose'],r['seed']) for r in rows}=={(d,s) for d in (0,10,20,40) for s in (13,14,15)}
    assert all(r['slot']=='C1' for r in rows)


def test_eligibility_excludes_self_conflicts_and_test_candidates():
    train=[(0,1,1),(0,2,1),(2,0,0),(0,3,0),(0,4,1),(0,5,0)]
    clean,pos,corpus=C.eligibility(train,{4,5})
    assert pos[0]==[1] and clean[0]==[3]
    assert 4 not in corpus and 5 not in corpus
    assert 2 not in pos[0] and 2 not in clean[0]


def test_nested_ladder_exact_counts_no_reused_positive_and_stable_baseline():
    stream=[(0,100)]
    clean={0:list(range(1,30))}
    pos={0:[0,100,*range(101,120)]}
    rows,design=C.make_ladder(stream,clean,pos)
    random.seed(9876)
    assert C.make_ladder(stream,clean,pos)==(rows,design)
    baseline=[r['negative'] for r in rows[0]]
    previous={}
    for dose,count in C.DOSES.items():
        negatives=[r['negative'] for r in rows[dose]]
        changed={i:n for i,n in enumerate(negatives) if n!=baseline[i]}
        assert len(changed)==count and len(set(negatives))==20
        assert all(n not in (0,100) for n in negatives)
        assert all(changed[i]==n for i,n in previous.items())
        assert sum(n in pos[0] for n in negatives)==count
        previous=changed


def test_replacements_are_deterministic_unused_and_shared():
    stream=[(0,9),(1,10)]
    clean={a:list(range(200,230)) for a in (0,1,50,51)}
    pos={0:[],1:list(range(10,25)),50:list(range(100,120)),51:list(range(100,120))}
    revised,replaced=C.replace_shortfalls(stream,clean,pos,{0,1,50,51})
    assert revised==[(50,100),(1,10)]
    assert replaced==[{'old_anchor':0,'old_positive':9,'anchor':50,'positive':100}]


def test_short_supplies_fail_instead_of_padding_or_repeating():
    with pytest.raises(ValueError):
        C.make_ladder([(0,100)],{0:list(range(1,20))},{0:list(range(101,110))})
    with pytest.raises(ValueError):
        C.make_ladder([(0,100)],{0:list(range(1,21))},{0:list(range(101,108))})


def test_original_training_recipe_is_unchanged():
    from embeded import settings as S
    for name,value in C.RECIPE.items(): assert getattr(S,name)==value


def test_incomplete_freeze_inventory_refused(tmp_path):
    C.save(tmp_path/'freeze.json',{'experiment':C.VERSION,'sha256':{}})
    with pytest.raises(ValueError,match='inventory'): C.verify(tmp_path)


def test_seed14_evaluation_uses_validation_only_and_replays(tmp_path,monkeypatch):
    from embeded import settings as S,evaluate as EV
    monkeypatch.setattr(S,'ARTIFACTS',tmp_path)
    (tmp_path/'fragments.jsonl').write_text(''.join(json.dumps({'idx':i,'text':str(i)})+'\n' for i in range(4)))
    (tmp_path/'pairs_valid.tsv').write_text('0 1 1\n0 2 0\n1 2 1\n2 3 0\n')
    (tmp_path/'pairs_test.tsv').write_text('0 1 1\n0 2 0\n1 2 0\n2 3 1\n')
    seen=[]
    def embed(condition,seed,**kwargs):
        seen.append((condition,seed));return lambda texts:np.eye(4),'test','fake'
    monkeypatch.setattr(EV,'default_embed_fn',embed)
    scores=iter([np.array([.9,.9,.8,.1],dtype=np.float32),np.array([.9,.7,.8,.2],dtype=np.float32)])
    monkeypatch.setattr(EV,'pair_cosines',lambda *args:next(scores))
    out=tmp_path/'out';out.mkdir();cfg={'id':'noise20_seed14','dose':20,'seed':14}
    result=C.evaluate(14,out,cfg)
    assert seen==[('C1',14)] and result['seed']==14 and result['config']==cfg
    assert result['threshold']==float(np.float32(.8)) and result['test_f1']==.5
    with np.load(out/'predictions.npz') as p:
        assert p['threshold'].dtype==np.float64
        assert EV.precision_recall_f1(p['test_scores'],p['test_labels'],float(p['threshold']))['f1']==.5
