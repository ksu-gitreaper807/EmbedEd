import numpy as np

from scripts import umap_reference_probe as U


def test_length_bucketing_restores_fragment_order(monkeypatch):
    from embeded import encoder
    data=[{'text':'aaaa'},{'text':'b'},{'text':'ccc'}]
    seen=[]
    def encode(model,tok,texts,**kwargs):
        seen.extend(texts)
        assert kwargs['amp_dtype']=='float32' and kwargs['max_len']==512
        return np.array([[len(t),ord(t[0])] for t in texts],dtype=np.float32)
    monkeypatch.setattr(encoder,'encode_texts',encode)
    tok=lambda text,**kw:{'input_ids':list(text)}
    output=U.encode_sorted(None,tok,data)
    assert seen==['b','ccc','aaaa']
    assert output[:,0].tolist()==[4,1,3]
    assert output[:,1].tolist()==[ord('a'),ord('b'),ord('c')]


def test_same_base_same_probe_has_explicit_alias(monkeypatch):
    monkeypatch.setattr(U,'BASE_PLAN',lambda:[{'family':'original','key':'original_C0'},
        {'family':'java250','key':'java_C0'}])
    p=U.reference_plan()
    assert p[1]['alias_of']=='original_C0'
    assert p[0]['probe']==p[1]['probe']
    assert p[0]['training_family']!=p[1]['training_family']
