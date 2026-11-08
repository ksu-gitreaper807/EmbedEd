"""Focused proofs for the isolated labelled-only extension; no real GPU needed."""
from pathlib import Path

import numpy as np
import pytest

from embeded.labelled_only import candidate_pools, mine_sets, anchor_stream
from embeded.mining.bm25_index import BM25Index
from embeded.mining.semantic_index import SemanticIndex


def test_explicit_pools_are_symmetric_deduped_split_safe_and_conflict_free():
    rows = [(0, 1, 1), (0, 2, 0), (2, 0, 0), (0, 3, 0), (0, 3, 1),
            (0, 4, 0), (0, 0, 0), (0, 5, 0)]
    pools = candidate_pools(rows, {4})
    assert pools[0] == [2, 5]
    assert pools[2] == [0]
    assert 0 not in pools[3]  # contradictory labels excluded both directions
    assert 4 not in pools[0]
    assert 1 not in pools[0]  # unknown pairs are not inferred negative
    assert len(pools[0]) == 2  # count distinct partners, not duplicate rows


def test_invalid_label_refused():
    with pytest.raises(ValueError, match="Invalid training label"):
        candidate_pools([(0, 1, 2)], set())


def test_semantic_restricted_pool_and_tie_order():
    emb = np.array([[1, 0], [1, 0], [1, 0], [0, 1]], dtype=np.float32)
    index = SemanticIndex(emb, [10, 12, 11, 15])
    assert index.topk_candidates(10, [15, 12, 11, 11, 10], 2) == [(11, 1), (12, 1)]
    assert index.topk_candidates(10, [15], 20) == [(15, 0)]
    with pytest.raises(KeyError):
        index.topk_candidates(10, [999], 1)


def test_bm25_restricted_pool_not_shallow_global_topk():
    index = BM25Index(["alpha beta", "alpha beta", "other tokens", "other tokens"])
    result = index.topk_candidates(0, [3, 2, 2, 0], 2)
    assert [i for i, _ in result] == [2, 3]
    assert len(index.topk_candidates(0, [2], 20)) == 1
    with pytest.raises(ValueError, match="outside"):
        index.topk_candidates(0, [99], 1)


def test_bm25_subset_scores_identical_to_full_corpus_scores():
    texts = ["public int sum a return a", "return alpha", "sum sum return",
             "unrelated String text", "class alpha return beta", "public void foo"]
    index = BM25Index(texts)
    for anchor in range(len(texts)):
        ids = [i for i in (1, 3, 5) if i != anchor]
        full = index._bm.get_scores(index._corpus[anchor])
        got = index.topk_candidates(anchor, ids, len(ids))
        expected = sorted([(i, float(full[i])) for i in ids], key=lambda row: (-row[1], row[0]))
        assert got == expected


class Ranker:
    def topk_candidates(self, anchor, candidates, k):
        return [(n, float(n)) for n in sorted(candidates, reverse=True)[:k]]


def test_mining_fixed_seed_shared_stream_and_no_padding():
    stream = [(0, 1), (2, 3)]
    pools = {0: list(range(10, 40)), 2: list(range(40, 70))}
    a = mine_sets(stream, pools, Ranker(), Ranker())
    assert a == mine_sets(stream, pools, Ranker(), Ranker())
    assert all(len(rows) == 40 for rows in a.values())
    for rows in a.values():
        assert [(r["anchor"], r["positive"]) for r in rows] == [(0, 1)]*20 + [(2, 3)]*20
        for r in rows:
            assert r["negative"] in pools[r["anchor"]]
    assert len({r["negative"] for r in a["C1"][:20]}) == 20
    assert [r["negative"] for r in a["C2"][:20]] == list(range(39, 19, -1))
    assert a["C2"] == a["C3"]
    assert a["C1"] != mine_sets(stream, pools, Ranker(), Ranker(), seed=14)["C1"]


def test_underfilled_pools_refused_without_padding():
    with pytest.raises(ValueError, match="fewer than 20"):
        mine_sets([(0, 1)], {0: list(range(2, 21))}, Ranker(), Ranker())


def test_anchor_stream_rejects_changed_positive(tmp_path):
    p = tmp_path / "triples.jsonl"
    p.write_text('{"anchor":0,"positive":1,"negative":2}\n'
                 '{"anchor":0,"positive":3,"negative":4}\n')
    with pytest.raises(ValueError, match="multiple positives"):
        anchor_stream(p)


def test_cpu_training_fails_before_reading_assets(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    from embeded.labelled_only import run_training
    with pytest.raises(SystemExit, match="CUDA unavailable"):
        run_training(tmp_path, tmp_path, "C1", 13)


def test_bad_condition_fails_before_reading_assets(tmp_path):
    pytest.importorskip("torch")
    from embeded.labelled_only import run_training
    with pytest.raises(ValueError, match="slots"):
        run_training(tmp_path, tmp_path, "C4", 13)


def test_failed_or_missing_hardness_gate_stops_training(tmp_path):
    from embeded.labelled_only import require_hardness_gate, VERSION
    import json
    with pytest.raises(SystemExit, match="Missing"):
        require_hardness_gate(tmp_path)
    p = tmp_path / "hardness_gate.json"
    p.write_text(json.dumps({"experiment": VERSION, "gate": {"ok": False}}))
    with pytest.raises(SystemExit, match="owner decision"):
        require_hardness_gate(tmp_path)


def test_owner_exception_is_hash_bound_and_seed13_only(tmp_path):
    from embeded.labelled_only import require_hardness_gate, digest, VERSION
    import json
    gate = tmp_path / "hardness_gate.json"
    gate.write_text(json.dumps({"experiment": VERSION, "gate": {"ok": False}}))
    freeze = tmp_path / "labelled_freeze.json"
    freeze.write_text('{}')
    decision = {"experiment": VERSION, "approved": True,
                "hardness_gate_sha256": digest(gate), "mining_freeze_sha256": digest(freeze),
                "allowed_runs": [{"slot": c, "seed": 13} for c in ("C1", "C2", "C3")]}
    (tmp_path / "owner_decision_seed13.json").write_text(json.dumps(decision))
    for c in ("C1", "C2", "C3"):
        assert require_hardness_gate(tmp_path, c, 13)["gate"]["ok"] is False
    with pytest.raises(SystemExit, match="not authorized"):
        require_hardness_gate(tmp_path, "C1", 14)
    with pytest.raises(SystemExit, match="not authorized"):
        require_hardness_gate(tmp_path, "C4", 13)
    freeze.write_text('{"changed": true}')
    with pytest.raises(SystemExit, match="not authorized"):
        require_hardness_gate(tmp_path, "C1", 13)
