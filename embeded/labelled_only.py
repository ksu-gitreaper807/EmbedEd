"""Isolated labelled-only extension; reuses the frozen training/evaluation loop.

prepare: build all three sets together from pinned inputs, without a GPU.
verify: replay eligibility/ordering and verify every frozen file hash.
train: run one seed on CUDA with unchanged historical hyperparameters.

C1/C2/C3 are INTERNAL slot names in the separate extension artifact root only.
Public names are L-random, L-BM25, L-semantic. Never write historical C1–C6.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import shutil

import numpy as np

VERSION = "labelled-only-v1"
REVISION = "e3144bea7732c20ab2803782282282be4fede7b4"
EMBEDDING_SHA256 = "fb406eec9ffa34c66865e214283992c19ee0f4172ed2bc30b6969531758b872b"
NAMES = {"C1": "L-random", "C2": "L-BM25", "C3": "L-semantic"}
K = 20
SEED = 13
DATA_FILES = ("fragments.jsonl", "pairs_train.tsv", "pairs_valid.tsv", "pairs_test.tsv")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_jsonl(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f]


def pairs(path):
    with Path(path).open() as f:
        return [tuple(map(int, line.split())) for line in f]


def candidate_pools(train_pairs, test_fragment_ids):
    """Explicit symmetric label 0 only; no self, positive conflict or test candidate."""
    positives, negatives = defaultdict(set), defaultdict(set)
    train_ids = set()
    for a, b, label in train_pairs:
        if label not in (0, 1):
            raise ValueError("Invalid training label")
        train_ids.update((a, b))
        target = positives if label else negatives
        target[a].add(b)
        target[b].add(a)
    corpus = train_ids - set(test_fragment_ids)
    pools = {a: sorted((negatives[a] - positives[a] - {a}) & corpus) for a in train_ids}
    return pools


def anchor_stream(path):
    stream = {}
    for row in read_jsonl(path):
        a, p = row["anchor"], row["positive"]
        if a in stream and stream[a] != p:
            raise ValueError("Anchor has multiple positives")
        stream[a] = p
    return list(stream.items())


def mine_sets(stream, pools, bm25, semantic, k=K, seed=SEED):
    rng = random.Random(seed)
    out = {c: [] for c in NAMES}
    for a, p in stream:
        eligible = pools.get(a, [])
        if len(eligible) < k:
            raise ValueError(f"Anchor {a} has fewer than {k} labelled negatives")
        selections = {"C1": rng.sample(eligible, k),
                      "C2": [i for i, _ in bm25.topk_candidates(a, eligible, k)],
                      "C3": [i for i, _ in semantic.topk_candidates(a, eligible, k)]}
        for c, selected in selections.items():
            if len(set(selected)) != k or not set(selected) <= set(eligible):
                raise ValueError("Invalid labelled candidate selection")
            out[c].extend({"anchor": a, "positive": p, "negative": n} for n in selected)
    return out


def prepare(source, embedding, dest):
    from .mining.bm25_index import BM25Index
    from .mining.semantic_index import SemanticIndex
    source, embedding, dest = Path(source).resolve(), Path(embedding).resolve(), Path(dest).resolve()
    if dest.exists():
        raise ValueError("Output already exists; refusing to overwrite an experiment")
    snapshot = json.loads((source.parent / "snapshot_manifest.json").read_text())
    if snapshot["revision"] != REVISION:
        raise ValueError("Wrong pinned data revision")
    input_names = (*DATA_FILES, "corpus_emb.meta.json", *(f"triples_C{i}.jsonl" for i in range(1, 7)))
    input_hashes = {name: digest(source / name) for name in input_names}
    for name, actual in input_hashes.items():
        if snapshot["sha256"]["artifacts/" + name] != actual:
            raise ValueError("Pinned source hash mismatch: " + name)
    if digest(embedding) != EMBEDDING_SHA256:
        raise ValueError("Wrong original semantic embeddings")
    frags = {r["idx"]: r["text"] for r in read_jsonl(source / "fragments.jsonl")}
    ids = sorted(frags)
    if ids != list(range(len(ids))):
        raise ValueError("BM25 requires dense canonical IDs")
    emb = np.load(embedding, allow_pickle=False)
    if emb.shape != (len(ids), 768) or not np.isfinite(emb).all():
        raise ValueError("Invalid original embedding matrix")
    if not np.allclose(np.linalg.norm(emb, axis=1), 1, atol=1e-4):
        raise ValueError("Original embeddings are not unit normalized")
    stream = anchor_stream(source / "triples_C1.jsonl")
    if len(stream) != 1600 or any(anchor_stream(source / f"triples_C{i}.jsonl") != stream for i in range(2, 7)):
        raise ValueError("Historical shared anchor/positive stream changed")
    train = pairs(source / "pairs_train.tsv")
    positive_pairs = {(a, b) for a, b, y in train if y == 1}
    if any((a, p) not in positive_pairs for a, p in stream):
        raise ValueError("Anchor positive is not an explicit training clone")
    test_ids = {i for row in pairs(source / "pairs_test.tsv") for i in row[:2]}
    pools = candidate_pools(train, test_ids)
    print("Building unchanged corpus BM25 index; ranking complete labelled pools", flush=True)
    mined = mine_sets(stream, pools, BM25Index([frags[i] for i in ids]), SemanticIndex(emb, ids))
    dest.mkdir(parents=True)
    for name in (*DATA_FILES, "corpus_emb.meta.json"):
        shutil.copyfile(source / name, dest / name)
    for c, rows in mined.items():
        (dest / f"triples_{c}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    protocol = {"experiment": VERSION, "public_conditions": NAMES, "input_revision": REVISION,
                "seed_list": [13, 14, 15], "mining_seed": SEED, "n_anchors": len(stream), "k": K,
                "triples_per_condition": 32000, "anchor_positive_stream": stream,
                "eligibility": "symmetric explicit training label 0; exclude self, direct training label-1 conflicts and test candidate fragment IDs",
                "pool_min": min(len(pools[a]) for a, _ in stream),
                "ranking": "Full eligible pool, no padding; score descending, fragment ID ascending for ties",
                "random": "random.Random(13).sample from sorted eligible IDs; fixed across training seeds",
                "bm25": "original corpus/tokenisation/BM25 statistics, eligible-only ranking",
                "semantic": "original untouched-base frozen corpus embeddings, eligible-only cosine ranking",
                "training": "historical one-epoch triplet loss, batch 8, 512 tokens, fp16; no hyperparameter changes",
                "base_model_revision": "2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d",
                "evaluation": "existing valid/test pairs, validation-selected threshold only",
                "input_sha256": input_hashes, "embedding_sha256": EMBEDDING_SHA256,
                "limitations": "Explicit non-clone labels are not proof of semantic correctness; existing anchor overlap is unchanged."}
    (dest / "labelled_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    summary = {"_run": {"version": VERSION, "n_anchors": len(stream), "k": K,
                        "seed": SEED, "protocol_sha256": digest(dest / "labelled_protocol.json")},
               **{c: {"public_name": NAMES[c], "n_triples": len(rows), "anchors_short": 0,
                       "padded": 0, "explicit_label_0": len(rows)} for c, rows in mined.items()}}
    (dest / "mining_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    frozen_names = (*DATA_FILES, "corpus_emb.meta.json", "labelled_protocol.json", "mining_summary.json",
                    *(f"triples_{c}.jsonl" for c in NAMES))
    (dest / "labelled_freeze.json").write_text(json.dumps(
        {"experiment": VERSION, "sha256": {n: digest(dest / n) for n in frozen_names}}, indent=2) + "\n")
    return verify(dest)


def verify(root):
    root = Path(root).resolve()
    freeze = json.loads((root / "labelled_freeze.json").read_text())
    if freeze["experiment"] != VERSION:
        raise ValueError("Not a labelled-only experiment")
    expected_names = {*DATA_FILES, "corpus_emb.meta.json", "labelled_protocol.json", "mining_summary.json",
                      *(f"triples_{c}.jsonl" for c in NAMES)}
    if set(freeze["sha256"]) != expected_names:
        raise ValueError("Incomplete frozen input inventory")
    for name, h in freeze["sha256"].items():
        if digest(root / name) != h:
            raise ValueError("Frozen extension input changed: " + name)
    protocol = json.loads((root / "labelled_protocol.json").read_text())
    if (protocol["experiment"] != VERSION or protocol["input_revision"] != REVISION
            or protocol["k"] != K or protocol["seed_list"] != [13, 14, 15]):
        raise ValueError("Wrong labelled protocol identity")
    test_ids = {i for row in pairs(root / "pairs_test.tsv") for i in row[:2]}
    pools = candidate_pools(pairs(root / "pairs_train.tsv"), test_ids)
    stream = [tuple(row) for row in protocol["anchor_positive_stream"]]
    if len(stream) != 1600 or len({a for a, _ in stream}) != 1600:
        raise ValueError("Wrong shared anchor stream")
    positive_pairs = {(a, b) for a, b, y in pairs(root / "pairs_train.tsv") if y == 1}
    if any(a == p or (a, p) not in positive_pairs for a, p in stream):
        raise ValueError("Invalid original positive pair")
    rng, expected_random = random.Random(SEED), []
    for a, p in stream:
        expected_random.extend({"anchor": a, "positive": p, "negative": n} for n in rng.sample(pools[a], K))
    for c in NAMES:
        rows = read_jsonl(root / f"triples_{c}.jsonl")
        if len(rows) != 32000:
            raise ValueError("Wrong triple budget")
        for j, (a, p) in enumerate(stream):
            block = rows[j*K:(j+1)*K]
            if any(r["anchor"] != a or r["positive"] != p or r["negative"] not in pools[a] for r in block):
                raise ValueError("Label, split or shared-anchor contract violated")
            if len({r["negative"] for r in block}) != K:
                raise ValueError("Duplicate negatives")
        if c == "C1" and rows != expected_random:
            raise ValueError("Random mining seed or ordering changed")
    result = {"status": "verified", "experiment": VERSION, "conditions": NAMES,
              "n_anchors": len(stream), "triples_per_condition": 32000,
              "total_explicit_label_0_triples": 96000, "padding": 0,
              "freeze_sha256": digest(root / "labelled_freeze.json")}
    print(json.dumps(result, indent=2), flush=True)
    return result


def configure(root, base):
    from . import settings as S
    root, base = Path(root).resolve(), Path(base).resolve()
    verify(root)
    # Only this extension process sees these settings. No settings.py edits.
    S.ARTIFACTS, S.VERSION, S.MODEL_ID = root, VERSION, str(base)
    return S


def require_hardness_gate(root, condition=None, seed=None):
    root = Path(root)
    path = root / "hardness_gate.json"
    if not path.is_file():
        raise SystemExit("Missing pre-training hardness measurement; do not launch training")
    record = json.loads(path.read_text())
    if record.get("experiment") != VERSION:
        raise SystemExit("Wrong hardness measurement identity")
    if record.get("gate", {}).get("ok") is True:
        return record
    decision_path = root / "owner_decision_seed13.json"
    if not decision_path.is_file():
        raise SystemExit("Labelled-only hardness gate did not pass; owner decision required before training")
    decision = json.loads(decision_path.read_text())
    if (decision.get("experiment") != VERSION or decision.get("approved") is not True
            or decision.get("hardness_gate_sha256") != digest(path)
            or decision.get("mining_freeze_sha256") != digest(root / "labelled_freeze.json")
            or {"slot": condition, "seed": seed} not in decision.get("allowed_runs", [])):
        raise SystemExit("Run not authorized by the hash-bound owner decision")
    return record


def run_training(root, base_assets, condition, seed):
    import gc
    import torch
    from . import settings as S
    from . import train as TR, evaluate as EV
    from demo.prepare_compare import BASE, BASE_REVISION, BASE_FILES
    if condition not in NAMES or seed not in (13, 14, 15):
        raise ValueError("Use labelled-only slots C1–C3 and seeds 13–15")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable; refusing CPU training or recipe changes")
    require_hardness_gate(root, condition, seed)
    base_assets = Path(base_assets).resolve()
    manifest = json.loads((base_assets / "inference_manifest.json").read_text())
    if manifest["base_model"] != BASE or manifest["base_revision"] != BASE_REVISION:
        raise ValueError("Wrong base model identity")
    for name in BASE_FILES:
        if digest(base_assets / "base" / name) != manifest["sha256"]["base/" + name]:
            raise ValueError("Base file hash mismatch: " + name)
    if (S.BATCH, S.MAX_LEN, S.EPOCHS, S.AMP_DTYPE, S.TRAIN_PAIRS_CAP, S.K_NEGATIVES,
        S.GRAD_CHECKPOINT, S.SEEDS) != (8, 512, 1, "float16", 32000, 20, False, (13, 14, 15)):
        raise ValueError("Historical training recipe changed")
    configure(root, base_assets / "base")
    out = TR.run_dir(condition, seed)
    if (out / TR.CHECKPOINT_NAME).exists() and not (out / TR.METRICS_NAME).exists():
        raise SystemExit("Interrupted run: do not use weight-only resume as exact continuation; preserve it and choose a fresh run root")
    print(f"Training {NAMES[condition]}, seed {seed}, on {torch.cuda.get_device_name()}", flush=True)
    TR.train(condition, seed, device="cuda")
    gc.collect()
    torch.cuda.empty_cache()
    EV.evaluate(condition, seed, device="cuda")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--embedding", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("verify")
    p.add_argument("--root", type=Path, required=True)
    p = sub.add_parser("train")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--base-assets", type=Path, required=True)
    p.add_argument("--condition", choices=NAMES, required=True)
    p.add_argument("--seed", type=int, choices=[13, 14, 15], required=True)
    args = ap.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.embedding, args.out)
    elif args.command == "verify":
        verify(args.root)
    else:
        run_training(args.root, args.base_assets, args.condition, args.seed)


if __name__ == "__main__":
    main()
