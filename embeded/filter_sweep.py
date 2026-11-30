"""Original-pool token-Jaccard/head-skip sweep, isolated from historical results."""
from __future__ import annotations
import argparse
from collections import defaultdict
from fractions import Fraction
import gc
import json
from pathlib import Path
import random
import shutil
import time

import numpy as np

from .labelled_only import REVISION, EMBEDDING_SHA256, anchor_stream, digest, pairs, read_jsonl

VERSION = 'filter-sweep-v1'
STRATEGIES = {'random': 'C1', 'bm25': 'C2', 'semantic': 'C3'}
CUTOFFS = (0.30, 0.40, 0.50)
SKIPS = (0, 10, 20)
DATA_FILES = ('fragments.jsonl', 'pairs_train.tsv', 'pairs_valid.tsv', 'pairs_test.tsv', 'corpus_emb.meta.json')


def save(path, obj):
    path = Path(path)
    part = path.with_suffix(path.suffix + '.part')
    part.write_text(json.dumps(obj, indent=2) + '\n')
    part.replace(path)


def grid():
    # Balanced interleaving: see all three strategies early, not nine random runs first.
    return [{'id': f'{s}_j{int(round(c * 100)):02d}_h{h:02d}', 'strategy': s,
             'slot': slot, 'cutoff': c, 'skip': h, 'seed': 13}
            for c in CUTOFFS for h in SKIPS for s, slot in STRATEGIES.items()]


class _IdentityIds:
    def __getitem__(self, key):
        return key


def filter_ranked(anchor, ranked, clones, corpus, k, cutoff, skip, jaccard, corpus_set=None):
    """Exact legacy bouncer semantics, including Jaccard-legal padding/skip relaxation."""
    from . import negatives as N, settings as S
    original = (S.C4_JACCARD_MAX, S.C4_SKIP_HEAD, N._jaccard)
    corpus_set = set(corpus) if corpus_set is None else corpus_set
    stats = defaultdict(int)
    try:
        S.C4_JACCARD_MAX, S.C4_SKIP_HEAD = cutoff, skip
        N._jaccard = lambda candidate, query: jaccard(query, candidate)
        # Identity values are fragment IDs; the substituted function uses the same token sets.
        selected = N.clean_candidates_filtered(anchor, ranked, clones, corpus_set, corpus,
                                               k, stats, _IdentityIds())
    finally:
        S.C4_JACCARD_MAX, S.C4_SKIP_HEAD, N._jaccard = original
    eligible = [c for c in ranked if c != anchor and c not in clones.get(anchor, set())
                and c in corpus_set and jaccard(anchor, c) < cutoff]
    stats['skipped_reintroduced_by_legacy_padding'] = len(set(selected) & set(eligible[:skip]))
    if len(selected) != k or len(set(selected)) != k:
        raise ValueError('Filter cannot supply exactly k distinct negatives; no short training run allowed')
    return selected, dict(stats)


def prepare(source, embedding, dest):
    from .mining.bm25_index import BM25Index, tokenize_code
    from .mining.semantic_index import SemanticIndex
    source, embedding, dest = Path(source).resolve(), Path(embedding).resolve(), Path(dest).resolve()
    if dest.exists():
        raise ValueError('Sweep output already exists; preserve rather than overwrite')
    snap = json.loads((source.parent / 'snapshot_manifest.json').read_text())
    if snap['revision'] != REVISION or digest(embedding) != EMBEDDING_SHA256:
        raise ValueError('Wrong pinned input identity')
    names = (*DATA_FILES, *(f'triples_C{i}.jsonl' for i in range(1, 7)))
    for name in names:
        if digest(source / name) != snap['sha256']['artifacts/' + name]:
            raise ValueError('Pinned source hash mismatch: ' + name)
    frags = {r['idx']: r['text'] for r in read_jsonl(source / 'fragments.jsonl')}
    ids = sorted(frags)
    stream = anchor_stream(source / 'triples_C1.jsonl')
    if ids != list(range(len(ids))) or len(stream) != 1600:
        raise ValueError('Canonical IDs/original anchors changed')
    if any(anchor_stream(source / f'triples_C{i}.jsonl') != stream for i in range(2, 7)):
        raise ValueError('Original anchor/positive streams differ')
    train = pairs(source / 'pairs_train.tsv')
    train_ids = {i for a, b, _ in train for i in (a, b)}
    test_ids = {i for a, b, _ in pairs(source / 'pairs_test.tsv') for i in (a, b)}
    corpus = sorted(train_ids - test_ids)
    corpus_set = set(corpus)
    clones = defaultdict(set)
    for a, b, label in train:
        if label == 1:
            clones[a].add(b)
            clones[b].add(a)
    if len(corpus) != 6451 or any(p not in clones[a] for a, p in stream):
        raise ValueError('Original corpus/positive eligibility changed')
    emb = np.load(embedding, allow_pickle=False)
    if emb.shape != (len(ids), 768) or not np.isfinite(emb).all():
        raise ValueError('Invalid original semantic embeddings')
    tokens = {i: set(tokenize_code(frags[i])) for i in ids}
    def jac(a, b):
        x, y = tokens[a], tokens[b]
        return len(x & y) / len(x | y) if (x or y) else 0.0
    print('Building original full-corpus rankers and fixed supplies', flush=True)
    bm = BM25Index([frags[i] for i in ids])
    sem = SemanticIndex(emb, ids)
    configs = grid()
    dest.mkdir(parents=True)
    shared = dest / 'shared'
    shared.mkdir()
    for name in DATA_FILES:
        shutil.copyfile(source / name, shared / name)
    supplies = {s: {} for s in STRATEGIES}
    rng = random.Random(13)
    # Original supplies: 90 sampled IDs for random, top-400 for BM25/semantic.
    for index, (a, p) in enumerate(stream):
        supplies['random'][a] = rng.sample(ids, min(90, len(ids)))
        supplies['bm25'][a] = [i for i, _ in bm.topk(a, 400)]
        supplies['semantic'][a] = [i for i, _ in sem.topk_for_fragment(a, 400)]
        if index % 100 == 0:
            print(f'Ranked {index + 1}/{len(stream)} anchors', flush=True)
    save(shared / 'ranked_supplies.json', {s: {str(a): v for a, v in rows.items()}
                                         for s, rows in supplies.items()})
    diagnostic = {}
    for cfg in configs:
        folder = dest / 'configs' / cfg['id']
        folder.mkdir(parents=True)
        totals = defaultdict(int)
        hardness = []
        triple_path = folder / f"triples_{cfg['slot']}.jsonl"
        with triple_path.open('x') as f:
            for a, p in stream:
                selected, stats = filter_ranked(a, supplies[cfg['strategy']][a], clones, corpus,
                                               20, cfg['cutoff'], cfg['skip'], jac, corpus_set)
                for key, value in stats.items():
                    totals[key] += value
                for n in selected:
                    if n == a or n in clones[a] or n not in corpus_set or jac(a, n) >= cfg['cutoff']:
                        raise ValueError('Selected negative violated sweep eligibility')
                    f.write(json.dumps({'anchor': a, 'positive': p, 'negative': n}) + '\n')
                    hardness.append(float(emb[a] @ emb[n]))
        summary = {'_run': {'version': VERSION, 'seed': 13, 'k': 20, 'n_anchors': 1600},
                   cfg['slot']: {'strategy': cfg['strategy'], 'triples': 32000,
                   'cutoff': cfg['cutoff'], 'skip': cfg['skip'], 'stats': dict(totals),
                   'base_cosine_mean': float(np.mean(hardness)), 'base_cosine_sd': float(np.std(hardness, ddof=1))}}
        save(folder / 'mining_summary.json', summary)
        save(folder / 'sweep_config.json', cfg)
        # A completed run root reads these relative links; the shared originals are copies.
        for name in DATA_FILES:
            (folder / name).symlink_to('../../shared/' + name)
        if cfg['cutoff'] == .40 and cfg['skip'] == 10:
            old_slot = {'random': 'C5', 'bm25': 'C4', 'semantic': 'C6'}[cfg['strategy']]
            diagnostic[cfg['strategy']] = {'old_slot': old_slot,
                'triples_byte_identical': digest(triple_path) == digest(source / f'triples_{old_slot}.jsonl')}
        print('Prepared', cfg['id'], dict(totals), flush=True)
    protocol = {'experiment': VERSION, 'date': '2026-11-19', 'input_revision': REVISION,
        'owner_request': 'single seed 13 run for each model and each sweep; original mining pools',
        'planned_training_runs': 27, 'seeds': [13], 'strategies': STRATEGIES,
        'cutoffs': CUTOFFS, 'skips': SKIPS, 'configs': configs,
        'same_anchors': 1600, 'negatives_per_anchor': 20, 'triples_per_run': 32000,
        'ranking_supply': 'fixed original 90 random / top-400 BM25 / top-400 semantic; full corpus statistics',
        'padding': 'unchanged legacy: Jaccard-legal corpus-order top-up; skipped heads may reenter; reported',
        'selection': 'actual validation F1; ties: validation MAP@R descending then config ID ascending',
        'threshold': 'exact validation max-F1 at distinct score-group boundaries; largest threshold wins ties',
        'test': 'scores cached but no test metrics computed/displayed until all validation results and winner lock exist',
        'backup': 'all run outputs locally SHA-256 verified before dedicated runtime release/next run',
        'scope': 'no seed 14/15 training, no labelled-only pools, no hyperparameter/epoch changes, no publication',
        'limitations': ['original train/test fragment overlap remains', 'rejection counts are not contamination rates',
                        'legacy padding may relax head skip', 'historical .40/10 reproduction diagnostic below'],
        'historical_reproduction': diagnostic, 'embedding_sha256': EMBEDDING_SHA256}
    save(dest / 'protocol.json', protocol)
    freeze_names = [p for p in dest.rglob('*') if p.is_file() and not p.is_symlink()]
    save(dest / 'freeze.json', {'experiment': VERSION,
        'sha256': {str(p.relative_to(dest)): digest(p) for p in sorted(freeze_names)}})
    print('Frozen 27 seed-13 configurations. Historical reproduction:', diagnostic, flush=True)


def verify(root):
    root = Path(root)
    freeze = json.loads((root / 'freeze.json').read_text())
    if freeze['experiment'] != VERSION:
        raise ValueError('Wrong sweep freeze')
    for name, sha in freeze['sha256'].items():
        if digest(root / name) != sha:
            raise ValueError('Sweep input hash mismatch: ' + name)
    protocol = json.loads((root / 'protocol.json').read_text())
    if protocol['configs'] != grid() or protocol['seeds'] != [13] or protocol['planned_training_runs'] != 27:
        raise ValueError('Unapproved sweep plan')
    for cfg in protocol['configs']:
        for name in DATA_FILES:
            if (root / 'configs' / cfg['id'] / name).resolve() != (root / 'shared' / name).resolve():
                raise ValueError('Configuration data link points outside the frozen shared inputs')
    return protocol


def select_threshold(scores, labels):
    """Tie-safe exact validation F1; never choose an unattainable prefix within a tie."""
    scores, labels = np.asarray(scores), np.asarray(labels)
    if len(scores) == 0 or not np.isfinite(scores).all() or not np.isin(labels, [0, 1]).all():
        raise ValueError('Invalid validation scores/labels')
    order = np.argsort(-scores, kind='stable')
    values, y = scores[order], labels[order]
    tp = np.cumsum(y == 1)
    ends = np.r_[np.flatnonzero(values[:-1] != values[1:]), len(values) - 1]
    f1 = 2 * tp[ends] / np.maximum(1, ends + 1 + int((labels == 1).sum()))
    return float(values[ends[int(np.argmax(f1))]])


def evaluate_cached(slot, seed, out):
    """Cache pair scores; expose only validation metrics until grid selection is locked."""
    from . import evaluate as EV
    from .data.prepare_data import load_fragments, load_pairs
    from .train import set_seed
    set_seed(seed)
    frags = load_fragments()
    split_pairs = {s: load_pairs(s) for s in ('valid', 'test')}
    ids = sorted({i for rows in split_pairs.values() for a, b, _ in rows for i in (a, b)})
    embed, _, note = EV.default_embed_fn(slot, seed, device='cuda')
    vectors = np.asarray(embed([frags[i] for i in ids]), dtype=np.float32)
    lookup = dict(zip(ids, vectors))
    scores = {s: EV.pair_cosines(lookup, rows).astype(np.float32) for s, rows in split_pairs.items()}
    labels = {s: np.asarray([y for _, _, y in rows], dtype=np.int8) for s, rows in split_pairs.items()}
    threshold = select_threshold(scores['valid'], labels['valid'])
    valid = EV.precision_recall_f1(scores['valid'], labels['valid'], threshold)
    metrics = {'experiment': VERSION, 'condition': slot, 'seed': seed, 'model': note,
        'threshold': threshold, 'valid': valid, 'valid_map_at_r': EV.map_at_r(scores['valid'], labels['valid']),
        'test_status': 'cached_scores_only_not_scored_until_selection_lock'}
    save(out / 'eval_metrics.json', metrics)
    save(out / 'validation_summary.json', {k: metrics[k] for k in ('threshold', 'valid', 'valid_map_at_r')})
    np.savez_compressed(out / 'predictions.npz', threshold=np.float64(threshold),
        valid_scores=scores['valid'], valid_labels=labels['valid'],
        test_scores=scores['test'], test_labels=labels['test'])
    return metrics


def run_one(root, config_id, base_assets):
    import torch
    from . import settings as S, train as TR
    from demo.prepare_compare import BASE, BASE_REVISION, BASE_FILES
    root, base_assets = Path(root).resolve(), Path(base_assets).resolve()
    protocol = verify(root)
    cfg = next((c for c in protocol['configs'] if c['id'] == config_id), None)
    if cfg is None or not torch.cuda.is_available():
        raise ValueError('Unknown sweep configuration or CUDA unavailable')
    manifest = json.loads((base_assets / 'inference_manifest.json').read_text())
    if manifest['base_model'] != BASE or manifest['base_revision'] != BASE_REVISION:
        raise ValueError('Wrong pinned base identity')
    for name in BASE_FILES:
        if digest(base_assets / 'base' / name) != manifest['sha256']['base/' + name]:
            raise ValueError('Base file hash mismatch')
    if (S.BATCH, S.MAX_LEN, S.EPOCHS, S.AMP_DTYPE, S.TRAIN_PAIRS_CAP, S.K_NEGATIVES,
        S.GRAD_CHECKPOINT, S.SEEDS) != (8, 512, 1, 'float16', 32000, 20, False, (13, 14, 15)):
        raise ValueError('Historical training recipe changed')
    S.ARTIFACTS = root / 'configs' / config_id
    S.VERSION, S.MODEL_ID = VERSION, str(base_assets / 'base')
    slot, seed = cfg['slot'], 13
    out = TR.run_dir(slot, seed)
    if out.exists():
        raise ValueError('Run output exists; no silent overwrite or weight-only resume')
    print('SWEEP TRAIN', config_id, 'seed 13', flush=True)
    TR.train(slot, seed, device='cuda')
    gc.collect()
    torch.cuda.empty_cache()
    metrics = evaluate_cached(slot, seed, out)
    print('VALIDATION_RESULT', config_id, json.dumps(metrics['valid']), flush=True)
    return cfg, out, metrics


def choose_winners(rows):
    """Consumes explicit validation summaries only; exact count-derived F1 first."""
    if len(rows) != 27 or {r['config']['id'] for r in rows} != {c['id'] for c in grid()}:
        raise ValueError('Winner selection requires the entire 27-configuration grid')
    def key(row):
        v = row['validation']['valid']
        denominator = 2 * v['tp'] + v['fp'] + v['fn']
        return (-Fraction(2 * v['tp'], denominator or 1),
                -row['validation']['valid_map_at_r'], row['config']['id'])
    return {s: min((r for r in rows if r['config']['strategy'] == s), key=key)['config']['id']
            for s in STRATEGIES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('prepare')
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--embedding', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('verify')
    p.add_argument('--root', type=Path, required=True)
    p = sub.add_parser('train')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--base-assets', type=Path, required=True)
    a = parser.parse_args()
    if a.command == 'prepare':
        prepare(a.source, a.embedding, a.out)
    elif a.command == 'verify':
        verify(a.root)
        print('Sweep freeze verified')
    else:
        run_one(a.root, a.config, a.base_assets)


if __name__ == '__main__':
    main()
