"""Isolated Java250, problem-disjoint seed-13 pilot; original trainer unchanged."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import shutil
import tarfile
import urllib.request

import numpy as np

from .labelled_only import digest, read_jsonl, pairs, mine_sets
from .filter_sweep import select_threshold

VERSION = 'java250-v1'
URL = 'https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-project-codenet/1.0.0/Project_CodeNet_Java250.tar.gz'
SOURCE_BYTES = 14582341
SPLIT_SEED = 20261127
SEED = 13
NAMES = {'C1': 'J-random', 'C2': 'J-BM25', 'C3': 'J-semantic'}
EVAL_PAIRS = 20000
RECIPE = {'MODEL_ID': 'microsoft/graphcodebert-base', 'POOLING': 'mean',
    'OPTION_B_DATAFLOW': False, 'BATCH': 8, 'MAX_LEN': 512, 'EPOCHS': 1,
    'AMP_DTYPE': 'float16', 'TRAIN_PAIRS_CAP': 32000, 'K_NEGATIVES': 20,
    'GRAD_CHECKPOINT': False, 'LOSS': 'triplet', 'TRIPLET_MARGIN': .1,
    'LR': 2e-5, 'WEIGHT_DECAY': .01, 'WARMUP_STEPS': 100, 'GRAD_CLIP': 1.0}
JAVA_TOKENS = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/|[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|[^\s]')


def save(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2) + '\n')


def normalized_hash(text):
    """Ignore only comments/layout; preserve identifiers, literals and token boundaries."""
    tokens = [m.group() for m in JAVA_TOKENS.finditer(text)
              if not m.group().startswith(('//', '/*'))]
    return hashlib.sha256(json.dumps(tokens, ensure_ascii=False).encode()).hexdigest()


def read_archive(path):
    programs = []
    seen = set()
    with tarfile.open(path, 'r:gz') as archive:
        for member in archive:
            if member.isdir():
                continue
            match = re.fullmatch(r'Project_CodeNet_Java250/(p\d{5})/(s\d{9})\.java', member.name)
            if not member.isfile() or not match or member.size > 2 * 1024**2:
                raise ValueError('Unexpected source archive member: ' + member.name)
            if member.name in seen:
                raise ValueError('Duplicate source member')
            seen.add(member.name)
            raw = archive.extractfile(member).read()
            text = raw.decode('utf-8')
            programs.append({'problem_id': match[1], 'submission_id': match[2], 'text': text,
                'source_sha256': hashlib.sha256(raw).hexdigest(),
                'normalized_sha256': normalized_hash(text)})
    counts = Counter(p['problem_id'] for p in programs)
    if len(programs) != 75000 or len(counts) != 250 or set(counts.values()) != {300}:
        raise ValueError('Not the expected official Java250 source benchmark')
    return programs


def deduplicate(programs):
    groups = defaultdict(list)
    for p in programs:
        groups[p['normalized_sha256']].append(p)
    kept, removed = [], []
    for group in groups.values():
        group.sort(key=lambda p: (p['problem_id'], p['submission_id']))
        if len({p['problem_id'] for p in group}) > 1:
            excluded, reason = group, 'same_normalized_program_across_problems'
        else:
            kept.append(group[0])
            excluded, reason = group[1:], 'within_problem_normalized_duplicate'
        removed.extend({'problem_id': p['problem_id'], 'submission_id': p['submission_id'],
                        'reason': reason, 'normalized_sha256': p['normalized_sha256']} for p in excluded)
    return kept, removed


def problem_splits(ids, seed=SPLIT_SEED):
    ids = sorted(set(ids))
    if len(ids) < 6:
        raise ValueError('Need at least six problem classes')
    random.Random(seed).shuffle(ids)
    n, v = len(ids) // 2, len(ids) // 4
    return {'train': ids[:n], 'valid': ids[n:n+v], 'test': ids[n+v:]}


def anchor_stream(groups, count=1600, seed=SEED):
    rng = random.Random(seed)
    problems = sorted(groups)
    rng.shuffle(problems)
    shuffled = {p: rng.sample(sorted(groups[p]), len(groups[p])) for p in problems}
    result = []
    for j in range(count):
        problem, index = problems[j % len(problems)], j // len(problems)
        ids = shuffled[problem]
        if index >= len(ids) or len(ids) < 2:
            raise ValueError('Too few unique training anchors')
        a = ids[index]
        result.append((a, rng.choice([v for v in ids if v != a])))
    return result


def evaluation_pairs(groups, count=EVAL_PAIRS, seed=SEED):
    if count % 2 or len(groups) < 2 or any(len(v) < 2 for v in groups.values()):
        raise ValueError('Invalid balanced evaluation population')
    rng, problems, seen, result = random.Random(seed), sorted(groups), set(), []
    for label in (1, 0):
        target, attempts = len(result) + count // 2, 0
        while len(result) < target:
            attempts += 1
            if attempts > count * 100:
                raise ValueError('Insufficient unique evaluation pairs')
            p = rng.choice(problems)
            if label:
                a, b = rng.sample(groups[p], 2)
            else:
                q = rng.choice([q for q in problems if q != p])
                a, b = rng.choice(groups[p]), rng.choice(groups[q])
            a, b = sorted((a, b))
            if (a, b) not in seen:
                seen.add((a, b)); result.append((a, b, label))
    rng.shuffle(result)
    return result


def token_profile(programs, tokenizer):
    lengths = defaultdict(list)
    prefixes = defaultdict(set)
    prefix_programs = defaultdict(list)
    for start in range(0, len(programs), 64):
        batch = programs[start:start+64]
        encoded = tokenizer([p['text'] for p in batch], truncation=False,
            return_attention_mask=False, return_token_type_ids=False, verbose=False)['input_ids']
        for p, ids in zip(batch, encoded):
            lengths[p['split']].append(len(ids))
            # Actual max-length tokenization uses a final SEP, rather than a sliced token list.
            prefix = ids if len(ids) <= 512 else ids[:511] + [tokenizer.sep_token_id]
            h = hashlib.sha256(np.asarray(prefix, dtype=np.int32).tobytes()).hexdigest()
            prefixes[h].add(p['split'])
            prefix_programs[h].append((p['idx'], p['problem_id']))
        if start % 6400 == 0:
            print(f'Token profile {start}/{len(programs)}', flush=True)
    return {'max_len': 512, 'special_tokens_included': True,
        'splits': {s: {'n': len(v), 'p50': float(np.percentile(v, 50)),
            'p90': float(np.percentile(v, 90)), 'max': max(v),
            'fraction_truncated': float(np.mean(np.asarray(v) > 512))} for s, v in lengths.items()},
        'identical_tokenized_input_groups_spanning_splits': sum(len(v) > 1 for v in prefixes.values()),
        'cross_problem_identical_tokenized_input_ids': sorted(i for group in prefix_programs.values()
            if len({p for _, p in group}) > 1 for i, _ in group),
        'prefix_note': 'Before outcomes, exclude all cross-problem identical max-length model inputs'}


def prepare(root, tokenizer_dir, source_archive=None):
    from transformers import AutoTokenizer
    root = Path(root).resolve()
    if root.exists():
        raise ValueError('Experiment root exists; preserve it and inspect before continuing')
    root.mkdir(parents=True)
    source = root / 'source'; source.mkdir()
    archive = source / 'Project_CodeNet_Java250.tar.gz'
    if source_archive is not None:
        if Path(source_archive).stat().st_size != SOURCE_BYTES:
            raise ValueError('Cached archive has wrong size')
        with Path(source_archive).open('rb') as source_file, archive.open('xb') as out:
            shutil.copyfileobj(source_file, out)
    else:
        with urllib.request.urlopen(URL, timeout=90) as response, archive.open('xb') as out:
            while block := response.read(1024**2):
                out.write(block)
    if archive.stat().st_size != SOURCE_BYTES:
        raise ValueError('Source size differs from verified official archive')
    programs = read_archive(archive)
    programs, removed = deduplicate(programs)
    splits = problem_splits(p['problem_id'] for p in programs)
    if {s: len(v) for s, v in splits.items()} != {'train': 125, 'valid': 62, 'test': 63}:
        raise ValueError('A problem class disappeared during deduplication')
    partition = {p: s for s, ids in splits.items() for p in ids}
    order = {'train': 0, 'valid': 1, 'test': 2}
    programs.sort(key=lambda p: (order[partition[p['problem_id']]], p['problem_id'], p['submission_id']))
    groups = {s: defaultdict(list) for s in splits}
    for idx, p in enumerate(programs):
        p.update(idx=idx, split=partition[p['problem_id']], sha1=hashlib.sha1(p['text'].strip().encode()).hexdigest())
        groups[p['split']][p['problem_id']].append(idx)
    if min(len(v) for g in groups.values() for v in g.values()) < 20:
        raise ValueError('Deduplication left too few solutions in a problem')
    inputs = root / 'inputs'; inputs.mkdir()
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), local_files_only=True)
    preflight = token_profile(programs, tokenizer)
    excluded = set(preflight['cross_problem_identical_tokenized_input_ids'])
    if excluded:
        removed.extend({'problem_id': p['problem_id'], 'submission_id': p['submission_id'],
            'reason': 'different_problem_identical_512_token_input',
            'normalized_sha256': p['normalized_sha256']} for p in programs if p['idx'] in excluded)
        programs = [p for p in programs if p['idx'] not in excluded]
        groups = {s: defaultdict(list) for s in splits}
        for idx, p in enumerate(programs):
            p['idx'] = idx
            groups[p['split']][p['problem_id']].append(idx)
        if any(len(groups[s]) != len(splits[s]) for s in splits) or min(len(v) for g in groups.values() for v in g.values()) < 20:
            raise ValueError('Identical-input cleanup left too few solutions')
    profile = token_profile(programs, tokenizer)
    if profile['identical_tokenized_input_groups_spanning_splits'] or profile['cross_problem_identical_tokenized_input_ids']:
        raise ValueError('Ambiguous or cross-split identical model inputs remain')
    save(inputs / 'precleanup_token_profile.json', preflight)
    with (inputs / 'fragments.jsonl').open('x') as f:
        for p in programs:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    stream = anchor_stream(groups['train'])
    save(inputs / 'anchor_stream.json', stream)
    (inputs / 'pairs_train.tsv').write_text(''.join(f'{a}\t{p}\t1\n' for a, p in stream))
    for split in ('valid', 'test'):
        rows = evaluation_pairs(groups[split], seed=SPLIT_SEED + (1 if split == 'valid' else 2))
        (inputs / f'pairs_{split}.tsv').write_text(''.join(f'{a}\t{b}\t{y}\n' for a, b, y in rows))
    save(inputs / 'deduplication.json', {'removed': removed, 'n_removed': len(removed),
         'rule': 'Remove cross-problem comment/layout-equivalent or identical 512-token-input groups; keep lowest normalized ID within a problem'})
    save(inputs / 'truncation_profile.json', profile)
    protocol = {'experiment': VERSION, 'source_url': URL, 'source_bytes': SOURCE_BYTES,
        'source_sha256': digest(archive), 'original_programs': 75000, 'retained_programs': len(programs),
        'dataset_kind': 'whole-program problem-based similarity; not BigCloneBench method-clone ground truth',
        'source_status': 'official curated Java250 membership; submissions not re-executed/rejudged',
        'problem_split_seed': SPLIT_SEED, 'problems': splits, 'split_problem_counts': {s: len(v) for s, v in splits.items()},
        'split_program_counts': {s: sum(len(v) for v in g.values()) for s, g in groups.items()},
        'pair_rule': 'same problem = positive; different problem = negative; not a proof of semantic equivalence',
        'eval_pairs_per_split': EVAL_PAIRS, 'eval_positive_fraction': .5,
        'anchor_positive_pairs': 1600, 'negatives_per_anchor': 20, 'triplets_per_condition': 32000,
        'conditions': NAMES, 'training_seeds': [13], 'mining_seed': 13,
        'training_recipe': RECIPE, 'ranking': 'complete training-only different-problem pool; no filters or padding; ID tie breaks',
        'bm25_scope': 'training-only corpus statistics; same historical tokenization/BM25 formula',
        'semantic_scope': 'untouched pinned GraphCodeBERT base; training-only fp32 normalized embeddings',
        'threshold': 'tie-safe validation max-F1; fixed for test; no test-driven selection',
        'differences_from_codexglue': ['whole programs', 'problem-disjoint splits', 'training-only BM25 statistics/candidate corpus',
            'complete problem-label candidate eligibility', '20000 balanced pairs per evaluation split',
            'comment/layout deduplication and cross-problem identical-512-token-input exclusion', 'tie-safe validation threshold selection'],
        'non_goals': ['no seeds 14/15', 'no filter sweep', 'no hyperparameter tuning', 'no HF/Git publication'],
        'tokenizer_file_hashes': {n: digest(Path(tokenizer_dir)/n) for n in
             ('config.json', 'merges.txt', 'vocab.json', 'special_tokens_map.json', 'tokenizer_config.json')}}
    save(inputs / 'dataset_protocol.json', protocol)
    save(inputs / 'dataset_freeze.json', {'experiment': VERSION,
        'sha256': {p.name: digest(p) for p in sorted(inputs.iterdir()) if p.is_file()}})
    verify_dataset(inputs)
    print(json.dumps({'retained': len(programs), 'removed': len(removed), 'truncation': profile}), flush=True)


def verify_dataset(inputs):
    inputs = Path(inputs)
    freeze = json.loads((inputs / 'dataset_freeze.json').read_text())
    if freeze['experiment'] != VERSION:
        raise ValueError('Wrong dataset identity')
    expected = {'fragments.jsonl', 'anchor_stream.json', 'pairs_train.tsv', 'pairs_valid.tsv',
                'pairs_test.tsv', 'deduplication.json', 'precleanup_token_profile.json',
                'truncation_profile.json', 'dataset_protocol.json'}
    if set(freeze['sha256']) != expected:
        raise ValueError('Incomplete frozen dataset inventory')
    for name, sha in freeze['sha256'].items():
        if Path(name).name != name or digest(inputs / name) != sha:
            raise ValueError('Dataset input hash changed: ' + name)
    protocol = json.loads((inputs / 'dataset_protocol.json').read_text())
    if (protocol['training_seeds'] != [13] or protocol['training_recipe'] != RECIPE
            or protocol['conditions'] != NAMES or protocol['eval_pairs_per_split'] != EVAL_PAIRS):
        raise ValueError('Protocol differs from approved pilot')
    profile = json.loads((inputs/'truncation_profile.json').read_text())
    if profile['identical_tokenized_input_groups_spanning_splits'] or profile['cross_problem_identical_tokenized_input_ids']:
        raise ValueError('Unresolved identical model-input leakage')
    programs = read_jsonl(inputs / 'fragments.jsonl')
    if [p['idx'] for p in programs] != list(range(len(programs))):
        raise ValueError('Invalid canonical IDs')
    if len({p['normalized_sha256'] for p in programs}) != len(programs):
        raise ValueError('Normalized duplicates remain')
    partition = {p: s for s, ids in protocol['problems'].items() for p in ids}
    if len(partition) != sum(len(v) for v in protocol['problems'].values()):
        raise ValueError('Problem overlaps across splits')
    for p in programs:
        if partition[p['problem_id']] != p['split'] or normalized_hash(p['text']) != p['normalized_sha256']:
            raise ValueError('Program identity/partition mismatch')
    for split in ('valid', 'test'):
        rows = pairs(inputs / f'pairs_{split}.tsv')
        if len(rows) != EVAL_PAIRS or sum(y for _, _, y in rows) != EVAL_PAIRS // 2:
            raise ValueError('Evaluation balance changed')
        if len({tuple(sorted((a, b))) for a, b, _ in rows}) != len(rows):
            raise ValueError('Repeated evaluation pair')
        for a, b, y in rows:
            pa, pb = programs[a], programs[b]
            if a == b or pa['split'] != split or pb['split'] != split or y != int(pa['problem_id'] == pb['problem_id']):
                raise ValueError('Evaluation label/split violation')
    stream = [tuple(v) for v in json.loads((inputs / 'anchor_stream.json').read_text())]
    if len(stream) != 1600 or len({a for a, _ in stream}) != 1600:
        raise ValueError('Training anchor budget changed')
    for a, p in stream:
        if a == p or programs[a]['split'] != 'train' or programs[p]['split'] != 'train' or programs[a]['problem_id'] != programs[p]['problem_id']:
            raise ValueError('Training positive/split violation')
    return programs, protocol, stream


class TrainingBM25:
    """Same rank_bm25 arithmetic, with sparse postings instead of scanning absent terms."""
    def __init__(self, texts):
        from .mining.bm25_index import BM25Index
        original = BM25Index(texts)
        self.tokens, self.bm = original._corpus, original._bm
        postings = defaultdict(list)
        for i, freq in enumerate(self.bm.doc_freqs):
            for word, count in freq.items():
                postings[word].append((i, count))
        self.postings = {w: (np.array([i for i, _ in v]), np.array([c for _, c in v])) for w, v in postings.items()}
        self.length = np.array(self.bm.doc_len)

    def topk_candidates(self, anchor, candidates, k):
        scores = np.zeros(len(self.tokens))
        bm = self.bm
        for word in self.tokens[anchor]:
            ids, freq = self.postings[word]
            scores[ids] += bm.idf.get(word, 0) * (freq * (bm.k1 + 1) /
                (freq + bm.k1 * (1 - bm.b + bm.b * self.length[ids] / bm.avgdl)))
        ids = sorted(set(candidates) - {anchor})
        if any(i < 0 or i >= len(scores) for i in ids):
            raise ValueError('Candidate is outside training corpus')
        order = sorted(ids, key=lambda i: (-scores[i], i))[:k]
        return [(i, float(scores[i])) for i in order]


def mine(inputs, base):
    from .mining.semantic_index import encode_corpus, SemanticIndex
    inputs = Path(inputs)
    programs, protocol, stream = verify_dataset(inputs)
    train = [p for p in programs if p['split'] == 'train']
    ids = [p['idx'] for p in train]
    if ids != list(range(len(ids))):
        raise ValueError('Training IDs must be a dense prefix; validation must not enter index')
    embeddings = encode_corpus([p['text'] for p in train], model_id=str(base), max_len=512,
                              batch_size=32, device='cuda')
    if not np.isfinite(embeddings).all() or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-4):
        raise ValueError('Invalid base embeddings')
    np.save(inputs / 'corpus_emb.npy', embeddings)
    from demo.prepare_compare import BASE, BASE_REVISION
    save(inputs / 'corpus_emb.meta.json', {'version': VERSION, 'model': BASE, 'revision': BASE_REVISION,
        'n': len(train), 'pooling': 'mean', 'max_len': 512, 'training_only': True,
        'dtype': 'float32', 'embedding_sha256': digest(inputs/'corpus_emb.npy')})
    groups = defaultdict(set)
    for p in train:
        groups[p['problem_id']].add(p['idx'])
    all_ids = set(ids)
    by_problem = {p: sorted(all_ids - v) for p, v in groups.items()}
    pools = {a: by_problem[programs[a]['problem_id']] for a, _ in stream}
    print('Mining three full training-only candidate pools.', flush=True)
    rows = mine_sets(stream, pools, TrainingBM25([p['text'] for p in train]), SemanticIndex(embeddings, ids))
    summary = {'_run': {'version': VERSION, 'seed': SEED, 'k': 20, 'n_anchors': 1600}, 'pool_min': min(map(len, pools.values()))}
    for condition, triples in rows.items():
        with (inputs / f'triples_{condition}.jsonl').open('x') as f:
            for r in triples:
                f.write(json.dumps(r) + '\n')
        cosines = [float(embeddings[r['anchor']] @ embeddings[r['negative']]) for r in triples]
        summary[condition] = {'name': NAMES[condition], 'triples': len(triples), 'padding': 0,
            'base_cosine_mean': float(np.mean(cosines)), 'base_cosine_sd': float(np.std(cosines, ddof=1))}
    summary['hardness_note'] = 'Descriptive measurement, not a legacy BigCloneBench G1 gate; no remine based on its outcome'
    save(inputs / 'mining_summary.json', summary)
    names = ['dataset_freeze.json', 'mining_summary.json', 'corpus_emb.npy', 'corpus_emb.meta.json',
             *(f'triples_{c}.jsonl' for c in NAMES)]
    save(inputs / 'mining_freeze.json', {'experiment': VERSION, 'sha256': {n: digest(inputs/n) for n in names}})
    verify_mining(inputs)


def verify_mining(inputs):
    inputs = Path(inputs)
    programs, protocol, stream = verify_dataset(inputs)
    freeze = json.loads((inputs / 'mining_freeze.json').read_text())
    if freeze['experiment'] != VERSION:
        raise ValueError('Wrong mining identity')
    expected = {'dataset_freeze.json', 'mining_summary.json', 'corpus_emb.npy', 'corpus_emb.meta.json',
                'triples_C1.jsonl', 'triples_C2.jsonl', 'triples_C3.jsonl'}
    if set(freeze['sha256']) != expected:
        raise ValueError('Incomplete frozen mining inventory')
    for name, sha in freeze['sha256'].items():
        if Path(name).name != name or digest(inputs/name) != sha:
            raise ValueError('Mining input changed')
    for condition in NAMES:
        triples = read_jsonl(inputs / f'triples_{condition}.jsonl')
        if len(triples) != 32000:
            raise ValueError('Triplet budget changed')
        for j, (a, p) in enumerate(stream):
            block = triples[j*20:(j+1)*20]
            if len({r['negative'] for r in block}) != 20:
                raise ValueError('Repeated negatives')
            for r in block:
                n = programs[r['negative']]
                if r['anchor'] != a or r['positive'] != p or n['split'] != 'train' or n['problem_id'] == programs[a]['problem_id']:
                    raise ValueError('Triplet label/split/anchor violation')
    return protocol


def evaluate(condition, out, *, seed=SEED):
    from . import evaluate as EV
    from .data.prepare_data import load_fragments, load_pairs
    from .train import set_seed
    set_seed(seed)
    frags = load_fragments()
    split_pairs = {s: load_pairs(s) for s in ('valid', 'test')}
    ids = sorted({i for rows in split_pairs.values() for a, b, _ in rows for i in (a, b)})
    embed, _, note = EV.default_embed_fn(condition, seed, device='cuda')
    vectors = np.asarray(embed([frags[i] for i in ids]), dtype=np.float32)
    lookup = dict(zip(ids, vectors))
    scores = {s: EV.pair_cosines(lookup, rows).astype(np.float32) for s, rows in split_pairs.items()}
    labels = {s: np.array([y for _, _, y in rows], dtype=np.int8) for s, rows in split_pairs.items()}
    threshold = select_threshold(scores['valid'], labels['valid'])
    result = {'experiment': VERSION, 'condition': condition, 'seed': seed, 'model': note,
        'threshold': threshold, 'threshold_policy': 'tie-safe max-F1 on validation only',
        'valid': EV.precision_recall_f1(scores['valid'], labels['valid'], threshold),
        'test': EV.precision_recall_f1(scores['test'], labels['test'], threshold),
        'test_map_at_r': EV.map_at_r(scores['test'], labels['test']),
        'metric_note': 'Pair-ranked AP@R as in original pipeline, not per-query retrieval MAP@R'}
    result['test_f1'] = result['test']['f1']
    save(out / 'eval_metrics.json', result)
    np.savez_compressed(out / 'predictions.npz', threshold=np.float64(threshold),
        valid_scores=scores['valid'], valid_labels=labels['valid'], test_scores=scores['test'], test_labels=labels['test'])
    return result


def train_one(inputs, base_assets, condition, *, seed=SEED):
    import torch
    from . import settings as S, train as TR
    from demo.prepare_compare import BASE, BASE_REVISION, BASE_FILES
    if condition not in NAMES or seed not in (13, 14, 15) or not torch.cuda.is_available():
        raise ValueError('Unapproved condition or CUDA unavailable')
    for name, expected in RECIPE.items():
        if getattr(S, name) != expected:
            raise ValueError('Historical recipe drift: ' + name)
    inputs, base_assets = Path(inputs).resolve(), Path(base_assets).resolve()
    verify_mining(inputs)
    manifest = json.loads((base_assets/'inference_manifest.json').read_text())
    if manifest['base_model'] != BASE or manifest['base_revision'] != BASE_REVISION:
        raise ValueError('Wrong base identity')
    for n in BASE_FILES:
        if digest(base_assets/'base'/n) != manifest['sha256']['base/'+n]:
            raise ValueError('Base file hash mismatch')
    S.ARTIFACTS, S.VERSION, S.MODEL_ID = inputs, VERSION, str(base_assets/'base')
    S.SEEDS = (seed,)
    out = TR.run_dir(condition, seed)
    if out.exists():
        raise ValueError('Run exists; refuse overwrite or weight-only continuation')
    TR.train(condition, seed, device='cuda')
    gc.collect(); torch.cuda.empty_cache()
    result = evaluate(condition, out, seed=seed)
    print('JAVA250_RESULT ' + json.dumps({'condition': condition, 'test_f1': result['test_f1']}), flush=True)
    return out, result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--action', choices=['prepare', 'mine', 'train', 'reference'], default='prepare')
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--tokenizer-dir', type=Path)
    ap.add_argument('--source-archive', type=Path)
    ap.add_argument('--base-assets', type=Path)
    ap.add_argument('--condition', choices=list(NAMES))
    args = ap.parse_args()
    if args.action == 'prepare':
        if not args.tokenizer_dir:
            ap.error('prepare requires --tokenizer-dir')
        prepare(args.root, args.tokenizer_dir, args.source_archive)
    elif args.action == 'mine':
        if not args.base_assets:
            ap.error('mine requires --base-assets')
        mine(args.root/'inputs', args.base_assets/'base')
    elif args.action == 'train':
        if not args.base_assets or not args.condition:
            ap.error('train requires --base-assets and --condition')
        train_one(args.root/'inputs', args.base_assets, args.condition)
    else:
        from . import settings as S
        if not args.base_assets:
            ap.error('reference requires --base-assets')
        verify_mining(args.root/'inputs')
        S.ARTIFACTS, S.VERSION, S.MODEL_ID = (args.root/'inputs').resolve(), VERSION, str((args.base_assets/'base').resolve())
        out = args.root/'reference'
        out.mkdir(exist_ok=False)
        evaluate('C0', out)


if __name__ == '__main__':
    main()
