"""Frozen C1 teacher filter on the original BM25/semantic candidate supplies."""
from __future__ import annotations
from collections import defaultdict
import gc
import json
from pathlib import Path
import shutil
import time

import numpy as np

from . import contamination as Original
from .filter_sweep import DATA_FILES, select_threshold
from .labelled_only import anchor_stream, digest, pairs, read_jsonl

VERSION = 'meaning-filter-v1'
RECIPE = Original.RECIPE
DATA = DATA_FILES


def plan():
    return [{'id': f'{method}_c1filter_seed13', 'method': method, 'seed': 13, 'slot': 'C1'}
            for method in ('bm25', 'semantic')]


def config_name(cfg):
    return cfg['method'] + '_c1filter'


def select_negatives(anchor, positive, ranked, corpus, known_clones, vectors, threshold, k=20):
    """Ranked-first, then corpus-order top-up. Never relax the teacher cutoff."""
    if not np.isfinite(threshold):
        raise ValueError('Nonfinite teacher threshold')
    selected, seen = [], set()
    stats = defaultdict(int)
    corpus_set = set(corpus)
    # Match the original bouncer's top-up order, but keep the C1 rule strict.
    for source, supply in (('ranked', ranked), ('padding', corpus)):
        for n in supply:
            if n in seen:
                continue
            seen.add(n)
            if n in (anchor, positive) or n in known_clones or n not in corpus_set:
                stats['ineligible'] += 1
                continue
            score = float(np.sum(vectors[anchor] * vectors[n], dtype=np.float32))
            if score >= threshold:
                stats[source + '_teacher_rejected'] += 1
                continue
            selected.append(n)
            stats[source + '_selected'] += 1
            if len(selected) == k:
                return selected, dict(stats)
    raise ValueError(f'Anchor {anchor}: fewer than {k} legal negatives; no cutoff relaxation')


def link_data(root):
    for cfg in plan():
        folder = Path(root) / 'configs' / config_name(cfg)
        for name in DATA:
            p = folder / name
            if not p.exists() and not p.is_symlink():
                p.symlink_to('../../shared/' + name)


def prepare(sweep, teacher, base_assets, root, *, precomputed=None):
    """Fixed teacher inference; validation-only calibration; freeze before training."""
    import torch
    from . import encoder, train
    from . import filter_sweep as F
    from demo.prepare_compare import BASE, BASE_REVISION, BASE_FILES

    sweep, teacher, base_assets, root = map(lambda p: Path(p).resolve(),
                                          (sweep, teacher, base_assets, root))
    if root.exists():
        raise ValueError('Preserve existing experiment; no overwrite')
    F.verify(sweep)
    teacher_manifest = teacher / 'backup_manifest.json'
    receipt = json.loads((teacher / 'local_backup_verified.json').read_text())
    manifest = json.loads(teacher_manifest.read_text())
    if digest(teacher_manifest) != receipt['manifest_sha256'] or manifest['run'] != 'C1_13':
        raise ValueError('Unverified teacher')
    for name, entry in manifest['files'].items():
        if digest(teacher / name) != entry['sha256']:
            raise ValueError('Teacher backup changed')
    teacher_config = json.loads((teacher / 'run_config.json').read_text())
    if teacher_config['condition'] != 'C1' or teacher_config['seed'] != 13:
        raise ValueError('Wrong teacher scope')
    base = json.loads((base_assets / 'inference_manifest.json').read_text())
    if base['base_model'] != BASE or base['base_revision'] != BASE_REVISION:
        raise ValueError('Wrong teacher base')
    for name in BASE_FILES:
        if digest(base_assets / 'base' / name) != base['sha256']['base/' + name]:
            raise ValueError('Teacher base changed')
    root.mkdir(parents=True)
    shutil.copytree(sweep / 'shared', root / 'shared')
    fragments = read_jsonl(root / 'shared/fragments.jsonl')
    if [r['idx'] for r in fragments] != list(range(len(fragments))):
        raise ValueError('Noncanonical fragment identity')
    if precomputed is None:
        train.set_seed(13)
        torch.set_num_threads(8)
        tok, model, device = encoder.load_encoder(str(base_assets / 'base'), 'cpu')
        checkpoint = train.load_trained_checkpoint(teacher / 'checkpoint.pt', model)
        if checkpoint['step'] != 4000:
            raise ValueError('Incomplete teacher training')
        model.eval()
        print('Encoding frozen labelled-random C1 teacher on CPU; no new training yet', flush=True)
        vectors = encoder.encode_texts(model, tok, [r['text'] for r in fragments], max_len=512,
                                      device=device, batch_size=8, amp_dtype='float32', progress_every=256)
        del model, tok
        gc.collect()
        scoring_device = 'cpu'
    else:
        precomputed = Path(precomputed)
        info = json.loads((precomputed / 'receipt.json').read_text())
        expected = {'teacher_sha256':digest(teacher / 'checkpoint.pt'),
                    'fragments_sha256':digest(root / 'shared/fragments.jsonl'),
                    'encoder_sha256':digest(Path(encoder.__file__)), 'amp_dtype':'float32', 'max_len':512}
        if any(info.get(k) != v for k,v in expected.items()) or digest(precomputed / 'teacher_embeddings.npy') != info['embedding_sha256']:
            raise ValueError('Precomputed teacher provenance mismatch')
        if info['step'] != 4000 or info['device'] != 'cuda':
            raise ValueError('Incomplete/wrong teacher inference')
        vectors = np.load(precomputed / 'teacher_embeddings.npy', allow_pickle=False)
        checkpoint = {'step':info['step'], 'fingerprint':info['fingerprint']}
        scoring_device = 'cuda'
    if not np.isfinite(vectors).all():
        raise ValueError('Nonfinite teacher embeddings')
    np.save(root / 'shared/teacher_embeddings.npy', vectors, allow_pickle=False)
    valid = pairs(root / 'shared/pairs_valid.tsv')
    scores = np.array([np.sum(vectors[a] * vectors[b], dtype=np.float32) for a,b,_ in valid], dtype=np.float32)
    labels = np.array([y for _,_,y in valid], dtype=np.int8)
    threshold = select_threshold(scores, labels)
    from .evaluate import precision_recall_f1
    Original.save(root / 'teacher_calibration.json', {
        'rule': 'maximum validation F1 at distinct score boundaries; largest threshold on ties',
        'threshold': threshold, 'scoring': scoring_device+' float32; same encoder pooling/tokenization; no test labels used',
        'n_validation_pairs': len(valid), 'teacher_checkpoint_sha256': digest(teacher / 'checkpoint.pt'),
        'validation_metrics':precision_recall_f1(scores,labels,threshold),
        'teacher_manifest_sha256': digest(teacher_manifest), 'teacher_fingerprint': checkpoint['fingerprint'],
        'teacher_origin': str(teacher), 'teacher_step': checkpoint['step'],
        'encoder_sha256':digest(Path(encoder.__file__)), 'base_revision':BASE_REVISION,
        'precomputed_receipt_sha256':digest(Path(precomputed) / 'receipt.json') if precomputed else None,
        'historical_fp16_threshold': json.loads((teacher / 'eval_metrics.json').read_text())['threshold']})
    supplies = json.loads((root / 'shared/ranked_supplies.json').read_text())
    stream = anchor_stream(sweep / 'configs/bm25_j30_h00/triples_C2.jsonl')
    training = pairs(root / 'shared/pairs_train.tsv')
    test_ids = {i for a,b,_ in pairs(root / 'shared/pairs_test.tsv') for i in (a,b)}
    corpus = sorted({i for a,b,_ in training for i in (a,b)} - test_ids)
    clones = defaultdict(set)
    for a,b,y in training:
        if y == 1:
            clones[a].add(b); clones[b].add(a)
    if len(stream) != 1600 or len(corpus) != 6451:
        raise ValueError('Original anchors/candidate corpus drift')
    for cfg in plan():
        folder = root / 'configs' / config_name(cfg)
        folder.mkdir(parents=True)
        totals = defaultdict(int)
        with (folder / 'triples_C1.jsonl').open('x') as out:
            for a,p in stream:
                negatives, stats = select_negatives(a,p,supplies[cfg['method']][str(a)],corpus,clones[a],vectors,threshold)
                for key,value in stats.items(): totals[key] += value
                for n in negatives:
                    out.write(json.dumps({'anchor':a,'positive':p,'negative':n}) + '\n')
        Original.save(folder / 'mining_summary.json', {'_run': {'version':VERSION,'seed':13,'k':20,'n_anchors':1600},
            'C1': {'method':cfg['method'], 'triples':32000, 'teacher_threshold':threshold,
                   'stats':dict(totals), 'jaccard_filter':False, 'skip':0}})
        print('Prepared', cfg['id'], dict(totals), flush=True)
    link_data(root)
    protocol = {'experiment':VERSION,'plan':plan(),'seeds':[13],'training_recipe':RECIPE,
        'frozen_before_new_training_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
        'planned_training_runs':2, 'source_sweep_freeze_sha256':digest(sweep / 'freeze.json'),
        'shared_source_sha256':{name:digest(sweep / 'shared' / name) for name in (*DATA,'ranked_supplies.json')},
        'anchor_positive_stream':stream, 'candidate_rule':'Original top-400 supplies and train-minus-test candidate corpus; exclude known train clones, self and paired positive',
        'filter_rule':'Reject C1 cosine >= frozen validation-selected teacher threshold; no Jaccard and no head skip',
        'padding':'Only teacher-legal candidates, corpus order; abort if fewer than 20, never relax filter',
        'teacher':'Frozen labelled-random C1 seed13 recovery; '+scoring_device+' float32 scoring calibrated on validation only',
        'comparators':'Historical original unfiltered and Jaccard sweep seed13; candidate supplies/anchors matched, not a teacher-training ablation',
        'limitations':['one training seed','teacher rejection is not proof of clone status',
            'historical anchor/positive split overlap remains','teacher trained on benchmark training labels',
            'teacher validation calibration reuses benchmark validation; no independent filter calibration set'],
        'authorization':'setup and run training for 1: BM25 and semantic C1 meaning filter seed13 only; no other seeds or experiments'}
    Original.save(root / 'protocol.json', protocol)
    paths = [p for p in root.rglob('*') if p.is_file() and not p.is_symlink()]
    Original.save(root / 'freeze.json', {'experiment':VERSION,'sha256':{str(p.relative_to(root)):digest(p) for p in sorted(paths)}})
    verify(root)
    print('FROZEN: two seed13 runs; teacher threshold', threshold, flush=True)


def verify(root):
    root = Path(root)
    freeze = json.loads((root / 'freeze.json').read_text())
    expected = {'protocol.json','teacher_calibration.json','shared/teacher_embeddings.npy',
                'shared/ranked_supplies.json', *('shared/' + n for n in DATA),
                *(f'configs/{config_name(c)}/{n}' for c in plan() for n in ('triples_C1.jsonl','mining_summary.json'))}
    if freeze['experiment'] != VERSION or set(freeze['sha256']) != expected:
        raise ValueError('Incomplete frozen inventory')
    for name,sha in freeze['sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or digest(root / name) != sha:
            raise ValueError('Frozen meaning-filter input changed')
    protocol = json.loads((root / 'protocol.json').read_text())
    if protocol['plan'] != plan() or protocol['seeds'] != [13] or protocol['training_recipe'] != RECIPE:
        raise ValueError('Unapproved training scope/recipe')
    for name,sha in protocol['shared_source_sha256'].items():
        if digest(root / 'shared' / name) != sha:
            raise ValueError('Historical source changed')
    vectors = np.load(root / 'shared/teacher_embeddings.npy', allow_pickle=False)
    if vectors.shape != (8063,768) or not np.isfinite(vectors).all():
        raise ValueError('Invalid teacher vectors')
    threshold = json.loads((root / 'teacher_calibration.json').read_text())['threshold']
    supplies = json.loads((root / 'shared/ranked_supplies.json').read_text())
    training = pairs(root / 'shared/pairs_train.tsv')
    test_ids = {i for a,b,_ in pairs(root / 'shared/pairs_test.tsv') for i in (a,b)}
    corpus = sorted({i for a,b,_ in training for i in (a,b)} - test_ids)
    clones = defaultdict(set)
    for a,b,y in training:
        if y == 1: clones[a].add(b); clones[b].add(a)
    for cfg in plan():
        folder = root / 'configs' / config_name(cfg)
        for name in DATA:
            if (folder / name).resolve() != (root / 'shared' / name).resolve():
                raise ValueError('Foreign data link')
        rows = read_jsonl(folder / 'triples_C1.jsonl')
        if len(rows) != 32000:
            raise ValueError('Wrong training budget')
        for j,(a,p) in enumerate(protocol['anchor_positive_stream']):
            expected,_ = select_negatives(a,p,supplies[cfg['method']][str(a)],corpus,clones[a],vectors,threshold)
            if rows[j*20:(j+1)*20] != [{'anchor':a,'positive':p,'negative':n} for n in expected]:
                raise ValueError('Filter/ranking/eligibility mismatch')
    return protocol


def run_one(root, identifier, base_assets):
    return Original.run_one(root, identifier, base_assets, verify_fn=verify, version=VERSION, folder_fn=config_name)
