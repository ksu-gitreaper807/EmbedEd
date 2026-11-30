"""Fixed-dose BCB false-negative intervention, isolated from all earlier results."""
from __future__ import annotations
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import random
import shutil

import numpy as np

from .labelled_only import pairs, read_jsonl, anchor_stream, candidate_pools, digest, EMBEDDING_SHA256
from .filter_sweep import select_threshold

VERSION = 'contamination-v1'
DOSES = {0: 0, 10: 2, 20: 4, 40: 8}
SEEDS = (13, 14, 15)
DATA = ('fragments.jsonl','pairs_train.tsv','pairs_valid.tsv','pairs_test.tsv','corpus_emb.meta.json')
RECIPE = {'MODEL_ID':'microsoft/graphcodebert-base','POOLING':'mean','OPTION_B_DATAFLOW':False,
    'BATCH':8,'EPOCHS':1,'MAX_LEN':512,'AMP_DTYPE':'float16','TRAIN_PAIRS_CAP':32000,
    'K_NEGATIVES':20,'LOSS':'triplet','TRIPLET_MARGIN':.1,'LR':2e-5,'WEIGHT_DECAY':.01,
    'WARMUP_STEPS':100,'GRAD_CLIP':1.,'GRAD_CHECKPOINT':False}


def save(path, value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


def plan():
    return [{'id':f'noise{dose:02d}_seed{seed}','dose':dose,'seed':seed,'slot':'C1'}
            for seed in SEEDS for dose in DOSES]


def eligibility(train, test_ids):
    positives, negatives = defaultdict(set), defaultdict(set)
    ids = set()
    for a,b,y in train:
        if y not in (0,1): raise ValueError('Invalid label')
        ids.update((a,b)); target=positives if y else negatives
        target[a].add(b); target[b].add(a)
    corpus=ids-set(test_ids)
    positive={a:sorted((positives[a]-negatives[a]-{a})&corpus) for a in ids}
    return candidate_pools(train,test_ids),positive,corpus


def replace_shortfalls(stream, clean, positives, corpus):
    original={a for a,_ in stream}
    eligible=[a for a in sorted(corpus-original) if len(clean.get(a,[]))>=20 and len(positives.get(a,[]))>=9]
    revised, replacements=[],[]
    for a,p in stream:
        if len(clean.get(a,[]))<20 or len(set(positives.get(a,[]))-{p})<8:
            if not eligible: raise ValueError('Insufficient replacement anchors')
            replacement=eligible.pop(0); positive=positives[replacement][0]
            replacements.append({'old_anchor':a,'old_positive':p,'anchor':replacement,'positive':positive})
            a,p=replacement,positive
        revised.append((a,p))
    if len({a for a,_ in revised})!=len(revised): raise ValueError('Repeated anchor')
    return revised,replacements


def make_ladder(stream, clean, positives):
    """Same clean baseline; nested slot/clone substitutions fixed across training seeds."""
    rng=random.Random(13)
    rows={d:[] for d in DOSES}; design=[]
    for a,p in stream:
        baseline=rng.sample(sorted(clean[a]),20)
        clones=rng.sample(sorted(set(positives[a])-{a,p}),8)
        slots=rng.sample(list(range(20)),8)
        design.append({'anchor':a,'positive':p,'baseline':baseline,'clone_order':clones,'slot_order':slots})
        for dose,count in DOSES.items():
            negatives=list(baseline)
            for slot,n in zip(slots[:count],clones[:count]): negatives[slot]=n
            if len(set(negatives))!=20: raise ValueError('Duplicate or conflicting negative candidates')
            rows[dose].extend({'anchor':a,'positive':p,'negative':n} for n in negatives)
    return rows,design


def link_data(root):
    root=Path(root)
    for dose in DOSES:
        folder=root/'configs'/f'noise{dose:02d}'
        for name in DATA:
            p=folder/name
            if not p.exists() and not p.is_symlink(): p.symlink_to('../../shared/'+name)


def prepare(source, embedding, root):
    source,embedding,root=map(lambda p:Path(p).resolve(),(source,embedding,root))
    if root.exists(): raise ValueError('Experiment exists; never overwrite')
    frozen=json.loads((source/'labelled_freeze.json').read_text())
    for name,sha in frozen['sha256'].items():
        if digest(source/name)!=sha: raise ValueError('Pinned source changed: '+name)
    if digest(embedding)!=EMBEDDING_SHA256: raise ValueError('Wrong untouched-base embeddings')
    train=pairs(source/'pairs_train.tsv')
    test_ids={i for a,b,_ in pairs(source/'pairs_test.tsv') for i in (a,b)}
    clean,positives,corpus=eligibility(train,test_ids)
    old_stream=anchor_stream(source/'triples_C1.jsonl')
    stream,replacements=replace_shortfalls(old_stream,clean,positives,corpus)
    if len(stream)!=1600 or len(replacements)!=7: raise ValueError('Preflight anchor assumptions changed')
    rows,design=make_ladder(stream,clean,positives)
    emb=np.load(embedding,allow_pickle=False)
    root.mkdir(parents=True); shared=root/'shared'; shared.mkdir()
    for name in DATA: shutil.copyfile(source/name,shared/name)
    save(shared/'intervention.json',design)
    diagnostics={}
    for dose,triples in rows.items():
        folder=root/'configs'/f'noise{dose:02d}'; folder.mkdir(parents=True)
        with (folder/'triples_C1.jsonl').open('x') as f:
            for row in triples: f.write(json.dumps(row)+'\n')
        cosines=np.array([float(emb[r['anchor']]@emb[r['negative']]) for r in triples])
        is_clone=np.array([r['negative'] in positives[r['anchor']] for r in triples])
        diagnostics[str(dose)]={'known_clone_slots':int(is_clone.sum()),'negative_slots':len(triples),
            'base_cosine_mean':float(cosines.mean()),'base_cosine_sd':float(cosines.std(ddof=1)),
            'clean_cosine_mean':float(cosines[~is_clone].mean()),
            'clone_cosine_mean':float(cosines[is_clone].mean()) if is_clone.any() else None}
        save(folder/'mining_summary.json',{'_run':{'version':VERSION,'mining_seed':13,'k':20,'n_anchors':1600},
            'C1':{'dose_percent':dose,'triples':32000,'known_clone_slots':int(is_clone.sum()),'padding':0}})
    link_data(root)
    save(root/'hardness_diagnostics.json',{'embedding_sha256':EMBEDDING_SHA256,'levels':diagnostics,
        'interpretation':'Label corruption changes similarity/difficulty too; this is not a hardness-matched mechanism isolation'})
    protocol={'experiment':VERSION,'plan':plan(),'doses':list(DOSES),'seeds':list(SEEDS),
        'original_input_revision':'e3144bea7732c20ab2803782282282be4fede7b4',
        'source_freeze_sha256':digest(source/'labelled_freeze.json'),'shared_source_sha256':{n:digest(source/n) for n in DATA},
        'anchor_positive_stream':stream,'replacements':replacements,'replacement_rule':'ascending eligible unused training-corpus anchor; smallest eligible positive',
        'training_recipe':RECIPE,'mining_seed':13,'triples_per_run':32000,'negatives_per_anchor':20,
        'contaminated_slots_per_anchor':{str(d):k for d,k in DOSES.items()},
        'intervention':'Nested random 0/2/4/8 slots per anchor; fixed clone and slot order across doses and all seeds',
        'clean_rule':'explicit symmetric train label0; no self, positive conflicts or test candidate IDs',
        'clone_rule':'explicit symmetric train label1; exclude self, paired positive, label0 conflicts, test candidate IDs; no inferred clones',
        'control':'Fresh 0% runs on revised common anchors; not historical L-random metrics',
        'threshold':'tie-safe max-F1 on validation, applied unchanged to fixed test; no dose selection on test',
        'limitations':['original cross-split anchor/positive overlap remains','dataset labels are not semantic proof',
            'corrupting labels also changes negative similarity','one fixed corruption realization, three optimizer seeds'],
        'authorization':{'owner_message':'start training','scope':'12 runs, 7 common replacements, workspace backups; no Java250 rerun or publication'}}
    save(root/'protocol.json',protocol)
    names=[p for p in root.rglob('*') if p.is_file() and not p.is_symlink()]
    save(root/'freeze.json',{'experiment':VERSION,'sha256':{str(p.relative_to(root)):digest(p) for p in sorted(names)}})
    verify(root)
    print(json.dumps({'experiment':VERSION,'runs':12,'replaced':7,'diagnostics':diagnostics,'freeze_sha256':digest(root/'freeze.json')},indent=2),flush=True)


def verify(root):
    root=Path(root)
    freeze=json.loads((root/'freeze.json').read_text())
    expected={'protocol.json','hardness_diagnostics.json','shared/intervention.json',
        *('shared/'+n for n in DATA),*(f'configs/noise{d:02d}/{n}' for d in DOSES for n in ('triples_C1.jsonl','mining_summary.json'))}
    if freeze['experiment']!=VERSION or set(freeze['sha256'])!=expected: raise ValueError('Wrong/incomplete frozen inventory')
    for name,sha in freeze['sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or digest(root/name)!=sha: raise ValueError('Frozen input mismatch')
    protocol=json.loads((root/'protocol.json').read_text())
    if protocol['plan']!=plan() or protocol['training_recipe']!=RECIPE or len(protocol['replacements'])!=7:
        raise ValueError('Unapproved campaign plan or recipe')
    for name,sha in protocol['shared_source_sha256'].items():
        if digest(root/'shared'/name)!=sha: raise ValueError('Original shared input changed')
    train=pairs(root/'shared/pairs_train.tsv'); test={i for a,b,_ in pairs(root/'shared/pairs_test.tsv') for i in(a,b)}
    clean,positives,corpus=eligibility(train,test)
    stream=[tuple(v) for v in protocol['anchor_positive_stream']]
    if len(stream)!=1600 or len({a for a,_ in stream})!=1600: raise ValueError('Anchor budget changed')
    # Original positive may be outside negative-candidate corpus, but must have label1 and no label0 conflict.
    positive_pairs={(a,b) for a,b,y in train if y==1}|{(b,a) for a,b,y in train if y==1}
    negative_pairs={(a,b) for a,b,y in train if y==0}|{(b,a) for a,b,y in train if y==0}
    if any(a==p or (a,p) not in positive_pairs or (a,p) in negative_pairs for a,p in stream):
        raise ValueError('Conflicting anchor-positive label')
    expected_rows,design=make_ladder(stream,clean,positives)
    if design!=json.loads((root/'shared/intervention.json').read_text()): raise ValueError('Corruption realization changed')
    for dose in DOSES:
        folder=root/'configs'/f'noise{dose:02d}'
        for name in DATA:
            if (folder/name).resolve()!=(root/'shared'/name).resolve(): raise ValueError('Shared link changed')
        actual=read_jsonl(folder/'triples_C1.jsonl')
        if actual!=expected_rows[dose] or len(actual)!=32000: raise ValueError('Dose, labels or order mismatch')
        if sum(r['negative'] in positives[r['anchor']] for r in actual)!=1600*DOSES[dose]:
            raise ValueError('Wrong exact contamination count')
    return protocol


def evaluate(seed,out,cfg,*,version=VERSION):
    from . import evaluate as EV
    from .data.prepare_data import load_fragments,load_pairs
    frags=load_fragments(); rows={s:load_pairs(s) for s in ('valid','test')}
    ids=sorted({i for pairs_ in rows.values() for a,b,_ in pairs_ for i in (a,b)})
    embed,_,note=EV.default_embed_fn('C1',seed,device='cuda')
    vectors=np.asarray(embed([frags[i] for i in ids]),dtype=np.float32); lookup=dict(zip(ids,vectors))
    scores={s:EV.pair_cosines(lookup,r).astype(np.float32) for s,r in rows.items()}
    labels={s:np.array([y for _,_,y in r],dtype=np.int8) for s,r in rows.items()}
    threshold=select_threshold(scores['valid'],labels['valid'])
    metrics={'experiment':version,'config':cfg,'seed':seed,'threshold':threshold,'model':note,
        'valid':EV.precision_recall_f1(scores['valid'],labels['valid'],threshold),
        'test':EV.precision_recall_f1(scores['test'],labels['test'],threshold),
        'test_map_at_r':EV.map_at_r(scores['test'],labels['test'])}
    metrics['test_f1']=metrics['test']['f1']
    save(out/'eval_metrics.json',metrics)
    np.savez_compressed(out/'predictions.npz',threshold=np.float64(threshold),
        valid_scores=scores['valid'],valid_labels=labels['valid'],test_scores=scores['test'],test_labels=labels['test'])
    return metrics


def config_name(cfg):
    return f"noise{cfg['dose']:02d}"


def run_one(root,identifier,base_assets,*,verify_fn=None,version=VERSION,folder_fn=config_name):
    import torch
    from . import settings as S,train as TR
    from demo.prepare_compare import BASE,BASE_REVISION,BASE_FILES
    root,base_assets=Path(root).resolve(),Path(base_assets).resolve()
    protocol=(verify_fn or verify)(root); cfg=next((c for c in protocol['plan'] if c['id']==identifier),None)
    if cfg is None or not torch.cuda.is_available(): raise ValueError('Unapproved run or CUDA unavailable')
    for name,value in RECIPE.items():
        if getattr(S,name)!=value: raise ValueError('Original recipe drift: '+name)
    manifest=json.loads((base_assets/'inference_manifest.json').read_text())
    if manifest['base_model']!=BASE or manifest['base_revision']!=BASE_REVISION: raise ValueError('Wrong base identity')
    for name in BASE_FILES:
        if digest(base_assets/'base'/name)!=manifest['sha256']['base/'+name]: raise ValueError('Base hash mismatch')
    S.ARTIFACTS=root/'configs'/folder_fn(cfg)
    S.VERSION,S.MODEL_ID=version,str(base_assets/'base')
    S.SEEDS=tuple(protocol['seeds'])  # Planned-seed metadata; optimizer seed is cfg['seed'].
    out=TR.run_dir('C1',cfg['seed'])
    if out.exists(): raise ValueError('Run exists; no silent overwrite or weight-only resume')
    TR.train('C1',cfg['seed'],device='cuda')
    gc.collect(); torch.cuda.empty_cache()
    metrics=evaluate(cfg['seed'],out,cfg,version=version)
    print('CONTAMINATION_RESULT '+json.dumps(metrics),flush=True)
    return cfg,out,metrics


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('prepare');q.add_argument('--source',type=Path,required=True);q.add_argument('--embedding',type=Path,required=True);q.add_argument('--root',type=Path,required=True)
    q=sub.add_parser('verify');q.add_argument('--root',type=Path,required=True)
    q=sub.add_parser('train');q.add_argument('--root',type=Path,required=True);q.add_argument('--id',required=True);q.add_argument('--base-assets',type=Path,required=True)
    a=p.parse_args()
    if a.action=='prepare': prepare(a.source,a.embedding,a.root)
    elif a.action=='verify': verify(a.root); print('Contamination inputs verified')
    else: run_one(a.root,a.id,a.base_assets)


if __name__=='__main__': main()
