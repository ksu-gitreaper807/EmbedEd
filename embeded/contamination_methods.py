"""Seed-13 Random/BM25/Semantic crossed with four fixed corruption doses."""
from pathlib import Path
import json
import shutil
import numpy as np

from . import contamination as Original
from .labelled_only import digest,read_jsonl,pairs,EMBEDDING_SHA256

VERSION='contamination-methods-v2'
METHODS=('random','bm25','semantic')
DOSES=Original.DOSES
RECIPE=Original.RECIPE


def plan():
    return [{'id':f'{method}_noise{dose:02d}_seed13','method':method,'dose':dose,'seed':13,'slot':'C1'}
            for method in METHODS for dose in DOSES]


def config_name(cfg): return f"{cfg['method']}_noise{cfg['dose']:02d}"


def link_data(root):
    for cfg in plan():
        folder=Path(root)/'configs'/config_name(cfg)
        for name in Original.DATA:
            p=folder/name
            if not p.exists() and not p.is_symlink(): p.symlink_to('../../shared/'+name)


def prepare(previous,embedding,root):
    from .mining.bm25_index import BM25Index
    from .mining.semantic_index import SemanticIndex
    previous,embedding,root=map(Path,(previous,embedding,root))
    old=Original.verify(previous)
    if root.exists(): raise ValueError('New experiment root already exists')
    if digest(embedding)!=EMBEDDING_SHA256: raise ValueError('Wrong original base embeddings')
    rows=read_jsonl(previous/'shared/fragments.jsonl');texts=[r['text'] for r in rows]
    if [r['idx'] for r in rows]!=list(range(len(rows))): raise ValueError('Noncanonical IDs')
    train=pairs(previous/'shared/pairs_train.tsv');test={i for a,b,_ in pairs(previous/'shared/pairs_test.tsv') for i in(a,b)}
    clean,positive,_=Original.eligibility(train,test)
    stream=[tuple(p) for p in old['anchor_positive_stream']]
    design=json.loads((previous/'shared/intervention.json').read_text())
    emb=np.load(embedding,allow_pickle=False);bm=BM25Index(texts);sem=SemanticIndex(emb,list(range(len(texts))))
    root.mkdir(parents=True);shutil.copytree(previous/'shared',root/'shared')
    summaries={}
    for method in METHODS:
        baselines={}
        for index,(a,p) in enumerate(stream):
            if method=='random': base=design[index]['baseline']
            else:
                ranker=bm if method=='bm25' else sem
                base=[n for n,_ in ranker.topk_candidates(a,clean[a],20)]
            if len(set(base))!=20 or not set(base)<=set(clean[a]): raise ValueError('Invalid clean baseline')
            baselines[a]=base
            if index%400==0: print('Clean mining',method,index,'/1600',flush=True)
        for dose,count in DOSES.items():
            cfg=next(c for c in plan() if c['method']==method and c['dose']==dose)
            folder=root/'configs'/config_name(cfg);folder.mkdir(parents=True)
            values=[]
            with (folder/'triples_C1.jsonl').open('x') as f:
                for record in design:
                    a,p=record['anchor'],record['positive'];negative=list(baselines[a])
                    for slot,n in zip(record['slot_order'][:count],record['clone_order'][:count]): negative[slot]=n
                    if len(set(negative))!=20: raise ValueError('Duplicate negative')
                    for n in negative:
                        f.write(json.dumps({'anchor':a,'positive':p,'negative':n})+'\n')
                        values.append(float(emb[a]@emb[n]))
            summaries[cfg['id']]={'base_cosine_mean':float(np.mean(values)),'base_cosine_sd':float(np.std(values,ddof=1))}
            Original.save(folder/'mining_summary.json',{'_run':{'version':VERSION,'mining_seed':13,'k':20,'n_anchors':1600},
                'C1':{'method':method,'dose_percent':dose,'triples':32000,'known_clone_slots':1600*count,'padding':0}})
            if method=='random' and digest(folder/'triples_C1.jsonl')!=digest(previous/'configs'/f'noise{dose:02d}'/'triples_C1.jsonl'):
                raise ValueError('Existing Random ladder changed; cannot import active run')
    link_data(root)
    protocol={**old,'experiment':VERSION,'plan':plan(),'seeds':[13],'methods':list(METHODS),
        'shared_source_sha256':old['shared_source_sha256'],'previous_freeze_sha256':digest(previous/'freeze.json'),
        'method_rule':'Only clean-negative selection differs; original corpus BM25 statistics/tokenization and untouched semantic embeddings',
        'cross_method_corruption':'Exact same anchors, positives, clone partners and slot positions; nested fixed draw',
        'authorization':{'owner_message':'yes commit to doing this','scope':'Random/BM25/Semantic x 0/10/20/40%, seed13 only; no seed14/15'},
        'control_note':'Fresh method-specific matched 0% controls required; active v1 Random may be adopted with byte-identical input proof'}
    Original.save(root/'protocol.json',protocol)
    Original.save(root/'hardness_diagnostics.json',{'embedding_sha256':EMBEDDING_SHA256,'methods':summaries,
        'note':'Corruption also changes similarity; this is one corruption draw, one training seed'})
    frozen={str(p.relative_to(root)):digest(p) for p in root.rglob('*') if p.is_file() and not p.is_symlink()}
    Original.save(root/'freeze.json',{'experiment':VERSION,'sha256':frozen})
    verify(root)
    print('Verified 12 method/dose configurations at seed13; all four Random inputs byte-identical.',flush=True)


def verify(root):
    root=Path(root);frozen=json.loads((root/'freeze.json').read_text())
    expected={'protocol.json','hardness_diagnostics.json','shared/intervention.json',*('shared/'+n for n in Original.DATA),
        *(f'configs/{config_name(c)}/{n}' for c in plan() for n in ('triples_C1.jsonl','mining_summary.json'))}
    if frozen['experiment']!=VERSION or set(frozen['sha256'])!=expected: raise ValueError('Wrong/incomplete inventory')
    for name,sha in frozen['sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or digest(root/name)!=sha: raise ValueError('Frozen data changed')
    protocol=json.loads((root/'protocol.json').read_text())
    if protocol['plan']!=plan() or protocol['seeds']!=[13] or protocol['training_recipe']!=RECIPE: raise ValueError('Wrong method/seed scope')
    for name,sha in protocol['shared_source_sha256'].items():
        if digest(root/'shared'/name)!=sha: raise ValueError('Shared source changed')
    train=pairs(root/'shared/pairs_train.tsv');test={i for a,b,_ in pairs(root/'shared/pairs_test.tsv') for i in(a,b)}
    clean,pos,_=Original.eligibility(train,test)
    design=json.loads((root/'shared/intervention.json').read_text())
    if len(design)!=1600 or [[r['anchor'],r['positive']] for r in design]!=protocol['anchor_positive_stream']:
        raise ValueError('Shared anchor/positive mismatch')
    for method in METHODS:
        control=read_jsonl(root/'configs'/f'{method}_noise00'/'triples_C1.jsonl')
        for dose,count in DOSES.items():
            cfg=next(c for c in plan() if c['method']==method and c['dose']==dose)
            folder=root/'configs'/config_name(cfg)
            for name in Original.DATA:
                if (folder/name).resolve()!=(root/'shared'/name).resolve(): raise ValueError('Wrong data link')
            rows=read_jsonl(folder/'triples_C1.jsonl')
            if len(rows)!=32000 or len(control)!=32000: raise ValueError('Wrong triplet budget')
            for j,d in enumerate(design):
                a,p=d['anchor'],d['positive'];base=control[j*20:(j+1)*20]
                if any(r['anchor']!=a or r['positive']!=p or r['negative'] not in clean[a] for r in base):
                    raise ValueError('Invalid clean control')
                expected=[r['negative'] for r in base]
                for slot,n in zip(d['slot_order'][:count],d['clone_order'][:count]):
                    if n in (a,p) or n not in pos[a]: raise ValueError('Invalid injected clone')
                    expected[slot]=n
                actual=rows[j*20:(j+1)*20]
                if len(set(expected))!=20 or any(r!={'anchor':a,'positive':p,'negative':n} for r,n in zip(actual,expected)):
                    raise ValueError('Nested/cross-method corruption mismatch')
    return protocol


def run_one(root,identifier,base_assets):
    return Original.run_one(root,identifier,base_assets,verify_fn=verify,version=VERSION,folder_fn=config_name)
