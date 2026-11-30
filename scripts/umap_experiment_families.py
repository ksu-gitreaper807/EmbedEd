"""Resumable CPU inference/UMAP gallery, seed13, all included experiment families.

Never trains, changes checkpoints, or allocates Colab. Separate datasets use
separate samples. Raw embeddings/2D coordinates are retained for every panel.
"""
from __future__ import annotations
from collections import defaultdict
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
ART=ROOT/'embeded/artifacts'
OUT=ROOT/'report/umap_families_seed13'
SEED=20260928


def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.part')
    q.write_text(json.dumps(v,indent=2)+'\n');q.replace(p)


def rows(p):
    return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]


def encode_probe(model,tok,data):
    from embeded.encoder import encode_texts
    return encode_texts(model,tok,[r['text'] for r in data],max_len=512,device='cpu',batch_size=4,amp_dtype='float32',progress_every=16)


def samples():
    from embeded.labelled_only import pairs
    source=ART/'filter_sweep_v1/shared';frags={r['idx']:r['text'] for r in rows(source/'fragments.jsonl')}
    positive=defaultdict(set)
    for a,b,y in pairs(source/'pairs_train.tsv'):
        if y==1 and a!=b:positive[a].add(b);positive[b].add(a)
    rng=random.Random(SEED);anchors=sorted(positive);rng.shuffle(anchors);used=set();data=[];groups=[]
    for a in anchors:
        if a in used or positive[a]&used:continue
        candidates=[n for n in sorted(positive[a]) if n not in used and not positive[n]&used]
        if len(candidates)<15:continue
        rng.shuffle(candidates);group=[a]+candidates[:15];label=f'Anchor neighborhood {len(groups)+1}'
        data.extend({'idx':i,'text':frags[i],'group':label,'held_out':False} for i in group)
        used.update(group);groups.append({'anchor':a,'members':group})
        if len(groups)==8:break
    if len(groups)!=8:raise ValueError('Cannot supply eight disjoint labelled neighborhoods')
    bcb={'dataset':'BCB','color_meaning':'Direct known-positive anchor neighborhoods, not global functionality classes',
         'source_sha256':{n:digest(source/n) for n in ('fragments.jsonl','pairs_train.tsv')},'groups':groups,'rows':data}
    java_source=ART/'java250_semantic13_recovery_v1/inputs/fragments.jsonl'
    by=defaultdict(list)
    for r in rows(java_source):by[(r['split'],r['problem_id'])].append(r)
    data=[]
    for split in ('train','test'):
        problems=sorted(p for s,p in by if s==split);rng.shuffle(problems)
        for problem in problems[:4]:
            candidates=sorted(by[split,problem],key=lambda r:r['idx']);rng.shuffle(candidates)
            data.extend({'idx':r['idx'],'text':r['text'],'group':problem,'held_out':split=='test'} for r in candidates[:16])
    java={'dataset':'Java250','color_meaning':'Programming-problem identity; stars are held-out test problems',
          'source_sha256':digest(java_source),'rows':data}
    return {'BCB':bcb,'Java250':java}


def plan():
    result=[];base=ART/'phase6_local_assets';original=json.loads((base/'inference_manifest.json').read_text())
    def add(family,key,title,path=None,dataset='BCB',sha=None):
        if path:
            path=Path(path)
            if not path.exists():raise ValueError('Missing checkpoint: '+str(path))
            if sha is None:sha=json.loads((path.parent/'backup_manifest.json').read_text())['files']['checkpoint.pt']['sha256']
        result.append({'family':family,'key':key,'title':title,'dataset':dataset,
            'checkpoint':str(path) if path else None,'checkpoint_sha256':sha,'seed':13})
    add('original','original_C0','C0: Untuned')
    descriptions=['Random','BM25','Semantic','BM25 + token filter','Random + token filter','Semantic + token filter']
    for i,name in enumerate(descriptions,1):
        rel=f'artifacts/runs/C{i}_13/checkpoint.pt'
        add('original',f'original_C{i}',f'C{i}: {name}',base/rel,sha=original['sha256'][rel])
    for c,name,folder in [('C1','Random','labelled_seed13_recovery_v1'),('C2','BM25','labelled_seed13_recovery_v1'),('C3','Semantic','labelled_semantic13_recovery_v1')]:
        add('labelled',f'labelled_{c}','Labelled '+name,ART/folder/'runs'/f'{c}_13/checkpoint.pt')
    protocol=json.loads((ART/'contamination_methods_v2/protocol.json').read_text())
    for c in protocol['plan']:
        add('contamination',c['id'],f"{c['method'].upper() if c['method']=='bm25' else c['method'].title()} / {c['dose']}% injection",
            ART/'contamination_methods_v2/results'/c['id']/'runs/C1_13/checkpoint.pt')
    protocol=json.loads((ART/'filter_sweep_v1/protocol.json').read_text())
    for c in protocol['configs']:
        add('sweep',c['id'],f"{c['strategy'].upper() if c['strategy']=='bm25' else c['strategy'].title()} / J{c['cutoff']:.2f} / skip {c['skip']}",
            ART/'filter_sweep_v1/results'/c['id']/'runs'/f"{c['slot']}_13/checkpoint.pt")
    add('java250','java_C0','Java250: Untuned',dataset='Java250')
    for c,name in [('C1','Random'),('C2','BM25'),('C3','Semantic')]:
        add('java250',f'java_{c}','Java250: '+name,ART/'java250_semantic13_recovery_v1/runs'/f'{c}_13/checkpoint.pt',dataset='Java250')
    if len(result)!=53:raise ValueError('Expected 53 seed13 panels')
    return result


def boards(items,sample,only_family=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    for family in dict.fromkeys(r['family'] for r in items):
        if only_family is not None and family!=only_family:continue
        family_items=[r for r in items if r['family']==family]
        for start in range(0,len(family_items),9):
            subset=family_items[start:start+9];nrows=(len(subset)+2)//3
            fig,axes=plt.subplots(nrows,3,figsize=(7,2.1*nrows+.5),squeeze=False,layout='constrained')
            groups=sorted({r['group'] for r in sample[subset[0]['dataset']]['rows']});palette=plt.get_cmap('tab10')
            for ax,item in zip(axes.flat,subset):
                folder=OUT/'models'/item['key'];p=folder/'projection.npz'
                ax.set_title(item['title'],fontsize=8)
                if p.exists():
                    with np.load(p,allow_pickle=False) as z:xy=z['xy']
                    data=sample[item['dataset']]['rows']
                    for k,g in enumerate(groups):
                        indexes=[i for i,r in enumerate(data) if r['group']==g]
                        held=data[indexes[0]]['held_out']
                        ax.scatter(xy[indexes,0],xy[indexes,1],c=[palette(k)],s=12 if not held else 25,marker='*' if held else 'o',edgecolors='black' if held else 'none',linewidths=.25)
                else:ax.text(.5,.5,'Pending inference',ha='center',va='center',transform=ax.transAxes,fontsize=8)
                ax.set_xticks([]);ax.set_yticks([])
            for ax in list(axes.flat)[len(subset):]:ax.axis('off')
            handles=[Line2D([],[],marker='o',linestyle='',color=palette(k),label=g,markersize=4) for k,g in enumerate(groups)]
            fig.legend(handles=handles,loc='outside lower center',ncol=4,fontsize=5.5,frameon=False)
            fig.suptitle(f'{family} / seed 13 / fixed sample / independent UMAP fits',fontsize=10)
            name=f'{family}_{start//9+1}'
            fig.savefig(OUT/(name+'.png'),dpi=180);fig.savefig(OUT/(name+'.pdf'));plt.close(fig)
    links=''.join(f'<p><a href="{p.name}">{p.stem}</a><br><img src="{p.name}" style="max-width:100%"></p>' for p in sorted(OUT.glob('*.png')))
    (OUT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>EmbedEd UMAP gallery</title><body style="max-width:1200px;margin:auto;font-family:sans-serif"><h1>Seed-13 UMAP: all included experiment families</h1><p>128 fixed fragments per dataset. BCB colors are direct positive-anchor neighborhoods, not functionality classes. Java250 colors are problem IDs; stars indicate test problems. Axes and distances across independently fitted panels are not comparable. Cluster appearance is not proof of clone detection or collapse. Learned C1 filtering is excluded.</p>'+links+'</body>')


def main():
    import fcntl
    import torch
    import umap
    from embeded.encoder import load_encoder,encode_texts
    from demo.prepare_compare import BASE_FILES
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    items=plan();sample_path=OUT/'samples.json'
    if sample_path.exists():sample=json.loads(sample_path.read_text())
    else:sample=samples();save(sample_path,sample)
    sample_sha=digest(sample_path)
    settings={'n_neighbors':15,'min_dist':.1,'metric':'cosine','random_state':SEED,'n_jobs':1}
    save(OUT/'plan.json',{'models':items,'umap':settings,'sample_sha256':sample_sha,
         'inference':'CPU float32, same original encoder, max512, four threads; no training',
         'scope':'Seed13 included families; original s-prime seven-panel image retained separately as historical',
         'panels':len(items),'distinct_encoder_probes':sum(not bool(x.get('alias_of')) for x in items),
         'probe_profile':globals().get('PROBE_PROFILE_METADATA',{'sample':'native datasets, 128 fragments each'})})
    state={'status':'starting','pid':os.getpid(),'completed':[],'planned':len(items),'started_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    def write(**kw):state.update(kw,updated_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));save(OUT/'status.json',state)
    write();boards(items,sample)
    base=ART/'phase6_local_assets';manifest=json.loads((base/'inference_manifest.json').read_text())
    for name in BASE_FILES:
        if digest(base/'base'/name)!=manifest['sha256']['base/'+name]:raise ValueError('Changed base asset')
    torch.set_num_threads(4);tok=None;model=None
    try:
        for item in items:
            folder=OUT/'models'/item['key'];folder.mkdir(parents=True,exist_ok=True)
            vectors_path=folder/'embeddings.npy';meta_path=folder/'embedding_receipt.json';projection=folder/'projection.npz'
            signature={'sample_sha256':sample_sha,'checkpoint_sha256':item['checkpoint_sha256'],
                       'base_revision':manifest['base_revision'],'encoder_sha256':digest(ROOT/'embeded/encoder.py')}
            if globals().get('PROBE_PROFILE_METADATA'):
                signature['probe_profile']=PROBE_PROFILE_METADATA
            if item.get('alias_of') and not meta_path.exists():
                alias=OUT/'models'/item['alias_of'];meta=json.loads((alias/'embedding_receipt.json').read_text())
                if any(meta[k]!=v for k,v in signature.items()) or digest(alias/'embeddings.npy')!=meta['embedding_sha256']:
                    raise ValueError('Alias does not have identical probe and encoder identity')
                for name in ('embeddings.npy','embedding_receipt.json','projection.npz','projection_receipt.json'):
                    shutil.copyfile(alias/name,folder/name)
                save(folder/'alias.json',{'same_encoder_and_probe_as':item['alias_of'],'not_an_independent_model':True})
            if meta_path.exists():
                meta=json.loads(meta_path.read_text())
                if any(meta[k]!=v for k,v in signature.items()) or digest(vectors_path)!=meta['embedding_sha256']:raise ValueError('Changed cached embedding')
            else:
                write(status='loading_model',current=item['key']);print('MODEL',item['key'],flush=True)
                if tok is None or item['checkpoint'] is None:
                    if model is not None:del model;gc.collect()
                    tok,model,_=load_encoder(str(base/'base'),'cpu')
                if item['checkpoint']:
                    if digest(item['checkpoint'])!=item['checkpoint_sha256']:raise ValueError('Changed checkpoint')
                    ck=torch.load(item['checkpoint'],map_location='cpu',weights_only=False,mmap=True)
                    model.load_state_dict(ck['model'],strict=True);fingerprint=ck['fingerprint'];del ck
                else:fingerprint='base'
                model.eval();data=sample[item['dataset']]['rows']
                write(status='encoding',current=item['key'],fragments=len(data))
                vectors=encode_probe(model,tok,data)
                if vectors.shape!=(len(data),768) or not np.isfinite(vectors).all():raise ValueError('Invalid embeddings')
                with vectors_path.with_suffix('.npy.part').open('wb') as f:np.save(f,vectors,allow_pickle=False)
                vectors_path.with_suffix('.npy.part').replace(vectors_path)
                save(meta_path,{**signature,'fingerprint':fingerprint,'embedding_sha256':digest(vectors_path),'shape':list(vectors.shape)})
            if not projection.exists():
                write(status='projecting',current=item['key']);vectors=np.load(vectors_path,allow_pickle=False)
                xy=umap.UMAP(**settings).fit_transform(vectors)
                if not np.isfinite(xy).all():raise ValueError('Nonfinite UMAP coordinates')
                np.savez_compressed(projection,xy=xy,fragment_ids=np.array([r['idx'] for r in sample[item['dataset']]['rows']]))
                save(folder/'projection_receipt.json',{'embedding_sha256':digest(vectors_path),'projection_sha256':digest(projection),'umap':settings,'umap_version':umap.__version__})
            else:
                receipt=json.loads((folder/'projection_receipt.json').read_text())
                if (receipt['embedding_sha256']!=digest(vectors_path) or receipt['projection_sha256']!=digest(projection)
                        or receipt['umap']!=settings):raise ValueError('Changed cached projection')
            state['completed'].append(item['key']);write(status='between_models',current=item['key']);boards(items,sample,only_family=item['family'])
            print('VERIFIED',item['key'],len(state['completed']),'/',len(items),flush=True)
        write(status='complete',current=None)
    except BaseException as exc:
        write(status='needs_attention',error_type=type(exc).__name__);raise


def console():
    import re
    while True:
        os.system('clear')
        p=OUT/'status.json';s=json.loads(p.read_text()) if p.exists() else {'status':'starting','completed':[]}
        print('EmbedEd | all-family UMAP | seed13 | inference only')
        print('Status:',s['status'],'| completed:',len(s['completed']),'/53')
        print('Current:',s.get('current'),'| updated:',s.get('updated_utc'))
        log=OUT/'controller.log'
        if log.exists():
            with log.open('rb') as f:
                f.seek(0,2);f.seek(max(0,f.tell()-4000));tail=f.read().decode(errors='replace')
            progress=re.findall(r'encoded (\d+)/(\d+)',tail)
            if progress:print('Most recent encoding progress:','/'.join(progress[-1]))
        print('Gallery:',OUT/'index.html')
        print('No training. Closing this monitor does not stop generation.')
        if s['status'] in ('complete','needs_attention'):return
        time.sleep(15)


if __name__=='__main__':
    if '--console' in sys.argv:console()
    else:main()
