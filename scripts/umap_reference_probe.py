"""All-family maps using the reference s-prime sample, colors and 2x4 layout."""
import json
from pathlib import Path
import sys

import numpy as np
from scripts import umap_experiment_families as batch

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report/umap_reference_probe_seed13'
BASE_PLAN=batch.plan


def shared_samples():
    from embeded.visualize import sample_fragment_ids
    source=ROOT/'artifacts/phase4_exports/2026-10-23/hf_snapshot_e3144bea/artifacts'
    mapping={int(k):str(v) for k,v in json.loads((source/'sprime_fragment_functions.json').read_text()).items()}
    texts={r['idx']:r['text'] for r in batch.rows(source/'sprime_fragments.jsonl')}
    holdout=json.loads((source/'sprime_split.json').read_text())['holdout']
    ids=sample_fragment_ids(mapping,18,version='phase01-v8')
    if len(ids)!=414 or len({mapping[i] for i in ids})!=23:raise ValueError('Unexpected reference sample')
    data=[{'idx':i,'text':texts[i],'group':mapping[i],'held_out':mapping[i] in {str(x) for x in holdout}} for i in ids]
    value={'dataset':'s-prime shared reference probe','color_meaning':'Functionality ID; stars mark original s-prime holdout groups only',
        'sampling_version':'phase01-v8','n_per_functionality':18,'rows':data,
        'historical_caveat':'Reconstructed with the reference sampling implementation; original raw projection/sample receipt is unavailable',
        'source_sha256':{n:batch.digest(source/n) for n in ('sprime_fragment_functions.json','sprime_fragments.jsonl','sprime_split.json')}}
    return {'BCB':value,'Java250':value}


def reference_plan():
    items=BASE_PLAN()
    for item in items:
        item['training_family']={'original':'BCB original','labelled':'BCB labelled-only','contamination':'BCB contamination',
            'sweep':'BCB filter sweep','java250':'Java250'}[item['family']]
        item['probe']='s-prime / same 414 fragments'
        if item['key']=='java_C0':item['alias_of']='original_C0'
    return items


def encode_sorted(model,tok,data):
    from embeded.encoder import encode_texts
    # Padding-only optimization: keep max512/pooling/precision fixed and put
    # every vector back into the original frozen fragment-ID order.
    lengths=[len(tok(r['text'],truncation=True,max_length=512)['input_ids']) for r in data]
    order=sorted(range(len(data)),key=lambda i:(lengths[i],i))
    vectors=encode_texts(model,tok,[data[i]['text'] for i in order],max_len=512,device='cpu',batch_size=4,
                         amp_dtype='float32',progress_every=16)
    restored=np.empty_like(vectors);restored[np.array(order)]=vectors
    return restored


def reference_boards(items,sample,only_family=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    data=sample['BCB']['rows'];funcs=sorted({r['group'] for r in data})
    palette=[*plt.get_cmap('tab20').colors,*plt.get_cmap('tab20b').colors]
    color={f:palette[i] for i,f in enumerate(funcs)}
    OUT.mkdir(parents=True,exist_ok=True)
    for family in dict.fromkeys(r['family'] for r in items):
        if only_family is not None and family!=only_family:continue
        group=[r for r in items if r['family']==family]
        for start in range(0,len(group),7):
            subset=group[start:start+7];nrows=1 if len(subset)<=3 else 2
            fig,axes=plt.subplots(nrows,4,figsize=(22,5.5*nrows),squeeze=False)
            for ax,item in zip(axes.flat,subset):
                folder=OUT/'models'/item['key'];p=folder/'projection.npz';meta=folder/'embedding_receipt.json'
                title=item['title']+' — '+item['training_family']+' / seed 13'
                if meta.exists():title+='\n(ckpt '+str(json.loads(meta.read_text())['fingerprint'])+')'
                if item.get('alias_of'):title+='\n(same untouched base as C0)'
                ax.set_title(title,fontsize=10)
                if p.exists():
                    with np.load(p,allow_pickle=False) as z:
                        xy=z['xy'];ids=z['fragment_ids']
                    if not np.array_equal(ids,[r['idx'] for r in data]):raise ValueError('Projection fragment order mismatch')
                    for f in funcs:
                        indexes=[i for i,r in enumerate(data) if r['group']==f];held=data[indexes[0]]['held_out']
                        ax.scatter(xy[indexes,0],xy[indexes,1],s=60 if held else 26,c=[color[f]],marker='*' if held else 'o',
                            edgecolors='black' if held else 'none',linewidths=.4,zorder=4 if held else 3)
                else:ax.text(.5,.5,'Pending encoder inference',ha='center',va='center',transform=ax.transAxes,fontsize=12)
                ax.set_xticks([]);ax.set_yticks([])
            legend_ax=list(axes.flat)[len(subset)]
            handles=[Line2D([],[],linestyle='',marker='*' if f in ('10','13','14') else 'o',color=color[f],markeredgecolor='black',
                markersize=9 if f in ('10','13','14') else 6,label=f+(' (s-prime holdout)' if f in ('10','13','14') else '')) for f in funcs]
            legend_ax.legend(handles=handles,loc='center left',fontsize=8,frameon=False);legend_ax.axis('off')
            for ax in list(axes.flat)[len(subset)+1:]:ax.axis('off')
            fig.suptitle('s′ shared fragment probe — '+family+' — same 414 snippets, fixed UMAP settings',fontsize=13)
            fig.text(.5,.015,'Stars identify original s′ holdout labels only; not guaranteed unseen for other training datasets. Independent fits; projection is illustrative.',ha='center',fontsize=9,style='italic')
            fig.tight_layout(rect=[0,.03,1,.96]);name=f'{family}_{start//7+1}'
            fig.savefig(OUT/(name+'.png'),dpi=150);fig.savefig(OUT/(name+'.pdf'));plt.close(fig)
    links=''.join(f'<section><h2>{p.stem}</h2><a href="{p.name}"><img src="{p.name}" style="width:100%"></a></section>' for p in sorted(OUT.glob('*.png')))
    (OUT/'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>EmbedEd reference-probe UMAP</title><body style="max-width:1700px;margin:auto;font-family:sans-serif"><h1>Common s′ probe across experiment families</h1><p>All panels use the same414 snippets,23 functionality colours, circle/star markers and 2×4 reference layout. Stars identify the original s′ holdout groups; other checkpoints have different training datasets. The reconstructed sampling protocol matches the original implementation; exact historical coordinates are not claimed. Models remain distinct, so cluster shapes need not match the old s′ models.</p><p><a href="../../Image_Graphs/umap_panels.png">Historical s′-trained reference</a> · <a href="../umap_families_seed13/native_sample_gallery.html">Earlier native-dataset diagnostics (paused)</a></p><p>53 board panels /52 encoder states: Java250 C0 reuses the identical untouched-base projection. Missing panels are marked pending. No training.</p>'''+links+'</body>')


def configure():
    batch.OUT=OUT;batch.samples=shared_samples;batch.plan=reference_plan
    batch.boards=reference_boards;batch.encode_probe=encode_sorted
    batch.PROBE_PROFILE_METADATA={'sample':'reconstructed phase01-v8 s-prime 18/functionality',
        'encoding':'length-bucketed batches4, CPUfloat32, max512, restored frozen-ID order',
        'source_sha256':batch.digest(Path(__file__))}


if __name__=='__main__':
    configure()
    if '--console' in sys.argv:batch.console()
    else:batch.main()
