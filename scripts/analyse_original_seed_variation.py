"""Replay original seed predictions and diagnose count/threshold sensitivity."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from scripts.export_confusion_matrices import read_run

ROOT=Path(__file__).resolve().parents[1]
SNAP=ROOT/'artifacts/phase4_exports/2026-10-23/hf_snapshot_e3144bea'
OUT=ROOT/'report/paper_draft_v1'


def main():
    pinned=json.loads((ROOT/'report/final/results.json').read_text())['input_sha256']
    hashes={};records=[];reference=None
    for c in ('C1','C2','C3'):
        for seed in (13,14,15):
            name=f'{c}_{seed}';row,y=read_run(SNAP,name,pinned,hashes)
            if reference is None:reference=y
            if not np.array_equal(y,reference):raise ValueError('Different test labels/order')
            with np.load(SNAP/f'artifacts/runs/{name}/predictions.npz',allow_pickle=False) as z:
                x=z['test_scores'];t=float(z['threshold']);pred=x>=t
                low=float(np.nextafter(np.float32(t),np.float32(-np.inf)))
                high=float(np.nextafter(np.float32(t),np.float32(np.inf)))
                q=np.quantile(x,[.1,.5,.9]).tolist()
                row.update(seed=seed,threshold=t,threshold_low=low,threshold_high=high,
                    score_quantiles_10_50_90=q,score_min=float(x.min()),score_max=float(x.max()),
                    unique_scores=int(len(np.unique(x))),
                    within_1e6=int(np.count_nonzero(abs(x.astype(np.float64)-t)<=1e-6)),
                    flips_low=int(np.count_nonzero((x>=low)!=pred)),
                    flips_high=int(np.count_nonzero((x>=high)!=pred)))
                tp,fn,fp,tn=np.array(row['matrix']).ravel().tolist()
                row.update(tp=tp,fn=fn,fp=fp,tn=tn,predicted_positive_fraction=(tp+fp)/len(y))
                records.append(row)
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,3,figsize=(7,4.8),layout='constrained')
    colors={'tp':'#228877','fn':'#ddaa33','fp':'#bb5566','tn':'#4477aa'}
    for j,c in enumerate(('C1','C2','C3')):
        rows=[r for r in records if r['condition']==c];x=np.arange(3);bottom=np.zeros(3)
        for key in ('tp','fn','fp','tn'):
            vals=np.array([r[key] for r in rows])/1000
            axes[0,j].bar(x,vals,bottom=bottom,color=colors[key],label=key.upper(),width=.6);bottom+=vals
        axes[0,j].set(title=f'{c}: '+{'C1':'Random','C2':'BM25','C3':'Semantic'}[c],xticks=x,xticklabels=(13,14,15),ylim=(0,440),xlabel='Training seed')
        if j==0:axes[0,j].set_ylabel('Test pairs (thousands)')
        for key,color,marker in [('precision','#bb5566','o'),('recall','#4477aa','s'),('f1','#228877','^')]:
            axes[1,j].plot(x,[r['metrics_from_counts'][key] for r in rows],label=key.title(),color=color,marker=marker,markersize=4)
        axes[1,j].set(xticks=x,xticklabels=(13,14,15),ylim=(0,1),xlabel='Training seed')
        axes[1,j].grid(alpha=.15)
        if j==0:axes[1,j].set_ylabel('Precision / recall / F1')
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=4,fontsize=7,frameon=False,loc='outside upper center')
    axes[1,0].legend(fontsize=6.5,frameon=False,loc='lower left')
    fig.savefig(OUT/'seed_behavior.pdf');fig.savefig(OUT/'seed_behavior.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(7,2.8),layout='constrained')
    labels=[r['run'].replace('_',' / ') for r in records];x=np.arange(9)
    cl=[{'C1':'#087e9b','C2':'#c45a08','C3':'#7828c8'}[r['condition']] for r in records]
    axes[0].bar(x,[100*r['within_1e6']/415416 for r in records],color=cl)
    axes[0].set(title='(a) Scores near their saved threshold',ylabel='Test pairs within +/- 0.000001 (%)',ylim=(0,105),xticks=x,xticklabels=labels)
    axes[1].bar(x,[100*r['flips_high']/415416 for r in records],color=cl)
    axes[1].set(title='(b) One float32 step upward',ylabel='Test decisions changed (%)',ylim=(0,32),xticks=x,xticklabels=labels)
    for ax in axes:ax.tick_params(axis='x',labelrotation=60,labelsize=6.5);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(OUT/'threshold_sensitivity.pdf');fig.savefig(OUT/'threshold_sensitivity.png',dpi=220);plt.close(fig)
    header='\\begin{tabular}{llrrrrrrr}\n\\toprule\nModel & Seed & TP & FN & FP & TN & Precision & Recall & F1 \\\\\n\\midrule\n'
    for r in records:
        vals=[r['condition'],str(r['seed']),*[f'{r[k]:,}' for k in ('tp','fn','fp','tn')],*[f"{r['metrics_from_counts'][k]:.4f}" for k in ('precision','recall','f1')]]
        header+=' & '.join(vals)+' \\\\\n'
    (OUT/'seed_confusions.tex').write_text(header+'\\bottomrule\n\\end{tabular}\n')
    report={'source':'Pinned original benchmark NPZ replay; shared 415416 test labels',
        'counterfactual':'One representable float32 step in threshold only; no test selection or source changes',
        'numeric_policy':'Same float32 array >= saved Python-float threshold predicate as historical confusion export',
        'limitations':'Pair IDs are not stored in NPZ; ordering is inherited from the pinned release evaluation pipeline',
        'runs':records,'input_sha256':hashes}
    (OUT/'seed_variation.json').write_text(json.dumps(report,indent=2)+'\n')
    main_manifest=OUT/'main_paper_evidence.json'
    if main_manifest.exists():
        main=json.loads(main_manifest.read_text())
        main['seed_diagnostics']={'report':'seed_variation.json','policy':report['numeric_policy'],
            'note':'Frozen-score replay and one-step counterfactual; no threshold retuning'}
        main['sha256'].update({str((SNAP/k).relative_to(ROOT)):v for k,v in hashes.items()})
        main['sha256']['report/paper_draft_v1/seed_variation.json']=hashlib.sha256((OUT/'seed_variation.json').read_bytes()).hexdigest()
        main_manifest.write_text(json.dumps(main,indent=2)+'\n')
    lines=['# Original C1/C2/C3 seed diagnostics','',
        'No training, score modification or threshold retuning. Figures replay frozen predictions.',
        'One-step sensitivity is a numerical diagnostic, not an alternative selected test threshold.','',
        '| Run | TP | FN | FP | TN | Precision | Recall | F1 | One-step-up flips |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append('| '+' | '.join([r['run'],*[str(r[k]) for k in ('tp','fn','fp','tn')],*[f"{r['metrics_from_counts'][k]:.4f}" for k in ('precision','recall','f1')],str(r['flips_high'])])+' |')
    lines+=['','C2_15 has two more FP in frozen NPZ replay than legacy metric JSON; this known count discrepancy is retained, not overwritten.',
        'Large count changes with similarly weak F1 are not evidence of equal classifiers. Precision/recall tradeoffs can hide behind the same F1.',
        'Score saturation and threshold sensitivity occur in C2 seeds13/14 and C3 seeds13–15. C2 seed15 remains poor without that saturation.',
        'These observations do not establish representational collapse or identify the cause of training behavior.']
    (OUT/'SEED_DIAGNOSTICS.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines[5:]))


if __name__=='__main__':main()
