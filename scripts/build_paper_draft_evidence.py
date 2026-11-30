"""Generate draft tables/Matplotlib figures from saved experiment evidence."""
import hashlib
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'report/paper_draft_v1'
ART=ROOT/'embeded/artifacts'
SOURCES={}


def read(path):
    path=Path(path);b=path.read_bytes()
    SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(b).hexdigest()
    return json.loads(b)


def table(name,columns,header,rows):
    text='\\begin{tabular}{'+columns+'}\n\\toprule\n'+header+' \\\\\n\\midrule\n'
    text+='\n'.join(' & '.join(row)+' \\\\' for row in rows)
    (OUT/name).write_text(text+'\n\\bottomrule\n\\end{tabular}\n')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    old=(ROOT/'paper/paper.tex').read_text()
    (OUT/'authors.tex').write_text(old[old.index('\\author{'):old.index('\\begin{document}')])
    labelled={c:[] for c in ('C1','C2','C3')}
    for seed in (13,14,15):
        for c in labelled:
            folder='labelled_recovery_v1' if seed!=13 else ('labelled_semantic13_recovery_v1' if c=='C3' else 'labelled_seed13_recovery_v1')
            labelled[c].append(read(ART/folder/'runs'/f'{c}_{seed}'/'eval_metrics.json')['test_f1'])
    names={'C1':'Random','C2':'BM25','C3':'Semantic'}
    table('labelled.tex','lrrrr','Strategy & Seed 13 & Seed 14 & Seed 15 & Mean $\\pm$ SD',
          [[names[c],*[f'{x:.4f}' for x in vals],f'{statistics.mean(vals):.4f} $\\pm$ {statistics.stdev(vals):.4f}'] for c,vals in labelled.items()])
    contamination=read(ART/'contamination_methods_v2/results.json')['runs']
    lookup={(r['config']['method'],r['config']['dose']):r['metrics']['test_f1'] for r in contamination}
    methods=('random','bm25','semantic');doses=(0,10,20,40)
    table('contamination.tex','rrrr','Injected share & Random & BM25 & Semantic',
          [[str(d)+'\\%',*[f'{lookup[m,d]:.4f}' for m in methods]] for d in doses])
    plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    original_record=read(ROOT/'report/final/results.json')
    primary=original_record['primary_benchmark']
    colors={'C0':'#737d87','C1':'#087e9b','C2':'#c45a08','C3':'#7828c8','C4':'#c45a08','C5':'#087e9b','C6':'#7828c8'}
    fig,axes=plt.subplots(1,2,figsize=(7,2.85),layout='constrained',sharey=True)
    for ax,ids,labels,title in zip(axes,[['C0','C1','C2','C3'],['C5','C4','C6']],
        [['Untuned','Random','BM25','Semantic'],['Random','BM25','Semantic']],
        ['(a) Original experiment','(b) First token-filter response']):
        vals=[primary[c]['f1']['mean'] for c in ids];sd=[primary[c]['f1']['sd'] for c in ids]
        bars=ax.bar(range(len(ids)),vals,yerr=sd,capsize=3,color=[colors[c] for c in ids],width=.65)
        if ids[0]=='C5':
            for bar in bars: bar.set_hatch('//')
        for i,v in enumerate(vals):ax.text(i,v+sd[i]+.025,f'{v:.3f}',ha='center',fontsize=8)
        ax.axhline(primary['C0']['f1']['mean'],color='#737d87',linestyle='--',linewidth=.9,label='Untuned reference')
        ax.axhline(.2406424,color='#222',linestyle=':',linewidth=.9,label='Always clone')
        ax.set(xticks=range(len(ids)),xticklabels=labels,ylim=(0,.9),title=title)
        ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    axes[0].set_ylabel('Test F1');axes[1].legend(fontsize=7,frameon=False,loc='upper right')
    fig.savefig(OUT/'original_results.pdf');fig.savefig(OUT/'original_results.png',dpi=220);plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(7,2.7),layout='constrained')
    axes[0].bar(range(3),[50.1,91.9,99.8],color=[colors[c] for c in ('C1','C2','C3')])
    axes[0].set(title='(a) Historical hardness probe',ylabel='Median similarity percentile',ylim=(0,110),xticks=range(3),xticklabels=['Random','BM25','Semantic'])
    for i,v in enumerate([50.1,91.9,99.8]): axes[0].text(i,v+2,str(v),ha='center',fontsize=8)
    ids=['C0','C1','C2','C3']
    for i,c in enumerate(ids):
        v=np.array(primary[c]['predicted_positive_fraction'])*100
        axes[1].plot([i,i],[min(v),max(v)],color=colors[c],linewidth=2)
        axes[1].scatter(np.full(len(v),i),v,color=colors[c],s=18)
    axes[1].axhline(100*56820/415416,color='#444',linestyle='--',linewidth=.9)
    axes[1].set(title='(b) Original prediction behavior',ylabel='Pairs predicted clone (%)',ylim=(0,100),xticks=range(4),xticklabels=['C0','C1','C2','C3'])
    axes[1].text(-.3,17,'Actual clones: 13.68%',fontsize=6.8)
    rates=[.42,.30,.12,0,.22];n=50;z=1.96
    centers=[(p+z*z/(2*n))/(1+z*z/n) for p in rates]
    half=[z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n) for p in rates]
    errors=np.array([[p-(c-h) for p,c,h in zip(rates,centers,half)],[(c+h)-p for p,c,h in zip(rates,centers,half)]])*100
    axes[2].errorbar(range(5),np.array(rates)*100,yerr=errors,fmt='o',capsize=3,color='#374c63')
    axes[2].set(title='(c) AI-review diagnostic',ylabel='Sample judged clone (%)',ylim=(-2,65),xticks=range(5),xticklabels=['C2','C3','C4','C5','C6'])
    for ax in axes: ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(OUT/'original_diagnostics.pdf');fig.savefig(OUT/'original_diagnostics.png',dpi=220);plt.close(fig)
    gen=original_record['generalisation'];ids=['C0','C1','C2','C3','C5','C4','C6']
    fig,ax=plt.subplots(figsize=(3.45,3.15),layout='constrained');y=np.arange(len(ids))
    for key,offset,color,label in [('seen',-.17,'#9db7c6','Seen validation'),('unseen',.17,'#146b8b','Unseen test')]:
        values=[gen[c][key]['mean'] for c in ids];sd=[gen[c][key]['sd'] or 0 for c in ids]
        ax.barh(y+offset,values,height=.30,xerr=sd,color=color,label=label,capsize=2)
    ax.set(yticks=y,yticklabels=['C0 Untuned','C1 Random','C2 BM25','C3 Semantic','C5 Random + filter','C4 BM25 + filter','C6 Semantic + filter'],xlim=(0,1),xlabel='F1 (different corpus from benchmark)')
    ax.invert_yaxis();ax.legend(frameon=False,fontsize=7,loc='lower right');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.savefig(OUT/'original_generalisation.pdf');fig.savefig(OUT/'original_generalisation.png',dpi=220);plt.close(fig)
    fig,ax=plt.subplots(figsize=(3.45,2.35),layout='constrained')
    for m,color,marker in zip(methods,('#087e9b','#c45a08','#7828c8'),('o','s','^')):
        ax.plot(doses,[lookup[m,d] for d in doses],label='BM25' if m=='bm25' else m.title(),color=color,marker=marker,markersize=4)
    ax.set(xlabel='Known clones assigned to negative slots (%)',ylabel='Test F1',xticks=doses,ylim=(.62,.94))
    ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=7)
    fig.savefig(OUT/'contamination.pdf');fig.savefig(OUT/'contamination.png',dpi=220);plt.close(fig)
    sweep=read(ART/'filter_sweep_v1/results.json')['results']
    read(ART/'filter_sweep_v1/winner_lock.json')
    winners=sorted([r for r in sweep if r['validation_selected']],key=lambda r:methods.index(r['config']['strategy']))
    table('winners.tex','lrrrr','Strategy & Cutoff & Skip & Valid F1 & Test F1',
          [[r['config']['strategy'].upper() if r['config']['strategy']=='bm25' else r['config']['strategy'].title(),str(r['config']['cutoff']),str(r['config']['skip']),
            f"{r['valid']['valid']['f1']:.4f}",f"{r['test']['f1']:.4f}"] for r in winners])
    fig,axes=plt.subplots(1,3,figsize=(7.0,2.35),layout='constrained')
    for ax,m in zip(axes,methods):
        a=np.array([[next(r['test']['f1'] for r in sweep if r['config']['strategy']==m and r['config']['cutoff']==cut and r['config']['skip']==skip) for skip in (0,10,20)] for cut in (.3,.4,.5)])
        im=ax.imshow(a,vmin=0,vmax=1,cmap='YlGnBu')
        ax.set(title='BM25' if m=='bm25' else m.title(),xticks=range(3),xticklabels=(0,10,20),yticks=range(3),yticklabels=('0.30','0.40','0.50'),xlabel='Head skip')
        if m=='random': ax.set_ylabel('Jaccard cutoff')
        for i in range(3):
            for j in range(3): ax.text(j,i,f'{a[i,j]:.3f}',ha='center',va='center',color='white' if a[i,j]>.6 else '#17222b',fontsize=9)
        for r in winners:
            if r['config']['strategy']==m:
                from matplotlib.patches import Rectangle
                i=(.3,.4,.5).index(r['config']['cutoff']);j=(0,10,20).index(r['config']['skip'])
                ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor='#ee6825',linewidth=2))
    fig.colorbar(im,ax=axes,shrink=.8,label='Test F1')
    fig.savefig(OUT/'filter_grid.pdf');fig.savefig(OUT/'filter_grid.png',dpi=220);plt.close(fig)
    java=read(ART/'java250_semantic13_recovery_v1/results.json')
    table('java250.tex','lr','Condition & Test F1',[[names[r['condition']],f"{r['test_f1']:.4f}"] for r in java['trained']]+[['Untuned',f"{java['untuned_reference']['test_f1']:.4f}"]])
    bm=read(ART/'meaning_filter_v1/results/bm25_c1filter_seed13/runs/C1_13/eval_metrics.json')
    teacher=read(ART/'meaning_filter_v1/teacher_calibration.json')
    learned=[['Teacher alone (C1)',f"{labelled['C1'][0]:.4f}",'Verified'],['BM25 target',f"{bm['test_f1']:.4f}",'Verified']]
    attempts=[]
    for folder,label in (('meaning_filter_v1','Semantic, initial'),('meaning_filter_semantic13_recovery_v1','Semantic, recovery')):
        state=read(ART/folder/'campaign_status.json');v=state['remote']['job']['test_f1']
        attempts.append({'folder':folder,'test_f1':v,'backup':'incomplete'})
        learned.append([label,f'{v:.4f}','Incomplete'])
    table('learned_filter.tex','lrl','Condition/attempt (seed 13) & Test F1 & Checkpoint',learned)
    for method in ('bm25','semantic'):
        read(ART/'meaning_filter_v1/configs'/f'{method}_c1filter'/'mining_summary.json')
    for f in ('protocol.json','freeze.json'):
        for exp in ('meaning_filter_v1','contamination_methods_v2','java250_semantic13_recovery_v1/inputs'):
            p=ART/exp/f
            if p.exists(): read(p)
    read(ART/'labelled_only_v1/labelled_freeze.json')
    for name in ('report/final/numbers.tex','report/final/benchmark.tex','report/final/generalisation.tex',
                 'report/human_ai_calibration_2026-11-07/agreement_summary.md','FINAL_SPEC.md','SCOPE.md','PHASE3_PLAN.md','report/measurements.md','report/final/audits.tex'):
        SOURCES[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    (OUT/'evidence.json').write_text(json.dumps({'labelled_by_seed':labelled,'labelled_means':{c:statistics.mean(v) for c,v in labelled.items()},
        'contamination':[{ 'method':m,'dose':d,'f1':lookup[m,d]} for m in methods for d in doses],
        'teacher_threshold':teacher['threshold'],'semantic_attempts':attempts,'sha256':SOURCES},indent=2)+'\n')
    main=json.loads((OUT/'evidence.json').read_text())
    for key in ('teacher_threshold','semantic_attempts'):main.pop(key)
    main['sha256']={k:v for k,v in SOURCES.items() if '/meaning_filter' not in k}
    (OUT/'main_paper_evidence.json').write_text(json.dumps(main,indent=2)+'\n')
    print('Generated tables and figures; evidence files:',len(SOURCES))


if __name__=='__main__': main()
