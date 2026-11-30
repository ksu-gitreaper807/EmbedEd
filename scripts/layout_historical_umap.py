"""Re-layout the existing s-prime UMAP raster; never regenerate coordinates."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]


def main():
    source=ROOT/'Image_Graphs/umap_panels.png';image=Image.open(source)
    if image.size!=(3300,1650):raise ValueError('Historical source geometry changed')
    expected=['b688fc2dd994264a','619f7166669ac423','cfae3cea034c55c8',
              '0521c0eedd22030d','f03e8af85d413950','fb38d0addbf58208']
    snapshot=ROOT/'artifacts/phase4_exports/2026-10-23/hf_snapshot_e3144bea'
    for i,fp in enumerate(expected,1):
        actual=json.loads((snapshot/f'artifacts/runs/sprime_C{i}_13/metrics.json').read_text())['fingerprint']
        if actual!=fp:raise ValueError('Historical displayed checkpoint fingerprint mismatch')
    boxes=[]
    for i in range(7):
        col=i%4;row=i//4;x=[22,841,1660,2479][col];y=[190,922][row]
        boxes.append((x+2,y+2,x+795,y+655))
    names=['C0: Untuned','C1: Random','C2: BM25','C3: Semantic',
           'C4: BM25 + filter','C5: Random + filter','C6: Semantic + filter']
    plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
    fig,axes=plt.subplots(3,3,figsize=(7,5.9),layout='constrained')
    for ax,name,box in zip(axes.flat,names,boxes):
        ax.imshow(image.crop(box));ax.set_title(name if name.startswith('C0') else name+' / s\u2032 seed 13',fontsize=8)
        ax.set_xticks([]);ax.set_yticks([])
    for ax in list(axes.flat)[7:]:ax.axis('off')
    funcs=['10','13','14','17','18','19','2','22','25','26','27','28','29','3','30','37','39','4','43','44','45','6','7']
    colors=[*plt.get_cmap('tab20').colors,*plt.get_cmap('tab20b').colors]
    handles=[Line2D([],[],linestyle='',marker='*' if f in ('10','13','14') else 'o',
        markeredgecolor='black' if f in ('10','13','14') else 'none',color=colors[k],markersize=5,
        label=f+(' (held out)' if f in ('10','13','14') else '')) for k,f in enumerate(funcs)]
    # Use the two unused panels for a readable replacement of the original legend.
    pos1=axes[2,1].get_position();pos2=axes[2,2].get_position()
    legend=fig.add_axes([pos1.x0,pos1.y0,pos2.x1-pos1.x0,pos1.height]);legend.axis('off')
    legend.legend(handles=handles,ncol=3,fontsize=6.3,frameon=False,loc='center',title='Functionality ID',title_fontsize=7)
    out=ROOT/'report/paper_draft_v1';out.mkdir(exist_ok=True)
    fig.savefig(out/'historical_sprime_umap.pdf');fig.savefig(out/'historical_sprime_umap.png',dpi=240)
    plt.close(fig)
    (out/'historical_umap_provenance.json').write_text(json.dumps({
        'source':str(source.relative_to(ROOT)),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'source_size':image.size,'source_crop_boxes':boxes,'checkpoint_fingerprints':dict(zip(names[1:],expected)),
        'operation':'Raster re-layout only; original point positions/colors retained; legend redrawn',
        'limitations':'Raw historical coordinates and fragment sample IDs unavailable locally; not a fresh embedding regeneration or quantitative evidence'},indent=2)+'\n')
    print('Re-laid out historical s-prime image; all six trained fingerprints match release')


if __name__=='__main__':main()
