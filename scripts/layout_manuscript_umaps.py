"""Paper-sized layouts of verified cached UMAPs; no new model inference."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.umap_experiment_families import digest, save

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report/paper_draft_v1'


def read_maps(cache, dataset, keys):
    sample = cache / 'samples.json'
    data = json.loads(sample.read_text())[dataset]['rows']
    plan = json.loads((cache / 'plan.json').read_text())
    by_key = {item['key']: item for item in plan['models']}
    maps, provenance = {}, {}
    for key in keys:
        folder = cache / 'models' / key
        meta = json.loads((folder / 'embedding_receipt.json').read_text())
        receipt = json.loads((folder / 'projection_receipt.json').read_text())
        if (meta['sample_sha256'] != digest(sample)
                or meta['checkpoint_sha256'] != by_key[key]['checkpoint_sha256']
                or digest(folder / 'embeddings.npy') != meta['embedding_sha256']
                or receipt['embedding_sha256'] != meta['embedding_sha256']
                or digest(folder / 'projection.npz') != receipt['projection_sha256']
                or receipt['umap'] != plan['umap']):
            raise ValueError('Changed UMAP provenance: ' + key)
        with np.load(folder / 'projection.npz', allow_pickle=False) as z:
            xy = z['xy']
            if not np.array_equal(z['fragment_ids'], [r['idx'] for r in data]):
                raise ValueError('Fragment order changed: ' + key)
        if xy.shape != (len(data), 2) or not np.isfinite(xy).all():
            raise ValueError('Invalid coordinates: ' + key)
        maps[key] = xy
        provenance[key] = {'embedding': meta, 'projection': receipt}
    return data, maps, {'cache_root': str(cache.relative_to(ROOT)),
                        'sample_sha256': digest(sample),
                        'fragment_ids': [r['idx'] for r in data],
                        'groups': [r['group'] for r in data],
                        'held_out': [r['held_out'] for r in data],
                        'umap': plan['umap'], 'models': provenance}


def scatter(ax, xy, data, colors):
    for group in sorted(colors):
        indexes = [i for i, r in enumerate(data) if r['group'] == group]
        held = data[indexes[0]]['held_out']
        ax.scatter(xy[indexes, 0], xy[indexes, 1], c=[colors[group]],
                   s=24 if held else 11, marker='*' if held else 'o',
                   edgecolors='black' if held else 'none', linewidths=.25,
                   zorder=4 if held else 3)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(.6)


def legend(fig, data, colors, *, java=False):
    handles = []
    for group in colors:
        held = next(r['held_out'] for r in data if r['group'] == group)
        label = group + (' (test)' if held else ' (train)') if java else group + ('*' if held else '')
        handles.append(Line2D([], [], linestyle='', marker='*' if held else 'o',
                              color=colors[group], markeredgecolor='black' if held else 'none',
                              markeredgewidth=.4, markersize=5.3 if held else 3.7, label=label))
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .005),
               ncol=4 if java else 8, frameon=False, fontsize=6.5 if java else 6,
               columnspacing=1.1, handletextpad=.35,
               title='Problem identity (* = test)' if java else 'Functionality ID (* = original s′ holdout group)',
               title_fontsize=7)


def export(fig, name):
    for suffix in ('pdf', 'png'):
        fig.savefig(OUT / f'{name}.{suffix}', dpi=240)
    plt.close(fig)


def main():
    plt.rcParams.update({'font.size': 8, 'pdf.fonttype': 42})
    palette = [*plt.get_cmap('tab20').colors, *plt.get_cmap('tab20b').colors]
    keys = [f'{family}_C{i}' for family in ('original', 'labelled') for i in (1, 2, 3)]
    data, maps, eligibility = read_maps(ROOT / 'report/umap_reference_probe_seed13', 'BCB', keys)
    colors = dict(zip(sorted({r['group'] for r in data}), palette))
    fig, axes = plt.subplots(2, 3, figsize=(7.1, 4.8))
    for ax, key in zip(axes.flat, keys):
        scatter(ax, maps[key], data, colors)
        strategy = {'1': 'Random', '2': 'BM25', '3': 'Semantic'}[key[-1]]
        regime = 'original' if key.startswith('original') else 'labelled-only'
        ax.set_title(f'{strategy}: {regime}', fontsize=8)
    legend(fig, data, colors)
    fig.tight_layout(rect=[0, .17, 1, 1], pad=.6, h_pad=1)
    export(fig, 'eligibility_umap')

    keys = ['java_C0', 'java_C1', 'java_C2', 'java_C3']
    data, maps, java = read_maps(ROOT / 'report/umap_java250_seed13', 'Java250', keys)
    colors = dict(zip(sorted({r['group'] for r in data}), palette))
    fig, axes = plt.subplots(2, 2, figsize=(7.1, 5))
    titles = ['Untuned reference', 'Random / seed 13', 'BM25 / seed 13', 'Semantic / seed 13']
    for ax, key, title in zip(axes.flat, keys, titles):
        scatter(ax, maps[key], data, colors)
        ax.set_title(title, fontsize=8)
    legend(fig, data, colors, java=True)
    fig.tight_layout(rect=[0, .13, 1, 1], pad=.6, h_pad=1)
    export(fig, 'java250_umap')

    value = {'operation': 'Paper-sized re-layout of verified cached 2D coordinates; no inference or refitting',
             'selection': 'All three strategies in both eligibility regimes, and all four Java250 models; seed13 for trained models',
             'eligibility': eligibility, 'java250': java,
             'limitations': 'Independent fits; axes, scale and global distances are not comparable across panels. Illustrative, not causal evidence or F1.',
             'generator_sha256': digest(Path(__file__))}
    save(OUT / 'fresh_umap_provenance.json', value)
    evidence_path = OUT / 'main_paper_evidence.json'
    evidence = json.loads(evidence_path.read_text())
    evidence['umap_scope'] = {
        'historical_sprime': 'Original seven-model reference raster re-layout; coordinates unchanged; unavailable historical raw sample receipt disclosed',
        'eligibility': 'Completed six-model benchmark original/labelled comparison on reconstructed shared s-prime414 transfer probe',
        'java250': 'Completed four-model native Java250 comparison on128 programs from8 frozen problem groups;4 train and4 test',
        'excluded': 'Contamination-dose, filter-grid and learned-filter UMAPs',
        'provenance': 'fresh_umap_provenance.json'}
    for name in ('eligibility_umap.pdf', 'java250_umap.pdf', 'fresh_umap_provenance.json'):
        evidence['sha256'][str((OUT / name).relative_to(ROOT))] = digest(OUT / name)
    evidence['sha256'][str(Path(__file__).relative_to(ROOT))] = digest(Path(__file__))
    save(evidence_path, evidence)
    print('Verified and laid out ten fresh maps for manuscript; evidence manifest updated')


if __name__ == '__main__':
    main()
