"""Render the paper-relevant eligibility comparison from verified cached maps.

No inference, training or new projection fitting. Keep the historical s-prime
reference separate from these benchmark-trained checkpoints.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from scripts.umap_experiment_families import digest, save

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'report/umap_reference_probe_seed13'
OUT = ROOT / 'report/umap_gallery'
KEYS = [f'{family}_C{i}' for family in ('original', 'labelled') for i in (1, 2, 3)]


def main():
    sample_path = CACHE / 'samples.json'
    sample_sha = digest(sample_path)
    data = json.loads(sample_path.read_text())['BCB']['rows']
    ids = np.array([row['idx'] for row in data])
    plan = {item['key']: item for item in json.loads((CACHE / 'plan.json').read_text())['models']}
    groups = sorted({row['group'] for row in data})
    palette = [*plt.get_cmap('tab20').colors, *plt.get_cmap('tab20b').colors]
    colors = dict(zip(groups, palette))
    receipts = {}
    settings = None
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    for ax, key in zip(axes.flat, KEYS):
        folder = CACHE / 'models' / key
        meta = json.loads((folder / 'embedding_receipt.json').read_text())
        receipt = json.loads((folder / 'projection_receipt.json').read_text())
        assert meta['sample_sha256'] == sample_sha, 'Probe sample changed'
        assert meta['checkpoint_sha256'] == plan[key]['checkpoint_sha256'], 'Checkpoint mismatch'
        assert digest(folder / 'embeddings.npy') == meta['embedding_sha256'] == receipt['embedding_sha256']
        assert digest(folder / 'projection.npz') == receipt['projection_sha256']
        if settings is None:
            settings = receipt['umap']
        assert receipt['umap'] == settings, 'Reducer settings differ'
        with np.load(folder / 'projection.npz', allow_pickle=False) as z:
            assert np.array_equal(ids, z['fragment_ids']), 'Fragment order differs'
            xy = z['xy']
        assert xy.shape == (414, 2) and np.isfinite(xy).all()
        for group in groups:
            indexes = [i for i, row in enumerate(data) if row['group'] == group]
            held = data[indexes[0]]['held_out']
            ax.scatter(xy[indexes, 0], xy[indexes, 1], c=[colors[group]],
                       s=60 if held else 26, marker='*' if held else 'o',
                       edgecolors='black' if held else 'none', linewidths=.4,
                       zorder=4 if held else 3)
        strategy = {'1': 'Random', '2': 'BM25', '3': 'Semantic'}[key[-1]]
        regime = 'Original mining pools' if key.startswith('original') else 'Labelled non-clone pools'
        ax.set_title(f'{strategy} — {regime}\n(seed 13; checkpoint {meta["fingerprint"]})', fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        receipts[key] = {'fingerprint': meta['fingerprint'],
                         'checkpoint_sha256': meta['checkpoint_sha256'],
                         'embedding_sha256': meta['embedding_sha256'],
                         'projection_sha256': receipt['projection_sha256']}
    handles = [Line2D([], [], linestyle='', marker='*' if g in ('10', '13', '14') else 'o',
                      color=colors[g], markeredgecolor='black', markersize=7,
                      label=g + (' (s′ holdout group)' if g in ('10', '13', '14') else '')) for g in groups]
    fig.suptitle('Negative eligibility: original versus labelled-only training\nSame 414 s′ snippets, functionality colours and fixed UMAP settings', fontsize=15)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .035), ncol=8,
               frameon=False, fontsize=8, title='Functionality ID')
    fig.text(.5, .012, 'Benchmark-trained models on an s′ transfer probe. Stars do not guarantee unseen training inputs. Independent fits; geometry does not establish F1 or causality.',
             ha='center', fontsize=8, style='italic')
    fig.tight_layout(rect=[0, .16, 1, .93])
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ('png', 'pdf'):
        fig.savefig(OUT / f'negative_eligibility.{suffix}', dpi=180)
    plt.close(fig)
    save(OUT / 'selection.json', {
        'scope': 'Historical s-prime seven-model reference, six-panel original/labelled eligibility comparison, and native Java250 four-model comparison',
        'historical_reference': 'Image_Graphs/umap_panels.png',
        'historical_reference_sha256': digest(ROOT / 'Image_Graphs/umap_panels.png'),
        'selected_cached_keys': KEYS, 'sample_sha256': sample_sha, 'umap': settings,
        'selection_rule': 'All three strategies in both original and labelled-only regimes, seed 13; no selection by cluster appearance or test F1',
        'java250_comparison': '../umap_java250_seed13/plan.json',
        'excluded': 'Contamination dose maps, all 27 filter-grid maps, learned C1 filter',
        'reason': 'Keep representations illustrative and focused; F1 dose curves, grid heatmaps and native-dataset scores answer the other paper questions directly',
        'new_inference_required': False, 'receipts': receipts})
    print('Verified and rendered six selected maps; original reference unchanged')


if __name__ == '__main__':
    main()
