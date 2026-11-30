"""Four native-Java250 maps for the selected paper gallery; inference only."""
import json
from pathlib import Path

import numpy as np

from scripts import umap_experiment_families as batch
from scripts.umap_reference_probe import encode_sorted

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'report/umap_java250_seed13'
GALLERY = ROOT / 'report/umap_gallery'
BASE_PLAN = batch.plan


def native_sample():
    source = ROOT / 'report/umap_families_seed13/samples.json'
    sample = json.loads(source.read_text())['Java250']
    inputs = ROOT / 'embeded/artifacts/java250_semantic13_recovery_v1/inputs/fragments.jsonl'
    if batch.digest(inputs) != sample['source_sha256']:
        raise ValueError('Java250 source differs from frozen sample')
    rows = sample['rows']
    if len(rows) != 128 or len({r['idx'] for r in rows}) != 128:
        raise ValueError('Invalid frozen Java250 sample')
    groups = {r['group'] for r in rows}
    if len(groups) != 8 or any(sum(r['group'] == g for r in rows) != 16 for g in groups):
        raise ValueError('Expected eight problems, sixteen programs each')
    if sum(r['held_out'] for r in rows) != 64:
        raise ValueError('Expected four training and four test problem groups')
    return {'Java250': sample}


def selected_plan():
    items = [item for item in BASE_PLAN() if item['family'] == 'java250']
    if [item['key'] for item in items] != ['java_C0', 'java_C1', 'java_C2', 'java_C3']:
        raise ValueError('Unexpected Java250 checkpoint selection')
    return items


def boards(items, samples, only_family=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = samples['Java250']['rows']
    groups = sorted({r['group'] for r in data})
    palette = plt.get_cmap('tab20').colors
    colors = dict(zip(groups, palette))
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    for ax, item in zip(axes.flat, items):
        folder = OUT / 'models' / item['key']
        projection = folder / 'projection.npz'
        meta_path = folder / 'embedding_receipt.json'
        title = item['title'] + (' — base' if item['checkpoint'] is None else ' — seed 13')
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            title += '\n(checkpoint ' + str(meta['fingerprint']) + ')'
        ax.set_title(title, fontsize=12)
        if projection.exists():
            with np.load(projection, allow_pickle=False) as z:
                if not np.array_equal(z['fragment_ids'], [r['idx'] for r in data]):
                    raise ValueError('Java250 fragment order changed')
                xy = z['xy']
            for group in groups:
                indexes = [i for i, r in enumerate(data) if r['group'] == group]
                held = data[indexes[0]]['held_out']
                ax.scatter(xy[indexes, 0], xy[indexes, 1], c=[colors[group]],
                           s=80 if held else 40, marker='*' if held else 'o',
                           edgecolors='black' if held else 'none', linewidths=.5)
        else:
            ax.text(.5, .5, 'Pending inference', ha='center', va='center', transform=ax.transAxes)
        ax.set_xticks([])
        ax.set_yticks([])
    handles = []
    for group in groups:
        held = next(r['held_out'] for r in data if r['group'] == group)
        handles.append(Line2D([], [], linestyle='', marker='*' if held else 'o',
                              color=colors[group], markeredgecolor='black', markersize=10,
                              label=group + (' — unseen test problem' if held else ' — training problem')))
    axes[1, 1].legend(handles=handles, loc='center', frameon=False, fontsize=11, title='Problem identity')
    axes[1, 1].axis('off')
    axes[1, 2].axis('off')
    axes[1, 2].text(.05, .8, 'Same 128 Java programs in every panel\n8 problems × 16 programs\n4 training and 4 unseen test problems\n\nFixed UMAP: cosine, 15 neighbours,\nmin_dist 0.1, random_state 20260928\n\nIndependent fits: positions and scale\nare not comparable across panels.\nCluster appearance does not establish F1.',
                    fontsize=11, va='top', linespacing=1.6, transform=axes[1, 2].transAxes)
    fig.suptitle('Java250 representations — untuned versus negative-selection strategies', fontsize=16)
    fig.tight_layout(rect=[0, .02, 1, .95])
    OUT.mkdir(parents=True, exist_ok=True)
    GALLERY.mkdir(parents=True, exist_ok=True)
    for target in (OUT / 'java250', GALLERY / 'java250'):
        fig.savefig(target.with_suffix('.png'), dpi=180)
        fig.savefig(target.with_suffix('.pdf'))
    plt.close(fig)
    (OUT / 'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Java250 UMAP</title><p><a href="../umap_gallery/index.html">Paper gallery</a></p><img src="java250.png" style="width:100%">')


def configure():
    batch.OUT = OUT
    batch.plan = selected_plan
    batch.samples = native_sample
    batch.encode_probe = encode_sorted
    batch.boards = boards
    batch.PROBE_PROFILE_METADATA = {
        'sample': 'frozen native Java250: 8 problems x16 programs; four train/four test',
        'encoding': 'length-bucketed batches4; CPUfloat32/max512; original ID order restored',
        'source_sha256': batch.digest(Path(__file__)),
        'encoding_helper_sha256': batch.digest(ROOT / 'scripts/umap_reference_probe.py')}


if __name__ == '__main__':
    configure()
    batch.main()
