"""Plot finalized seed-13 F1 without selecting settings on test results."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('embeded/artifacts/filter_sweep_v1'))
    parser.add_argument('--out', type=Path, default=Path('report/filter_sweep_v1/f1_grid_seed13.png'))
    args = parser.parse_args()
    status = json.loads((args.root / 'campaign_status.json').read_text())
    result = json.loads((args.root / 'results.json').read_text())
    lock_bytes = (args.root / 'winner_lock.json').read_bytes()
    lock = json.loads(lock_bytes)
    assert status['status'] == 'complete' and len(status['completed']) == 27
    assert hashlib.sha256(lock_bytes).hexdigest() == result['winner_lock_sha256']
    strategies = ('random', 'bm25', 'semantic')
    cutoffs, skips = (.3, .4, .5), (0, 10, 20)
    rows = result['results']
    indexed = {(r['config']['strategy'], r['config']['cutoff'], r['config']['skip']): r for r in rows}
    expected = {(s, c, h) for s in strategies for c in cutoffs for h in skips}
    assert len(rows) == len(indexed) == 27 and set(indexed) == expected
    for row in rows:
        c = row['config']
        assert c['seed'] == 13
        assert row['validation_selected'] == (lock['winners'][c['strategy']] == c['id'])
        for metric in (row['valid']['valid'], row['test']):
            tp, fp, fn = (metric[k] for k in ('tp', 'fp', 'fn'))
            exact = 2 * tp / (2 * tp + fp + fn)
            assert abs(exact - metric['f1']) <= 5.01e-5

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10})
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.4), facecolor='white')
    for row_index, split in enumerate(('validation', 'test')):
        for col, strategy in enumerate(strategies):
            ax = axes[row_index, col]
            grid = np.array([[indexed[(strategy, c, h)]['valid']['valid']['f1']
                              if split == 'validation' else indexed[(strategy, c, h)]['test']['f1']
                              for h in skips] for c in cutoffs])
            im = ax.imshow(grid, cmap='YlGnBu', vmin=0, vmax=1, aspect='equal')
            for i, c in enumerate(cutoffs):
                for j, h in enumerate(skips):
                    selected = indexed[(strategy, c, h)]['validation_selected']
                    label = f'{grid[i, j]:.4f}' + (' *' if selected else '')
                    ax.text(j, i, label, ha='center', va='center', fontsize=12,
                            weight='bold' if selected else 'normal',
                            color='white' if grid[i, j] >= .62 else '#172333')
                    if selected:
                        ax.add_patch(Rectangle((j-.47, i-.47), .94, .94, fill=False,
                                              edgecolor='#f59e0b', linewidth=2.7))
            ax.set_xticks(range(3), [str(h) for h in skips])
            ax.set_yticks(range(3), [f'{c:.2f}' for c in cutoffs])
            ax.set_xlabel('Head skip (candidates)')
            ax.set_ylabel('Jaccard rejection cutoff')
            ax.set_title(f'{strategy.capitalize() if strategy != "bm25" else "BM25"} | {split.title()} F1',
                         fontsize=13, weight='bold', pad=10)
            ax.tick_params(length=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    fig.suptitle('Negative-selection filter sweep: all 27 models',
                 fontsize=20, weight='bold', y=.98)
    fig.text(.5, .934, 'Seed 13 only | same encoder and training budget | original mining pools',
             ha='center', fontsize=11, color='#475569')
    fig.subplots_adjust(left=.07, right=.90, top=.88, bottom=.18, wspace=.40, hspace=.43)
    cax = fig.add_axes([.93, .22, .018, .52])
    fig.colorbar(im, cax=cax, label='F1 (higher is better)')
    fig.text(.07, .035, '* Orange outline = locked validation-selected setting for that strategy; not a test-selected winner.\n'
             'Lower cutoff is stricter. Cutoff rejects overlap >= cutoff; skip removes surviving head candidates.\n'
             'One run per cell: this figure does not estimate seed uncertainty or statistical significance.',
             fontsize=10, color='#475569', linespacing=1.45)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=180, facecolor='white')
    plt.close(fig)
    print(args.out.resolve())


if __name__ == '__main__':
    main()
