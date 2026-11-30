"""Plot saved Phase 3 unseen-functionality results using the Phase 2 palette.

python -m scripts.plot_unseen_functionality --runs-dir PATH
Uses evaluation JSON counts, rather than float32 NPZ replay, to match the
published generalisation table. Outputs a seven-condition matrix board, F1
comparison and machine-readable provenance. No training or GPU is required.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from scripts.plot_confusion_matrices import COND_COLOR, INK, CELL_TAG

NAMES = ["Untuned reference", "Random", "BM25", "Semantic", "BM25 + bouncer",
         "Random + bouncer", "Semantic + bouncer"]


def load_results(runs: Path) -> dict:
    result = {}
    for i in range(7):
        cond = f"C{i}"
        records = []
        for seed in ([13] if i == 0 else [13, 14, 15]):
            name = f"sprime_transfer_C0_{seed}" if i == 0 else f"sprime_{cond}_{seed}"
            path = runs / name / "eval_metrics.json"
            saved = json.loads(path.read_text())
            test = saved["test"]
            tp, fp, fn, n = (int(test[k]) for k in ("tp", "fp", "fn", "n"))
            tn = n - tp - fp - fn
            assert min(tp, fp, fn, tn) >= 0
            assert n == 600 and tp + fn == 300 and fp + tn == 300
            f1 = 2 * tp / (2 * tp + fp + fn)
            assert abs(f1 - saved["f1_unseen"]) < 5.1e-5
            records.append({"source": str(path), "seed": seed,
                            "matrix": [[tp, fn], [fp, tn]],
                            "f1": saved["f1_unseen"], "threshold": saved["threshold"]})
        matrix = np.mean([r["matrix"] for r in records], axis=0)
        f1s = [r["f1"] for r in records]
        result[cond] = {"name": NAMES[i], "runs": records,
                        "matrix": matrix.tolist(), "mean_f1": float(np.mean(f1s)),
                        "sd_f1": float(np.std(f1s, ddof=1)) if i else None}
    return result


def draw_matrix(ax, cond, data):
    matrix = np.asarray(data["matrix"])
    shares = matrix / matrix.sum(axis=1, keepdims=True)
    cmap = LinearSegmentedColormap.from_list(cond, ["white", COND_COLOR[cond]])
    ax.imshow(shares, cmap=cmap, vmin=0, vmax=1)
    for r in range(2):
        for c in range(2):
            white = shares[r, c] > .6
            ax.text(c, r - .23, CELL_TAG[r][c], ha="center", va="center",
                    fontsize=10, color="white" if white else "#64748b")
            ax.text(c, r, f"{shares[r,c]:.1%}", ha="center", va="center",
                    fontsize=18, weight="bold", color="white" if white else INK)
            count = f"{matrix[r,c]:.1f}" if len(data["runs"]) > 1 else f"{matrix[r,c]:.0f}"
            ax.text(c, r + .24, count, ha="center", va="center", fontsize=10,
                    color="#e2e8f0" if white else "#64748b")
    summary = (f"mean F1 {data['mean_f1']:.4f} ± {data['sd_f1']:.4f}"
               if data["sd_f1"] is not None else f"F1 {data['mean_f1']:.4f} (seed 13)")
    ax.set_title(f"{cond}: {data['name']}\n{summary}", fontsize=13,
                 weight="bold", color=COND_COLOR[cond], pad=12)
    ax.set_xticks([0, 1], ["pred clone", "pred not-clone"], fontsize=10)
    ax.set_yticks([0, 1], ["actual clone", "actual not-clone"], fontsize=10)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("report/figures/unseen_functionality"))
    args = ap.parse_args()
    data = load_results(args.runs_dir)
    published = json.loads(Path("report/final/results.json").read_text())["generalisation"]
    for cond, d in data.items():
        assert abs(d["mean_f1"] - published[cond]["unseen"]["mean"]) < 1e-10
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(20, 11), facecolor="white")
    for ax, (cond, d) in zip(axes.flat, data.items()):
        draw_matrix(ax, cond, d)
    legend = axes.flat[-1]
    legend.axis("off")
    legend.text(.02, .96, "Unseen functionality", fontsize=16, weight="bold", color=INK)
    legend.text(.02, .84,
                "Held-out IDs: 10, 13, 14\n600 pairs: 300 per class\n\n"
                "C1–C6: seeds 13–15, mean ± SD\nC0: untuned, one run\n\n"
                "Cells: row % and mean count\nSeen-validation thresholds\napplied unchanged to unseen pairs\n\n"
                "Always-clone F1 = 0.6667",
                fontsize=11.5, color=INK, va="top", linespacing=1.35)
    fig.suptitle("Unseen-functionality confusion matrices — seven conditions", y=.98,
                 fontsize=23, weight="bold", color=INK)
    fig.text(.03, .025, "Source: saved Phase 3 evaluation counts. C1–C6 fine-tuned on s′; "
             "C0 is the untuned reference. Mean counts are not an ensemble.\n"
             "Mean per-seed F1 is reported above each panel, not F1 recomputed from mean counts.",
             fontsize=11, color="#64748b")
    fig.subplots_adjust(left=.065, right=.985, top=.87, bottom=.12, wspace=.5, hspace=.48)
    for ext in ("png", "pdf"):
        fig.savefig(args.out_dir / f"unseen_confusion_matrices.{ext}", dpi=180, facecolor="white")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 6), facecolor="white")
    x = np.arange(7)
    means = [d["mean_f1"] for d in data.values()]
    ax.bar(x, means, color=[COND_COLOR[c] for c in data], width=.62)
    for i, d in enumerate(data.values()):
        if d["sd_f1"] is not None:
            ax.errorbar(i, d["mean_f1"], yerr=d["sd_f1"], fmt="none", color=INK, capsize=5)
        ax.text(i, d["mean_f1"] + (d["sd_f1"] or 0) + .018,
                f"{d['mean_f1']:.4f}", ha="center", fontsize=12, weight="bold", color=INK)
    ax.axhline(2/3, color="#64748b", linestyle="--", linewidth=1.2,
               label="Always predict clone: F1 = 0.6667")
    ax.set_xticks(x, [f"C{i}\n{n.replace(' + ', chr(10) + '+ ')}" for i, n in enumerate(NAMES)], fontsize=10)
    ax.set_ylim(0, .86)
    ax.set_ylabel("Unseen-functionality F1", fontsize=12)
    ax.set_title("Unseen-functionality F1 — seven conditions", fontsize=19, weight="bold", pad=18)
    ax.legend(loc="lower left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, alpha=.15)
    fig.text(.1, .015, "C1–C6: mean ± sample SD, seeds 13–15. C0: one untuned run. "
             "Same 600 held-out pairs; thresholds selected on seen validation.", fontsize=9, color="#64748b")
    fig.tight_layout(rect=(0, .055, 1, 1))
    for ext in ("png", "pdf"):
        fig.savefig(args.out_dir / f"unseen_f1_scores.{ext}", dpi=180, facecolor="white")
    plt.close(fig)
    provenance = {"count_source": "eval_metrics.json test counts", "layout": [["TP", "FN"], ["FP", "TN"]],
                  "note": "Saved JSON matches published F1. Float32 NPZ replay differs slightly for C3 seeds 14/15.",
                  "conditions": data}
    (args.out_dir / "unseen_results.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Verified all seven F1 means against report/final/results.json. Saved to {args.out_dir}")


if __name__ == "__main__":
    main()
