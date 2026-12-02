# Seed extensions and prediction replay · 2 December 2026

The priority campaign completed all **30** new training runs: 24 BigCloneBench contamination runs and six Java250 runs. All 30 checkpoint backups verified, and all three training runtimes were released. [Machine-readable results](results_2026-12-02.json) include every new run's validation threshold, validation and test metrics, GPU, and checkpoint hash.

## Controlled contamination on BigCloneBench

The seed extensions keep each strategy's original split, anchors, triples and contamination draw fixed and vary the training seed. The cells report test F1. The last column is the three-run mean and sample standard deviation.

| Strategy and contamination | Seed 13 | Seed 14 | Seed 15 | Mean ± SD |
|---|---:|---:|---:|---:|
| Random, 0% | 0.9025 | 0.8944 | 0.8977 | 0.8982 ± 0.0041 |
| Random, 10% | 0.8593 | 0.8755 | 0.8714 | 0.8687 ± 0.0084 |
| Random, 20% | 0.8085 | 0.7997 | 0.7710 | 0.7931 ± 0.0196 |
| Random, 40% | 0.6694 | 0.6782 | 0.6616 | 0.6697 ± 0.0083 |
| BM25, 0% | 0.8948 | 0.8797 | 0.8828 | 0.8858 ± 0.0080 |
| BM25, 10% | 0.8461 | 0.8767 | 0.8578 | 0.8602 ± 0.0154 |
| BM25, 20% | 0.8165 | 0.7992 | 0.8027 | 0.8061 ± 0.0091 |
| BM25, 40% | 0.6801 | 0.6801 | 0.6107 | 0.6570 ± 0.0401 |
| Semantic, 0% | 0.9023 | 0.9026 | 0.9001 | 0.9017 ± 0.0014 |
| Semantic, 10% | 0.8827 | 0.8730 | 0.8744 | 0.8767 ± 0.0052 |
| Semantic, 20% | 0.8385 | 0.8280 | 0.8207 | 0.8291 ± 0.0089 |
| Semantic, 40% | 0.6975 | 0.6810 | 0.6938 | 0.6908 ± 0.0087 |

Mean F1 falls at every dose step for all three strategies. The 0% to 40% drops are 0.229 for Random, 0.229 for BM25 and 0.211 for Semantic. Semantic has the highest mean at every dose in this controlled grid. This comparison uses one fixed contamination draw, so it does not estimate variability across different draws or identify the full cause of the original mining failure.

## Java250 held-out problems

| Strategy | Seed 13 | Seed 14 | Seed 15 | Mean ± SD |
|---|---:|---:|---:|---:|
| Random | 0.9175 | 0.9205 | 0.9199 | 0.9193 ± 0.0016 |
| BM25 | 0.9067 | 0.8957 | 0.8973 | 0.8999 ± 0.0059 |
| Semantic | 0.8526 | 0.6719 | 0.6723 | 0.7323 ± 0.1042 |

The ranking is Random, BM25, Semantic at each seed. Semantic scores 0.8526 at seed 13 and approximately 0.672 at seeds 14 and 15, compared with the fixed untuned reference of 0.6654. The magnitude of the Semantic drop is unstable across runs. GPU types and software environments can differ, and these comparisons hold the Java250 problem split fixed.

## Semantic meaning-filter replacement

The original BM25 result remains 0.8850. The new Semantic seed-13 replacement scored **0.8581** and its local weights match the [pinned Hugging Face checkpoint](https://huggingface.co/datasets/Kusshal/Embed/blob/cef100ceb7fbf5abb983de2d36653cfe32d9c6d4/paper_backups/meaning_filter/semantic_c1filter_seed13/148248a41692ac95c54d71ab899da8e4357eed8af448e743294eec4d96e88647/checkpoint.pt). The recovery notebook uses the frozen input archive, trains for 4,000 steps and exports a replay bundle. This remains an exploratory experiment outside the working manuscript. [Colab notebook](../../notebooks/Semantic_Meaning_Filter_Replacement_Colab.ipynb)

## Replay and checkpoint transfer

The replay plan covers 122 evaluations: original benchmark (19), unseen functionality (19), labelled-only (9), contamination (36), filter grid (27), Java250 (10), and meaning filter (2). Three evaluations use the untuned encoder, leaving 119 distinct trained checkpoints. Replay uses saved thresholds and the original pair order and reports score and decision differences.

- Prediction replay is stopped at **0/122**. The current controller expects local weights for the completed priority runs, including 24 whose local download was deferred.
- The Hugging Face upload batch is paused by the owner. Preflight matched **67** checkpoints (31.1 GiB) by SHA-256. **52** checkpoints (24.2 GiB) still need mirroring according to the last preflight. The uploader rechecks remote hashes on resumption.
- The remaining replay work is to provide the missing weights to Colab, run the saved-weight evaluations, and verify the resulting predictions. The training results above are already verified backup metrics.

Local campaign state stays under `embeded/artifacts/`. The [training controller](../../scripts/run_paper_extra_seeds.py) verifies checkpoint backups and handles GPU allocation and queue stealing. The [checkpoint uploader](../../scripts/mirror_replay_checkpoints.py) supports a read-only inventory with `--check`. The [replay controller](../../scripts/replay_paper_campaign.py) handles the sequential inference campaign.

Run `python -m scripts.monitor_paper_campaign` to view the read-only console from the checkout that holds the campaign artifacts.
