# Original-pool filter sweep — seed 13 only

Owner request, 19 November 2026: run random, BM25 and semantic for every filter
setting, initially **one training seed (13) only**. This supersedes the earlier
33-run proposal. Exactly **27 training runs** are authorized here; no winner
replicates at seeds 14/15 and no contamination-percentage experiment.

| Factor | Values |
|---|---|
| Negative supply | original random / BM25 / semantic mining pools |
| Token-set Jaccard rejection cutoff | 0.30, 0.40, 0.50 |
| Head survivors skipped | 0, 10, 20 candidates, not percentages |
| Training seed | 13 |

The filter rejects candidates with anchor–candidate Jaccard **at or above**
the cutoff, then skips the requested number of surviving head candidates.
Training clone exclusions and train-minus-test candidate membership are
unchanged. All settings retain the original 1,600 anchor-positive pairs and
20 negatives per anchor, giving 32,000 triplets/run. Original full-corpus BM25
statistics, tokenizer and pinned untouched-base semantic embeddings are reused.
Candidate rankings are frozen once and shared across settings: 90 sampled
IDs/anchor for random; top 400 for BM25 and semantic, matching the historical
filtered strategies' supply. This is not the labelled-only experiment.

## Preserve the existing filter, including its limitations

The implementation reuses the original `clean_candidates_filtered` routine.
Its deterministic fallback is still required to satisfy the Jaccard cutoff,
but can reintroduce skipped-head candidates when supply is short. Each setting
records padding and skipped-candidate reintroduction counts explicitly. Short
or duplicate negative sets are refused, rather than training on fewer examples.
The .40/10 setting is compared byte-for-byte with historical C4/C5/C6 mining
as a reproduction diagnostic. Any mismatch stays disclosed; old artifacts are
never overwritten. Rejection counts are **not** contamination rates.

The training implementation and recipe remain unchanged: token-only
GraphCodeBERT, mean pooling, 512 tokens, batch 8, one epoch, fp16, the historical
triplet loss and optimizer settings. Checkpoints are separate from original
C0–C6 and all nine saved labelled-only checkpoints.

## Validation selection and held-out reporting

The sweep exposes only validation F1/MAP@R while running. The new isolated
validation threshold selector groups tied cosine scores before maximizing
actual F1; the old historical evaluator is not modified. This avoids choosing
an unattainable prefix within equal scores. Threshold ties favor the largest
threshold. Setting selection uses exact count-derived validation F1; setting
ties use validation MAP@R, then ascending configuration ID.

Test pair scores are cached for reproducibility and later local reporting, but
**no test metric is formed or displayed until all 27 backups are verified and
`winner_lock.json` has frozen the validation-only winners**. Test results cannot
change that lock. There is only one seed here: do not claim seed robustness,
statistical significance, contamination causality or unseen-functionality gains.
The original train/test fragment overlap remains a limitation.

## Durable execution

Local orchestration update, 21 November: preparation transport waits increased
from 120/150 seconds (remote/local) to 300/330 seconds following a pretraining
setup timeout. Snapshot and acknowledgment waits remain 30/60 seconds. All
53 focused tests pass, including the preparation-only timeout regression.
The immutable source ZIP used by remote workers is unchanged; its original
controller/test copies remain in that ZIP. The timeout adjustment affects only
the current local orchestration, not mining, training or evaluation.

`scripts/run_filter_sweep.py` uses one dedicated T4 runtime per training run.
After every run it downloads and SHA-256 verifies weights, predictions and
metadata before acknowledging completion, releasing that runtime and allocating
the next. It reuses the tested 32 MiB transfer protocol. Closing the read-only
console does not stop the detached controller. Keep the computer awake/online.

At the previously measured T4 speed, training alone is roughly 18–20 GPU-hours
for this queue; allocation, installation and backups add time. All 27 checkpoints
need roughly 14 GB plus temporary transfer space. The queue pauses rather than
deleting data if free local space falls below 2 GiB. Allocation/training or
repeated connection failures leave a durable `needs_attention` state; there is
no automatic retraining, parameter change or accelerator upgrade.

Local state/results (Git-ignored): `embeded/artifacts/filter_sweep_v1/`.

```sh
.venv/bin/python -m scripts.run_filter_sweep --root embeded/artifacts/filter_sweep_v1 --console
```

Use `--resume` only after inspecting a paused controller/session. A filesystem
lock prevents duplicate live controllers; existing output directories cannot be
silently overwritten or weight-only resumed. No publication/push is included.

When finished, `winner_lock.json`, `results.json` and `results.md` record all
27 settings and the three validation-selected winners. Existing primary tables
and pilot/recovery metrics stay unchanged.

## CPU preflight and launch

All 864,000 triplets passed independent eligibility/count checks; 52 focused
tests passed. See `cpu_preflight.json`. Random/BM25 .40/10 mining reproduces
historical triples exactly. Semantic differs in 93 rows (47 anchors), all
exchanging equal current cosine scores; only one anchor changes membership.
This is preserved as a tied-ranking reproduction limitation, not suppressed.

Freeze SHA-256:
`ed8dcf9c6b6d8b55e1be56f665df9d0fa9b311e3a2f0e5b42633888677d1a36e`.
Source bundle SHA-256:
`88d876277ef477d94b8b195f1f6595f4d5b860a376077104ed443ff1dfa7ff8e`.
The independent controller launched 19 November 2026 at 15:19:11 IST; initial
session `embeded-fs-random_j30_h00-13`. This is launch evidence, not a claim
of completed training. Inspect the live local campaign state for current work.
