# Labelled-only comparison: isolated extension

Purpose: test random, BM25 and semantic negative selection when every selected
negative has an explicit training-split label 0. This is a new experiment;
historical C1–C6 remain unchanged.

**Current recovery:** the seed-13 three-run runtime disappeared after random
and BM25 outputs were backed up. Only semantic seed 13 is missing. The owner
authorized a separate, single-condition recovery; see
[SEMANTIC13_RECOVERY.md](SEMANTIC13_RECOVERY.md). Its live local state lives in
`embeded/artifacts/labelled_semantic13_recovery_v1/supervisor_status.json`.
Do not use the older three-run monitor as current live state.

**10 November update:** all six seed-14/15 recovery runs finished and 42 local
backup files passed SHA-256 verification. The owner subsequently authorized
three separate seed-13 weight-recovery reruns. They launched at 01:24:55 IST
with the same mandatory backup gate; original seed-13 metrics are not replaced.
See [SEED13_RECOVERY.md](SEED13_RECOVERY.md) and its launch receipt. Check local
`embeded/artifacts/labelled_seed13_recovery_v1/supervisor_status.json` for live
seed-13 progress; the six-run recovery directory remains a completed record.

**Recovery update, 8 November 2026:** the owner reports the original six-run
extension finished, but its runtime disappeared before the remaining outputs
were retrieved. Seed-13 metrics and L-random seed-14 metrics are retained;
missing checkpoint weights and seed-15 results must not be inferred. The owner
authorized fresh seed-14/15 recovery reruns with a mandatory verified local
backup after each run. See [RECOVERY.md](RECOVERY.md) for scope, proof and
the independent training/backup console. All snapshots below are historical.

## Seeds 14–15 extension (2026-11-08)

Progress snapshot, **2026-11-08 09:11:07 UTC / 14:41:07 IST**: L-random seed 14
finished with test F1 **0.8891** (downloaded `L_random_seed14_eval_metrics.json`);
L-BM25 seed 14 was at **2,750/4,000** training steps. L-semantic seed 14 and all
three seed-15 runs were queued. The campaign process was alive on Tesla T4.
This repository snapshot is not a continuously updated status display.

Seed 13 completed: test F1 L-random **0.9017**, L-BM25 **0.8868**,
L-semantic **0.8916**. Its metrics, campaign status, original approval,
freeze and SHA-256 inventory (including checkpoints) were downloaded in
`seed13_completed_evidence.zip`; archive SHA-256:
`1e8e605b2f4da72091135b9e58461d493b2eb7d419e5caa5b778be809b85465f`.
Checkpoint weights remain on Colab, unchanged; the evidence ZIP does not contain them.

The owner then explicitly requested seeds 14 and 15 and a live console.
`owner_decision_seeds14_15.json` authorizes exactly six additional runs against
the same failed hardness measurement and unchanged frozen inputs. The original
seed-13 decision and campaign status are not overwritten. The extension uses
`embeded/artifacts/labelled_only_v1_seeds14_15` on the existing T4 session;
only within that new root the decision occupies the gate loader's legacy
`owner_decision_seed13.json` filename. Its content authorizes only seeds 14/15.

Queue: L-random, L-BM25, L-semantic at seed 14, then the same order at seed 15.
Each run evaluates immediately after training, with validation-only threshold
selection. Training/evaluation code, mining lists and hyperparameters are unchanged.
See `seeds14_15_launch.json` for the launch receipt, not completion evidence.
Local focused tests: **16 passed**. Runtime CUDA tensor probe passed on Tesla T4.

```sh
python3 -m scripts.labelled_progress --watch --seeds 14 15 \
  --run-dir embeded/artifacts/labelled_only_v1_seeds14_15 \
  --log-name seeds14_15_campaign.log \
  --receipt-name launch_receipt_seeds14_15.json
```

The console refreshes every 30 seconds and can be closed without stopping
training. Do not release the Colab VM before retrieving all checkpoint weights.
The sections below retain the chronology of the earlier seed-13 pilot.

## Seed-13 pilot approved and launched

After the gate failure below was disclosed, the owner requested only three
pilot runs: L-random seed 13, L-BM25 seed 13, and L-semantic seed 13.
`owner_decision_seed13.json` records the explicit scope and binds it to both
the original failed-gate hash and unchanged mining-input freeze hash. It does
not change the measured gate result. Seeds 14 and 15 are not approved by this
exception; the runner refuses them.

The pilot was launched in dedicated Colab session `embeded-labelled-seed13`,
using a Tesla T4, platform torch 2.14.1+cu130 and transformers 4.46.3. Local
and remote focused tests each passed 12 tests. The CUDA tensor probe passed,
all six pinned base-model files were verified, and the planned queue contains
exactly the three approved runs. See `seed13_pilot_launch.json` for the launch
snapshot, process/log locations and source-bundle hash. A launch snapshot is
not evidence that a run has finished. Actual L-random training was then verified
at step 50/4,000 on the T4; the other two seed-13 conditions are queued. See
`seed13_pilot_progress.json` for this point-in-time progress snapshot. Results live on the Colab VM
until downloaded; do not terminate it before retrieval.

## Pre-pilot result: mining verified; training originally withheld

All three sets were built and SHA-256 frozen. There are 96,000 total triplets,
all explicitly labelled 0 under the eligibility rule below, with no padding.
The original 1,600 anchor-positive pairs are retained.

The unmodified original hardness procedure (1,000 anchors per condition,
seed 13) gives:

| Condition | Mean base-model anchor–negative cosine | SD |
|---|---:|---:|
| L-random | 0.95970 | 0.02575 |
| L-BM25 | 0.96576 | 0.02326 |
| L-semantic | 0.97624 | 0.01295 |

The order holds, but the original standardized BM25–random gap is **d=0.247**,
below the existing **0.50** gate. This is a measured failure, not a mining or
label-eligibility failure. The smaller, label-restricted candidate pools may
reduce separation; that interpretation is a hypothesis, not a demonstrated cause.

No new model training or evaluation was started. A dedicated Colab T4 session
was created and verified, but training was withheld on the failed gate. It was
requested to stop after this finding to avoid idle GPU usage. No unrelated
runtime was stopped. A later execution receipt records confirmed cleanup.

At that point an owner decision was required: preserve the original gate failure and explicitly
authorize a labelled-negative ablation despite the smaller hardness separation,
or defer this experiment. Do not adjust the gate, mine again to force a pass,
alter historical results, or imply that restricted pools are contamination-free.

`hardness_gate.json` retains full per-anchor measurements and legacy helper
output. The helper's generic CI prose incorrectly says the point estimate
passes even on a failed gate; the boolean verdict is false. Its bootstrap
standardizes anchor means rather than the individual-negative scores used for
the point estimate, so that interval is not reported as a confidence interval
for d=0.247. These limitations are explicitly preserved in the JSON notes.

Public conditions are **L-random**, **L-BM25**, **L-semantic**. Internally they
reuse C1/C2/C3 slot names only beneath `embeded/artifacts/labelled_only_v1`.
Never combine their output with historical C1–C6 by condition name alone.

## Frozen design

- Same original 1,600 anchor-positive pairs and 20 negatives per anchor.
- Symmetric explicit training label 0, excluding self, direct training
  label-1 conflicts and test-set candidate fragments. No inferred negatives.
- BM25 retains the original full-corpus statistics and tokenizer; scoring is
  restricted to the complete eligible pool. Semantic mining uses the pinned
  original untouched-base corpus embeddings. Ties use ascending fragment ID.
- No unlabelled top-ups, overfetch cutoff or bouncer filter in this comparison.
- Mining is fixed with seed 13, shared across training seeds 13–15.
- Same 32,000 triplets, batch 8, one epoch, 512 tokens, fp16, triplet margin
  loss and optimizer settings as the historical main experiment.
- Validation selects each run's threshold; test results never select settings.

The proposal's coverage check passed for all original anchors (minimum 68
eligible partners). Explicit dataset labels are not proof of semantic correctness.
Known original train/test anchor overlap remains a limitation. This comparison
does not change the held-out-functionality experiment.

## Commands

Read-only progress console (system Python is sufficient; Colab CLI must be on PATH):

```sh
python3 -m scripts.labelled_progress --watch
```

It refreshes every 30 seconds, shows per-condition steps/loss/phase and displays
test F1 as soon as its evaluation file exists. Omit `--watch` for one snapshot.
Ctrl+C stops only the console; it does not stop Colab training. A failed request
is marked unavailable, never interpreted as successful training. Completed,
failed or stopped campaigns end the console's refresh loop. The console has no
start/restart/stop capability and makes only bounded status reads through Colab CLI.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m embeded.labelled_only prepare \
  --source artifacts/phase4_exports/2026-10-23/hf_snapshot_e3144bea/artifacts \
  --embedding embeded/artifacts/labelled_only_inputs/artifacts/corpus_emb.npy \
  --out embeded/artifacts/labelled_only_v1

.venv/bin/python -m embeded.labelled_only verify --root embeded/artifacts/labelled_only_v1

.venv/bin/python -m scripts.run_labelled_campaign \
  --root embeded/artifacts/labelled_only_v1 \
  --base-assets embeded/artifacts/phase6_local_assets
```

The campaign runs nine training/evaluation pairs, records progress in
`campaign_status.json`, and refuses CPU training. On Colab use its Python
executable and a prepared pinned base directory. `--prepare-base` downloads
only the six base files, with pinned-revision size and hash verification.
No secrets are needed for public inputs. Nothing is published to HF or Drive.

Mining inputs are SHA-256 frozen. Preparation refuses to overwrite a directory.
Incomplete runs must not be silently weight-only resumed, because the historical
checkpoint format does not retain the optimizer/scaler/scheduler state required
for exact continuation. Preserve an interrupted run and plan an explicit restart.

Verification: the full offline suite passed **248 tests**, with 14 existing
Matplotlib/Pyparsing deprecation warnings. A second mining verification passed,
all frozen extension inputs retained their hashes, and Colab confirmed no active
sessions after termination. Details and source hashes are in `execution_receipt.json`.

Tests exercise pool eligibility, conflicts, deterministic ranking, random seed,
full-versus-subset BM25 score equality, no padding and CUDA-only training gates.
The campaign runner refuses a missing hardness measurement or a failed gate
without a matching, hash-bound owner exception for that specific condition and
seed. Current execution status is recorded separately; this plan is not a claim
that a training run completed.
