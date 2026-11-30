# PROGRESS.md — what has been done, measured, inferred and decided

## Meaning-filter outcomes and Semantic recovery — 28 November 2026

BM25+C1-filter seed13 .8850 is fully backed up. Semantic observed .8821 after
4k steps, but its VM vanished during checkpoint transfer (9/15 chunks saved).
Two server checks found no runtime; original partial evidence preserved.
Owner continuation now runs a single fresh Semantic seed13 replacement under
meaning_filter_semantic13_recovery_v1; BM25 is adopted, not trained again.
Teacher embeddings/cutoff .7219855785369873, all triplets/data/recipe unchanged.
Local/remote Semantic-only guards and legacy tests:51 passed. Controller306317,
inhibitor306311. Live state determines actual progress. Read recovery report;
keep lost-run metric separate from the new complete replacement result.

## C1 meaning-filter pilot setup — 28 November 2026

Authorized two seed13 models: BM25 and semantic, original candidate pools,
frozen labelled-random C1 teacher. Float32 inference and validation-only
cutoff calibration precede frozen mining and Colab training; unchanged original
32k-triplet recipe. Strict score cutoff, distinct legal negatives, no cutoff
relaxation on padding. Shared runner preserves legacy paths and now dispatches
by meaning-filter-v1 protocol. Initial 26 tests passed, including two-run scope,
threshold equality, eligibility and backup gating. Expanded suite: 49 passed,
including teacher transport checks. Slow unfinished CPU inference is preserved
as a preflight; a dedicated Colab GPU now prepares hash-verified teacher
embeddings before releasing and launching the two model-training sessions. See
`report/meaning_filter_v1/README.md` and live preparation/campaign state.

Java250 Semantic recovery finished: C3 .8526, C0 .6654, full verified backups,
final results and runtime released. C1 .9175 and C2 .9067 were preserved.

## Java250 missing Semantic checkpoint recovery — 28 November 2026

Latest: chunked-upload retry controller73950 succeeded. Snapshot10:36:08 IST
confirmed Semantic seed13 at25/4000 steps, loss .1122, process alive. C1/C2
weights remain preserved; failed pretraining attempt73027 is historical.

Owner authorized exactly fresh Semantic seed13, no Random/BM25 retraining.
Old dataset and mined inputs verified and copied; both preserved complete
model backups rehashed. New `java250_semantic13_recovery_v1` root keeps old
Semantic .7669 observation/manifest separate. Original training recipe unchanged;
untuned reference evaluation follows verified checkpoint backup. 22 focused
tests passed. Initial large source upload failed before training and released
its VM. Archived failure/source evidence; retry uses hash-verified32MiB upload
parts, without altering training/data. Inspect live state for actual execution.
See `report/java250_v1/SEMANTIC13_RECOVERY.md`; no paper/Git/HF publication.

Contamination v2 is complete: all12seed13 model backups, finalized results and
runtime release confirmed. Its initial seed13-only scope migration is history.

## Contamination scope revised: three methods, seed13 only

Owner approved Random/BM25/Semantic x four doses, 12 models total, not three
optimizer seeds. Old queue controller405069 stopped without interrupting
Random0 GPU training. Transition supervisor518175 will back up and adopt that
exact Random0 run (four Random triplet files byte-identical between scopes),
then launch remaining11 v2 jobs. No seed14/15 or automatic v1 continuation.
New inputs frozen at `contamination_methods_v2`; shared clone/slot/anchor design
verified across methods; 48 focused tests passed. Keep three matched0% controls;
old labelled-only runs are not substitutes. Read METHOD_SCOPE_V2.md and live
transition/v2 state rather than obsolete launch notes below. No old data removed.

## Controlled contamination 12-run campaign launched — 27 November 2026

Owner authorized "start training" after seven-anchor replacement proposal and
space checks. Four nested fixed contamination sets (0/10/20/40%, exactly
0/3200/6400/12800 known-clone slots out of32k), seeds13–15, twelve fresh runs.
All conditions share revised1600 anchors; only seven original pairs replaced
deterministically. 0% controls are newly trained, not borrowed from prior data.
Original trainer/encoder/settings bytes and hyperparameters retained; same
validation/test pairs, tie-safe validation thresholds, no test-based selection.
Direct labels only, conflicts/self/paired-positive/test candidates excluded.
Input freeze and measured difficulty changes are recorded in HANDOFF and the
new `report/contamination_v1/README.md`. 46 focused tests passed.

Controller405069 and sleep/lid guard405061 launched18:52:21 IST. Initial
Colab T4 allocation succeeded, remote preflight passed; live snapshot18:55:48
IST confirmed optimizer training at25/4000 steps, loss.0518, worker alive.
Read `contamination_v1/campaign_status.json` for subsequent progress.
Dedicated T4 per job; complete verified
local backup required before release/next model. Read-only console opened.
Workspace ~49GiB free; no external storage, deletion, push or Java250 rerun.

## Java250 pilot authorized and launched — 27 November 2026

Three new runs only: J-random, J-BM25, J-semantic, seed 13, isolated from the
completed 27-run BCB filter sweep. User approved problem-disjoint whole-program
Java250 adaptation with original training settings. Official 75k source was
verified; 3 normalized duplicates and 922 cross-problem identical-512-token
inputs were excluded before outcomes, leaving 74,075 programs. Train/valid/test
problems 125/62/63, programs 37021/18385/18669, fixed 20k balanced eval pairs.
21.24% of training programs truncate at unchanged 512 tokens; final identical
model inputs across splits: zero. Initial outcome-free draft and failed source
download remain preserved. Dataset freeze and source identity in HANDOFF.

Original train/encoder/settings/rankers byte-verified against frozen BCB source;
50 focused tests passed. Training budget remains 32k triplets, batch8, one
epoch, fp16, margin.1, lr2e-5, and original optimizer/schedule. Training-only
mining, class-identity eligibility, split/pair construction, and tie-safe
evaluation changes are disclosed in `report/java250_v1/README.md`.

Detached controller 270137 / sleep-lid inhibitor 270129 launched 09:38:17 IST.
T4 allocated; source verified and setup tests passed. Snapshot at 09:39:44 IST
confirmed live encoding/mining at 32/37,021 training programs, before optimizer
training. Inspect live artifact state for later progress. Remote worker waits for a verified local
prepared-input backup, then each checkpoint backup before proceeding. C0 is
an untuned reference, not extra training; no seeds14/15, tuning or publication.

## Final two grid configurations resumed — 22 November 2026

Twenty-five configurations are fully backed up. BM25 .50/skip20's runtime
disappeared after its last observed 950/4000 steps; no local checkpoint exists.
The owner requested continuation. Server absence was confirmed, interruption
evidence archived, every saved backup and frozen input/source hash reverified,
and 26 focused tests passed. Controller PID 434180 launched at 21:02:04 IST to
restart that unfinished configuration, then final Semantic .50/skip20, both
seed 13. A live snapshot at 21:04:04 IST confirmed the replacement T4 training
at 25/4000 steps (loss 0.1112), process alive. Read live state for later progress.
No completed model, mining list, recipe or test-selection protocol changed.
Sleep/lid protection remains active; no automatic repeat of the old sleep intent.

## Usage verified and diagnostic setup passed — 22 November 2026

Colab reported 70.69 compute units, 0.00/hr and no active assignments before
this attempt; no evidence of exhausted paid balance. Fresh T4 allocation and
a 4.63-second kernel probe succeeded. Stage-instrumented original preparation
completed in 31.71 seconds with CUDA and all 19 remote tests passing. Previous
setup timeout did not reproduce; exact past cause remains unknown. Diagnostics
did not launch training or modify frozen worker/data/recipe.

All 15 full backups, frozen inputs and source ZIP reverified; 26 focused local
tests passed. Normal detached controller PID 337665 resumed at 10:19:21 IST,
starting Random .40/skip 20/seed 13 on the prepared runtime. Twelve remain.
Remote snapshot at 10:20:12 IST reported `training`, process alive, with the
first step counter not emitted yet. Read live state for subsequent progress.
Sleep/lid protection
was confirmed active; no repeat of the previously fulfilled sleep request.

## Explicit retry underway — 22 November 2026

Owner requested retry again. Frozen inputs/source verified, fresh T4 source
upload succeeded, controller PID 331303 resumed for Random .40/skip 20. As of
09:40 IST, state is `preparing_runtime`, not confirmed training. Fifteen saved
models are unchanged, twelve pending; sleep protection is active. Consult live
status for setup completion/timeout rather than prior attempt notes below.

## Resume blocked during Colab setup — 22 November 2026

No new training started after the requested continuation. Random .40/skip 20
setup timed out at 330 seconds; one fresh retry failed during source upload.
Both unused runtimes were released. Fifteen backups remain verified; twelve
configurations pending. Campaign is `needs_attention`, no allocation active.
Sleep/lid protection remains active; no saved model or recipe changed. The
fulfilled one-time sleep request remains archived, not scheduled again.

## Resumed after sleep — 22 November 2026

The requested single-run sleep completed successfully: Semantic .40/skip 10
saved at validation F1 0.4016, runtime released, suspend requested at 03:07 IST.
Owner then requested continuation. Fifteen full backups reverified; all 59 tests
passed. The completed sleep intent/logs were archived separately, and the normal
controller relaunched at 09:23:14 IST for twelve remaining configurations,
starting Random .40/skip 20/seed 13. Re-enable sleep protection; do not repeat
the fulfilled one-time suspend request. Read live state for actual progress.

## Finish current run and suspend request — 22 November 2026

Owner requested laptop sleep after current Semantic .40/skip 10/seed 13.
The multi-run controller was stopped locally only; remote training continues
under a detached finish/sleep wrapper. It reuses backup/ack/VM-release checks
and blocks the next allocation. It will request non-forced suspend only after
local output hash verification, runtime release and sleep-inhibitor exit.
Transfer/release failure does not trigger sleep or another run. All 59 focused
tests passed, including ordering and failure-path safety tests. Request is
armed, not yet completed; actual state is in `sleep_after_current.json` and
`campaign_status.json` under the filter-sweep artifact root.

## BM25 recovery rerun authorized — 22 November 2026

Owner authorized continuing with a rerun of BM25 .40/skip 10/seed 13 after
its runtime/checkpoint loss. Thirteen full backups reverified; 53 tests passed.
Partial files and the old observed validation F1 0.4351 were archived apart
from the replacement. Controller relaunched at 01:26:05 IST in session
`embeded-fs-bm25_j40_h10-13-r1`, with fourteen pending configurations including
this rerun. No completed model is retrained. Frozen worker/data/recipe unchanged;
sleep protection remains active. Check live campaign state for actual progress.

## Lost checkpoint recovery attempt — 21 November 2026

Thirteen grid models are complete locally; Random .40/skip 10 validation F1
is 0.6830. BM25 .40/skip 10 finished at observed validation F1 0.4351 but only
one verified 32 MiB chunk of its 475.6 MiB checkpoint was downloaded. Owner
requested recovery. Two fresh session checks ultimately reported no active
sessions; target runtime was not found. Partial files and score are preserved;
the missing weights cannot be recovered from that chunk. No rerun started.
Campaign is `needs_attention` pending owner direction on retraining, with all
thirteen completed backups untouched. See the recovery attempt receipt.

## Preparation timeout retry — 21 November 2026

Random .40/skip 10 setup timed out before training after reconciliation of
the twelve backups. The continuation retry increases only preparation waits
to 300 seconds remote / 330 seconds local; snapshot/ack budgets stay 30/60.
Regression proof added; 53 focused tests passed. Frozen worker source ZIP,
training inputs, model recipe and evaluation are unchanged. No completed
model was retrained. Check campaign status for actual retry progress.

## Backup reconciliation and continuation — 21 November 2026

Twelve models are fully backed up, including BM25 .40/skip 0 (validation F1
0.3959) and Semantic .40/skip 0 (0.3302). The last pause occurred on the
remote backup-acknowledgment call after successful local download. The old
runtime was gone at resumption; all files in all twelve backups were freshly
hash-verified and Semantic was recorded complete from that independent local
evidence, without retraining. Prior state and reconciliation receipt are
preserved. The controller resumed at 20:02:19 IST with fifteen configurations
remaining, starting Random .40/skip 10/seed 13. Frozen data/recipe unchanged;
sleep protection remains active and about 24 GiB is free. Live state is the
source of actual allocation/training progress, not this launch note.

## Setup recovery — 21 November 2026

Ten configurations are fully backed up, including Random .40/skip 0
(validation F1 0.7531). BM25 .40/skip 0 setup timed out before training;
owner requested continuation. Ten backups and frozen inputs/source reverified,
52 focused tests passed. An upload retry failed and released its unused runtime;
a bounded diagnostic retry succeeded, and the controller resumed on the fresh
T4 after CUDA/19 remote checks passed. See campaign status for actual training
progress. Sleep protection remains active. About 6.3 GiB free means the queue
will eventually hit its 2 GiB reserve without additional disk space; no files
were deleted. Seventeen configurations remain, including the current one.

## Keep-awake protection — 21 November 2026

The existing controller remained active; no duplicate training was launched.
Five models are backed up, including BM25 .30/skip 10 (validation F1 0.5786).
Owner-requested native sleep/idle/lid-switch inhibition was installed and
verified through logind; five lifecycle checks passed. It is temporary, not
a permanent power-setting change, and releases after completion or a safe
stop with runtime release. It stays active through connection/backup errors.
See the live campaign and keep-awake receipts in the filter-sweep artifact root.

## Owner-requested restart — 21 November 2026

Restart authorized after the safe stop. All four complete backups and frozen
input/source hashes reverified; 52 focused tests passed. The detached controller
was relaunched at 07:59:38 IST to restart BM25 .30/skip 10/seed 13 from zero
(no checkpoint at the previous stop). There are 23 configurations remaining,
including this run; completed models are skipped. Stop evidence is preserved.
Live allocation/training state is in the campaign status file, not this note.

## Owner-requested safe stop — 20 November 2026

Campaign is stopped, not running. The local controller was stopped first;
BM25 .30/skip 10 was then stopped at step 425/4,000 without a checkpoint.
Its logs were saved locally and verified before releasing its T4; the session
is no longer listed. No automatic resume. Four complete models were reverified,
including the successful Random .30/skip 10 rerun (validation F1 0.7671,
separate from the lost run's 0.7648). There are 23 configurations pending,
including the stopped BM25 run. See live `campaign_status.json` and the
`user_stop_receipt.json` in `embeded/artifacts/filter_sweep_v1/`.

## Checkpoint-loss rerun — 20 November 2026

Three .30/skip 0 configurations are complete and locally verified: validation
F1 random 0.7594, BM25 0.5451, semantic 0.7328. Random .30/skip 10 finished
with observed validation F1 0.7648, but its runtime disappeared before the full
checkpoint was retrieved (320/475.6 MiB). The owner explicitly authorized a
rerun. Partial files and the old score were archived separately, not deleted
or combined with the replacement. All completed backups reverified and 52
focused tests passed. A detached controller was relaunched on unchanged frozen
inputs/source/recipe; 24 configurations remain including this rerun. Session:
`embeded-fs-random_j30_h10-13-r1`. Current status remains authoritative in
`embeded/artifacts/filter_sweep_v1/campaign_status.json`; no new completed
model is claimed from this launch note.

## Resume — 20 November 2026

Owner requested continuation of the stopped 27-run seed-13 filter sweep.
One completed Random .30/skip 0 run is locally hash-verified (validation F1
0.7594); 26 configurations remain. BM25 .30/skip 0 restarts from zero because
the stopped run had no checkpoint at step 250/4,000. Stop evidence and the
pre-resume state are preserved. All 52 focused tests passed again; frozen
inputs, source bundle and training recipe are unchanged. The detached controller
has been relaunched with `--resume`; actual live state, not this launch note,
is `embeded/artifacts/filter_sweep_v1/campaign_status.json`. No seeds 14/15,
test-based selection, automatic publication or Git push are authorized here.

## Current: seed-13 original-pool filter sweep — 19 November 2026

Owner scope: exactly 27 runs, three strategies × three Jaccard cutoffs × three
head-skip values, all seed 13. No 14/15 repeats. CPU preparation froze all
27 × 32,000 triplets; an independent check passed all 864,000 rows and 52
focused tests passed. See `report/filter_sweep_v1/cpu_preflight.json` for hashes
and the disclosed semantic tied-ranking reproduction difference.

The detached controller was launched at 09:49:11 UTC / 15:19:11 IST; its
initial T4 session is `embeded-fs-random_j30_h00-13`. Actual live state is in
`embeded/artifacts/filter_sweep_v1/campaign_status.json`, not this launch note.
Each completed run is backed up locally before releasing its dedicated T4 and
starting the next. Validation-only selection is locked before any test metric
is computed. The console is read-only. See `report/filter_sweep_v1/README.md`.

## Current recovery — 10 November 2026

Seed-13 L-random/L-BM25 recovery completed and backed up at F1 0.8950/0.8884,
but that runtime disappeared before semantic output was retrieved. Eight model
checkpoints are safe. Owner authorized a fresh single L-semantic seed-13 job
using unchanged data/model/training and mandatory local backup, with runtime
release only after verification. New session `embeded-labelled-semantic13`;
local status `embeded/artifacts/labelled_semantic13_recovery_v1/supervisor_status.json`.
See `report/labelled_only_v1/SEMANTIC13_RECOVERY.md`; older progress below is
historical. No completed semantic recovery is claimed without its backup proof.

## Latest update — 10 November 2026

Six seed-14/15 recovery runs completed with all 42 output files locally
hash-verified, including checkpoint weights and predictions. Their F1 values:
L-random 0.8982/0.8980, L-BM25 0.8848/0.8892, L-semantic 0.8982/0.9001
(seeds 14/15). Original seed-13 metrics remain unchanged.

Three seed-13 model-weight recovery reruns were authorized and launched in
`embeded-labelled-seed13-recovery` at 01:24:55 IST. This uses a separate output
root and mandatory verified-local-backup gate. Local status:
`embeded/artifacts/labelled_seed13_recovery_v1/supervisor_status.json`.
See `report/labelled_only_v1/SEED13_RECOVERY.md` for tests, transport proof and
launch provenance. These rerun metrics will remain separate from the original
seed-13 metrics; no automatic change to the earlier three-seed summary.

## Current progress — 8 November 2026

**Later update (19:25 IST):** original seed-14/15 runs reportedly finished but
their runtime disappeared before remaining outputs were downloaded. Do not
read the earlier table below as current live state. Owner-authorized recovery
reruns of all six seed-14/15 conditions now use a mandatory verified-local-backup
gate and detached local supervisor. A real 40 MiB transfer test passed before
launch; 21 local focused tests passed. See
`report/labelled_only_v1/RECOVERY.md` and `recovery_launch.json` for evidence.
Seed-13 metrics are preserved; no seed-13 recovery retraining was launched.

The Phase 0/1 log below is historical; current resumption context is in
`HANDOFF.md` and `report/labelled_only_v1/README.md`.

Completed: 30-pair human–AI calibration (29/30 agreement; kappa 0.786),
explicit-negative coverage for all 1,600 original anchors, frozen labelled-only
mining, and three seed-13 training/evaluation runs. Original study outputs remain
unchanged. The failed hardness gate (d=0.247 < 0.50) is preserved with explicit
hash-bound owner exceptions, not changed to a pass.

| Labelled-only condition | Seed 13 test F1 | Seed 14 status at snapshot | Seed 15 |
|---|---:|---|---|
| L-random | 0.9017 | Complete: test F1 0.8891 | Queued |
| L-BM25 | 0.8868 | Training: 2,750/4,000 steps | Queued |
| L-semantic | 0.8916 | Queued | Queued |

Snapshot: **8 November 2026, 14:41:07 IST (09:11:07 UTC)**, verified through
Colab CLI. Campaign running on Tesla T4, parent process alive. Each model uses
validation-only threshold selection and immediate test evaluation. The console
refreshes every 30 seconds; repository numbers are point-in-time snapshots.

Seed-13 evidence (metrics, original decisions and checkpoint hash inventory) is
saved in `report/labelled_only_v1/seed13_completed_evidence.zip`. Checkpoint weights
remain on Colab. Retrieve all outputs before releasing the VM. Next: complete the
six new runs and calculate the separate three-seed summary. Neither label-noise
causality nor unseen-functionality gains are established by this experiment.

---

Running log for the Phase 0 / Phase 1 work. **Facts (measured numbers) and inferences
(our reading of them) are kept in separate sections on purpose.** Numbers are copied from
`report/measurements.md` and the Colab outputs of 2026-09-26; the report file is the source
of truth if the two ever disagree.

*Last updated 2026-09-28 · branch `arena/01a0e714-embeded` · the Phase 3 runner
(`embeded/generalize.py` + tests, `SPRIME_TRAIN_CAP`) landed against the notebook's CLI contract;
Phase 3 still produces no numbers until Phase 2's nine runs exist, s′ is fetched on a GPU machine,
and D3–D6 are recorded.*

---

## 0. Status at a glance

| Step (IMPLEMENTATION_PLAN) | Status | Evidence |
|---|---|---|
| 0.2 load + verify counts (**Gate G0**) | ✅ PASS | 9,126 / 8,063 / 901,028 / 415,416 / 415,416 |
| 0.3 train/test fragment overlap | ✅ measured | 76 / 860 test fragments (8.8 %) |
| 0.4 token lengths → `MAX_LEN` | ✅ frozen | p50 474, p90 1,535 → `MAX_LEN = 512` |
| 0.5 throughput → `BATCH` / `TRAIN_PAIRS_CAP` / `EPOCHS` | ✅ frozen | 512:8 → 8 / 32,000 / 1 |
| 0.7 s′ acquisition (**s′ gate**) | ✅ PASS | 4,600 pairs, 23 functionalities |
| 1.0 all-fragment embeddings | ✅ ran once (245 s, T4) — **artifact lost with the VM, must be regenerated** | `corpus_emb.npy` 8,063 × 768 |
| 1.1 mining C1 / C2 / C3 | ✅ ran once — **artifacts lost, regenerate** | 32,000 triples per condition |
| 1.2 tests | ✅ | 70 passed at `arena/01a0e257-embeded` (36 at `4146485`, 29 at the time of the mining run) |
| 1.3 **Gate G1** hardness check | ❌ FAIL under the v1–v5 absolute margin → ✅ **PASS under decision D1** (`d = 0.614 ≥ 0.5`); the FAIL is kept verbatim | `report/measurements.md` G1 history; `hardcheck --recorded report/gate_g1/run_2026-09-26_phase01-v5.json` |
| 1.4 hardness diagnostics + label-noise floors | ✅ measured | §2.6 |
| 1.5 smoke run | ⏸ not run (harmless, but pointless before G1 is settled) | — |
| 2.0 Phase 2 runner (`embeded.train` / `embeded.evaluate`) | ✅ implemented + unit-tested offline | `embeded/{encoder,train,evaluate}.py`, 70 tests |
| 2.x **training** | ⛔ **not run** — G1 no longer blocks it, but the artifacts must be regenerated (criterion 2) and the audit scored (criterion 4); needs a T4 | `PHASE2_PLAN.md` §2 |
| 2.5 50 + 50 false-negative audit | 🛠 tooling ready, **pulled forward to before training** | `scripts/audit_sample.py` |
| 3.x Phase 3 runner (`embeded.generalize`) | ✅ implemented + unit-tested offline (17 tests; census → mine → gate G1s → smoke run → transfer → table all exercised on a synthetic s′) — **not run for real**: needs s′ + a GPU | `embeded/generalize.py`, `embeded/tests/test_generalize.py`, `PHASE3_PLAN.md` §9 |

One decision is still open (§4.2): **what to do about near-duplicate negatives** (D2). The
**gate rule** (D1) was recorded on 2026-09-27 and is implemented.

---

## 1. Timeline (commits on PR #6)

| Commit | What |
|---|---|
| `7437c90` | Phase 0: `MAX_LEN = 512` from measured token lengths; throughput test rewritten to fit the T4 (fp16 AMP, OOM-tolerant) |
| `f01a150` | Phase 0.5: sweep results; `BATCH = 8`, `TRAIN_PAIRS_CAP = 32_000`, `EPOCHS = 1` frozen |
| `502ef54` | Gate G1 FAIL recorded as-is; `scripts/hardness_diagnostics.py`; `hardcheck` keeps a run history instead of overwriting |
| `3a8fdf5` | Diagnostics: label-noise floors (valid-split labels, token-Jaccard near-duplicates) |
| `ff212c9` | Resume protocol: every stage artifact-gated; notebook checkpoints to the HF dataset repo after each heavy cell |
| `4146485` | Blind 50 + 50 audit tooling (`make` / `score`, Wilson CIs, report section) |

Colab sessions: one full T4 session (Phase 0 → G1 → diagnostics), one VM recycle that lost
the un-checkpointed embeddings/triples, one CPU-only reconnect (Phase 0 redone in 3 min 42 s,
first successful HF checkpoint push).

---

## 2. Measured numbers (facts)

### 2.1 Dataset (Phase 0.2–0.4)

| quantity | value |
|---|---|
| `data.jsonl` lines / unique fragment texts | 9,126 / 8,063 (1,063 byte-identical duplicates) |
| pairs train / valid / test | 901,028 / 415,416 / 415,416 |
| fragments appearing in train pairs / test pairs | 6,527 / 860 |
| test fragments also in a train pair | 76 (8.84 %) |
| GraphCodeBERT tokens per fragment p50 / p90 / p95 / p99 / max | 474 / 1,535 / 2,233 / 5,944 / 36,823 |
| mining corpus (train fragments − test fragments) | 6,451 |

### 2.2 Throughput on the Colab T4 (Phase 0.5, fp16 autocast, 512 tokens)

| max_len:batch | triples/s | peak GB | cap for a 40-min epoch |
|---|---|---|---|
| 512:4 | 11.9 | 4.37 | 28,648 |
| 512:8 | **13.5** | **6.71** | 32,367 |
| 512:16 | 14.1 | 11.39 | 33,951 |
| 512:32 | OOM | — | — |

Plain fp32 at the original candidates (256:32) OOMed outright — the fp16 recipe is now shared
with `train.py`.

### 2.3 s′ (Phase 0.7)

Zenodo replication package of *Detecting Clones of Unseen Functionality* (ASE '25), 138 MB:
`datasets/bcb_v2_sampled_bf/data_bcb_v2_sampled_bf.pickle` — 4,600 pairs, labels 2,300 / 2,300,
`functionality_id` with 23 unique values (+ 4 duplicate copies elsewhere in the package). **PASS.**

### 2.4 Mining run (Phase 1.0–1.1, T4)

- `corpus_emb.npy`: 8,063 × 768, mean-pooled, `max_len = 512`, 245 s on the T4.
- Anchor stream: 1,600 (anchor, positive) pairs (= `TRAIN_PAIRS_CAP // k`), identical for all
  conditions; `k = 20` → 32,000 triples per condition; `anchors_short = 0`; `padded = 7` for
  C2 and C3 (7 of 32,000 slots topped up deterministically after exclusion).
- BM25 mining is ~15–30 min of single-threaded CPU; everything else is seconds to minutes.

### 2.5 Gate G1 (1,000 sampled anchors × 20 = 20,000 per condition)

| | mean cos(anchor, negative) | sd |
|---|---|---|
| C1 random | 0.96068 | 0.0257 |
| C2 bm25 | 0.97526 | 0.0216 |
| C3 semantic | 0.98845 | 0.0072 |

Ordering `C1 < C2 ≤ C3` holds. `C2 − C1 = +0.0146 < HARDNESS_MARGIN = 0.02` → **FAIL**.
Recorded in `report/measurements.md` under *Gate G1 — hardness check* (run history; later
runs are appended, never overwrite this one).

### 2.6 Diagnostics (all 1,600 anchors × 20 = 32,000 per condition)

Scale of the space: **random corpus pair cos = 0.9603**; **cos(anchor, labelled positive) =
0.9651** (sd 0.023).

| | C1 | C2 | C3 |
|---|---|---|---|
| mean cos / sd | 0.9606 / 0.026 | 0.9755 / 0.021 | 0.9883 / 0.008 |
| gap vs C1 | — | +0.0150 | +0.0278 |
| standardised gap *d* vs C1 | — | **0.63** | 1.46 |
| position in the C1→C3 range | 0 | 0.54 | 1 |
| percentile of negative in the anchor's corpus ranking, mean / **median** | 50.0 / **50.1** | 79.6 / **91.9** | 99.8 / **99.8** |
| negatives inside the anchor's top-20 / top-100 (of 6,451) | 0.3 % / 1.5 % | 15.4 % / 28.3 % | 94.8 % / 99.98 % |
| negatives closer to the anchor than its labelled positive | 39.6 % | 71.5 % | 99.2 % |

Negative-set overlap per anchor: C1∩C2 0.3 %, C1∩C3 0.3 %, **C2∩C3 15.8 %**.

Label-noise floors (proxies, not the audit):

| | C1 | C2 | C3 | labelled positives |
|---|---|---|---|---|
| negatives that are **train**-labelled clones (exclusion self-check) | 0 | 0 | 0 | — |
| negatives that the **valid** split labels as clones | 0.02 % | 0.04 % | 0.05 % | — |
| median token-set Jaccard with the anchor | 0.21 | 0.37 | 0.40 | 0.28 |
| Jaccard ≥ 0.5 | 0.9 % | **28.0 %** | **31.4 %** | 5.1 % |
| Jaccard ≥ 0.75 | 0.03 % | 6.6 % | 6.9 % | 0.2 % |

Eyeballed examples (first negative per condition): anchor `copy(pathFileIn, pathFileOut)` →
C3 #1 `copyFileAscii(src, dest)` with the same body, C2 #1 `copyFileToDir`; anchor
`newGuidSeed(secure)` → C2/C3 #1 `getRandomGuid` / `getRandomGUID`. The anchors' *labelled*
positives were `choosePivotVertex()` and `encryptPassword()`.

### 2.7 False-negative audit (blind 50 + 50, scored 2026-09-27)

`python -m scripts.audit_sample score`, version `phase01-v6`. The key matched the re-mined
triples **50/50 in both conditions** (so the labels score pairs that exist in the mining being
trained on) and all 100 labels parsed. Judge: the Arena agent, blind — `audit_key.csv` never
left the Colab VM; rubric, tie-breaks and every flippable call are in
`artifacts/audit/AUDIT_JUDGEMENTS.md`.

| condition | n | clone | not_clone | unsure | FN rate [95% CI] | upper bound incl. unsure |
|---|---|---|---|---|---|---|
| C2 | 50 | 21 | 29 | 0 | **42%** [29%, 56%] | 42% [29%, 56%] |
| C3 | 50 | 15 | 34 | 1 | **30%** [19%, 44%] | 32% [21%, 46%] |

Pooled: 36/100 = **36%** [27%, 46%]. Two-proportion test on the C2−C3 difference: +12 pp,
z = 1.25, **p = 0.21** — at n = 50 per condition the ordering is *not* resolvable; 252 per
condition would be needed for 80% power at the observed effect (161 at 45% vs 30%). The
defensible reading is one finding, not a ranking: **about a third of mined "negatives" are
functionally equivalent to their anchor.**

This is the labelled counterpart to §2.6's proxies, and it is not the same measurement: §2.6
could only ask "how lexical is the negative", which found ~28–31% of negatives at Jaccard ≥ 0.5
while the *labelled positives* sit at 5.1% (median Jaccard 0.28 vs 0.37–0.40). Lexical
similarity is therefore a weak proxy for functional equivalence in this corpus, and the
label × similarity cross-tabulation that decides D2 is `scripts/audit_separability.py`.

Separability of the contamination (`report/audit_separability.txt`), median [p25, p75]:

| | embedding cosine | token Jaccard | difflib ratio |
|---|---|---|---|
| C2 clone (21) | 0.987 [0.984, 0.994] | 0.418 [0.253, 0.625] | 0.253 [0.147, 0.573] |
| C2 not_clone (29) | 0.976 [0.964, 0.984], max 0.989 | 0.168 [0.091, 0.232], **max 0.345** | 0.093, max 0.318 |
| C3 clone (15) | 0.992 [0.991, 0.994] | 0.347 [0.218, 0.447] | 0.319 [0.119, 0.443] |
| C3 not_clone (34) | 0.984 [0.981, 0.989], max 0.994 | 0.153 [0.097, 0.224], max 0.814 | 0.089, max 0.861 |

**A near-verbatim exclusion — what D2(b) actually proposed — buys almost nothing**: Jaccard ≥ 0.8
removes 5% (C2) / 7% (C3) of the contamination, difflib ≥ 0.8 removes 10% / 7%. The contaminated
pairs are functionally equivalent implementations written differently: a clone pair differs in
roughly 70% of its characters (median difflib 0.25 / 0.32).

What does separate, in one place each: **in C2 every not_clone pair sits at Jaccard ≤ 0.345 while
the clone median is 0.418**, so a cut near 0.4 removes ~40% of C2's contamination without dropping
a single clean pair — in-sample, on 50 pairs, so it identifies a candidate threshold and does not
validate one. **C3 has no clean cut on any metric**; its best available is cosine ≥ 0.99, which
removes 80% of the contamination at the cost of 40% of the condition — and cosine is the metric
that *defines* C3, so cutting on it changes the independent variable rather than cleaning it.

---

## 3. Inferences (our reading — each tagged with the facts it rests on)

**I1 — The untuned encoder's space is extremely anisotropic.** A random pair of corpus
methods already scores 0.960; the model's own nearest neighbours reach 0.988. The entire
usable range of the cosine ruler is ≈ 0.028 wide. *(§2.6 scale row.)*

**I2 — Off-the-shelf GraphCodeBERT carries almost no signal for BigCloneBench's labels.**
Labelled clones sit at 0.965 vs 0.960 for random pairs (d ≈ 0.2), and 40 % of *random*
fragments are closer to an anchor than its labelled clone. This is consistent with the
dataset's make-up — ~95 % of its clone pairs are weak Type-3 / Type-4 (see
`GROUND_TRUTH.md`) — and it means the C0 baseline should be expected near chance, and that
"cos(anchor, negative) > cos(anchor, positive)" is **not** a false-negative indicator in this
space. *(§2.6.)*

**I3 — The G1 FAIL is a scale artefact of an absolute margin, not a failed manipulation.**
`HARDNESS_MARGIN = 0.02` was written into `settings.py` before the spread of the space was
known (SCOPE only says "a visible gap"); it demands that BM25 negatives cover ~75 % of the
0.028-wide ruler. In scale-free terms the manipulation is large: the median BM25 negative
sits in the top 8 % of the corpus by the model's own ranking, 28 % are in the anchor's
top-100, and the gap is d = 0.63 (~70 standard errors). *(§2.5, §2.6.)* The gate did its job
by forcing this to be examined; the verdict as defined still stands until the rule is
changed explicitly (§4.2).

**I4 — C2 and C3 are genuinely different manipulations.** Only 16 % of their negatives
coincide per anchor, and C3 is a tight cluster (sd 0.008, 95 % inside the anchor's top-20)
while C2 is broad (mean percentile 80, median 92 — a long tail of poor lexical matches).
*(§2.6 overlap and sd rows.)*

**I5 — Correction 5 has materialised, and it is not a labelled-clone leak.** The exclusion
removes every train-labelled clone (0 %), and the valid split adds almost nothing (0.0x %).
The issue is *unlabelled* pairs: 28–31 % of hard negatives share ≥ 50 % of their token set
with the anchor, against 5 % for BCB's own clones — the corpus is full of textual near-copies
that were never labelled for that pair. It affects C2 and C3 about equally, so it does not
bias the C2-vs-C3 comparison, but it caps how "hard negatives" may be interpreted. *(§2.6
label-noise table, examples.)*

**I6 — Token Jaccard is a floor, not a filter.** The near-verbatim `copyFileAscii` copy
scored only 0.57 (different lengths) while a related-but-different `getRandomGuid` scored
0.71, so a Jaccard threshold would both miss and over-catch. The measurement the plan
prescribes — the manual 50 + 50 audit — is the right instrument, and it needs only the
triples, hence pulling it ahead of training. *(§2.6 examples.)*

**I7 — `MAX_LEN = 512` truncates about half the fragments** (p50 = 474, p90 = 1,535). Accepted
because the alternative (1,024+) does not fit a 40-min-per-run T4 budget; consequence to
report: clones whose distinguishing code lies past token 512 are invisible to every condition
equally. *(§2.1, §2.2.)*

**I8 — Batch 8 over 16.** 512:16 is only 4 % faster but peaks at 11.4 of 15 GB — one long
batch from OOM; 512:8 is within 10 % of the best at 6.7 GB. Rule recorded in
`scripts/phase0_throughput.py::suggest`. *(§2.2.)*

**I9 — Operational: the environment is recoverable only if the expensive artifacts are
checkpointed.** Model weights and the dataset re-hydrate from the Hub in ~1 min; the things
that cost time are the GPU encode (4 min), BM25 mining (15–30 min) and every measured
number — those now go to the HF dataset repo after each heavy cell, and every stage skips
itself when its artifacts are present (`COLAB.md`, *Resume protocol*).

**I10 — The contamination is semantic, not textual — and I6 was wrong to dismiss Jaccard
outright.** I6 argued from two eyeballed pairs that a Jaccard threshold "would both miss and
over-catch". On 100 labelled pairs that is half right: it is useless at the near-verbatim end
(≥ 0.8 catches 5–7% of the clones), but in C2 the not_clone distribution *ends* at 0.345 while
the clone median is 0.418, so a threshold near 0.4 is precision-perfect in-sample. The wider
point stands and is the interesting one: pairs that are functionally identical differ in ~70% of
their characters, so **no textual near-duplicate filter can find them** — which is exactly the
failure mode `GROUND_TRUTH.md` attributes to the corpus's own ground truth, now measured inside
our negatives rather than argued from the literature. Consequence for the write-up: the
false-negative rate is a property of the dataset, not an artefact of our mining, and it is
reported as a label-noise floor rather than filtered away. *(§2.7.)*

---

## 4. Decisions

### 4.1 Frozen (in `embeded/settings.py`, `VERSION = "phase01-v5"`)

| Decision | Value | Basis |
|---|---|---|
| `MAX_LEN` | 512 | §2.1 token lengths + T4 budget (I7) |
| precision | fp16 autocast, grad checkpointing off | fp32 OOMs at the original candidates |
| `BATCH` / `TRAIN_PAIRS_CAP` / `EPOCHS` | 8 / 32,000 / 1 | §2.2 sweep (I8); 1,600 anchors × k = 20 |
| `K_NEGATIVES` | 20, same for all conditions | SCOPE P2-6 |
| anchor stream, exclusion, k | identical across C1/C2/C3 (tested) | `test_mining_invariants` |
| s′ source | ASE '25 replication package, `bcb_v2_sampled_bf` | §2.3 |
| G1 record | FAIL kept verbatim, run history from now on | SCOPE P6-3 transparency |
| **G1 rule (D1)** | `C1 < C2 ≤ C3` **and** `d(C1→C2) ≥ HARDNESS_D_MIN = 0.5`, percentiles reported; `HARDNESS_MARGIN = 0.02` reported but not decisive | §2.5/§2.6 + I1/I3; recorded 2026-09-27 |
| Phase 2 loss | explicit-triplet cosine hinge, `TRIPLET_MARGIN = 0.10`, AdamW `LR = 2e-5`, one loss for all conditions | SCOPE P1-4; PHASE2_PLAN §3.2 |
| threshold policy | F1-maximising cosine threshold on **validation**, applied unchanged to test | PHASE2_PLAN §3.3 |
| settings version | `phase01-v6` (gate rule change; artifacts regenerate bit-identically, mining unchanged) | §4.2 D1 |

### 4.2 Open — owner's call, to be recorded before training

**D1 — the gate rule. ✅ RECORDED 2026-09-27: option (b) adopted.** SCOPE P1-6 requires `C1 < C2 ≤ C3` "with a visible gap"; the 0.02
absolute margin is an implementation choice that ignores the scale of the space (I1, I3).
Options: (a) keep 0.02 and change the mining until it passes (sanctioned by the plan, but
pushes the *lexical* condition to look *semantic*, and the ceiling of the ruler makes it
unlikely); (b) re-operationalise "visible gap" scale-free — **recommended: standardised gap
`d(C1→C2) ≥ 0.5`, ordering kept, percentiles reported alongside**, committed once with the
rationale and the FAIL left in the history. Current numbers pass (b) with d = 0.63. **Implemented as specified**: `hardcheck.evaluate_gap`
is the verdict, `standardized_gap` is the single definition shared with the diagnostics,
`HARDNESS_MARGIN` is still computed and written into every recorded run, the 2026-09-26 FAIL is
untouched, and `hardcheck --recorded` re-judges the recorded run offline (d = 0.614 on the
1,000-anchor gate sample; 0.63 on the full 32,000-negative diagnostics run). Uncertainty is
bootstrapped over **anchors**.

**D2 — near-duplicate negatives (I5, I6).** Options: (a) keep the mining as specified and
*measure* the false-negative rate (the plan's default); (b) extend the exclusion to drop
near-verbatim candidates from all conditions. **Recommended: (a) now — run the blind 50 + 50
audit before training; revisit (b) only if the audit shows a large rate (≳ 30 %) in C3.**

**Status 2026-09-27 — ✅ RECORDED: option (a), keep the mining and report the rate.** The audit
came back at C3 = 30% [19%, 44%] (32% counting `unsure`), so the ≳ 30% trigger was met at the
point estimate — but the separability measurement (§2.7) then showed that **(b) as written does
not work**: dropping *near-verbatim* candidates (Jaccard or difflib ≥ 0.8) removes only 5–10% of
the contamination, because functionally equivalent pairs in this corpus differ in ~70% of their
characters. The variants that do separate are new experiments rather than fixes:

- a token-Jaccard cut near **0.40** is precision-perfect in C2 (every not_clone pair is ≤ 0.345)
  and would remove ~40% of C2's contamination — but it is an in-sample threshold on 50 pairs, and
  C3 has no equivalent clean cut;
- **cosine ≥ 0.99** removes 80% of C3's contamination but drops 40% of the condition, and cosine
  is the metric that *defines* C3 — cutting on it changes the independent variable, so the
  C1 < C2 ≤ C3 comparison and gate G1 would both have to be recomputed on truncated sets.

Either variant costs a VERSION bump, re-mining all three conditions together, a re-run of G1, and
a fresh sheet with fresh labels, for a benefit bounded by the residual rates above. So (a) stands:
the mining is unchanged, the 36% pooled rate is reported as a label-noise floor (§2.7), and the
C2-vs-C3 comparison carries it as a stated confound rather than an averaged-away one. If the owner
later wants the filtered variant it is a **v7 experiment**, validated on a fresh audit sample
first; the runs made under (a) remain the baseline and stay valid.

Rules in force while D2 is open: no fourth strategy (SCOPE P6-1), no quiet edits to
`HARDNESS_MARGIN` (it is now reported rather than decisive, and any change to it still has to be
recorded), all three conditions re-mined together after any mining change. Training is no longer
blocked by G1 but still requires PHASE2_PLAN §2 criteria 2, 4, 5 and 6.

---

## 5. Incidents and lessons

| Incident | Consequence | Fix / lesson |
|---|---|---|
| A live HF token was pasted into a notebook cell | token exposed | revoked and recreated; tokens live only in Colab secrets |
| fp32 throughput test OOMed at 256:32 on the T4 | Phase 0.5 blocked | fp16 autocast + OOM-tolerant sweep; 512:32 still OOMs in fp16 — never suggest it |
| Colab VM recycled with nothing checkpointed | embeddings + triples lost (~35 min of compute), Phase 0 redone | HF checkpoint now configured (`Kusshal/Embed`, first push done); stages artifact-gated; heavy cells push on completion |
| Reconnect landed on a **CPU** runtime (`torch 2.11.0+cpu`) | cell 13 cannot run sensibly | check `cuda=True` in cell 2 before any GPU step; switch runtime type first |
| `report/measurements.md` is generated *and* committed | `git pull` conflicts in the Colab clone | `git checkout -- report/measurements.md` before pulling; gate sections append rather than overwrite |
| Cell 0's `rm -rf` on a live VM | would delete the clone's report edits | only run cell 0 on a fresh VM |
| Every `hf push` staged the whole artifacts dir, s′ package included | 481 MB / 2,149 files per checkpoint; `huggingface_hub` "upload a large folder" warning on each push (2026-09-27) | `stage_upload_tree` now skips `sprime/*` and `*.zip` by default (re-downloadable by DOI + MD5); `EMBEDED_HF_EXCLUDE` overrides. Already-uploaded copies must be pruned in the Hub UI |
| The blind audit sheet outlives the artifacts it was sampled from | a re-encode can reorder C3's top-k, so labels could describe pairs nobody trains on | `audit_sample score` now verifies every key row against the current triples and refuses a stale sheet; `make` refuses to overwrite a sheet that already has labels (`--force` to override) |
| A v6 checkout pointed at v5 artifacts (2026-09-27, first Phase 2 launch) | `embeded.train` exits 1 via `SystemExit(message)` with no traceback, so the notebook showed only `CalledProcessError` and the nine-run loop died before printing anything useful | `require_training_artifacts` was right to refuse; the notebook was wrong to let it be the first place the mismatch surfaced. The artifact cell now compares `mining_summary._run.version` with `settings.VERSION` and says what to do. Recovery: back up `triples_C*.jsonl`, `python -m embeded.negatives --force` (CPU, reuses `corpus_emb.npy`), then diff — v5→v6 changed no mining input, so identical triples mean the blind audit key still matches |
| Files attached to the chat never appear in the agent sandbox (2026-09-27: `audit_pairs.md` + blank `audit_labels.csv` attached, `/home/user/uploads/` did not exist, filesystem-wide `find` empty) | two turns lost waiting for data that was not there | route files through GitHub — push to a branch, then `git fetch origin 'refs/heads/<b>:refs/remotes/origin/<b>'` (the clone is single-branch, so a bare `fetch --prune` silently gets nothing) |
| The 100-pair audit was labelled by the agent, not a human (2026-09-27) | the rate inherits one reader's granularity calls, and that reader has read `GROUND_TRUTH.md` and so knows a high rate hurts the claim | rubric + tie-breaks + every flippable call written down in `artifacts/audit/AUDIT_JUDGEMENTS.md`; one `unsure`, which `score` counts *against* the mining via `fn_rate_upper_incl_unsure`; a human κ calibration on ~20 pairs is still the check that matters |

---

## 6. Where everything lives

| What | Where |
|---|---|
| Code, frozen constants, this log | GitHub, branch `arena/01a0dc7d-embeded`, PR #6 |
| Measured numbers | `report/measurements.md` (Phase 0, 0.5, s′, G1 history, diagnostics when re-run) |
| Generated artifacts checkpoint | HF dataset repo `Kusshal/Embed` — currently Phase 0 artifacts + report (10 files); embeddings / triples to be added on the next GPU run |
| Diagnostics | `scripts/hardness_diagnostics.py` → `hardness_diagnostics.json` + report section |
| Gate G1 logic, rule + replay | `embeded/hardcheck.py` (`evaluate_gap`, `bootstrap_d`, `--recorded`); recorded run `report/gate_g1/run_2026-09-26_phase01-v5.json`; machine-readable history `artifacts/gate_runs.json` |
| Phase 2 runner | `embeded/encoder.py` (one pooling path), `embeded/train.py`, `embeded/evaluate.py` → `artifacts/runs/<cond>_<seed>/{checkpoint.pt,run_config.json,train_log.jsonl,metrics.json,eval_metrics.json,predictions.npz}` |
| Audit | `scripts/audit_sample.py` → `artifacts/audit/{audit_pairs.md, audit_labels.csv, audit_key.csv, audit_result.json}` |
| VM → GitHub push | `scripts/colab_git.py` (`diagnose` / `push`): PAT from Colab Secrets → mode-0600 `~/.git-credentials`, git `store` helper, redacted output; notebook §8 |
| Notebook | `notebooks/Phase0_Phase1_Colab.ipynb` (sequencer only; all logic in `embeded/`) |

---

## 7. Next steps

1. Get a T4 (`Runtime ▸ Change runtime type`), confirm `cuda=True` in cell 2, and check out
   `arena/01a0e257-embeded` (Phase 2 notebook cell 0 already points at it).
2. Cells 0 → 1 → 2 → 5 (`[cache]`) → 11 (`70 passed`) → 13 (encode, ~4 min GPU) → 14 (mine all
   three conditions, ~15–30 min CPU) → 15 (diagnostics + gate under D1). Cell 15 must reproduce
   the recorded PASS with a real measurement; the run is appended to the G1 history next to the
   2026-09-26 FAIL, with the legacy margin reading beside it.
3. Audit — **done, scored and decided**: C2 42% [29%, 56%], C3 30% [19%, 44%] (§2.7), key matched
   the re-mined triples 50/50, separability measured (`report/audit_separability.txt`), and **D2
   recorded as option (a)** — keep the mining, report the rate (§4.2). Nothing here blocks
   training. The VM's own commit `505264e` carries both artifacts into the repo:
   `report/audit_separability.txt` and the audit section of `report/measurements.md`.
4. Smoke run: `python -m embeded.train --condition C1 --seed 13 --smoke` (trains, reloads the
   checkpoint, evaluates and prints metrics).
5. Phase 2: `train` + `evaluate` for C1/C2/C3 × seeds 13/14/15 (≈ 6 GPU-h), then
   `evaluate --condition C0` and `evaluate --results-table`; append the real entries to
   `PHASE2_PLAN.md` §6.
6. Phase 3 (generalisation on s′, UMAP figure, demo): planned in `PHASE3_PLAN.md`, blocked on the
   runs above and on decisions D3–D6 recorded there. Note the documentation gap it flags —
   `FINAL_SPEC.md` ends at §6, so the §9.3/§11/§12 that five files cite do not exist.
