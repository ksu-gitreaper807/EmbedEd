# EmbedEd — current handoff

## Completed training and paused replay — 2 December 2026

- The priority campaign finished with 30/30 verified backups and released all
  three Colab runtimes. See the [three-seed results and run metrics](report/paper_replay_v1/README.md).
- The Semantic meaning-filter replacement completed at test F1 0.8581. Its
  cleaned replay bundle and matching checkpoint were verified. The original
  BM25 result and prior interrupted Semantic attempts are preserved.
- Replay is stopped at 0/122. It still needs access to all 119 checkpoints.
  Hugging Face preflight verified 67 existing checkpoints. The owner paused
  the 52-file mirror batch and will explicitly request its restart.
- The priority controller uses A100 40 GB → L4 → T4, with a 10-minute retry
  after a failed allocation cycle. A ready lane with an empty queue can claim
  an unstarted run from another lane. Checkpoint weights can remain on
  Hugging Face after size and SHA-256 verification.
- No campaign sleep inhibitor is held. The manuscript PDF and source package
  are the 30 November snapshot. Use the report for the December results.

The December 1 entries below document the earlier run setup and allocation changes.

## GPU selection at verified run boundaries — 1 December 2026

Owner ordered A100 40 GB, then L4, then T4 for every run. A group already
on a verified A100 keeps that session. Other groups ask for a better GPU
after backing up the current run and retain a usable L4/T4 until a better
assignment is verified. If no runtime exists, try all three in order.
Groups 1 and 2 controllers were reattached with the new policy. Group 3
already has an A100 and continues on it. The previous one-time upgrade
directives have been superseded by the per-run policy.

## Twelve-hour target — 1 December 2026

After repeated Colab A100 503 errors, the owner requested faster-than-T4
training and a twelve-hour deadline. Priority controller requests three
L4 runtimes with ten distinct jobs per runtime. It uses the frozen bundle
and reports each runtime in the aggregate campaign status and terminal.
Colab still has to grant the allocations. At 1.94 units/hour per L4,
three runtimes for twelve hours would cost about 70 compute units. This
is a planning estimate based on reported rates and the 114.64 unit balance.
The controller reports actual timing and GPU separately for each run.
Latest allocation order: request L4 first and use T4 if Colab refuses the
L4 and has not created a runtime. Groups 2 and 3 reached that fallback
after their L4 requests failed. Keep the active L4 in group 1.

## Priority training expanded — 1 December 2026

Owner restored screenshot task 2 and prioritized it above weight replay.
The live read-only Konsole window is titled EmbedEd Colab progress and runs
`tmp/embeded_progress.py`. The new campaign is
`scripts/run_paper_extra_seeds.py` with local results and live status under
`embeded/artifacts/paper_extra_seeds_v1`. It trains Java250 C1–C3 at seeds
14/15 (6) and the three contamination methods at doses 0/10/20/40% at seeds
14/15 (24). The original inputs, mining seed, split and single contamination
draw stay fixed. Seed 13 baselines remain the prior T4 runs. Runtime records
identify GPU/software for every new run, so hardware differences are visible.

The Semantic replacement is already training on T4. Extra seeds get the
next allocation after it releases, then all 122 weight replays follow the
priority training backups. The owner removed the 50-unit switch for the
priority campaign. It requests a standard A100 and verifies 40 GB of GPU
memory before uploading inputs. A mismatched runtime is released.
Colab allocation and account limits still apply. Last preflight balance 115.88 units.
The owner authorized checkpoint upload to Kusshal/Embed. New priority models
are mirrored by SHA-256 on Hugging Face directly from Colab when credentials
are available. Local retrieval uses the immutable commit and verifies the
checkpoint against the backup manifest. Colab chunk transfer remains the
fallback. Semantic attempt v2 lost its runtime at 352 of 475.6 MiB. All 11
local chunks were hash-verified, and there is no complete matching local copy.
Planning estimate 10–18 hours on one A100 for 30 runs including evaluation
and backups, based on 39–45 minutes of prior T4 training per run and assumed
2–3x training speedup. Measure actual time and unit rate at launch.
The active-controller status is authoritative; launch is not completion.

## Active recovery + full weights replay — 1 December 2026

Owner requested screenshot tasks1 and3, explicitly no task2/new seeds14–15.
Replacement Semantic meaning-filter seed13 is running on Colab T4 under
embeded/artifacts/meaning_filter_semantic13_recovery_v2; controller115728,
inhibitor115697. Original BM25 backup adopted, previous two lost Semantic
observations retained separately. Paper still excludes the meaning filter.
Local GPU module unloaded; owner explicitly said use Colab for replay.
Observed account115.99 compute units, active T4 rate1.24/hour. Owner says use
faster GPU if above50: replay controller rechecks balance, requests A100 if>50,
otherwise T4; no extra allocation until full recovery backup/runtime release.
Replay scripts/replay_paper_campaign.py freezes92 jobs over7 experiment
families, including original and s-prime seeds13–15, labelled9, grid27,
contamination12, Java2504 and meaning2. Existing seeds replayed, no new seeds.
Status/artifacts under embeded/artifacts/paper_replay_v1. Details in
report/paper_replay_v1/README.md. Do not claim completion from launch.
Use saved thresholds and original pair order, never overwrite paper scores;
report numerical/decision drift explicitly on A100/software differences.

## Completed UMAPs integrated into paper — 29 November 2026

Updated paper/negative_construction_draft.tex: preserved original historical
s-prime figure; added6-panel eligibility comparison near labelled-only results
and4-panel native Java250 comparison near its results. Added probe methods,
sample/marker distinctions and bounded visual interpretation. Compact PDFs
report/paper_draft_v1/eligibility_umap.pdf and java250_umap.pdf use verified
cached coordinates without refitting; generator layout_manuscript_umaps.py.
fresh_umap_provenance.json and main_paper_evidence.json record hashes/IDs.
Current PDF12 pages; new figures visually checked, final references balanced;
no overfull boxes or unresolved references. Portable source ZIP refreshed.
Historical paper/paper.tex and paper/compiled/paper.pdf remain unchanged.

## Java250 UMAP explicitly added — 29 November 2026

COMPLETE: four native Java250 maps verified; report/umap_java250_seed13/status.json
is complete, verification.json records hashes/fingerprints. Final board is
report/umap_gallery/java250.png and .pdf. Sample128 texts/labels/markers checked
against inputs and problem splits disjoint. Worker587591/inhibitor587588 exited;
temporary sleep lock released. No remaining UMAP inference scheduled.

Owner added Java250 to narrowed paper scope. Run only untuned + Random/BM25/
Semantic seed13, on frozen native Java250128-program sample (8 problems×16,
4 train/4 unseen test). scripts/umap_java250_paper.py reuses verified batch
engine in a NEW root report/umap_java250_seed13, not the stopped53-model job.
Gallery report/umap_gallery/index.html gains Java250 board, updated per model.
Read new status.json for progress. No training/Colab/checkpoint downloads.
Keep historical reference and six-panel eligibility supplement. Contamination,
grid and learned-filter UMAPs remain excluded. Native Java250 maps must not be
confused with incomplete old java250_1.png on the s-prime transfer probe.

## UMAP scope narrowed to the paper — 29 November 2026

Latest owner request overrides all-family generation below. Stopped broad
worker576052; inhibitor576047 exited and its temporary sleep block released.
Keep historical Image_Graphs/umap_panels.png as the main seven-model s-prime
figure. Supplement only with original-vs-labelled C1/C2/C3, seed13, a six-panel
matched-probe comparison assembled from verified completed caches. No new
inference needed. Gallery: report/umap_gallery/index.html. Generator:
scripts/layout_paper_umaps.py; selection/provenance: gallery/selection.json.
Exclude contamination-dose, filter-grid and Java250 UMAPs: use their F1 curves,
heatmaps and tables. Learned C1 filter remains excluded. No appearance-based
model selection. Preserve exploratory caches; do not resume the53-map batch.
Old status files are marked stopped_scope_narrowed and redirect to main gallery.

## UMAP reference mismatch corrected — 29 November 2026

Owner said native gallery does not look like supplied image. Diagnosis:
reference is byte-identical to Image_Graphs/umap_panels.png, uses414 s-prime
fragments/23 functionalities and s-prime-trained models, whereas new batch used
128 native fragments/8 groups and different checkpoint families. Paused,
preserved16 completed native panels, then terminated worker568707. Owner said
"whatever you recommend" for common-probe vs layout-only choice. Recommended
and launched common reconstructed s-prime414 probe for all included families.

NEW script: scripts/umap_reference_probe.py, reusing resumable batch worker.
NEW output: report/umap_reference_probe_seed13. Inhibitor576047/worker576052,
console576048.53 panel slots,52 encoder states (JavaC0 explicit alias of same
base+probe). Same23 colors/54 stars/reference2x4 format, UMAPcosine n15/min.1/
seed20260928; max512 CPUfp32 length-bucketed batches4 restored to frozen-ID order.
Two tests pass; preflight414unique/23x18/54stars/onealias checked. Common probe
is transfer visualization: stars are not guaranteed unseen for other training
datasets. New model titles retain actual training family; do not force shapes
to match the historical s-prime checkpoints. Old native outputs retained as
native_sample_gallery.html; old gallery index redirects to corrected output.
Historical raw coordinate receipt unavailable; sampling reconstructed from
original phase01-v8 implementation, not a claim of bitwise historical matches.
Paper caption/text updated to distinguish historical illustration and new
common-probe regeneration. Learned C1 filter still excluded. No training.
Read NEW status.json; old superseded status must not be treated as active.
First corrected C0 projection verified and visually inspected:414 points,
23-color/star legend and2x4 reference layout; C1 encoding at last check.
The complete53-panel gallery is still running, not finished.

## All-family UMAP generation — 29 November 2026

Owner requested UMAP for "all experiment families" after asking for more
diagrams. Created scripts/umap_experiment_families.py; local CPU inference only,
no training or Colab allocations. Plan53 seed13 panels: original7, labelled3,
corruption12, sweep27, Java2504. Historical s-prime7 are already available as
Image_Graphs/umap_panels.png. Learned C1 filter stays excluded.
Pinned project umap-learn0.5.6 + sklearn1.6.1 installed into existing .venv;
no torch replacement. Fresh shared samples128 per dataset, BCB colors are
eight direct-positive anchor neighborhoods (not functionality labels), Java
colors are eight problem IDs, stars heldouttest. Encoders CPUfp32/max512,
UMAPcosine/n15/min_dist.1/reducerseed20260928/n_jobs1. All vectors/coordinates,
IDs, hashes and params cached under report/umap_families_seed13/models.
Job parent/inhibitor568704, worker568707; temporary sleep/idle block only.
Status/index.html/family boards update incrementally, resumable per verified
embedding cache under process lock. C0 fresh map verified; C1 encoding at
last check. This is NOT all53 completed. --console provides read-only monitor.

scripts/layout_historical_umap.py re-lays out the original raster into readable
3x3 panels for the paper, preserving point positions/colors and redrawing
legend. All six displayed fingerprints match release s-prime metrics. Source
crop/hash provenance saved; unavailable raw historical coords are disclosed.
Paper includes this historical image alongside original unseen-functionality
results, explicitly distinguishes it from benchmark-model geometries, and
does not use UMAP as evidence of F1 or collapse. Per-seed numerical diagrams
remain quantitative evidence. Manuscript now compiled and visually checked;
updated portable source package includes historical UMAP and seed diagnostics.
Float barrier keeps pending figures ahead of discussion; final references
balanced. Fresh maps still pending (C0/C1 verified, C2 encoding at last check).
No training/model scores have changed. Live status is authoritative.

## Original seed-instability diagnostics added — 29 November 2026

Owner requested more diagrams and interpretation of large confusion-count
variation in C2/C3. Added scripts/analyse_original_seed_variation.py using
pinned original snapshot NPZ replay (seeds13--15, C1 control). New paper figures
seed_behavior and threshold_sensitivity; full counts/provenance in
report/paper_draft_v1/seed_variation.json and SEED_DIAGNOSTICS.md.
C2_13 TP51123/FP311480, C2_15 TP34028/FP165655; similar weak F1 masks large
precision/recall tradeoffs. C2_13 413595 scores lie within1e-6 of threshold;
one representable float32 upward step flips117527/415416 decisions (28.29%).
C1 zero flips in all three; C2_15 unsaturated yet poor; all C3 runs sensitive.
This is a fixed-score numerical counterfactual, not test tuning or proof that
rounding caused seed variance/representation collapse. Kept known C2_15
NPZ-versus-JSON discrepancy of2 FP. Paper adds this distinction explicitly.
Learned C1 filter remains excluded. No training/source predictions changed.

## Learned C1 filter excluded from paper — 29 November 2026

Owner questioned its connection and said it should not be included. Removed
the entire learned-filter section/table and all teacher/pilot references from
abstract, introduction, purpose map, methods, discussion, validity, future work
and conclusion of negative_construction_draft.tex. Preserve experiment results
and exploratory notes; do not delete or silently promote them back into paper.
Main thread remains first expectation/result -> diagnosis -> eligibility,
controlled contamination, Jaccard sweep and generalization checks. Current
paper package excludes learned_filter.tex; main_paper_evidence.json excludes
teacher/pilot fields and sources. Prior source package retained under
negative_construction_draft_with_learned_filter.zip. No new training.

## Paper revised around first experiment — 29 November 2026

Owner felt recent experiments displaced the first experiment. Revised existing
negative_construction_draft.tex/PDF/portable ZIP to an eight-page IEEE draft,
"When Harder Negatives Hurt: Investigating Java Clone Detection". Main arc:
original expectation -> C0--C3 failure -> hardness/prediction/audit diagnostics
-> first C4--C6 filter response and original unseen-functionality results ->
later experiments as tests of explanations. FINAL_SPEC records competing
monotone, inverted-U and flat hypotheses; no invented expected F1 curve.
Three new Matplotlib figures in report/paper_draft_v1: original_results,
original_diagnostics, original_generalisation. Hardness sample1000 historical
anchors, AI-review limitations, and separate16k-triplet s-prime training are
explicit. Original six-page draft preserved as negative_construction_draft_v1
PDF/ZIP. Evidence generator now records34 sources. New PDF compiled twice,
no overfull boxes/undefined refs; layouts visually checked. Teacher baseline
and incomplete Semantic attempts remain disclosed. No new training launched.

## Connected paper draft — 29 November 2026

User requested a cohesive draft connecting each experiment and its purpose,
plus proposals for better next experiments. Created separate six-page IEEE
source `paper/negative_construction_draft.tex` and compiled PDF of that name
under paper/compiled; historical paper.tex/paper.pdf unchanged. Six author
slots blank. Portable source ZIP under paper/latex. Generated tables and
Matplotlib figures under report/paper_draft_v1; evidence.json hashes28 inputs.
Argument: initial gap -> eligibility -> controlled corruption -> filter grid
-> functionality/Java250 transfer -> learned-filter pilot, with causal limits.
Critical added baseline: teacher alone .8950 exceeds saved BM25 target .8850;
no practical gain over teacher demonstrated. Both Semantic learned-filter
attempts .8821/.8545 are incomplete and not pooled or selected. Java250 .8526
complete replacement and lost .7669 observation are distinguished.
PDF compiled twice, six pages, no overfull boxes or unresolved references;
pages visually checked. NEXT_EXPERIMENTS.md prioritizes reproducibility,
teacher-only comparison, blinded accepted/rejected audit, matched random
rejection/top-up controls, independent calibration/corruption draws. No new
training, GPU allocation, commit or publication during drafting.

## Meaning filter: original models finished; Semantic recovery — 28 November 2026

Original BM25+C1 filter seed13 finished at test F1 .8850 and is fully verified.
Original Semantic+C1 filter finished at observed .8821 but lost its Colab VM
after9/15 checkpoint chunks (288/475.6MiB). Two server checks found0 assignments;
snapshot failed. Original evidence/root remains unchanged and incomplete.
Owner said continue; a separate Semantic-only fresh recovery was launched to
finish the requested experiment, preserving verified BM25 without retraining.
Read `report/meaning_filter_v1/SEMANTIC13_RECOVERY.md`.

Current root: `embeded/artifacts/meaning_filter_semantic13_recovery_v1`.
Controller306317/inhibitor306311. Exactly one NEW training run; old BM25 adopted.
Local and remote guards enforce Semantic seed13 only and unchanged freeze:
`a940439586292157c444600a987b2c03724aaf78a6fe33ed7832bed4c46de9f2`.
No teacher inference/re-mining. Cutoff .7219855785369873 remains fixed.
51 checks passed. Original .8821 observation must not be silently replaced,
averaged as another seed or chosen over the replacement. Inspect live state;
do not infer training from receipt alone. New read-only console accepts --root.
Live28Nov16:46:10 UTC /22:16:10 IST confirmed Semantic recovery training on
T4 at75/4000 steps, loss .0677, worker alive. Source upload, scope checks,
runtime tests and GPU probe passed. Current controller state is training.

## C1 meaning-filter pilot authorized — 28 November 2026

Owner requested setup/run of ROI item 1: two seed13 models, BM25 and semantic
with frozen labelled-random C1 teacher. Read `report/meaning_filter_v1/README.md`.
Float32 teacher inference and validation-only cutoff calibration run before
mining and input freeze. Slow unfinished CPU attempt was preserved separately;
`scripts/prepare_meaning_teacher.py` now uploads verified teacher chunks for
GPU inference, downloads/hash-verifies embeddings, releases that runtime, then
freezes inputs and starts the two training jobs. Same original sweep sources, 1600 anchors,
top400 supplies, 20 negatives, unchanged 32k-triplet original training recipe.
Strict teacher cutoff also applies to corpus-order padding; shortages abort.
No Jaccard/head skip, no teacher retraining, other seeds, classifier or InfoNCE.
Single-use launcher `tmp/start_meaning_filter.py`; preparation log/state in tmp.
After freeze, shared contamination runner dispatches meaning-filter-v1 and
launches two dedicated Colab jobs with full backup-before-release gates.
Inspect `embeded/artifacts/meaning_filter_v1/campaign_status.json` when present;
do not infer training from preparation alone. 49 focused checks passed,
including legacy behavior and teacher transport hash guards. Read-only console:
`.venv/bin/python -m scripts.meaning_filter_progress`.

Initial GPU allocation failed; account usage check showed120.02 units and0
active assignments. A bounded diagnostic retry ultimately allocated T4
`embeded-c1-filter-teacher13`; failed allocation state is preserved separately
under meaning_teacher_allocation_attempt_*. The explicit preallocated-session
resume uploads/validates fixed teacher chunks; it must not allocate a duplicate
teacher VM. Current preparation parent280869 (inhibitor280859), live console
280860. Inspect meaning_teacher_v1/status.json for current transfer/encoding;
training starts only after that inference backup and the mining freeze.

Java250 recovery is now COMPLETE: verified C3 .8526, reference .6654, preserved
Random .9175/BM25 .9067, final results saved and T4 released. Original missing
Semantic .7669 observation remains historical; no checkpoint reconstructed.

## Java250 Semantic-only recovery authorized — 28 November 2026

Owner explicitly requested "rerun the missing Semantic checkpoint". Exactly
one fresh Java250 C3/J-semantic seed13 run is authorized, using the old frozen
dataset/mining inputs and original recipe. Random .9175 and BM25 .9067 complete
backups are copied/hash-verified in a separate root, never retrained. Old
Semantic observed .7669, manifest and failed transfer evidence remain intact.
Read `report/java250_v1/SEMANTIC13_RECOVERY.md`.

Current recovery root: `embeded/artifacts/java250_semantic13_recovery_v1`.
Scope manifest binds dataset/mining freezes and permits C3 seed13 only.
No re-encoding, re-mining, other seeds or condition changes. The originally
pending untuned-reference evaluation follows verified Semantic backup, then
T4 release. All new outputs are separately named; the old run is not overwritten.
22 focused tests passed, including legacy flow, recovery scope and chunked
upload hash checks. Initial 122 MiB upload failed before training; its VM was
released and original source ZIP/state archived. Bounded retry uses 32 MiB
source upload parts with per-part and full-archive SHA verification; frozen
mining and training unchanged. `tmp/retry_java250_recovery_upload.py` launches
the retry controller after rebuilding its source bundle; inspect live state.

Retry succeeded: controller73950; source chunks assembled and verified, remote
setup passed. Live28Nov05:06:08 UTC /10:36:08 IST confirmed C3 training at
25/4000 steps, loss .1122, worker alive. Only Semantic trains; C1/C2 are verified
preserved outputs. The first failed attempt's controller73027 is obsolete.

Sleep/lid inhibitor PID73020 was launched for this recovery; a read-only console
was opened. Do not infer training from launch receipts or prior attempts.
Current status/controller log/launch history are in the recovery root. Do not
restart the original all-three Java250 worker. No paper edits or publication.

The contamination-methods experiment is complete: all12 models at seed13 are
verified locally, T4 released, results finalized at28Nov01:18:27 UTC. Random
F1s0/.1/.2/.4: .9025/.8593/.8085/.6694; BM25 .8948/.8461/.8165/.6801;
Semantic .9023/.8827/.8385/.6975. Preserve source/seed/dose limitations.

## Approved contamination scope changed to three methods, seed13 only

Latest owner decision: "yes commit to doing this" = Random/BM25/Semantic x
0/10/20/40%, twelve models at seed13 only. No seeds14/15. Keep matched 0%
controls because historical labelled-only sets are not identical. See
`report/contamination_v1/METHOD_SCOPE_V2.md` for protocol and transition.

Old controller405069 stopped locally only; Random0/seed13 remote training
continued (last directly checked2500/4000). New method inputs are frozen and
verified under `embeded/artifacts/contamination_methods_v2`. All four Random
triples byte-match v1; BM25/Semantic use complete explicit-label0 pools and
the same original rankers. Shared anchor/positive/injected-clone/slot patterns
are identical across methods. Core recipe unchanged. 48 focused tests passed.

Transition supervisor518175 (`tmp/switch_contamination_methods.py`) is handling
the current run: verify full backup, ack and release, prove equivalence, adopt
Random0 with original metadata/provenance, then launch the remaining11 v2 jobs.
No next v1 allocation or seed14/15 can be issued by this supervisor. Failure
pauses without auto-rerun. Inspect `contamination_v1/scope_transition.log` and
status for this phase; v2 campaign_status/launch_receipt appears after adoption.
Old freeze/source/results preserved; v1 metadata must not be presented as v2
training. New sleep watcher confirmed before retiring old guard. No Java250
Semantic rerun, paper update, external backup or publication in this task.

## Controlled contamination campaign launched — 27 November 2026

Current task: owner said "start training" after reviewing the seven-anchor
adjustment and then freeing workspace storage. This authorizes the proposed
seven deterministic common anchor-positive replacements and workspace backups.
Exactly 12 new BCB/CodeXGLUE runs: doses 0/10/20/40%, each at seeds 13/14/15.
No Java250 rerun, extra mining strategies, publication or Git push included.
Read `report/contamination_v1/README.md`, not older campaign launch notes.

All 1600 anchors are shared across doses/seeds; 1593 original pairs retained,
seven deterministic replacements from eligible unused training-corpus IDs.
Fresh 0% controls, not historical L-random weights/metrics. Exact known-clone
negative slots per run: 0/3200/6400/12800, or 0/2/4/8 per anchor. Clean baseline,
clone partners and substituted slots are a fixed nested seed-13 draw shared
across the three optimizer seeds. Only direct training labels are used;
conflicts, self, paired-positive reuse, test candidates and repeated negatives
are excluded. No inferred/AI labels or unlabelled padding. Original cross-split
anchor/positive overlap remains disclosed, not removed by candidate exclusions.

Original training/encoder/settings bytes verified against immutable sweep ZIP.
Same 32k triplets, 4k steps, batch8, one epoch, max512, fp16, margin.1, AdamW
lr2e-5, wd.01, warmup100, clip1, original LR schedule. Existing validation/test
pairs are byte-identical; thresholds use tie-safe validation selection with
full-precision prediction replay. No dose selected on test; label corruption
also changes similarity/difficulty, measured before outcomes and disclosed.
46 focused tests passed locally; remote setup tests/CUDA passed before launch.

Input freeze SHA-256:
`1306149318111ac5a98af61eaf23a9a46d76339c31b143b2ca5bbe2ce902ad36`.
Mean base negative cosine 0% .95920, 40% .96177. Actual labels/slot counts
independently replayed from frozen inputs. No legacy BCB hardness-gate pass
is claimed or required for this newly specified dose intervention.

Detached controller PID 405069 / temporary sleep-idle-lid inhibitor 405061
launched 18:52:21 IST. One dedicated T4 per run, order all doses at seed13,
then seed14, then seed15. Live snapshot at 18:55:48 IST confirmed the first
worker training `noise00_seed13` at 25/4000 steps, loss .0518, process alive.
Inspect live state for actual progress. Every completed model is SHA-256
backed up locally before ack, VM release and next allocation. No automatic
retraining on runtime loss. Workspace had approximately 49 GiB free; no
external partition or file deletion needed. Sleep protection remains on errors
until explicitly resolved/released; permanent power settings unchanged.

Live status: `embeded/artifacts/contamination_v1/campaign_status.json` with
controller log, launch receipt, protocol, freezes, diagnostics and results.
Read-only console is open; reopen with `.venv/bin/python -m
scripts.run_contamination_campaign --root embeded/artifacts/contamination_v1
--console`. Closing console does not stop training. `results.json` is written
only after all twelve complete backups pass final hash verification.

Java250 remains incomplete: Random .9175 and BM25 .9067 test F1 saved with
weights; Semantic .7669 observed, but runtime disappeared before any checkpoint
chunk arrived. No active session at recovery checks; no Java250 rerun approved
as part of this new task. Untuned Java250 reference remains pending. Its old
sleep lock was explicitly released at owner's request.

## Java250 seed-13 pilot launched — 27 November 2026

Owner approved the annotated proposal: separate problem-labelled Java250
experiment, exactly Random/BM25/Semantic seed 13, keeping CodeXGLUE training
parameters as close as possible. See `report/java250_v1/README.md` for the fixed
recipe and all dataset/protocol differences. No seeds 14/15, filter sweep,
hyperparameter tuning, existing-result replacement, Git push or publication.

IBM's official standalone archive has 75,000 Java members, 250 problems, 300
submissions per problem; SHA-256
`48004d058cf52300f77d7a26fa1b6a2ff14bec3f05ed68835a13147990e61316`.
An outcome-free first draft found 3 normalized duplicates and 170 groups of
identical truncated model inputs across proposed splits; it was preserved at
`embeded/artifacts/java250_preflight_20261127_v1`. The final dataset removes
those 3 duplicates plus all 922 members of cross-problem identical-512-token
groups, leaving 74,075 programs (37,021 train / 18,385 valid / 18,669 test).
Problems are disjoint: 125/62/63, split seed 20261127. No identical model inputs
cross final splits. Training truncation fraction is 21.24%; whole-program,
problem-based labels are not method-clone ground truth or semantic proof.

Final dataset freeze SHA-256:
`93be7e9296d6a998029439d80973042853bd50175092646c5f9822a5a40e2df6`.
Same original train/encoder/settings/ranker source bytes verified against the
immutable filter-sweep ZIP. New adapter/runner and 50 focused tests pass.
Same 32k triplets, 1600 anchors, 20 negatives, 4000 steps, batch8, one epoch,
512 tokens, fp16, triplet margin .1, AdamW lr2e-5, wd.01, warmup100, clip1.
Training-only BM25/semantic pools; balanced fixed 20k validation/test pairs;
tie-safe validation thresholds. Separate J-* names and artifact namespace.

Controller PID 270137 and inhibitor PID 270129 launched 09:38:17 IST, session
`embeded-java250-seed13-v1`. A live snapshot at 09:39:44 IST confirmed the
worker alive in `encoding_and_mining`, 32/37,021 training programs encoded;
model optimizer training had not begun. Read live state for later progress.
Worker prepares the pinned base,
encodes training programs in fp32, mines/freeze all sets, waits for verified
local input backup, then trains each condition in a fresh process with a
checkpoint backup/ack gate before the next. Untuned C0 is evaluated after the
three trained backups; VM release follows all outputs. Local capacity checked
(3.8 GiB before launch); do not delete unrelated data to make space.

Live state: `embeded/artifacts/java250_v1/campaign_status.json`; logs/receipt
beside it. Read-only console: `.venv/bin/python -m scripts.run_java250_campaign
--root embeded/artifacts/java250_v1 --console`. On runtime loss/transfer error,
inspect and preserve: no automatic retraining or weight-only exact resume.
Sleep protection retains on failures. A previous interrupted source download
is preserved separately; cached official bytes were hash-verified and reused.

The prior filter sweep is complete: all 27 models and full backups verified,
validation winners locked, test scores finalized. Its local `results.json`,
`results.md`, winner lock and Matplotlib F1 grid remain unchanged.

## Final two configurations resumed after runtime loss — 22 November 2026

Owner requested continuation after status reported 25 saved runs and a missing
BM25 .50/skip20/seed13 runtime. A fresh server check again reported no active
sessions; there are no local outputs/checkpoint for the interrupted configuration.
Its last observed progress was 950/4000, not completion. It cannot be resumed
exactly from that progress. The entire prior campaign state and continuation
scope are preserved in `resume_history/20261122T153204Z_rerun_bm25_j50_h20/`
under the ignored filter-sweep artifact root.

Every file in all 25 completed backups, frozen inputs and source ZIP was
reverified; 26 focused tests passed. Detached controller PID 434180 launched
at 15:32:04 UTC / 21:02:04 IST, restarting only unfinished BM25 .50/skip20 on
session `embeded-fs-bm25_j50_h20-13-r1`, then final Semantic .50/skip20.
No completed model is retrained; frozen recipe/data unchanged. At 21:04:04 IST
a live snapshot confirmed training at 25/4000 steps, loss 0.1112, process alive.
Inspect live state for subsequent progress. Sleep/lid protection
PID 327132 remains active. No new suspend intent, push or publication.

## Setup diagnostics passed; queue resumed — 22 November 2026

Owner asked to continue and check Colab usage. `colab usage` returned 70.69
compute units, zero consumption and zero assignments before allocation: the
paid balance was not exhausted. One T4 allocation succeeded; a minimal kernel
probe returned in 4.63 seconds. A setup-only tracer then ran the existing local
preparation routine: archive/source/input checks passed, dependency installation
took about 17 seconds, CUDA passed on Tesla T4, and all 19 remote tests passed.
Preparation completed in 31.71 seconds. The earlier timeout did not reproduce;
its exact historical cause remains unconfirmed, not attributed to quota.

Frozen inputs/source and every file in all 15 backups were reverified; 26 focused
local tests passed. Detached normal controller PID 337665 resumed at 04:49:21
UTC / 10:19:21 IST on the already-prepared runtime for Random .40/skip 20/seed 13.
Twelve configurations remain. An independent remote snapshot at 04:50:12 UTC
reported `training`, process alive; no step counter had been emitted yet.
Temporary diagnostic scripts are under `tmp/`; receipts
are `setup_kernel_diagnostic.json` and `setup_preparation_diagnostic.json` in the
ignored campaign artifact root. Frozen worker/source ZIP, data and training
recipe remain unchanged. Sleep/idle/lid inhibitor PID 327132 was confirmed
active. The completed one-time sleep intent remains archived, not repeated.

## Latest retry in preparation — 22 November 2026

Owner explicitly requested another retry. Frozen inputs/source were verified.
A bounded fresh-T4 upload test succeeded; normal controller PID 331303 resumed
on that runtime for Random .40/skip 20/seed 13. As of 09:40 IST, it is still
`preparing_runtime` (preparation started 09:37:59 IST), not confirmed training.
Fifteen complete models remain unchanged; twelve pending. Sleep/lid protection
is active and the console was reopened. No further source/recipe changes or
unbounded retries were added. Inspect live state for preparation success or
timeout; the earlier blocked-status notes below describe prior attempts.

## Latest resume blocked before training — 22 November 2026

The after-sleep continuation below did not reach training. Random .40/skip 20
preparation exceeded the 300/330-second transport deadline; its unused runtime
was released. One fresh-runtime retry then failed during source upload before
any training request and also released its runtime. Campaign is now
`needs_attention`, `allocated=false`, `pretraining_runtime_released=true`.
Fifteen complete models remain hash-verified and unchanged; twelve configurations
remain. Sleep/lid protection was re-enabled and is still active. Do not report
training as running from the launch notes below. Further work needs a Colab
transport/availability check before another bounded setup retry; no model rerun
or parameter change is required. The completed sleep request remains archived.

## Resume after completed sleep request — 22 November 2026

The prior finish/sleep workflow succeeded: Semantic .40/skip 10 validation F1
0.4016 was fully backed up, its T4 released, and suspend requested successfully
at 03:07 IST. Fifteen models are now complete locally. Owner subsequently
requested "continue training". All fifteen backups and frozen inputs/source
were reverified; 59 focused tests passed. The fulfilled one-time sleep intent
and workflow logs were archived under
`embeded/artifacts/filter_sweep_v1/resume_history/20261122T035314Z_after_sleep/`.
The normal multi-run controller resumed at 09:23:14 IST, with twelve pending
configurations starting Random .40/skip 20/seed 13. Completed models are not
retrained. The old sleep request is not repeated on this continuation; sleep/lid
protection is re-enabled for the queue. Actual allocation/training state remains
in `campaign_status.json`. Sources/data/recipe unchanged; no push/publication.

## Finish current Semantic run, then sleep — 22 November 2026

Owner explicitly requested "after this one put the laptop to sleep" while
Semantic .40/skip 10/seed 13 was running. The multi-run local controller was
identity-checked and stopped without interrupting remote training. A detached
single-run finish/sleep wrapper now resumes the existing backup-gated controller
but blocks its next allocation before any external call. No further model may
start. See `scripts/finish_filter_run_and_sleep.py`; 59 focused tests passed,
including no-next-allocation, wrong-runtime-stop rejection, hash mismatch,
backup/release-before-suspend ordering, and no sleep on transfer failure.

Intent: `embeded/artifacts/filter_sweep_v1/sleep_after_current.json`.
Log/launch: `finish_and_sleep.log`, `finish_and_sleep_launch.json` beside it.
The wrapper verifies all current-run files again, confirms VM release, marks
the campaign `stopped_by_user`, lets the existing sleep inhibitor exit, checks
CanSuspend, then requests ordinary non-forced `systemctl suspend`. Failure
before safe backup/release leaves the laptop awake and intent `needs_attention`;
it never retrains or starts the next configuration. System suspend is not yet
claimed: the request is armed. Do not restart a multi-run controller while this
wrapper is active. A later user cancellation should stop/disarm this wrapper
before any queue resumption. The active controller PID now belongs to the
finish/sleep module, not the normal runner command line.

## Owner-authorized BM25 rerun — 22 November 2026

Owner replied "continue training" to the explicit BM25 .40/skip 10/seed 13
rerun question. All thirteen complete backups were fully hash-reverified;
53 focused tests passed. The lost run's partial checkpoint, manifest and
observed validation F1 0.4351 are preserved separately under
`embeded/artifacts/filter_sweep_v1/resume_history/20261121T195605Z_rerun_bm25_j40_h10/`.
They must not be merged with or substituted for the replacement's outputs.
The detached controller was relaunched at 01:26:05 IST on 22 November to
restart this one missing checkpoint on a fresh T4, then continue the queue.
Session: `embeded-fs-bm25_j40_h10-13-r1`. Fourteen configurations remain,
including the rerun; thirteen complete models are not retrained. Frozen
source ZIP, triplets, training recipe and evaluation are unchanged; the local
preparation-only 300/330-second wait adjustment remains in place. Sleep/lid
protection was checked. Read live status for actual training/launch outcome.

## Recovery blocked by lost BM25 runtime — 21 November 2026

Thirteen models are fully backed up; latest Random .40/skip 10 validation F1
is 0.6830. BM25 .40/skip 10 completed with observed validation F1 0.4351, but
its checkpoint download timed out at 32/475.6 MiB. Owner requested recovery.
After transient connection failures, two fresh server session checks reported
no active assignments and the target session was not found. Only one of fifteen
checkpoint chunks exists locally and passed its manifest hash; a complete
checkpoint cannot be reconstructed. The partial chunk, manifest and observed
score are preserved. No replacement training has been started or authorized.
See `embeded/artifacts/filter_sweep_v1/bm25_j40_h10_recovery_attempt.json`.
Campaign remains `needs_attention`, runtime confirmed missing; thirteen further
grid configurations have not started. Sleep protection remains active through
this failed recovery by design. Ask the owner before rerunning the lost model.

## Setup wait adjustment — 21 November 2026

After the twelve-backup reconciliation below, Random .40/skip 10 preparation
hit the original 120-second remote / 150-second local transport deadline;
no training was requested and its runtime was released. The owner-requested
continuation now retries with **300-second remote / 330-second local setup
waits only**. Snapshot/ack waits remain 30/60 seconds. A regression test proves
this boundary; all 53 focused tests passed. This is a local orchestration
change, not a change to frozen source ZIP, triplets, worker training recipe,
model settings or evaluation. The original immutable source ZIP still supplies
the worker; its hash is unchanged. Keep the timeout delta disclosed when
reproducing the local controller. Read campaign state for the retry outcome.

## Backup acknowledgment reconciliation — 21 November 2026

Twelve configurations are fully saved locally: all nine .30 settings, plus
Random/BM25/Semantic .40/skip 0 with validation F1 0.7531/0.3959/0.3302.
The controller had paused on the last backup-acknowledgment timeout, after
all seven Semantic output files had been downloaded and verified. By the
owner's continuation request, that runtime was absent from the server list.
Every file in all twelve backups was independently hash-reverified against
its bound manifest; Semantic was reconciled as complete without retraining.
This is not a recovered remote acknowledgment: completion is evidenced by
the full local backup. Evidence and prior state are preserved in
`embeded/artifacts/filter_sweep_v1/resume_history/20261121T143219Z_backup_reconcile/`.

The detached controller was resumed at 14:32:19 UTC / 20:02:19 IST. Fifteen
configurations remain, starting Random .40/skip 10/seed 13. Frozen sources,
inputs and recipe remain unchanged. Sleep/lid protection stays active; disk
has about 24 GiB free. Check live state before claiming active/completed work.

## Continuation after setup timeout — 21 November 2026

Ten configurations are completed and locally verified: all nine cutoff .30
settings and Random .40/skip 0 (validation F1 0.7531). BM25 .40/skip 0 setup
timed out before any training request and its runtime was released. Owner
requested continuation. All ten saved backups and frozen source/input hashes
were reverified; 52 focused tests passed. An initial retry failed during source
upload before training and released its unused runtime. One bounded transport
diagnostic then succeeded; the existing controller was resumed on that fresh
T4, which passed CUDA and all 19 remote tests. Training recipe/source/input
bundle remain unchanged. Actual worker status is in `campaign_status.json`.

There are 17 pending configurations including BM25 .40/skip 0. Disk space was
about 6.3 GiB free, insufficient for all remaining checkpoints plus the 2 GiB
safety reserve; the existing low-disk gate will pause instead of deleting data.
No deletion of `/home/kushal/Desktop/EL/.venv` was authorized/performed here.
The existing sleep/idle/lid-switch inhibitor remains active. No publication
or Git push is included. Earlier progress notes below are historical.

## Keep-awake protection enabled — 21 November 2026

Owner requested continuation and that the laptop not sleep while training.
The controller was already alive, so it was not duplicated or restarted.
Five models are fully backed up (BM25 .30/skip 10 validation F1 0.5786);
Semantic .30/skip 10 is the current run. Read live state for progress.

A native `systemd-inhibit` block was verified active for
`sleep:idle:handle-lid-switch`, named `EmbedEd filter sweep`. The detached
watcher is `tmp/keep_filter_sweep_awake.py`; local receipt/log are
`embeded/artifacts/filter_sweep_v1/keep_awake_receipt.json` and `keep_awake.log`.
Five lifecycle checks passed. It releases on campaign `complete`, or
`stopped_by_user` with `runtime_released=true`; it deliberately keeps protecting
the laptop if the controller pauses/fails with unsaved remote outputs. No
permanent power settings changed. It cannot prevent power loss, forced sleep
or shutdown. Keep the laptop plugged in and ventilated. To re-enable after a
future authorized resume, run the helper; it refuses duplicates and a safely
stopped/completed campaign. Earlier launch/stop notes below are historical.

## Restart requested — 21 November 2026

Owner explicitly requested restart after the safe stop below. The guarded
resume helper reverified all four complete backups, the stopped-run evidence,
and unchanged frozen input/source hashes. All 52 focused tests passed again.
The detached controller was relaunched at 02:29:38 UTC / 07:59:38 IST,
restarting checkpointless BM25 .30/skip 10/seed 13 from zero on a fresh T4.
There are 23 configurations pending, including this restarted configuration.
The prior stop state/receipt are preserved under
`embeded/artifacts/filter_sweep_v1/resume_history/20261121T022938Z/`.
Read `campaign_status.json` for actual allocation/training state; launch alone
is not proof of running or completed training. Existing backups and historical
scores remain unchanged; no publication or Git push is included.

## Safely stopped at owner request — 20 November 2026

The owner requested a safe stop. The local queue was stopped, and the current
BM25 .30/skip 10/seed 13 worker was stopped at last logged step 425/4,000.
It had no checkpoint; stopped-run logs were downloaded and SHA-256 verified
under `embeded/artifacts/filter_sweep_v1/stopped_runs/bm25_j30_h10/`.
Its T4 was released and no longer appears in the server session list.
There is **no active training or automatic resume**. Durable campaign status
is `stopped_by_user`; resuming requires a new owner request and a fresh
restart of the checkpointless current configuration, not plain `--resume`.

Four complete models and all their manifest-listed files were reverified:
random .30/skip 0 (validation F1 0.7594), BM25 .30/skip 0 (0.5451), semantic
.30/skip 0 (0.7328), and the owner-authorized random .30/skip 10 rerun
(0.7671). The earlier lost random run's 0.7648 remains separate historical
evidence, not the replacement score. There are 23 pending configurations,
including the stopped BM25 run. Older launch notes below are historical.

## Owner-authorized checkpoint-loss rerun — 20 November 2026

Three filter configurations (.30/skip 0: random, BM25, semantic) are fully
backed up locally; validation F1 is 0.7594/0.5451/0.7328 respectively. Random
.30/skip 10 subsequently completed with observed validation F1 0.7648, but
repeated downloads failed and its Colab runtime disappeared with only 320 MiB
of its 475.6 MiB checkpoint downloaded. That is not a restorable checkpoint.

The owner explicitly said **"rerun"**. The partial results, old campaign state,
observed score and hash-bound manifest are preserved under
`embeded/artifacts/filter_sweep_v1/resume_history/20261120T133355Z_rerun_random_skip10/`.
They must not be merged with the new run or counted as a second grid result.
All three completed backups were hash-reverified; all 52 focused tests passed.
Frozen data, source bundle, training recipe and 27-config seed-13 scope are
unchanged. The detached controller restarts only Random .30/skip 10, using
session `embeded-fs-random_j30_h10-13-r1`, then continues the existing queue.
There are 24 pending configurations including this rerun. Read live state for
actual progress; do not treat allocation or launch as completed training.

## Resume requested — 20 November 2026

The owner explicitly requested continuation after the 19 November safe stop.
Random .30/skip 0 finished and its checkpoint, predictions and metadata were
reverified locally (validation F1 0.7594). BM25 .30/skip 0 was stopped at the
last logged step 250/4,000 with no checkpoint; its stopped-run logs and receipt
are preserved. Its dedicated runtime was released. Resume restarts only this
incomplete configuration from zero on a fresh T4, then continues the remaining
queue: **26 remaining, 27 total, seed 13 only**. No completed run is retrained.

All 52 focused tests passed again. Frozen inputs and the original source ZIP
are unchanged. The guarded local resume helper archives the old campaign state
and stop receipt under `embeded/artifacts/filter_sweep_v1/resume_history/`;
the resumed detached controller uses the existing backup-gated runner. Read
`campaign_status.json` for actual allocation/training status; launch alone is
not proof of active training. No publication or Git push is included.

## Current work — 19 November 2026 filter sweep

The owner authorized **27 original-pool filter configurations, seed 13 only**:
random/BM25/semantic × Jaccard 0.30/0.40/0.50 × skip 0/10/20. This supersedes
the earlier 33-run proposal: no seed-14/15 repetitions and no contamination
percentage experiment. All nine labelled-only checkpoints from the November
recoveries are already saved locally; the notes below describe their history.

Current source: `embeded/filter_sweep.py`, `scripts/run_filter_sweep.py`.
Live local state: `embeded/artifacts/filter_sweep_v1/campaign_status.json`;
controller log: `controller.log` beside it. Run `--console` on the sweep runner
for the read-only progress window. Closing the console does not stop its
detached controller. One dedicated T4 per run is released only after checkpoint,
predictions and metadata have locally verified SHA-256 backups. Keep this
computer awake/online; the queue pauses on failures/low disk without retraining
or deleting anything. Use `--resume` only after inspecting paused state.

CPU preflight: 52 focused tests passed; all 864,000 triplets were independently
checked for counts, anchor/positive consistency, clone/self/test-candidate
exclusion and Jaccard legality. Freeze SHA-256:
`ed8dcf9c6b6d8b55e1be56f665df9d0fa9b311e3a2f0e5b42633888677d1a36e`.
Source bundle SHA-256:
`88d876277ef477d94b8b195f1f6595f4d5b860a376077104ed443ff1dfa7ff8e`.
The .40/10 random and BM25 triples reproduce historical C5/C4 exactly; semantic
differs in 93/32,000 rows at cosine ties, with only one anchor changing negative
membership. New supplies are frozen for all settings; this is disclosed, not
called byte-identical C6 reproduction. Legacy padding can relax head skip;
counts are reported, not interpreted as contamination rates.

Only validation results are exposed during the sweep. Test scores are cached,
but no test metrics are formed until all 27 runs are backed up and the three
validation-selected winners are frozen in `winner_lock.json`. See
`report/filter_sweep_v1/README.md` and `cpu_preflight.json`. No original metrics,
paper tables, HF data or GitHub branch is modified by this campaign.

## Current single-model recovery — 10 November 2026

The three-run seed-13 recovery runtime disappeared after L-random and L-BM25
were saved locally (F1 0.8950 and 0.8884). Semantic was last observed at
1,575/4,000, with no final backup. Eight model checkpoints are safe locally.
The owner explicitly requested recovery of the one missing model. Fresh
session: `embeded-labelled-semantic13`; remote root:
`/content/embeded_labelled_semantic13_recovery`; local root:
`embeded/artifacts/labelled_semantic13_recovery_v1/`. Only C3 seed 13 is
authorized by `owner_decision_semantic13_recovery.json`. The old local monitor
for the missing session was identity-checked and stopped; old files remain.
See `report/labelled_only_v1/SEMANTIC13_RECOVERY.md`. The new detached backup
supervisor will request release of only its dedicated runtime after all model
outputs are verified locally. Training and original metrics remain unchanged.
Use the single-model local supervisor state for current stats, not the stale
three-run seed-13 directory. Preparation is not proof of completed recovery.

## Latest resumption note — 10 November 2026

All six seed-14/15 recovery runs completed and all 42 downloaded output files
passed local SHA-256 verification. Their weights/predictions are in ignored
`embeded/artifacts/labelled_recovery_v1/runs/`. Original seed-13 metrics remain
in the evidence ZIP, but its weights were missing. The owner then authorized
three separate seed-13 weight-recovery reruns. Session:
`embeded-labelled-seed13-recovery`; remote root:
`/content/embeded_labelled_seed13_recovery`. Launch: 10 November 01:24:55 IST.
Local state/backups: `embeded/artifacts/labelled_seed13_recovery_v1/`.
The detached local backup supervisor must verify each run before the next
starts; keep the computer awake and online. See
`report/labelled_only_v1/SEED13_RECOVERY.md`. Do not overwrite original metrics
with rerun scores or interpret this launch receipt as completed training.

Updated 8 November 2026. See the current extension below before the historical
26 October handoff. This replaces the older downloaded handoff as the
current-state guide; that version is preserved under
artifacts/phase4_exports/2026-10-23/pre_finalization/HANDOFF.md.
Do not run destructive commands from historical handoffs.

## Current extension — 8 November 2026

**Later recovery update:** the owner reports the original seed-14/15 campaign
completed hours earlier, but Colab CLI subsequently found no active session.
Only seed-13 metrics and L-random seed-14 metrics were downloaded; observed
seed-14 scores are not substitutes for missing checkpoint/prediction files.
The owner authorized six fresh seed-14/15 reruns. They launched in dedicated
session `embeded-labelled-recovery` at 13:55:01 UTC / 19:25:01 IST with a
mandatory local-backup gate. `scripts/labelled_recovery.py` runs independently
of the console and blocks the next run until all outputs are locally hash
verified. Computer must stay awake/online. See
`report/labelled_only_v1/RECOVERY.md`; old live snapshots below are historical.

The owner explicitly authorized a separate labelled-negative experiment after
the original study closed. The historical "no new training" scope below still
protects the original C0–C6 results; it does not prohibit this newly authorized
extension. No original results, paper tables or release receipts were replaced.

- Human–AI calibration: one human vs one study-aware AI, 30 pairs, 29 matches
  (96.7%), three-category Cohen's kappa 0.786. Human independence is based on
  participant attestation. See `report/human_ai_calibration_2026-11-07/`.
- Labelled-negative coverage: all original 1,600 anchors have at least 20
  eligible training-label-0 partners (minimum 68). See
  `report/labelled_negative_feasibility_2026-11-08/`.
- Isolated experiment: L-random / L-BM25 / L-semantic, same 1,600 positives,
  20 negatives per anchor, 32,000 triplets, frozen mining and historical recipe.
  Explicit label 0 is not a guarantee of semantic correctness.
- Hardness gate remains **failed**, d=0.247 vs required 0.50. Hash-bound owner
  decisions authorize the pilot despite failure; do not relabel the gate passed.
- Seed 13 finished: test F1 **0.9017 / 0.8868 / 0.8916**, respectively.
  Its downloaded evidence ZIP includes metrics and checkpoint hashes, not weights.
- Live snapshot **2026-11-08 09:11:07 UTC (14:41:07 IST)**: L-random seed 14
  complete, test F1 **0.8891**; L-BM25 seed 14 training at **2,750/4,000**;
  remaining four runs queued. This is a dated snapshot, not a live status claim.
- Colab session `embeded-labelled-seed13`, Tesla T4. Extension runs live under
  `/content/embeded_labelled_seed13/embeded/artifacts/labelled_only_v1_seeds14_15`.
  Original seed-13 root and campaign status remain untouched. Seeds 14 then 15
  each run random, BM25, semantic, evaluating immediately after each training run.
- See `report/labelled_only_v1/README.md` for decisions, evidence, launch
  receipts and the six-run live-console command. Closing the console does not
  stop training. Results/checkpoints remain on Colab until explicitly retrieved;
  do not terminate the VM before retrieval. No HF publication authorized.

Next: finish and retrieve the six runs, verify saved outputs, then summarize
seeds 13–15 as mean and sample SD separately from the historical study. One
seed's ranking is not proof of significance; changes in pool composition/hardness
and existing train/test fragment overlap prevent a contamination-only causal claim.

## Historical handoff — 26 October 2026

## Goal and boundaries

Finish the existing seven-condition Java clone study, verify its evidence,
reconcile claims and produce a reviewed local release candidate. No new
training, mining, thresholds, audit relabeling or extra seeds. On 26 October the
owner authorized a GitHub `main` push of the organized project; HF publication,
public hosting and paper submission are not included. On 25 October the owner selected the seven-model
webpage as Phase 6, separate from Phase 5's historical closure. Its private
Colab prototype, notebook and live evidence are in `PHASE6_PLAN.md` and
`output/phase6/closure.json`; see `demo/PHASE6_README.md` to launch it.

## Source and immutable evidence

- Existing branch: arena/01a0e714-embeded, base HEAD 13264f112e5f257bbc1bf786dbcda56cd5f56981.
  This is a dirty source tree, not a released commit. Preserve unrelated changes
  and the user's notebooks/Phase4_Colab_output.ipynb.
- HF input: Kusshal/Embed, revision e3144bea7732c20ab2803782282282be4fede7b4.
- Local analysis copy:
  artifacts/phase4_exports/2026-10-23/hf_snapshot_e3144bea.
  snapshot_manifest.json records 524 verified files, SHA-256 hashes and omissions.
  Total 1,474,661,955 bytes. Checkpoints/embeddings/redundant archives are omitted.
- Earlier threshold-repair evidence: a77f8d2d1f26b5168a88822a7d1138f027eee4af.
- New audit protocol P4-AI-AUDIT-2026-10-23; frozen CSVs and rationales are in
  report/phase4_ai_review_c4.csv, c5.csv, c6.csv. Never edit frozen judgments.

## Read first

1. PROJECT_REPORT.md — current plain-language findings.
2. report/final/tables.md and results.json — generated numbers and 111 input hashes.
3. PHASE5_PLAN.md and notebooks/Phase5_Colab.ipynb — guarded closure workflow.
4. report/phase4_audit_completion.md and sanitycheck.md §§9.6–9.9 — voided
   copied-label incident, amendment and score-bound outcomes.

## Scientific facts not to regress

Primary benchmark = C1–C6 seeds 13/14/15, C0 once. Six-seed extension stays
separate. Benchmark F1: C0 .2572; C1 .7533; C2 .2542; C3 .2728; C4 .4208;
C5 .7288; C6 .4688. Primary C3 MAP@R .0770; .1826 is six-seed C6.

All-negative F1=0; all-positive F1=.2406424 at the benchmark prevalence.
Saturated thresholds do not mean all-negative predictions. Replay actual NPZ.
The bouncer compares candidate with anchor, not positive; Jaccard ≥.40 then
skip ten survivors. C5/C6 candidate rejection .27%/13.6% is not contamination.

New AI audit rates: C4 12% [5.6–23.8%], C5 0% [0–7.1%],
C6 22% [12.8–35.2%]; unsure-inclusive 16%/0%/24%.
Historical C2/C3 are also agent review, not human ground truth. C1 is an estimate.
Review passes differ. No independent human validation or causal mechanism proof.

Unseen F1: C5 .7244, C3 .7057, C1 .7031, C0 .6934, C6 .6865,
C4 .6687, C2 .6674. C3 exceeds C0 numerically; do not assert all mined
conditions are below C0 or that nearby means are statistically equal.
Seen F1 uses the threshold-selection validation slice, not an independent test.
Do not compare absolute scores across the two pair regimes.

## Execution evidence

CPU Colab session created for Phase 5: embeded-phase5. The verification
notebook executed five code cells successfully, including the full 176-test
suite, 37 F1 replays with zero mismatches, three audit gates and 300 text checks.
That is an earlier-source pass; final tests/review status belongs in the
Phase 5 closure receipt, not an assumed repeat of that pass.

Executed notebook:
artifacts/phase4_exports/2026-10-23/Phase5_verification_executed.ipynb.
Initial Colab proof:
artifacts/phase4_exports/2026-10-23/phase5_colab_proof.
Generated tables use scripts/phase5_report.py and can rebuild from the local
pinned snapshot without model weights. Paper source is paper/paper.tex;
compiled PDF output is output/pdf/paper.pdf.

On 26 October generated files were moved without changing bytes: the PDF/build
evidence is in `paper/compiled/`, portable source in `paper/latex/`, the figure
ZIP in `report/figures/`, and phase releases/evidence in
`artifacts/releases/phase5/` and `artifacts/releases/phase6/`. Relative symlinks
under `output/` preserve all original receipt paths. Check
`report/output_relocation.json` with `python -m scripts.verify_output_layout`.

Preserve and verify remote outputs before stopping the Phase 5 runtime.
Never stop an unrelated session. No credentials belong in Git, reports,
notebook outputs, command output or release ZIPs.

## Remaining release actions

Local closure, including the later IEEE paper and reference-styled figures, is
recorded in `output/phase5/closure.json`, with current-source test evidence and
the verified ZIP under `output/phase5/`. Check its hashes before reuse.
`report/phase5_closure.json` and the earlier Phase 5 ZIP are historical pre-IEEE
records, not evidence for later changes. All 37 F1 replays pass within 5e-4;
six legacy count differences remain disclosed in the paper/figure JSON. Exact
count/precision/recall equality must not be inferred from the F1 gate.

The historical receipts describe their then-dirty, unpublished source, not
the later GitHub publication. The owner authorized committing and pushing
this organized project to GitHub `main` on 26 October; use normal fast-forward
updates and verify the remote commit. HF publication still requires separate
approval. Six author/affiliation slots remain blank intentionally; venue rules
and contributor details are owner decisions before submission. Never
force-push, reset, clean or overwrite unrelated work.

## Phase 6 demo handoff

Use `notebooks/Phase6_Colab.ipynb` with `output/phase6/EmbedEd_Phase6_source.zip`.
The two editable, unlabeled Java examples are evaluated by C0-C6, all seed 13.
There is one active encoder with sequential checkpoint swapping, not seven
resident models. No Java execution, request-body logging or public tunnel.
235 full-suite tests passed; 14 real T4 scores/decisions matched the original
offline inference path exactly. Cold comparison: 18.0865 seconds, peak GPU
allocation: 673.5 MB. Check the receipt hashes before reusing those claims.
The Phase 6 test runtime was stopped after evidence export. Start a fresh T4
with the notebook when demonstrating; no always-on endpoint is being left up.
No study results, audit labels, thresholds or historical release ZIPs changed.
# UMAP figure preference — 29 November 2026

Owner prefers the original reference image. Main gallery:
report/umap_gallery/index.html, displaying Image_Graphs/umap_panels.png unchanged.
Keep the historical s-prime UMAP as the paper's main figure; the current manuscript
already includes its labelled raster re-layout. New common-probe maps remain
supplementary and must not replace the reference or be described as reproducing
its s-prime-trained checkpoints. The active inference worker is unchanged.
