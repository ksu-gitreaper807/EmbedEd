# Experiments suggested by the connected draft

These are proposals, not running or authorized training jobs. Draft date:
29 November 2026. The main paper is `paper/negative_construction_draft.tex`;
historical `paper/paper.tex` and its PDF are preserved.

The central finding is sensitivity to candidate construction under a fixed
embedding recipe. Contamination is harmful in the specified intervention,
but is not established as the sole cause of the original mining gap.

Revision focus: the first experiment and its failed hardness expectation now
lead the paper. The later campaigns test explanations rather than supplanting
the original question. A useful zero-training extension is to plot saved
positive/negative test cosine distributions for C0--C3 and replay precision,
recall and predicted-positive fractions at the saved thresholds. That can
characterize score separation without declaring representation collapse from
a near-one threshold. Inference or absent score files may still require work.
If another training experiment is chosen specifically for this original
question, compare semi-hard versus nearest negatives within the same explicit
non-clone pools and anchor stream, with one frozen ranking reference, unchanged
training budget and validation-only selection. This tests excessive difficulty
more directly than simultaneously changing loss, epochs and dataset; imperfect
labels and changes in negative diversity still limit causal interpretation.

## Priority 0: resolve reproducibility before expanding the experiment

The two learned-filter Semantic attempts observed .8821 and .8545, but neither
has a complete checkpoint. Java250's original lost Semantic observation .7669
also differs from its complete replacement .8526. These discrepancies cannot
be dismissed as demonstrated nondeterminism or treated as independent seeds.

Check available source/data/teacher/triplet hashes, GPU and package versions,
seed setup, launch state, training logs and threshold implementation. Replay
saved predictions where available and distinguish absent evidence from a
failed check. A fixed score vector should always replay identically under a
fixed threshold. For a future run, record CUDA/cuDNN/torch/transformers versions,
deterministic settings and RNG states; verify model initialization and sampled
triplet order. Establish a durable checkpoint transfer path first. Any new
execution setting is a separately identified replication, not a silent repair
of historical results. Do not choose the higher score.

Compute: mostly read-only analysis first. One controlled training repeat is
about 40–50 T4 training minutes, plus evaluation and backup; it is conditional
on the diagnostic findings, not automatically required or started.

## Priority 1: use the teacher-alone baseline (no training)

The actual labelled-random C1 seed-13 teacher has test F1 .8950. The saved
filtered BM25 target is .8850. Compare their saved predictions with identical
evaluation code and report precision, recall and F1. Paired test-pair resampling
may describe evaluation uncertainty, but dependence between shared fragments
requires a suitable cluster-aware design; it does not estimate training variance.

Question: why train a student after filtering if the teacher already does
better? The existing result shows improvement relative to earlier original-pool
miners, not a demonstrated improvement over the available trained system.
This comparator is now in the draft and needs no new GPU run.

## Priority 2: blind accepted/rejected audit (no training)

Reconstruct examined candidates from the fixed top-400 supplies, known-positive
exclusions, teacher vectors and cutoff. Sample both accepted and rejected
candidates, stratified by BM25/semantic, without showing the reviewer acceptance
status, score, method or model outcome. A feasible pilot is 160 judgments:
40 per method × accept/reject stratum, with uncertainty allowed. Record the
sampling frame, pair deduplication, rubric, rationales and uncertainty intervals.
Use sampling weights for a combined population estimate, because the four
strata do not necessarily have equal prevalence.

Question: does rejection actually enrich for clones, or mainly remove difficult
non-clones? This is the missing evidence for a denoising mechanism. One-human
labels remain one-human evidence; use a second independent reviewer where feasible.

## Priority 3: matched random-rejection/top-up control

Start with BM25 because its learned-filter checkpoint is complete. Keep the
teacher, anchor stream, candidate universe, training recipe and evaluation
fixed. Compare its score-based rejection with a predeclared random mask matched
to per-anchor rejection counts on the full eligible supply. Specify the mask
before training; do not match only the path-dependent count examined before
20 candidates were accepted. Report top-up and score-difficulty distributions.
If top-up differs, add a design that matches ranked-versus-padding slots per
anchor rather than claiming one control simultaneously isolates every factor.

Question: is the teacher's ordering useful beyond removing and replacing hard
candidates? A seed-13 BM25 control is one new training run; adding semantic is
another. Confirm any selected comparison across seeds only after a fixed design
and reliable checkpoint capture. Do not select the winning design on test.

## Priority 4: reduce validation reuse and extend the corruption evidence

For learned filtering, reserve a training-internal calibration partition to
choose the teacher threshold; keep benchmark validation for final-model
threshold selection. Use the same partition and calibration policy in controls.
Cross-fitting the teacher is a stronger but more costly information-control
experiment. Changing the teacher changes the experimental condition and should
not overwrite the existing pilot.

For contamination, distinguish optimizer seeds from injected-clone draw seeds.
First repeat a fixed dose ladder with an independent draw, preserving matched
0% controls. Similarity-matched clone/non-clone substitution could test whether
the dose effect persists when a measured hardness distribution is held closer,
but cannot guarantee matching all semantic properties. This is more informative
for mechanism claims than simply adding more optimizer seeds to one fixed draw.

## Lower priority for this paper's central claim

- Official GraphCodeBERT classifier reproduction: valuable reference for the
  learning setup; it does not isolate the negative-construction mechanism.
- InfoNCE, extra epochs and more data: change one factor at a time. A combined
  recipe cannot attribute improvements and batch negatives need valid labels.
- More problem/functionality partitions: useful for external validity after
  the execution and artifact issues are addressed.

The next best use of effort is Priority 0, the zero-training teacher comparison,
and the blinded audit. Those sharpen what the current paper can claim more
directly than launching another broad training grid.
