# Frozen C1 meaning-based filter — seed 13

Owner authorized setup and training of the first recommended experiment on
28 November 2026: two new models, BM25 and semantic negatives filtered with a
frozen C1 teacher. No classifier, InfoNCE, additional epochs or other seeds.

## Design fixed before new outcomes

The teacher is the locally verified labelled-random C1 seed-13 recovery at
`embeded/artifacts/labelled_seed13_recovery_v1/runs/C1_13`. It is not retrained.
Its checkpoint SHA and fingerprint are recorded in teacher_calibration.json.
The pinned base model is GraphCodeBERT revision
`2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d`.

Teacher inference uses Colab GPU float32, maximum 512 tokens, using the
existing mean-pooling/L2-normalization encoder. A slow, unfinished CPU attempt
is preserved separately under meaning_filter_cpu_preflight_*. No training
started in that attempt. Uploaded checkpoint chunks, assembled weights,
encoder source and output embeddings are SHA-verified. The temporary inference
runtime is released only after the embeddings/receipt are verified locally.
It performs no training or test evaluation. The teacher cutoff is chosen
once by exact maximum validation F1 at distinct cosine boundaries (largest
threshold on ties). Calibration is repeated in float32 rather than applying
the historical fp16 threshold to scores with different numerical precision.
It is frozen before either new model trains; no test metric selects the filter.

Inputs reuse the original filter-sweep source data, all 1,600 anchor-positive
pairs, original top-400 BM25/semantic supplies, full-corpus ranking statistics
and historical train-minus-test candidate corpus. Known training clones,
self and the paired positive are excluded. Unlabelled candidates remain
eligible: this tests a learned filter on original pools, not labelled-only mining.

Reject a candidate when teacher cosine >= its frozen cutoff. No Jaccard cut
or head skip is applied. Select 20 distinct negatives per anchor, ranked-first
then corpus-order top-up. All top-up candidates obey the teacher rule; report
rejections and top-up counts. Abort on shortage instead of relaxing the cutoff,
duplicating examples, dropping anchors or shortening training.

Both models train from the untouched base, never from teacher weights. The
historical recipe is unchanged: 32k triplets / 4k steps, batch 8, one epoch,
max512, fp16, triplet margin .1, AdamW lr2e-5, weight decay .01, warmup100,
gradient clipping1, no gradient checkpointing. The runner uses internal slot
C1 for both models; config IDs and mining summaries identify BM25/semantic.
The slot is a storage convention, not a claim of random sampling.

Each model gets its own T4 session. Training runs as a detached remote worker
without a training-duration timeout. The local controller downloads and
SHA-verifies all checkpoint/prediction/metadata outputs before acknowledging,
releasing that runtime and allocating the next. CLI request deadlines do not
terminate the detached trainer. On lost runtime, preserve evidence and pause;
no automatic retraining. A temporary sleep/idle/lid inhibitor protects the
controller until successful completion; permanent power settings are unchanged.

## Interpretation and comparators

Compare to original unfiltered BM25/semantic and the seed-13 Jaccard sweep.
Report matched source, anchors, candidate supplies, training budget and
evaluation splits, plus the changed acceptance/replacement distributions.
This is a two-condition pilot, not a filter-threshold sweep or teacher ablation.
Historical controls require uniform prediction replay before final paper use.
Target-model training budgets match the controls; total pipeline compute does
not. Account for the previously trained teacher and additional corpus scoring,
and disclose its labelled-only negative supervision when interpreting gains.

Teacher rejection is not a verified clone label. C1 can remove useful hard
negatives or retain clones. Reject/accept audits would be needed to claim
contamination reduction. The teacher was trained on benchmark training labels;
there is no independent teacher-training-data control. Validation is reused
for teacher calibration and final-model threshold selection. Original fragment
overlap across splits remains; one seed supplies no training-variance estimate.
No test-driven selection, publication, uploads to HF or Git push is included.

## Execution and monitoring

Local preparation: `tmp/start_meaning_filter.py` (single-use; refuses overwrite).
Preparation state/log: `tmp/meaning_filter_preparation.json` and `.log`.
Teacher transfer/encoding state and verified outputs: `embeded/artifacts/meaning_teacher_v1`.
Frozen input root and campaign state: `embeded/artifacts/meaning_filter_v1`.

```sh
.venv/bin/python -m scripts.meaning_filter_progress
```

The shared runner dispatches by protocol version; completed contamination
experiments retain their frozen source ZIPs and results. Closing a monitor
does not stop the controller. Do not relaunch the single-use preparation script
to resume a running or partially prepared campaign.
