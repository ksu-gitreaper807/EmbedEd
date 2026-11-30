# Java250: isolated seed-13 problem-similarity pilot

Owner approved three runs on 27 November 2026: Random, BM25 and Semantic at
seed 13 only, preserving the CodeXGLUE training parameters as closely as possible.
This is an additional benchmark, not a replacement or pooled analysis of the
historical BigCloneBench, labelled-only or filter-sweep experiments.

## Unchanged training recipe

The existing `embeded.train` and `embeded.encoder` implementations are reused,
byte-checked against the immutable filter-sweep source bundle before launch.
GraphCodeBERT base revision `2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d` supplies
fresh initial weights for each condition. The encoder is token-only, with
mask-aware mean pooling and L2 normalization, not full data-flow GraphCodeBERT.

| Parameter | Pilot value, same as original training |
|---|---|
| Anchor-positive pairs | 1,600, shared across all conditions |
| Negatives per anchor | 20 distinct different-problem training programs |
| Triplets / steps | 32,000 / 4,000 |
| Batch / epochs | 8 / 1 |
| Token limit / AMP | 512 / fp16 |
| Objective / margin | Cosine triplet hinge / 0.10 |
| Optimizer / LR | AdamW / 0.00002 |
| Weight decay / warmup | 0.01 / 100 steps |
| LR schedule / clip | Original warmup/linear decay / 1.0 |
| Gradient checkpointing | Off |
| Training seed | 13 only; 14 and 15 are not authorized here |

No filter, head skip, InfoNCE, classifier head, extra epochs, or test-driven tuning.
Public names are J-random, J-BM25, J-semantic; internal C1/C2/C3 slots exist only
under the separate `embeded/artifacts/java250_v1` artifact root. C0 is an untuned
evaluation reference, not a fourth training run.

## Data and predeclared differences

Source: IBM's standalone `Project_CodeNet_Java250.tar.gz` at
https://codait-cos-dax.s3.us.cloud-object-storage.appdomain.cloud/dax-project-codenet/1.0.0/Project_CodeNet_Java250.tar.gz

The adapter checks the archive's 14,582,341 bytes, 75,000 unique Java members,
250 problem classes, and 300 submissions per class, then records SHA-256.
It reads Java as text and never executes submissions. Curated benchmark
membership is checked; submissions are not independently rejudged.

- Whole programs replace method fragments. Same problem is the positive label;
  different problem is the negative label. This is not a proof of semantic
  equivalence or a claim of perfect non-clone labels.
- Split seed 20261127 is independent of training seed 13. Problem IDs are
  partitioned into 125 train / 62 validation / 63 test before mining.
- Comment/layout-equivalent duplicates are removed deterministically. All
  cross-problem groups with identical actual 512-token model inputs are also
  excluded before the final freeze, preventing truncated-input leakage and
  indistinguishable cross-problem labels. Whole programs otherwise remain intact.
- Initial outcome-free preflight found 3 normalized duplicates and 170 groups
  of identical model inputs crossing the proposed splits. Its original frozen
  draft remains in `embeded/artifacts/java250_preflight_20261127_v1`. The failed
  repeat download is preserved separately, not silently overwritten.
- BM25 statistics and both miners' candidate corpus use training programs only.
  Both rank the complete different-problem eligible pool, without padding.
  Sparse BM25 postings use the identical historical tokenizer/formula and are
  regression-tested against the existing BM25 implementation.
- Validation and test each contain 20,000 fixed, unique, undirected pairs,
  balanced 50/50; pair manifests are identical across conditions. Therefore
  always-clone F1 is 2/3. Raw F1 must not be equated with the imbalanced BCB task.
- Threshold selection groups tied validation scores before maximizing F1, then
  applies the full-precision threshold unchanged to test. Saved predictions
  support exact replay. Secondary AP@R uses the original global pair-ranking
  implementation, not per-query retrieval MAP@R from external CodeNet papers.
- Hardness statistics are descriptive under this new protocol. The historical
  BCB-specific G1 gate is not repurposed or reported as passed on this dataset.

## Provenance, execution and recovery

`inputs/dataset_freeze.json` freezes local data before any model outcomes.
The remote worker prepares the pinned base and training-only semantic index,
mines all three sets, and freezes their hashes. It then **waits for a complete
hash-verified local input backup before starting training**. Each completed
model also waits for a verified local checkpoint/prediction/metadata backup
before the next condition starts. The untuned reference is evaluated after
the three trained backups. Only after all outputs are retrieved is the T4
released. No model/data publication or Git push is included.

Only one T4 is used, sharing preprocessing but starting each condition in a
fresh process with fresh pinned initial weights. Closing a console does not
stop the detached controller. A temporary sleep/idle/lid inhibitor protects the
local backup controller and remains active on errors until explicitly resolved.
Connection loss pauses supervision after five failures; it never retrains a
lost model automatically. Interrupted weights are not exact optimizer resumes.
Disk checks reserve space for remaining checkpoints and transfer scratch; no
existing user files or prior experiment outputs are deleted to make space.

Read-only progress console:

```sh
.venv/bin/python -m scripts.run_java250_campaign --root embeded/artifacts/java250_v1 --console
```

Actual state, not launch assumptions, is in `campaign_status.json` beside
`controller.log`, `launch_receipt.json`, input freezes and eventual results.
No claim about relative strategy performance is made before these runs finish.
