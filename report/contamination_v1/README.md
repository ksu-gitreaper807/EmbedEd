# Controlled false-negative contamination: 12-run campaign

Owner authorized launch with "start training" after reviewing the seven-anchor
shortfall and available workspace storage. Separate experiment:
`embeded/artifacts/contamination_v1`; no historical BCB, labelled-only, sweep,
or Java250 results are overwritten. Java250 Semantic recovery is not included.

## Fixed design

| Dose | Known-clone negative slots / anchor | Total known-clone slots / run |
|---|---:|---:|
| 0% | 0 / 20 | 0 / 32,000 |
| 10% | 2 / 20 | 3,200 / 32,000 |
| 20% | 4 / 20 | 6,400 / 32,000 |
| 40% | 8 / 20 | 12,800 / 32,000 |

Four input sets, each trained at seeds 13, 14 and 15. Order: all four doses at
seed 13, then seed 14, then seed 15. All twelve runs are fresh; historical
L-random scores are not substituted for the new 0% control.

The seven shortfall anchor-positive pairs from PREFLIGHT.md are replaced in
every condition with the first eligible unused training-corpus anchors in
ascending ID order, using their smallest eligible positive partner. The frozen
protocol records old/new pairs. The other 1,593 pairs are retained. Every dose
shares the same revised 1,600 anchors and positives.

Clean negatives are explicit symmetric training-label-0 partners, excluding
self, known-positive conflicts and test candidate IDs. Injected clones are
direct symmetric training-label-1 partners, excluding self, the paired positive,
label-0 conflicts and test candidate IDs. No transitive or AI-inferred labels,
unlabelled padding, paired-positive reuse or repeated negatives are permitted.

One RNG seeded 13 draws each clean baseline, eight clone partners and eight
negative-slot positions. Substitutions are nested: the first 2/4/8 selected
positions receive the first 2/4/8 clone partners. Previously corrupted slots and
all untouched clean negatives remain identical across doses. The entire
realization is fixed across training seeds: seed variation measures optimizer
variation, not independent corruption draws.

## Preserved recipe and evaluation

Unmodified historical trainer, encoder and settings are byte-checked against
the immutable filter-sweep source ZIP. Pinned GraphCodeBERT base revision
`2b0488a7bb0eefc7041f1bb2cad1ab26b0da269d`, token-only, mean pooled and
L2 normalized. Same 32k triplets, 4000 steps, batch8, one epoch, max512, fp16,
cosine triplet hinge margin .1, AdamW lr2e-5, wd.01, warmup100, original linear
decay, gradient clip1, no gradient checkpointing. Each run starts fresh.

Original frozen fragments and train/validation/test pairs remain unchanged.
Only the training-negative slots differ across doses. Each run selects a
tie-safe maximum-F1 validation threshold and applies it unchanged to test.
Predictions and full-precision thresholds are saved for replay. All four doses
are predeclared; test metrics do not select a dose. Secondary AP@R retains the
original global pair-ranking definition, not per-query retrieval MAP@R.

Prior cross-split anchor/positive overlap and imperfect benchmark labels remain
limitations. Negative-candidate exclusions do not eliminate original overlap.
Replacing label-0 partners with label-1 partners changes similarity/difficulty
as well as labels. `hardness_diagnostics.json` records this: base mean negative
cosine rises from about .95920 at 0% to .96177 at 40%. Do not interpret this as
isolating contamination from hardness or explaining every mined-negative failure.
This is not a BCB hardness-separation experiment; the old G1 gate is not claimed
as a measurement or pass for the dose intervention.

Input freeze SHA-256:
`1306149318111ac5a98af61eaf23a9a46d76339c31b143b2ca5bbe2ce902ad36`.
Source input identities derive from pinned labelled-only data; shared-file
hashes and source freeze are recorded in `protocol.json`. Forty-six focused
tests passed before launch, including exact/nested dose construction, split and
label conflicts, recipe identity, seed14 threshold replay, and every-model
backup-before-next-allocation behavior.

## Durable execution

One dedicated T4 per run; completed weights, scores and metadata must be
downloaded and SHA-256 verified before acknowledgment, runtime release and next
allocation. A failed/lost run never retrains automatically. No partial
weight-only checkpoint is treated as exact optimizer continuation. Transfer
uses the existing 32 MiB chunk protocol. Disk checks reserve all remaining
weights plus transfer scratch and a 1 GiB margin; no existing outputs are
deleted for space. Workspace had about 49 GiB available at preparation.

The controller is detached; a separate temporary sleep/idle/lid inhibitor
persists through recoverable failures until explicitly released. No permanent
power settings changed. No sleep-after-current request, external backup path,
HF upload, Git push or paper update is included in this campaign.

```sh
.venv/bin/python -m scripts.run_contamination_campaign --root embeded/artifacts/contamination_v1 --console
```

Read-only console; closing it does not stop training. Current status and
receipts are beside `controller.log` in the artifact root. `results.json` is
written only after all twelve complete backups pass final verification. A
launch receipt is not evidence that model training has begun or finished.
