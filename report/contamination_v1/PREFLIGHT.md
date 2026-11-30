# Controlled contamination preflight — 27 November 2026

Owner requested continuation with four negative-slot corruption levels (0%,
10%, 20%, 40%) and training seeds 13–15: twelve runs. No GPU allocated or
training started during this preflight. This is the original BCB/CodeXGLUE
task, separate from the unfinished Java250 checkpoint recovery.

Pinned labelled-only input hashes verified for train/valid/test pairs,
original Random triples and protocol. Original stream: 1,600 anchors;
explicit conflict-free label-0 pool minimum: 68 partners. Clone-injection
candidates are direct symmetric training-label-1 partners, excluding self,
the paired positive, explicit label-0 conflicts, and test candidate IDs.
No transitive or AI-inferred positive labels are used.

Seven anchors cannot supply eight distinct eligible clone negatives:

| Anchor | Paired positive | Eligible other clones |
|---:|---:|---:|
| 5723 | 2590 | 5 |
| 1965 | 3561 | 6 |
| 6718 | 3629 | 6 |
| 2385 | 2862 | 7 |
| 6847 | 80 | 1 |
| 1908 | 5717 | 6 |
| 780 | 5299 | 0 |

There are 2,566 eligible unused training-corpus anchors with at least 20
explicit non-clones and at least 9 conflict-free training-corpus positives.
Proposed, not implemented: replace the seven shortfall anchors deterministically
in every dose/seed; freeze the revised common 1,600-anchor stream and rerun
its 0% control. Do not silently reuse old control metrics/checkpoints.
Alternative: keep original anchors and redistribute corruption globally;
this would no longer give exactly 0/2/4/8 contaminated slots per anchor.

Workspace free space measured at 2.58 GiB. Twelve approximately 475.6 MiB
checkpoints need 5.57 GiB before transfer scratch, inputs and reserve.
Mounted partition `/run/media/kushal/64FA4132FA410232` has about 340 GiB free.
Owner choice needed: use a dedicated new backup directory there, or make
at least approximately 8 GiB available in the workspace. No existing data
was deleted and no files were written to that mounted partition.

Await confirmation of anchor-design adjustment and backup destination before
building/finalizing inputs or starting the twelve-run GPU campaign. Keep the
original training recipe and frozen validation/test pairs unchanged. Track
similarity/hardness changes; label corruption alone does not explain all
historical mined-negative failures.
