# Semantic seed-13 checkpoint recovery — 28 November 2026

Both original meaning-filter models finished training:

- BM25 seed13 test F1 .8850; all outputs/checkpoint hash-verified locally.
- Semantic seed13 observed test F1 .8821; checkpoint transfer stopped after
  288/475.6 MiB (9/15 verified chunks). This is an observation, not a complete
  locally reproducible model release.

On owner continuation, direct snapshot failed and two Colab server session
checks reported no active assignments. The remaining Semantic checkpoint
cannot be recovered from its partial bytes. No weights are reconstructed or
substituted. The original root and partial outputs remain unchanged:
`embeded/artifacts/meaning_filter_v1`.

To finish the authorized two-model experiment, continue in a separate root:
`embeded/artifacts/meaning_filter_semantic13_recovery_v1`.
This is one fresh Semantic seed13 run, not an optimizer-state resume.
The original full BM25 backup is copied and reverified, never retrained.
The replacement's metric must remain distinct from the old .8821 observation;
do not average them as independent training seeds or select the better result.

All frozen input bytes are copied unchanged, including the teacher embeddings,
validation cutoff .7219855785369873, mined triplets, anchor stream, shared data
and original training recipe. No teacher scoring, re-mining or tuning occurs.
Input freeze SHA-256:
`a940439586292157c444600a987b2c03724aaf78a6fe33ed7832bed4c46de9f2`.

Recovery scope is enforced locally before allocation and remotely before
preparation/training: only semantic_c1filter_seed13 may train, and the freeze
and preserved BM25 manifest must match. Fifty-one focused tests pass,
including both new scope guards and legacy campaign/backup behavior.

Launcher: `tmp/recover_meaning_semantic.py` (single-use, refuses overwrite).
Controller306317, sleep/lid inhibitor306311. The obsolete original watcher was
explicitly released only after the new guard started. Launch receipt records
two total result slots, one adopted backup and exactly one new training run.
Inspect the live state rather than assuming an allocation means training.
Live check28Nov16:46:10 UTC /22:16:10 IST confirmed the recovery worker alive
at75/4000 optimizer steps, loss .0677, after successful source/scope/runtime
checks and GPU probe. This is actual training, not only an allocation receipt.

```sh
.venv/bin/python -m scripts.meaning_filter_progress \
  --root embeded/artifacts/meaning_filter_semantic13_recovery_v1
```

Full checkpoint/prediction/metadata backup and SHA verification still precede
remote acknowledgment and T4 release. No other seeds, classifier, InfoNCE,
Git/HF publication or other training is included.
