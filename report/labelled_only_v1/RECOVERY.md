# Labelled-only output recovery — 8 November 2026

The original seed-14/15 campaign finished according to the owner, but its Colab
runtime disappeared before outputs were collected. Closing the read-only console
did not stop training. CLI checks later showed no active runtime. The exact
termination cause is unknown; do not attribute it to the owner's console action.

Retained evidence: all seed-13 metrics in `seed13_completed_evidence.zip`,
L-random seed-14 evaluation JSON, and point-in-time observations of the other
seed-14 F1 scores. No seed-15 metrics or new checkpoint weights were retrieved.
Historical Phase 6 checkpoint files are not the missing labelled-only models.

The owner authorized recovery reruns. The six runs (seeds 14 and 15, each
L-random / L-BM25 / L-semantic) use a fresh root and the same frozen inputs,
base revision and training recipe. The seed-13 metrics are not replaced or
rerun; its missing weights are not recovered by this six-run campaign.
Fresh execution is not exact recovery of the original missing bytes. Preserve
the original downloaded seed-14 metric and identify new results as reruns.

## Backup gate

`scripts/run_labelled_campaign.py --require-local-backup` freezes a completed
run's output hashes and waits. A detached local `scripts/labelled_recovery.py`
process downloads metrics, configuration, predictions and checkpoint weights.
Large files are split into 32 MiB pieces and checked both individually and
after assembly. Only a matching manifest-hash acknowledgement releases the
next run. The optional console only reads local status; closing it affects
neither training nor the detached backup supervisor. Original campaign mode
is unchanged when this new flag is absent.

The computer must stay awake, online and have free disk space. If the local
supervisor cannot download/verify outputs, the remote campaign waits after the
current run rather than continue. This reduces loss of completed runs but
cannot preserve an in-progress run if Colab reclaims its runtime. The historical
checkpoint format does not support exact optimizer-state resume.

Session: `embeded-labelled-recovery`, Tesla T4.
Remote source root: `/content/embeded_labelled_recovery`.
Local outputs: `embeded/artifacts/labelled_recovery_v1/` (Git-ignored).
Local state: `supervisor_status.json`, backed-up runs: `runs/C1_14` etc.

```sh
python3 -m scripts.labelled_recovery \
  --out embeded/artifacts/labelled_recovery_v1 --console
```

Validation: 21 local focused tests passed, including corruption rejection,
chunk reassembly and the backup-before-next-training sequence. The prepared
remote source bundle passed 16 focused tests and its T4 CUDA tensor probe.
The bundle SHA-256 is
`896b4d672e82e8aeed570755bc1322dca83e7245c789f56e6ba4694a328e62dd`.
It preserves the original training implementation and mining freeze, adding
only orchestration, transfer logic and an explicit recovery owner decision.

The real **40 MiB transfer probe passed** before training launch: a chunked
test checkpoint and companion metadata were downloaded, reassembled and
verified locally. This was explicitly a transport test, not model evidence.
The recovery campaign launched at **2026-11-08 13:55:01 UTC (19:25:01 IST)**;
see `recovery_launch.json`. The independent local supervisor PID at launch
was 1443864. A live snapshot confirmed the campaign process alive, all six
pinned base files verified and L-random seed 14 selected as the first run.
These are launch checks, not evidence of completed recovery training.

Do not release the runtime until all six runs are locally verified. No HF
publication, new settings, contamination experiment, seed-13 retraining or
historical-results replacement is included in this recovery.
