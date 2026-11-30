# Seed-13 model-weight recovery — 10 November 2026

The original seed-13 metrics remain available, but its checkpoint weights were
not downloaded before the original Colab runtime disappeared. The owner said
"continue" after the explanation that restoring those weights requires three
separate reruns; the assistant announced this interpretation before acting.
`owner_decision_seed13_recovery.json` binds this scope to the unchanged mining
freeze and preserved failed hardness gate.

Scope: L-random, L-BM25 and L-semantic, seed 13 only. This is weight recovery,
not permission to replace original reported metrics or repeat seeds 14/15.
Training implementation, base revision, frozen mining and validation-only
threshold selection remain unchanged. New weights may not yield bit-identical
scores; preserve their own evaluation outputs alongside them.

Dedicated session: `embeded-labelled-seed13-recovery` (Tesla T4).
Remote root: `/content/embeded_labelled_seed13_recovery`.
Local output: `embeded/artifacts/labelled_seed13_recovery_v1/` (Git-ignored).
Each run must download and SHA-256 verify its checkpoint, predictions and
metadata before the next run starts. The detached local supervisor is separate
from the read-only console. Keep this computer awake and online for backups.

```sh
python3 -m scripts.labelled_recovery \
  --out embeded/artifacts/labelled_seed13_recovery_v1 --console
```

The recovery supervisor now validates the exact campaign plan rather than
assuming six outputs, and accepts acknowledgements only for the current run
while it is waiting for backup. All 24 focused local tests passed. The new
bundle SHA-256 is
`344a69507b5899ef0fb8394dae35a81194d691ed9add4abe17d4308e698a2e5c`.
The original metrics archive and completed six-run recovery directory are not
overwritten. No HF upload, demo integration or GitHub publication is included.

Preparation and launch receipts are point-in-time evidence, not a claim that
the three recovery runs have completed. Check the local supervisor status and
backup manifests for actual completion before releasing the runtime.

Launch verified: **10 November 2026, 01:24:55 IST** (9 November 19:54:55 UTC).
See `seed13_recovery_launch.json`. T4 CUDA and 20 remote focused tests passed;
a real 40 MiB chunked download/reassembly/hash check passed before training
launch. Local backup supervisor PID at launch: 1785377; it runs independently
of the console. Initial snapshot confirmed the campaign alive, all six pinned
base files verified and L-random seed 13 selected. This is launch evidence,
not a claim of completed training.
