# Single remaining model recovery — 10 November 2026

Eight labelled-only model checkpoints are saved locally: all six seed-14/15
recovery models plus L-random and L-BM25 at seed 13. The seed-13 recovery
runtime subsequently disappeared. Its last available semantic snapshot was
step 1,575/4,000, not a completion result. No final semantic checkpoint was
retrieved. The exact runtime termination cause is unknown.

The owner requested "recover it". Only L-semantic seed 13 (internal isolated
slot C3) is authorized for this fresh run. Existing weights and all original
metrics remain untouched. `owner_decision_semantic13_recovery.json` binds the
single-run scope to the unchanged input freeze and preserved failed hardness
measurement. It is not permission to change the model or training recipe.

Session: `embeded-labelled-semantic13`, Tesla T4.
Remote root: `/content/embeded_labelled_semantic13_recovery`.
Local root: `embeded/artifacts/labelled_semantic13_recovery_v1/` (Git-ignored).
The old, identity-checked local supervisor for the missing session was stopped;
no saved output files were removed or overwritten.

The runner's new `--conditions C3 --seeds 13` selection is checked before base
download/training and cannot authorize other conditions under this decision.
Mandatory local backups include checkpoint weights, predictions, metrics and
configuration with per-file SHA-256 verification. Large files transfer in
bounded chunks. The independent local supervisor will request release of only
this dedicated runtime after its entire one-run plan has verified backups.
Failed backup or verification cannot trigger runtime release.

Keep this computer awake and online for local downloads. Closing the console
does not stop training or the supervisor. Colab can still reclaim an in-progress
runtime; the original checkpoint format does not support exact mid-run resume.
Do not claim the lost original model's bytes or scores were recovered exactly.

```sh
python3 -m scripts.labelled_recovery \
  --out embeded/artifacts/labelled_semantic13_recovery_v1 --console
```

Validation: 26 focused local tests passed, including selecting only C3/13 and
requesting runtime release only after verified local backup. Bundle SHA-256:
`5702d921720296dc7424cc7b0ce2ef994522e4e96f7167628bfea7cd48d4800d`.
Launch receipts and local backup acknowledgements, not this plan, establish
actual execution and completion. No HF publication or GitHub push is included.

Launch receipt: `semantic13_recovery_launch.json`, **10 November 2026 at
10:00:31 IST (04:30:31 UTC)**. All 22 remote focused tests and the T4 CUDA
probe passed. The real 40 MiB chunked transfer/reassembly/hash test passed
before launch. Local supervisor PID at launch: 1827614. A live snapshot
confirmed exactly one planned run (C3/13), all pinned base assets verified
and the remote campaign alive. The read-only console was reopened. These
are launch checks; completed recovery requires the final model's local
backup manifest and acknowledgement.
