# Missing Java250 Semantic checkpoint: approved recovery

Owner requested "rerun the missing Semantic checkpoint". Exactly one fresh
training run is allowed: C3 / J-semantic, seed13. Original Random/BM25 weights,
scores and metadata are retained and hash-verified; they must not retrain.
Original observed Semantic F1 .7669 and its lost-checkpoint manifest remain
in the old root, not overwritten by this replacement's result.

New root: `embeded/artifacts/java250_semantic13_recovery_v1`.
Original root: `embeded/artifacts/java250_v1`.
Prepared inputs are copied from the original verified local input backup.
Dataset and mining freeze hashes must match; no new split, pair sampling,
semantic encoding or negative mining is allowed. The old training recipe and
pinned base model remain unchanged. This is a fresh run, not an optimizer-state
resume or reconstruction of the missing weights.

`recovery_scope.json` is source-bundled and enforces Semantic-only/seed13 on
the worker. It binds mining/data freezes and both preserved completed runs.
The old campaign path remains compatible when no recovery scope exists.
22 focused tests passed, including refusal of other conditions or seeds and
hash-bound chunked recovery uploads. The first recovery attempt failed before
training while uploading the 122 MiB source/input bundle; the unused VM was
released. That source ZIP and state are preserved in the recovery root's
`resume_history`. The retry uploads 32 MiB parts and verifies their hashes and
the assembled archive before executing it. This changes transport only.

The existing local backup controller verifies Semantic's checkpoint, scores
and metadata before acknowledgment. The originally pending untuned-reference
evaluation follows the verified Semantic backup; it is not another trained
model. Release the T4 only after all outputs have been downloaded. Local
sleep/lid inhibition protects the controller; permanent power settings remain
unchanged. Do not treat an upload/allocation receipt as proof of training.

Launcher: `tmp/start_java250_semantic_recovery.py`.
Live state/receipts: new root's `campaign_status.json`, `controller.log`,
`launch_receipt.json`; source and previous-run evidence are preserved there.

```sh
.venv/bin/python -m scripts.run_java250_campaign --root embeded/artifacts/java250_semantic13_recovery_v1 --console
```

No seeds14/15, model tuning, paper edits, Git push or HF publication included.
