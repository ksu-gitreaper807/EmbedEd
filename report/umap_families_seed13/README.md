# UMAP maps across all included experiment families

Requested 29 November 2026. CPU inference only: no training, no checkpoint
changes, no Colab allocations or uploads. Seed13 is used consistently across
families; this does not mean every optimizer seed is projected.

Fresh plan: 53 panels, comprising original C0–C6 (7), labelled-only (3),
controlled contamination (12), filter grid (27), Java250 including base (4).
All required local checkpoints exist. Learned C1 filtering stays excluded
under the owner's prior paper-scope decision. The original s-prime seven-panel
image is included separately in the paper as a historical illustration;
its six trained fingerprints match pinned release metadata. Its unavailable
raw coordinates are not fabricated or relabelled as a fresh generation.

For new panels, BCB uses the same 128 fragments for every BCB-family model:
eight disjoint direct-positive anchor neighborhoods, 16 fragments each. Colors
mean those neighborhoods, not global functionality classes. Java250 uses a
separate 128-program sample, eight problems ×16, half training and half test
problem identities. Colors are problem IDs; stars indicate held-out problems.
All IDs/text/source hashes are frozen in samples.json before first inference.
Do not compare absolute cluster positions across datasets or independent fits.

Encoding uses the existing mean-pooled normalized 768-dimensional encoder,
max512, CPU float32, four torch threads, eval/no-grad. Checkpoints and base
assets are hash-verified before use. Embeddings and per-panel receipts persist
under models/. UMAP uses project-pinned0.5.6, cosine metric, n_neighbors15,
min_dist0.1, reducer seed20260928 and n_jobs1. Each projection saves coordinates,
fragment IDs, embedding/projection hashes and the parameters.

`scripts/umap_experiment_families.py` runs under a single-process lock and
resumes from verified embedding caches. Missing panels are visibly marked
pending. Do not treat a launch receipt as completed maps. The main live state
is status.json, logs are controller.log, and the gallery is index.html.
Family boards update incrementally. Gallery pages have nine panels at most,
so the 27-grid configuration is split across three boards.

```sh
.venv/bin/python -m scripts.umap_experiment_families
```

A temporary sleep/idle inhibitor protects this local inference job, released
when the process exits. Permanent power settings are unchanged. The first
run may take hours across51 checkpointed encoders plus two base panels; no
completion time is assumed from the plan. Closing a viewer does not stop it.

UMAP is a qualitative nonlinear projection. It may visually spread a nearly
collapsed cloud or distort global distances. It is not evidence of F1,
contamination or representation collapse. Keep the original precision/recall,
prediction-count and numerical-sensitivity diagnostics as the quantitative
evidence. Full per-seed NPZ replay lives in report/paper_draft_v1/SEED_DIAGNOSTICS.md.
