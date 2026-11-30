# Reference-aligned UMAP comparison — 29 November 2026

LATEST SCOPE: all-family generation was stopped at the owner's request.
Only the historical seven-model reference and the original-vs-labelled C1–C3
comparison are selected for paper use; see ../umap_gallery/index.html and its
selection.json. Six cached projections suffice; no further inference is needed.
All other completed artifacts remain exploratory. Do not restart the53-map job.
Older launch details below are historical and superseded by this selection.

Owner preference: retain the historical s-prime reference as the main figure.
The stable main gallery is ../umap_gallery/index.html and displays the original
Image_Graphs/umap_panels.png unchanged. This directory contains supplementary
common-probe maps, not replacements for the historical s-prime experiment.

Owner reported that the earlier gallery did not resemble the supplied
umap_panels.png and asked the assistant to recommend a correction.

Use the same reconstructed s-prime reference probe for every checkpoint,
not different native-dataset samples. This compares representations on a
common input. It does not turn every model into an s-prime-trained model.
The historical image's C1–C6 are s-prime checkpoints; the new families retain
their actual BCB/labelled/corruption/grid/Java250 training identities in titles.
Different weights and numerical execution can still yield different shapes.
No projection setting is tuned to force a visual match.

## Frozen probe and presentation

- 414 unique fragment IDs:23 functionalities ×18 snippets.
- Reconstruct with embeded.visualize.sample_fragment_ids using phase01-v8.
- Same frozen s-prime texts/map/split for every family, with their source hashes.
- tab20 +tab20b colors, sorted functionality IDs, same as reference code.
- Stars for the54 snippets of functionality IDs10/13/14. These identify the
  original s-prime holdout labels, not guaranteed unseen inputs for other models.
- Reference2×4 layout with seven model slots and a functionality legend;
  families with more models span multiple seven-panel boards.
- UMAP0.5.6, cosine, n_neighbors15, min_dist.1, seed20260928, n_jobs1.
- CPUfloat32 original encoder, max512, eval/no-grad. Length-bucket batches4
  only to reduce padding, then restore the exact frozen fragment-ID order.

The original image's raw coordinate/sample receipt is unavailable locally.
This reconstructs its documented sampling method, not a claim of bitwise
historical coordinates. Positions/orientations across fits are arbitrary;
UMAP is illustrative, not evidence of classifier F1 or representation collapse.

## Scope and status

53 panel slots across original7, labelled3, contamination12, grid27, Java2504.
There are52 encoder/probe states: the Java250 untuned slot explicitly reuses
the original untouched base projection because both weights and probe match.
No new training, model download or Colab allocation. Learned C1 filtering
remains excluded by the owner's paper-scope choice.

Run: `.venv/bin/python -m scripts.umap_reference_probe`.
Monitor: same command with `--console`.
Status: status.json. Gallery: index.html. Source/sample/parameter freeze:
samples.json and plan.json. Per-model vectors, coords and hash receipts: models/.
Resume from verified caches under the shared process lock; changing this
script changes the recorded probe-profile hash and requires explicit handling.

Earlier128-fragment outputs are preserved under report/umap_families_seed13
as native_sample_gallery.html, marked superseded. The original index.html
redirects to this corrected gallery. Original worker568707 was terminated
after preserving16 completed panels; no model weights were altered.
New inhibitor576047/worker576052; read-only console576048. Temporary sleep/idle
block only; no permanent power-policy changes. Live status determines progress.

Checks: two focused tests pass for length-order restoration and explicit base
aliasing. Preflight independently checked414 unique IDs,23 groups of18,
54 stars and one base alias. These are not all53 maps completed.
