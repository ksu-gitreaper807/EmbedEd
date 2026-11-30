# Java250 paper comparison

Completed 29 November 2026: all four models, all embedding/projection hashes
and fragment orders verified. Sampled texts/problem labels/split flags checked
against frozen input data; training/test problem identities are disjoint.
See verification.json. Worker exited and its temporary sleep block released.

Owner explicitly added Java250 to the narrowed UMAP scope. Generate only the
untuned base and Random/BM25/Semantic seed-13 checkpoints, not the full campaign.
Use the frozen native Java250 sample (128 programs; eight problems ×16; four
training and four unseen test problems), rather than the s-prime transfer probe.
The old common-probe java250_1.png had pending panels and is not this result.

Colours identify problem IDs; stars mark test problems disjoint from training
problems. Problem identity is a dataset label, not proof of semantic equivalence.
All models receive identical inputs and reducer settings; independent UMAP
orientations/distances are not comparable. No selection by visual separation.
Use F1 to assess detection performance; these maps are illustrative.

Generator: scripts/umap_java250_paper.py. Inference only, existing local model
files, CPU float32/max512. No training, network downloads or Colab allocation.
Status: status.json; frozen sample/plan: samples.json and plan.json; verified
vectors/coordinates/receipts: models/. Per-model caches are resumable. The
paper gallery ../umap_gallery/index.html displays the incremental PNG/PDF.
