# Why these maps differ from the supplied image

The attached file is byte-identical to Image_Graphs/umap_panels.png.
Its six trained fingerprints match the released s-prime seed13 checkpoints.
It uses a 414-fragment functionality sample (23 ×18), functionality colours,
and star markers for IDs10/13/14. The compatible sample can be reconstructed
from the frozen fragment-function map and phase01-v8 sampling implementation;
raw historical projection coordinates are not available locally.

The new batch used 128-fragment samples per native dataset: eight direct
positive-anchor neighborhoods for BCB and eight problem IDs for Java250.
It also loaded different checkpoints than the historical s-prime models.
Changing sample, labels and weights changes UMAP structure, even with the
same reducer settings. This mismatch is not evidence of new learning failure.

Batch paused at16/53 panels, caches retained. A choice is pending between
using the shared s-prime reference probe for all model families (transfer
visualization, not native-dataset performance), and keeping native samples
while changing presentation only. The meaning of held-out markers must be
qualified for checkpoints not trained on the s-prime split. Do not force
clusters to look alike by adjusting projection settings after seeing results.
