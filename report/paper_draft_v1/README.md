# Revised IEEE draft: original experiment first — 29 November 2026

Paper updated with the completed UMAP comparisons. Current manuscript is12
pages, retaining the historical s-prime reference and adding eligibility_umap
(original-vs-labelled Random/BM25/Semantic, seed13) plus java250_umap (untuned
and all3 strategies, native problem-labelled programs). Compact paper layouts
preserve verified cached coordinates; generator scripts/layout_manuscript_umaps.py.
Methods specify sample/reducer/inference settings; captions/text distinguish
the transfer probe from native Java250 and limit qualitative interpretation.
Provenance: fresh_umap_provenance.json; main_paper_evidence.json updated.
The portable source ZIP includes both new figure PDFs and provenance.
Recompile using the existing local font tree and inspect the new figure pages.
No new training/model scores/thresholds changed. Latest scope overrides older
pending/all-family descriptions below.

Java250 scope update: owner explicitly requested its UMAPs as well. Add only
untuned/Random/BM25/Semantic on a shared native Java250128-program probe,
four training and four held-out test problems; colours are problem IDs and
stars identify test problems. Separate output report/umap_java250_seed13;
paper gallery report/umap_gallery/index.html. These do not use the s-prime
probe. Contamination/grid/learned-filter UMAP exclusions remain in effect.

Latest UMAP scope: owner narrowed generation to paper-relevant comparisons.
Keep the historical C0–C6 s-prime reference as main figure. Supplement only
with matched original-vs-labelled C1/C2/C3 seed13 maps from verified caches:
report/umap_gallery/index.html. The53-map worker is stopped; no additional
inference is required. Contamination, grid and Java250 UMAPs are omitted;
their F1 curves/heatmaps/tables remain the direct evidence. Older all-family
generation notes below are superseded. No appearance-based selection.

Current UMAP correction: the128-fragment native-dataset gallery did not match
the owner's reference and was stopped with16 panels preserved. Owner chose
the assistant's recommendation: shared reconstructed s-prime414-fragment
probe across all families, original23 colors/star markers/reference2x4 layout.
New running job is report/umap_reference_probe_seed13 (53 slots/52 encoders),
not the superseded native gallery. Old gallery link redirects to it. Titles
retain training-family identities, so new shapes are not expected to duplicate
the old s-prime-trained checkpoints. Main text now recommends common probes;
the historical UMAP figure remains explicitly historical. See the new job's
README/status rather than older progress descriptions below.

Latest UMAP request: owner selected all experiment families. The paper now
includes a legible raster re-layout of Image_Graphs/umap_panels.png, covering
all seven historical s-prime seed13 models. The displayed six trained
fingerprints match release metadata; historical coordinates/sample IDs are
unavailable, so the paper labels it illustrative, not fresh or quantitative.
Fresh UMAP generation is running separately under report/umap_families_seed13:
53 seed13 panels across original, labelled, corruption, filter-grid and Java250
families, with fixed per-dataset samples and saved embedding/coordinate caches.
Do not infer completion from this note; read its status.json/index.html.

Latest diagnostics: owner asked whether TP/FP/FN/TN swings across seeds mean
the models cannot learn. Added seed_behavior and threshold_sensitivity vector
figures to the original-result diagnosis. Build these after the base evidence
script with `.venv/bin/python -m scripts.analyse_original_seed_variation`.
This verifies pinned NPZ/metric hashes for original C1--C3 seeds13--15, replays
counts and records full results in seed_variation.json/SEED_DIAGNOSTICS.md.
C2_13 one float32 upward threshold step flips117527 decisions (28.29%);
C2_15 is unsaturated but still poor. These observations establish neither
representation collapse nor a sole cause. Source predictions/thresholds are
unchanged. The diagnostic source hashes extend main_paper_evidence.json.

Latest scope decision: owner excluded the learned C1 filter. Removed its
section, table, abstract/introduction/method/discussion/conclusion claims and
teacher-specific future work from the main manuscript. Original results and
exploratory notes remain under report/meaning_filter_v1 and the experiment
artifact roots. The previous source package is preserved as
paper/latex/negative_construction_draft_with_learned_filter.zip.
The current portable paper package excludes learned_filter.tex and uses
main_paper_evidence.json, which omits the excluded experiment's claims/sources.
Older descriptions below record previous revisions, not the current scope.

Revised to eight pages following the owner's request to restore the first
experiment as the central point. Title: "When Harder Negatives Hurt:
Investigating Java Clone Detection". Abstract/introduction/early results and
conclusion now start with recorded expectations and the C0--C3 outcome;
later work investigates that failed expectation. Monotone improvement, flat
and inverted-U alternatives are attributed to FINAL_SPEC.md rather than
invented numerical targets or universal literature predictions.

New Matplotlib figures: original_results (initial F1 and first filter response),
original_diagnostics (historical hardness, prediction fractions, AI-review
rates with Wilson intervals), and original_generalisation (seen/unseen).
Hardness probe is explicitly historical/1,000 anchors; review differences
and the separate 16k-triplet s-prime fine-tuning protocol are disclosed.
The previous six-page PDF and portable ZIP are preserved as *_v1.*.

Main source: `paper/negative_construction_draft.tex`.
Compiled PDF: `paper/compiled/negative_construction_draft.pdf`.
Historical `paper/paper.tex` and `paper/compiled/paper.pdf` are preserved.
Six author/affiliation slots remain blank as requested.

The argument follows the original mining gap through explicit eligibility,
controlled corruption, the filter sweep, functionality/Java250 transfer and
the learned-filter pilot. Every experiment states its purpose, observed result,
remaining ambiguity and connection to the next test. Table I summarizes the
chain. The conclusion is about sensitivity to negative construction under
this recipe, not a new encoder or universal mining ranking.

Tables/Matplotlib plots are generated by:

```sh
.venv/bin/python -m scripts.build_paper_draft_evidence
```

`evidence.json` records per-seed results and SHA-256 hashes for 34 evidence
files, including historical tables, calibration, campaign states and protocols.
Generation uses saved metric precision; it does not independently replay every
checkpoint. The draft discloses that uniform prediction replay remains a
release task. The learned-filter Semantic attempts (.8821/.8545) are incomplete,
not pooled or selected; verified BM25 is .8850. The teacher-alone comparator
is .8950, so no gain over deploying the existing teacher is established.
Java250 reports the complete .8526 replacement and explicitly discloses the
earlier lost .7669 attempt.

Build from `paper/` with pdflatex twice. This host requires the existing isolated
font tree, `tmp/pdfs/ieee/texmf`, set as TEXMFHOME; no new TeX installation or
margin/font substitution was made. The portable ZIP under paper/latex/ includes
the unchanged IEEE class, source, author slots, generated tables and vector
figures. It needs a normal TeX installation and no model/data download.

Related work presently cites primary GraphCodeBERT/CodeXGLUE implementations,
contrastive false-negative/hard-negative papers, unseen-functionality research
and CodeNet. This is a focused initial context, not a completed systematic
novelty review. Before submission, select a venue and check page limits,
anonymization/authorship requirements, citation metadata and wider related work.

See NEXT_EXPERIMENTS.md for ranked proposals. No new training was launched
while drafting. Priority is reproducibility and the teacher-alone comparison,
then a blinded accepted/rejected audit and matched random-rejection control.
