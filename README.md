# Java code clone detection — BigCloneBench / GraphCodeBERT

**Current results (2 December 2026):** all 30 new contamination and Java250
training runs are verified. Three-seed results, the recovered Semantic
meaning-filter result, and the paused replay status are in the
[seed-extension report](report/paper_replay_v1/README.md).

**Working manuscript (30 November 2026 snapshot):** the expanded
[12-page IEEE working paper](paper/compiled/negative_construction_draft.pdf)
investigates the original hard-negative failure through labelled-only mining,
controlled clone injection, the 27-setting filter sweep and Java250.
Its [portable LaTeX package](paper/latex/negative_construction_draft.zip) includes
the original s′ UMAP reference plus the completed eligibility and native
Java250 comparisons. See the [paper evidence](report/paper_draft_v1/README.md),
[selected UMAP gallery](report/umap_gallery/index.html) and [handoff](HANDOFF.md).
The learned C1 filter remains exploratory and excluded from the manuscript.
The earlier Phase 5 paper and release receipts below are preserved historical
deliverables; the expanded paper is a working draft, not a submitted paper.

**Local Phase 5 release candidate (24 October 2026):** see the current
[completion receipt](artifacts/releases/phase5/closure.json), [release directory](artifacts/releases/phase5/README.md), reconciled
[project report](PROJECT_REPORT.md), [generated results](report/final/tables.md),
[Phase 5 workflow](PHASE5_PLAN.md) and [current handoff](HANDOFF.md).
Primary results use seeds 13–15; the six-seed extension is separate. Audits are
agent/AI review, not independent human validation. The seven-model Colab webpage
is now implemented as [Phase 6](PHASE6_PLAN.md), authorized 25 October 2026;
see its [launch guide](demo/PHASE6_README.md). It is a private temporary demo,
not public hosting or new experimental evidence.
The same webpage can also run entirely on this computer: follow the
[local NVIDIA setup](demo/PHASE6_README.md#local-nvidia-gpu-setup), then run
`bash scripts/run_demo_local.sh` and open `http://127.0.0.1:7860`.
The owner authorized publishing this checkout to GitHub `main` on 26 October
2026. This does not authorize an HF upload, public demo hosting or paper
submission. Six paper author slots remain blank intentionally; the earlier
closure receipts and release ZIPs remain historical records.

## Deliverables

Generated outputs are organized beside their owning sources or under versioned
release directories. The old `output/` paths are compatibility symlinks so
historical hash-bound receipts, notebook instructions and build commands still
work without modifying the original artifacts.

| Deliverable | Location |
|---|---|
| Current 12-page IEEE working paper | [paper/compiled/negative_construction_draft.pdf](paper/compiled/negative_construction_draft.pdf) |
| Current portable LaTeX source | [paper/latex/negative_construction_draft.zip](paper/latex/negative_construction_draft.zip) |
| Selected UMAP comparisons | [report/umap_gallery/](report/umap_gallery/) |
| Historical five-page IEEE paper | [paper/compiled/paper.pdf](paper/compiled/paper.pdf) |
| Historical portable LaTeX source | [paper/latex/EmbedEd_IEEE_conference_source.zip](paper/latex/EmbedEd_IEEE_conference_source.zip) |
| Matplotlib figures and image ZIP | [report/figures/](report/figures/) |
| Phase 5 release and verification evidence | [artifacts/releases/phase5/](artifacts/releases/phase5/) |
| Phase 6 source/release ZIPs and demo evidence | [artifacts/releases/phase6/](artifacts/releases/phase6/) |
| Final numerical tables | [report/final/tables.md](report/final/tables.md) |
| New three-seed contamination and Java250 results | [report/paper_replay_v1/](report/paper_replay_v1/README.md) |

See [the output index](output/README.md) and
[the relocation manifest](report/output_relocation.json) for the byte-preserving
mapping. Verify it with `python -m scripts.verify_output_layout`.

**The project in this repository.** Domain-specific contrastive embeddings for code similarity:
compare negative-sampling strategies on Java clone pairs from BigCloneBench, fine-tuning
GraphCodeBERT as the encoder. Everything this repository used to hold around it is archived under
`junk/` — see [Repository layout](#repository-layout).

| | |
|---|---|
| Domain | Java code clone detection |
| Corpus | ~8,063 unique Java fragments — 9,126-line `data.jsonl` (BigCloneBench via CodeXGLUE) |
| Base model | `microsoft/graphcodebert-base` (768-d) |
| Framing | Pair classification (F1) + MAP@R |
| Independent variable | How negatives are selected: random / BM25 / semantic |
| Extra test | **Generalisation to unseen functionality** |

**The question:** does negative-sampling strategy matter **for generalisation**? Not just F1 on a
fixed benchmark — whether the strategy changes how big the drop is on functionality the model
never trained on. There is a published baseline for the drop itself (Kitsios et al., ASE 2025:
up to 48%, average 31%), and no published answer for the strategy question.

---

## Documents

| File | What it is | Read it when |
|---|---|---|
| [`FINAL_SPEC.md`](FINAL_SPEC.md) | The specification, with verified dataset facts and eight corrections folded in | **Start here.** Before week 1 |
| [`IMPLEMENTATION_PLAN.md`](IMPLEMENTATION_PLAN.md) | The engineering plan: phases, modules, gates, run matrix, and the deck-vs-spec fixes | After the spec, before writing code |
| [`SCOPE.md`](SCOPE.md) | MUST / SHOULD / optional / out of scope, anti-scope-creep rules, stop condition, fallback | Before week 1; again in week 3 |
| [`GROUND_TRUTH.md`](GROUND_TRUTH.md) | BigCloneBench's documented ground-truth defects, and what this project does about them | Before week 1, and again before writing the limitations section |
| [`appendix.md`](appendix.md) | Plain-language glossary of the project's terminology, with one end-to-end Java example | When a term in the specification or code is unfamiliar |
| [`CLOUD.md`](CLOUD.md) | GPU consolidation runbook: what runs locally (CPU-only) vs the Colab T4, session budget, resume protocol | Before attaching a GPU |
| [`PROGRESS.md`](PROGRESS.md) | Running log: what has been measured, what was inferred from it, what is frozen and what is still open | Whenever you resume work |

For the code phases: `bash scripts/run_all.sh` drives Phase 0/1; the GPU/real-data steps run
in [`notebooks/Phase0_Phase1_Colab.ipynb`](notebooks/Phase0_Phase1_Colab.ipynb) — GPU
consolidation (what stays CPU-only local vs the Colab T4, session budget, resume protocol) is
in [`CLOUD.md`](CLOUD.md); collaboration and sharing rules for the notebook, including the
Hugging Face artifact checkpoint flow that replaces the old Drive mount, are in [`COLAB.md`](COLAB.md).

---

## The eight corrections, in one place

Numbered as in [`FINAL_SPEC.md`](FINAL_SPEC.md).

| # | The correction |
|---|---|
| 1 | "~8 million clone pairs" describes BigCloneBench, **not** the CodeXGLUE file you download, which is 9,126 lines / 8,063 unique fragments and 901,028 / 415,416 / 415,416 pairs |
| 2 | The CodeXGLUE version has **no functionality column**, so the generalisation test needs data from outside it (use Kitsios et al.'s released BCB s′) |
| 3 | GraphCodeBERT's **data-flow signal does not survive a default `sentence-transformers` load** — pick a loading option and state it honestly |
| 4 | Do not assume `Random < BM25 < Semantic` in difficulty — **measure it**; an untuned code encoder is largely lexical, and the NLP analogue found BM25 ≈ semantic |
| 5 | The true-clone exclusion check is **necessary but not sufficient** — it cannot remove unlabelled clones, which are exactly what harder mining finds more of |
| 6 | Explicit `(anchor, positive, negative)` triples mean you are **not** using `MultipleNegativesRankingLoss`; pick one loss, once, and say which |
| 7 | The generalisation test as written **cannot run on the CodeXGLUE file alone** (see 2) |
| 8 | The 2D visualisation is **a figure, not evidence** — fix the seed, use one shared sample, keep it after the table |
| 9 | The **9,134** in the CodeXGLUE paper is the paper's number; the released `data.jsonl` has **9,126 lines**, 1,063 of which duplicate another fragment's text → **8,063 unique fragments**. The pipeline verifies 9,126 / 8,063 / 901,028 / 415,416 / 415,416, in both `--hf` and `--dir` mode |

---

## The three findings from checking the specification

These came out of verifying the spec against sources, and each one changed the plan.

1. **The generalisation test already exists.** Kitsios et al. (ASE 2025) measured an F1 drop of up
   to 48% (average 31%) for task-specific models on unseen functionality. Do not claim RQ3 is
   novel. The open question — and the contribution — is **whether the negative-sampling strategy
   changes the size of that gap**.

2. **BigCloneBench's ground truth is contested.** 93% of a sample of 406 WT3/T4 clone pairs were
   found mislabelled, and WT3/T4 is 95% of the dataset; at least 15% of labels are estimated
   subjective or erroneous. Not a reason to switch — a reason to **report differences rather than
   levels** and to measure the false-negative rate. See [`GROUND_TRUTH.md`](GROUND_TRUTH.md).

3. **CodeXGLUE's own pipeline uses 10% of the training data.** Your "manageable subset" decision
   has direct precedent in the benchmark's reference implementation. Use it as a justification.

---

## Repository layout

The repository used to hold several parallel tracks and a large body of distilled research notes.
The code clone detection project is now the whole repository; everything else has been archived.

| Path | Status |
|---|---|
| `README.md` | This file — the project index |
| [`FINAL_SPEC.md`](FINAL_SPEC.md) | The specification |
| [`SCOPE.md`](SCOPE.md) | MUST / SHOULD / out of scope, and the stop condition |
| [`GROUND_TRUTH.md`](GROUND_TRUTH.md) | BigCloneBench's ground-truth defects |
| `junk/` | **Archived, gitignored.** Not part of the project: `distilled/` and `distilled-project/` (research notes — the spec still cites `junk/distilled/negative-pair-research/`), `presentations/`, `research/`, `project/distilled/` (the archived duplicate-questions material), the `README.md` that indexed them, and `README-EmbedEd-original.md` (this repo's first stub README) |

`junk/` is ignored by git (`.gitignore`) so it stays out of commits, but it is **not deleted** —
the files remain on disk, and the same content is preserved in the history of branch
`arena/01a0aae7-embeded`. To bring any of it back under version control, delete the `junk/` line
from `.gitignore` and `git add junk/`.
