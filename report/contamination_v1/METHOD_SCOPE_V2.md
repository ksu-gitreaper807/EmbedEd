# Approved revision: three methods, seed 13 only

Owner approved "yes commit to doing this" after discussing Random, BM25 and
Semantic crossed with 0%, 10%, 20%, 40% deliberately corrupted negative slots.
Exactly twelve models total, all seed13. No seed14/15 runs are approved in
this revised campaign. Original v1 input freeze/source/history are preserved.

Matched 0% controls remain required: the historical labelled-only runs used
the old anchor stream and do not share this intervention's exact negatives.
The seven revised anchor-positive pairs and the current Random baseline are
retained. All four Random triplet files in v2 were checked byte-identical to
v1, so the running v1 Random0/seed13 can be carried over without retraining.
Its metadata stays v1, with an explicit adoption receipt, not relabelled as a
new v2 training run. Core trainer/encoder/settings source and all shared
inputs/Random0 triples are checked before adoption.

New root: `embeded/artifacts/contamination_methods_v2`.
Plan: random0/10/20/40, bm25 0/10/20/40, semantic0/10/20/40, seed13 only.
Complete symmetric training-label-0 eligible pools supply each method's clean
negatives. BM25 uses the original full-corpus statistics/tokenizer; semantic
uses original pinned untouched-base embeddings. All methods receive exactly
the same anchor-positive stream, injected clone IDs, nested random slot order
and 0/2/4/8 corrupted slots per anchor. No overlap filters or padding added.
Same optimizer recipe and fixed BCB validation/test pairs; tie-safe validation
thresholds. One fixed corruption realization and one optimizer seed: this
pilot does not estimate training-seed robustness or isolate label corruption
from associated similarity changes. 0% means zero deliberate label-1 injection,
not independently verified absence of all semantic label errors.

Old local controller405069 was identity-checked and terminated without touching
remote training, preventing any next v1 allocation. Transition supervisor518175
is finishing/backing up the existing Random0 worker, then will acknowledge,
release its T4, verify/copy the full backup with provenance, and launch v2.
If recovery fails it pauses rather than auto-retraining or starting other seeds.
Transition log: `contamination_v1/scope_transition.log`; intent/old-state
receipts beside it. New launch receipt/status will appear in the v2 root only
after that verified handoff. The new sleep inhibitor must be confirmed before
retiring the old v1 watcher. New controller skips only manifest-verified adopted
outputs and backs up each subsequent model before next allocation.

48 focused tests passed after the backward-compatible controller routing
change, including legacy flow, actual-seed replay, v2-only plan and version
routing. All twelve frozen input sets independently verified before transition.
No historical data deleted, no Java250 recovery started, no push/publication.
