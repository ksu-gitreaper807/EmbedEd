# Human–AI calibration: 7 November 2026

Status: human review and agreement scoring completed 8 November 2026. See
`agreement_summary.md` and `agreement_2026-11-08.json`. Primary three-category
agreement is 29/30 (96.7%), Cohen's kappa 0.786. The human confirmed labeling
before viewing AI answers. Both original label sets remain unchanged.

## Open these first

1. `human/README.md`: common rubric and independent-review instructions.
2. `human/pairs.md`: the 30 blinded code pairs.
3. `human/labels.csv`: the blank human response sheet. Save your own completed copy.

`human_blinded_pack.zip` contains exactly those three files and no AI labels or source key.
Do not open `private_do_not_open_until_done` until the human responses are finished.
These files are separated by convention, not encryption or access control.

## What is already complete

- A deterministic, condition-stratified 30-pair subset of existing audit sheets.
- One current AI label and pair-specific explanation per pair, without consulting old labels.
- A SHA-256 freeze covering the AI labels, blinded code sheet, rubric, sample key and protocol.
- All 30 pairs checked against their recorded mining triples. Original audit sources remain unchanged.
- Agreement arithmetic checked on synthetic examples, including undefined-kappa cases.
- The scorer refuses blank human responses, duplicate IDs, mismatched IDs and invalid labels.

No new training or mining was performed. No historical audits, paper results or release
receipts were changed. Existing source judgments have not yet been compared with the new
labels. AI code review does not execute the Java snippets or prove functional equivalence.

## Scoring workflow (retained for reproducibility)

The current submitted CSV uses `pair_id`, whereas the original scorer expects
`id`. The completed result matched these headers in memory without rewriting
the CSV. Normalize the header only in a separate working copy if using the
original command below; preserve and hash the original submitted file.

Return the completed response sheet. Then run from the project root:

```sh
.venv/bin/python -m scripts.score_human_ai_calibration \
  --labels /absolute/path/to/completed_labels.csv \
  --out /absolute/path/to/a/new/agreement_directory
```

Add `--prior-ai-exposure` if the human saw answers before finishing. The output preserves
the submitted human file, reports three-category agreement and Cohen's kappa, and gives
a secondary binary comparison excluding pairs either reviewer marked unsure. It also
lists disagreements and uncertainty counts. Undefined kappa is reported as null.

Keep original responses when discussing disagreements. Any consensus label belongs in a
separate, later adjudication record and must not replace either independent response.

This is one human versus one study-aware AI, not four independent human reviewers.
The small stratified calibration sample must not be used to claim population contamination
rates or broad validity of all earlier AI judgments. The detailed sampling and AI-review
limitations are retained in the private protocol for inspection after review.
