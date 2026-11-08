# Independent human review: 30 pairs

Read pairs.md and fill labels.csv. Do not view the AI answer key, source IDs, mining conditions or historical labels until you finish all 30. Do not ask an AI to label your human response sheet. Java is text only; do not execute it.

Judge the main functionality of the two complete snippets:

- clone: the same main operation at comparable scope, even with different syntax. Renaming, implementation choices and auxiliary safeguards alone need not change the label.
- not_clone: different main operations, or only a small shared subroutine inside a substantially different overall task. Shared APIs or token overlap are insufficient.
- unsure: missing context, wrapper behaviour, domain assumptions or an ambiguous functional boundary prevents a defensible call. Mark it after about a minute; do not guess. Record the reason.

This is a functional-clone judgment, not a proof of identical outputs for all inputs. Note material differences and assumptions in your explanation.

Use exactly clone, not_clone or unsure. Leave IDs and row order unchanged. Add a brief note, especially for uncertainty or substantial behavioural differences. Save a copy before comparison; disclose any prior exposure to answers. One human reviewer provides human–AI agreement, not four-human inter-rater reliability.
