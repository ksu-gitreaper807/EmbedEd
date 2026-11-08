# Human–AI calibration result

Completed 8 November 2026. One human reviewer and one study-aware AI reviewer independently labeled the same 30 pairs. The human confirmed in chat that labeling was completed before viewing the AI answers; this is participant attestation, not independently observed timing.

| Comparison | Pairs | Matches | Agreement | Cohen's kappa |
|---|---:|---:|---:|---:|
| Primary: clone / not_clone / unsure | 30 | 29 | 96.7% | 0.786 |
| Secondary: neither reviewer unsure | 29 | 29 | 100% | 1.000 |

The sole disagreement is H14387f1c-23: human not_clone, AI unsure. The human distinguishes relocation into tracked temporary storage from copying an Android asset. The AI reserved judgment because of missing helper context and ambiguity in functional scope. Both original judgments remain unchanged; no consensus adjudication has occurred. The primary analysis retains unsure as its own category rather than treating it as an error or deleting it.

The machine-readable result includes every submitted human response, source-file SHA-256 hashes, label distributions, the agreement table and the disagreement rationales. Human pair_id was matched to AI id in memory; the source CSV was not edited. All prior AI freeze hashes passed verification.

This is a small stratified calibration sample, not evidence that all earlier audit labels are correct or an estimate of population contamination. It measures one-human/one-AI agreement, not four-human reliability. The AI knew the broader study context. Agreement alone is not proof of functional equivalence.

The human audit/calibration task is complete for this agreed one-human design. No paper, historical audit, training input or release receipt was changed. The next proposed task is the read-only labelled-negative coverage check, before any new training is authorized.
