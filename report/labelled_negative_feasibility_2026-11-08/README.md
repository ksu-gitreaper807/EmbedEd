# Task 2: labelled-negative coverage check

Checked 8 November 2026 against pinned HF snapshot e3144bea7732c20ab2803782282282be4fede7b4.

## Outcome: PASS

Every original training anchor has at least 20 explicitly labelled eligible non-clone partners. No anchor subset change or reduced negative count is needed for the proposed comparison.

| Anchor population | Anchors | At least 20 partners | Minimum | Median | Maximum |
|---|---:|---:|---:|---:|---:|
| Original shared main-study anchor set | 1,600 | 1,600 | 68 | 101 | 3,612 |
| All anchors in the existing oriented-positive stream | 4,235 | 4,235 | 58 | 108 | 3,612 |
| All training fragments / positive-pair endpoints | 6,527 | 6,527 | 58 | 120 | 3,612 |

The original 1,600 anchor-positive mappings match across C1–C6 and reproduce the first 1,600 entries from the original seed-13 shuffled positive stream. None of these selected positive pairs is a self-pair or has contradictory direct training labels.

## Exact eligibility rule

Treat clone detection labels as symmetric. For each canonical fragment ID, count distinct partner IDs explicitly paired with it with label 0 in pairs_train.tsv. Exclude self-pairs and every partner also directly labelled 1 with that anchor in the training data. Intersect partners with the original candidate corpus: training fragments minus fragments appearing in test pairs. Test pair membership is used only to retain the existing candidate-exclusion policy; test labels and validation labels are not used to select negatives.

There are 901,028 training rows: 450,166 labelled 0 and 450,862 labelled 1. These are row counts, not unique edges. The original eligible candidate corpus has 6,451 fragment IDs.

## Label hygiene

- 23 unique unordered training pairs carry both labels. They are excluded as negatives under the rule above.
- Eight label-0 rows are self-pairs involving three canonical fragments. Self-pairs are excluded as negatives.
- The training data also contains 1,144 label-1 self-pair rows, but none is a selected original anchor-positive pair.
- Explicit label 0 does not guarantee semantic non-equivalence. Call these explicitly labelled negatives, not perfectly clean or verified contamination-free negatives.

The machine-readable result records exact contradictory pair IDs, population statistics and SHA-256 hashes. All eight input files matched the pinned snapshot manifest. The analysis reads existing data; no source labels, mining files, settings, checkpoints or historical results were modified. No transitive clone closure was inferred.

## Recommended next implementation (not executed)

1. Keep the same 1,600 anchors and positives, 20 negatives per anchor and 32,000 triplets per condition.
2. Build one explicit-labelled candidate pool per anchor under the eligibility rule above.
3. Compare labelled-random, labelled-BM25 and labelled-semantic on those same candidate pools. Rank the entire eligible pool, rather than ranking globally and hoping a shallow overfetch finds 20 eligible candidates. Do not pad with unlabelled negatives.
4. Freeze mining lists and provenance before training. Use seeds 13–15 with the existing loss, epoch count, token limit and training budget so negative selection remains the controlled difference.
5. Keep the new experiment separately versioned from C1–C6. Nine new training runs are needed for the three-condition, three-seed comparison. Select each run's threshold on validation only.

The existing candidate-only test-fragment exclusion does not remove the study's known train/test anchor overlap. Preserve and disclose that limitation rather than treating this coverage check as a new leakage-free evaluation.
