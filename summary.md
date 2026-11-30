The paper’s central story is: **we expected harder negative examples to help, found a large failure, and then investigated which parts of negative construction could explain it.**

Below, I follow the manuscript’s paragraph order. Figures sometimes appear later in the PDF because of the two-column layout.

:codex-file-citation{path="/home/kushal/Desktop/EL/EmbededV2/EmbedEd/paper/compiled/negative_construction_draft.pdf" purpose="source"}

**Abstract**

**1. The whole investigation in one paragraph**

We trained the same kind of code encoder using three ways of choosing negative examples: Random, BM25 and Semantic. Random performed much better than the harder methods. We then investigated labels, contamination, filtering and different evaluation settings.

The conclusion is deliberately bounded: **negative construction matters, but we have not isolated one complete explanation for the original failure.**

Here, a *negative* means a code pair the model is taught to separate. A *false negative in training* is actually a clone that was incorrectly used as a negative.

**I. Introduction**

**2. “A contrastive code encoder is trained…”**

A model learns from both kinds of instruction:

- “These two programs belong together.”
- “These two programs should be separated.”

Our project studies the second instruction. Finding two similar-looking programs does not establish that they are a useful negative pair: they might actually be clones.

**Why this paragraph matters:** it introduces the distinction between a negative being **difficult**, **eligible for selection**, and **correctly labelled**.

**3. “The project began by asking…”**

Our starting expectation was that harder comparisons might teach finer distinctions.

Random negatives might be easy. BM25 finds code sharing words and tokens. Semantic mining finds code close in the base encoder’s embedding space.

However, we also allowed the possibility that excessively difficult negatives could hurt. The paper therefore describes several possible outcomes rather than pretending improvement was guaranteed.

**4. “The first benchmark experiment…”**

The surprising result was much larger than a small difference between two miners. Both BM25 and Semantic performed far below Random.

**This is the event the paper is trying to explain.** The later experiments belong in the paper because they investigate this initial result.

**5. “We follow that question through…”**

This paragraph gives the investigation’s route:

**Unexpected result → inspect the negatives → restrict their labels → deliberately introduce wrong labels → investigate filtering → check another dataset.**

Each experiment addresses something the previous experiment could not resolve.

**6. “The contribution is an empirical investigation…”**

Our contribution is an experimental finding and its investigation.

We have not introduced a new encoder architecture or reproduced a state-of-the-art clone classifier. The value lies in showing how negative construction changes results under a controlled training recipe.

**II. The First Experiment: Expectation and Result**

**7. “The original comparison contains C0…”**

The initial comparison uses:

| Condition | Meaning |
|---|---|
| C0 | Pretrained encoder without our fine-tuning |
| C1 | Fine-tuned with Random negatives |
| C2 | Fine-tuned with BM25 negatives |
| C3 | Fine-tuned with Semantic negatives |

The model architecture, objective, positives and training budget are shared. Each trained condition is repeated with seeds 13–15.

**Purpose:** make negative selection the central experimental difference.

**8. “Before interpreting results…”**

We must distinguish two questions:

1. Did mining actually produce harder examples?
2. Did those harder examples improve the model?

The possible performance patterns were:

- **Monotone:** Random ≤ BM25 ≤ Semantic.
- **Inverted U:** BM25 improves over Random, but Semantic becomes too difficult.
- **Flat:** differences are small relative to variation.

Producing harder examples does not automatically satisfy the second question.

**9. “Random reaches F1…”**

The observed means were:

| Strategy | Test F1 |
|---|---:|
| Random | 0.7533 |
| BM25 | 0.2542 |
| Semantic | 0.2728 |

Neither expected improvement pattern appeared: even BM25 performed much worse than Random.

F1 balances finding clones with avoiding false clone predictions. **An F1 of 0.7533 does not mean 75.33% of all predictions were correct.**

Figure 1 makes this unexpected gap visible.

**10. “We therefore retain this original result…”**

This paragraph establishes the paper’s structure: every later experiment must help explain or qualify the first result.

It prevents the paper from becoming a collection of unrelated training runs.

**III. Background and Research Questions**

**11. “GraphCodeBERT incorporates data flow…”**

We use pretrained GraphCodeBERT weights to generate code embeddings through token processing and mean pooling.

We do not reproduce its official supervised clone-classification system or provide explicit data-flow graphs during our adaptation.

**Why it matters:** a published classifier score cannot be treated as a directly comparable result from our embedding-and-triplet pipeline.

**12. “False negatives and the tension…”**

Previous contrastive-learning research motivates our concern: a negative can be difficult because it is informative, or because it actually belongs with the anchor.

This paragraph connects the project to that broader research problem. It also explains why we examine unseen functionality instead of relying on one benchmark ranking.

**13. “We organize the investigation…”**

The three research questions are:

- **RQ1:** Does harder mining improve performance?
- **RQ2:** Could candidate validity and wrong negative assignments explain the failure?
- **RQ3:** Can filtering help, and does the result change across evaluation settings?

Table II connects each experiment to one of these questions.

The paragraph also discloses that the follow-ups were developed after seeing the initial outcome; they were not all planned in advance.

**IV. Shared Experimental Design**

**14. “We use microsoft/graphcodebert-base…”**

Each code snippet becomes a vector containing 768 numbers. We average token representations and normalize the resulting vector.

Training uses three snippets:

- An **anchor**.
- A **positive clone**.
- A **negative non-clone**.

The loss asks the positive to be more similar to the anchor than the negative by a margin of 0.1. For example, positive similarity 0.8 and negative similarity 0.7 satisfy that margin.

The shared budget is 32,000 triplets and one training epoch.

**15. “The Java benchmark has…”**

This describes the benchmark and its class balance.

Only about **13.68% of test pairs are labelled clones**. Consequently, large numbers of false clone predictions can overwhelm the true positives.

It also discloses historical fragment overlap between splits. We therefore cannot describe this benchmark as completely free of overlap or equivalent to testing entirely new functionality.

**16. “BM25 uses lexical ranking…”**

BM25 ranks by lexical resemblance. Semantic mining ranks by similarity in the untouched base encoder’s vectors.

Neither ranking certifies whether a candidate is a clone.

The labelled-only experiment introduces a stronger eligibility rule: a candidate must have an **explicit training label of non-clone**. A missing relationship is insufficient.

**17. “A pair is classified as a clone…”**

We convert similarity into a decision using a threshold:

\[
\text{Predict clone if similarity}\geq\tau.
\]

We choose that threshold on validation data and freeze it before test evaluation.

The paragraph also explains a useful reference point: predicting **every pair as a clone** already produces F1 around 0.2406 on this benchmark. Thus, a result near 0.25 can indicate very weak discrimination.

**18. “Seeds 13–15 support…”**

Some comparisons have three training repetitions: the original experiment, labelled-only experiment and functionality holdout.

The contamination experiment, filter grid and Java250 comparison use only seed 13.

That distinction limits our claims: a single run shows an observed outcome, but does not measure how much that outcome varies across training seeds.

**19. “The fresh UMAP comparisons…”**

UMAP turns 768-dimensional vectors into a two-dimensional picture.

Within each comparison, the models receive the same sampled inputs and use the same projection settings:

- Original versus labelled-only: 414 s′ snippets.
- Java250: 128 programs from eight problems.

The UMAP random state controls the drawing procedure; it is separate from training seed 13.

**Purpose:** illustrate representations while keeping F1 as the performance measurement.

**V. Investigating Why the First Experiment Failed**

**20. “The recorded pre-fine-tuning hardness probe…”**

We first check whether the miners actually selected harder candidates.

In the historical probe, median similarity ranks were approximately:

- Random: 50th percentile.
- BM25: 92nd percentile.
- Semantic: 99.8th percentile.

So the intended difficulty ordering was present in that probe. The failure cannot simply be dismissed as “the miners never produced harder negatives.”

This does not remeasure every final training example.

**21. “Original test predictions show…”**

We next inspect what the models predicted.

Although only 13.68% of test pairs are clones, BM25 predicts roughly **48–87%** as clones across seeds. Semantic also predicts many more clones than actually occur.

This identifies a concrete symptom: **too many false clone predictions**, rather than a model simply answering “not clone” to everything.

Figure 2 combines this behavior with the hardness and audit diagnostics.

**22. “Figure… replays original C1–C3…”**

Similar F1 scores can conceal very different behavior.

For BM25:

- Seed 13 finds many true clones, but also produces 311,480 false positives.
- Seed 15 finds fewer true clones and produces fewer false positives.

Precision improves while recall falls, leaving F1 relatively similar.

Figure 3 shows why we should inspect the confusion counts and precision–recall tradeoff alongside F1.

**23. “Score concentration supplies another diagnostic…”**

In some runs, almost every similarity score lies extremely close to the threshold.

For BM25 seed 13, moving the threshold upward by just one representable float32 step changes **117,527 decisions**.

That demonstrates fragile decision behavior. However, BM25 seed 15 also performs poorly without this extreme sensitivity.

Therefore, numerical concentration is part of the diagnosis, but cannot explain the entire failure. Figure 4 illustrates this distinction.

**24. “If a mined candidate is actually a clone…”**

This introduces the main mechanism hypothesis.

Suppose two snippets genuinely belong together, but training calls them a negative pair. The loss then tells the encoder to push them apart.

Hard mining could select particularly similar examples and therefore create particularly contradictory instructions.

This is plausible, but low F1 alone does not prove it happened often enough to cause the original result.

**25. “The historical AI review judged…”**

The sampled review judged these mined negatives to be clones:

- BM25: 21 of 50.
- Semantic: 15 of 50.

That makes label validity a concern.

But Semantic had the harder similarity probe and a lower reviewed-clone rate than BM25. The evidence therefore does not support a simple rule that greater hardness always means greater contamination.

**26. “The historical ‘bouncer’ rejects…”**

Our first attempted remedy was the token filter.

It rejected candidates with Jaccard overlap at least 0.40 and skipped the first ten surviving ranked candidates.

BM25 improved to 0.4208 and Semantic to 0.4688, but both remained below Random. Filtering Random slightly reduced its result.

**Meaning:** filtering can help, but its usefulness depends on the candidate-selection strategy.

**27. “Audits motivated the label-quality question…”**

The filtered-negative audit found fewer suspected clones in some conditions, including zero among 50 filtered-Random samples.

However, observing zero in a small sample does not prove the whole pool is clean. The Wilson interval still allows a population rate up to approximately 7.1%.

The human–AI comparison produced 29/30 agreement, but involved one human and one AI reviewer. It supports limited calibration, not universal label correctness.

**28. “The original research question also concerns generalization…”**

The s′ experiment asks whether the models handle functionality excluded from their fine-tuning data.

Functions 10, 13 and 14 are held out. The models are trained separately on the remaining functionality, using a shared 16,000-triplet cap.

**These are different trained checkpoints from the original benchmark models.** This distinction explains why their UMAPs can look different despite sharing C1–C6 strategy names.

**29. “Unseen means are…”**

On unseen functionality:

- Random reaches 0.7031.
- BM25 reaches 0.6674.
- Semantic reaches 0.7057.
- Filtered Random reaches 0.7244.

Semantic is therefore close to Random here, despite its poor original benchmark result.

The lesson is that **the large original strategy gap does not automatically transfer to another evaluation setting**. Figure 5 shows this comparison.

**30. “Figure… retains the original qualitative embedding visualization…”**

This explains your preferred reference UMAP, Figure 6.

It shows the separately trained s′ models. Colours represent functionality, and stars identify held-out groups.

The figure illustrates their representations, but cannot explain the behavior of different benchmark checkpoints by itself. A two-dimensional cluster picture also cannot establish model collapse or replace the clone-detection metrics.

**VI. Follow-up Tests of the Original Failure**

**31. “The labelled-only experiment retains…”**

We now change negative eligibility.

Every selected negative must be explicitly labelled non-clone in training. All 1,600 anchors have enough eligible partners; the smallest pool contains 68.

Random, BM25 and Semantic still determine **which eligible negatives are selected**.

**Purpose:** examine whether the original result depends on treating incompletely labelled candidates as negatives.

**32. “Table… shows that the large original separation narrows…”**

The three-seed means become:

| Strategy | Labelled-only F1 |
|---|---:|
| Random | 0.8971 |
| BM25 | 0.8875 |
| Semantic | 0.8975 |

The enormous original gap nearly disappears.

This strongly shows sensitivity to candidate eligibility. However, restricting the pool also changes difficulty and diversity. We cannot attribute the entire improvement specifically to removing hidden clones.

**33. “Figure… asks whether the eligibility change…”**

Figure 7 compares the original and labelled-only models using exactly the same 414 probe snippets.

The labelled-only BM25 and Semantic maps show more localized same-functionality groups than their original counterparts.

This provides a visual companion to the F1 improvement. It does not isolate the cause or measure unseen-functionality accuracy for those benchmark-trained checkpoints.

That remaining uncertainty motivates deliberate contamination.

**VII. Controlled Clone Injection**

**34. “We construct random, BM25 and semantic clean-negative controls…”**

We start with labelled non-clones, then deliberately replace some negative slots with known clones.

For each anchor’s 20 negatives:

| Contamination | Incorrect negative slots |
|---|---:|
| 0% | 0 |
| 10% | 2 |
| 20% | 4 |
| 40% | 8 |

This directly asks: **does teaching the model to separate known clones harm performance?**

**35. “The clone draw and slot order are fixed…”**

The injected clones are shared across strategies and nested across contamination levels. This makes the comparisons more controlled.

Seven anchors needed replacement because they lacked enough eligible clone partners. Consequently, this experiment uses fresh matched 0% controls.

The earlier labelled-only models cannot automatically serve as controls because their exact training examples differ.

**36. “All three strategies decline monotonically…”**

Every strategy loses F1 as contamination increases.

From 0% to 40%, the drops are approximately:

- Random: 0.2331.
- BM25: 0.2147.
- Semantic: 0.2048.

Figure 8 shows this dose–response pattern.

This demonstrates harm under the tested intervention. One seed and one contamination draw do not establish a universal robustness ranking.

**37. “Crucially, the procedure is not a reconstruction…”**

The clones we deliberately inject may differ from the hidden clones originally selected by the miners.

Replacing a negative with a clone changes both its label correctness and its similarity characteristics.

Therefore, this experiment supports the proposed mechanism without proving that contamination alone caused the original BM25/Semantic failure.

**VIII. Filtering and Evaluation Context**

**38. “We cross Jaccard cutoffs…”**

The grid tests:

\[
3\text{ strategies}\times3\text{ cutoffs}\times3\text{ skips}=27\text{ runs}.
\]

A lower Jaccard cutoff rejects more overlapping candidates. Skip removes the first surviving candidates by rank.

These are different controls: overlap rejection examines token resemblance; skipping examines position in the ranked list.

A complication is that the historical replacement procedure can reintroduce skipped candidates.

**39. “All validation results are collected…”**

We select each strategy’s configuration using validation F1, then report its test score.

We do not inspect test results and choose whichever setting happens to look best there.

For example, one Random setting scores 0.7645 on test, but the validation-selected setting scores 0.7570. Keeping that selection preserves the evaluation rule.

**40. “Random wins all nine matched settings…”**

Random wins each matched cutoff/skip combination. Stricter overlap filtering improves BM25 and Semantic, but increasing skip does not help consistently.

Figure 9 shows the complete grid.

However, some settings require substantial replacement examples to fill the training budget. Their results describe the entire **filter-and-replacement procedure**, rather than pure rejection in isolation.

**41. “The original functionality holdout already qualified…”**

Java250 tests whether the findings persist with whole programs and explicit programming-problem labels.

Training, validation and test contain different problem identities. Same-problem pairs are labelled positive; different-problem pairs are labelled negative.

This gives another generalization setting, but “solves the same programming problem” is a different label definition from method-level clone equivalence.

**42. “Mining is training-only…”**

Java250 mining uses only training data, while keeping the target training recipe close to the original.

Whole programs also encounter the 512-token limit more often: around one-fifth are truncated in training or test.

The observed test ranking is:

| Model | F1 |
|---|---:|
| Random | 0.9175 |
| BM25 | 0.9067 |
| Semantic | 0.8526 |
| Untuned | 0.6654 |

The untuned result is close to the balanced all-positive baseline, so 0.6654 does not indicate strong discrimination.

**43. “Java250 therefore qualifies the eligibility finding…”**

Even with explicit problem-based negative labels, the strategies are not interchangeable: Semantic remains below Random and BM25.

The paragraph also records recovery history. The complete Semantic checkpoint comes from a replacement run after a transfer failure. The earlier observed score is preserved, but is not averaged with the replacement or counted as another seed.

**44. “Figure… complements the dataset-level check…”**

Figure 10 uses actual Java250 programs:

- Colours identify programming problems.
- Circles represent training problems.
- Stars represent unseen test problems.

Fine-tuned models show localized problem groups, although some groups remain close or mixed.

These pictures illustrate representation differences. The full test-pair F1 results determine the reported performance ranking.

**IX. Discussion**

**45. “The first experiment remains the central result…”**

This paragraph connects the evidence:

- The original experiment establishes the failure.
- Labelled-only training shows that eligibility changes the result substantially.
- Injection shows that wrong negative assignments can hurt.
- The grid shows that filtering choices matter.
- s′ and Java250 show that one ranking does not hold identically everywhere.

Each experiment explains or limits part of the original interpretation.

**46. “This is not an additive causal decomposition…”**

We cannot divide the original F1 loss into clean percentages caused by contamination, difficulty and filtering.

Our interventions change several properties together.

The practical implication is to report the complete negative-construction process: candidate pool, missing-label treatment, ranking, rejection, replacement and training budget. A miner’s name alone does not describe its training data.

**X. Validity, Reproducibility and Next Tests**

**47. “Internal validity is limited…”**

This paragraph defines where our claims stop.

Limitations include historical overlap, imperfect labels, unequal candidate pools, single-seed follow-ups and one model/training recipe.

We also have not reproduced the supervised classifier or InfoNCE alternatives. Consequently, the results cannot establish what would happen under those substantially different training approaches.

**48. “Construct validity also limits the audits…”**

Agreement between a human and AI does not guarantee either reviewer is correct.

Similarly, token overlap does not establish clone status.

This matters because an experiment can accurately measure overlap or reviewer agreement while still leaving the underlying semantic relationship uncertain.

**49. “Input/source freezes, run identifiers…”**

This describes how the results can be checked.

We retain source identifiers, metric files, model checkpoints and verification hashes. Historical discrepancies are disclosed rather than silently overwritten.

Recomputing predictions from complete saved weights provides stronger verification than relying only on training logs. A consistent replay across experiment families remains a release task.

**50. “Replay the original predictions…”**

The proposed next experiments target remaining uncertainty:

- Inspect score distributions.
- Repeat contamination with different injected examples.
- Match clone and non-clone substitutions by similarity.
- Compare moderately difficult versus nearest negatives within the same labelled pool.
- Test classifier or training-recipe alternatives.

Some original prediction replay is already present in the draft; the remaining reproducibility task is to extend that checking consistently across families.

**XI. Conclusion**

**51. “The project began by expecting harder negatives…”**

The final paragraph returns to the original question.

Under our fixed embedding-and-triplet recipe, harder mining failed to provide the expected benefit. Later experiments show that eligibility, wrong negative assignments, filtering, replacement and evaluation context all matter.

**The defensible learning is that negative difficulty alone is an inadequate description of training quality.** Our evidence supports controlling and reporting how negatives are constructed, while leaving the exact causal explanation of the original failure unresolved.