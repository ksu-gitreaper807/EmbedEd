# Original C1/C2/C3 seed diagnostics

No training, score modification or threshold retuning. Figures replay frozen predictions.
One-step sensitivity is a numerical diagnostic, not an alternative selected test threshold.

| Run | TP | FN | FP | TN | Precision | Recall | F1 | One-step-up flips |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| C1_13 | 43195 | 13625 | 15875 | 342721 | 0.7313 | 0.7602 | 0.7454 | 0 |
| C1_14 | 43731 | 13089 | 15350 | 343246 | 0.7402 | 0.7696 | 0.7546 | 0 |
| C1_15 | 44404 | 12416 | 15650 | 342946 | 0.7394 | 0.7815 | 0.7599 | 0 |
| C2_13 | 51123 | 5697 | 311480 | 47116 | 0.1410 | 0.8997 | 0.2438 | 117527 |
| C2_14 | 36989 | 19831 | 198158 | 160438 | 0.1573 | 0.6510 | 0.2534 | 6116 |
| C2_15 | 34028 | 22792 | 165655 | 192941 | 0.1704 | 0.5989 | 0.2653 | 0 |
| C3_13 | 30390 | 26430 | 147094 | 211502 | 0.1712 | 0.5348 | 0.2594 | 2197 |
| C3_14 | 28138 | 28682 | 111487 | 247109 | 0.2015 | 0.4952 | 0.2865 | 7210 |
| C3_15 | 31492 | 25328 | 142752 | 215844 | 0.1807 | 0.5542 | 0.2726 | 12950 |

C2_15 has two more FP in frozen NPZ replay than legacy metric JSON; this known count discrepancy is retained, not overwritten.
Large count changes with similarly weak F1 are not evidence of equal classifiers. Precision/recall tradeoffs can hide behind the same F1.
Score saturation and threshold sensitivity occur in C2 seeds13/14 and C3 seeds13–15. C2 seed15 remains poor without that saturation.
These observations do not establish representational collapse or identify the cause of training behavior.
