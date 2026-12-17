# Which birds benefit from extra compute?

**Neither learned policy consistently beat confidence routing on Waterbirds validation.** Gain routing did best at the 60% cap. Confidence had the highest overall accuracy from the 80% through 90% caps. All three came close to the direct final classifier's 81.70% at the largest budget.

The important difference was which birds received more compute. At the 75% cap, gain and confidence were within 0.27 percentage points overall. Gain improved landbirds on water by 6.44 points and reduced waterbirds on land by 13.47 points. Their typical–unusual gaps were almost identical.

![Validation accuracy and background gap against mean cost](../reports/gates/tradeoff.png)

## What the gates learned

We kept the [independently trained heads](CONFIDENCE_REVIEW.md) fixed. Each seed used 599 validation birds for gate fitting and a separate 600 for threshold selection. Five seeds gave 20 fitted gates. The four models per seed trained concurrently on CPU using the existing frozen feature cache. Each early gate saw 128 pooled features and absolute early logit. Each middle gate saw 256 pooled features, absolute middle logit, signed early logit and a class-switch indicator.

| Policy | What leads to stopping? |
|---|---|
| Confidence | The current head's predicted class has high probability. |
| Correctness | Binary logistic regression predicts a high probability the current answer is right. |
| Gain | Three-class logistic regression predicts little net benefit from paying for the rest of the network. |

Gain estimates the probability of a fix minus the probability of introducing an error. Both exits compare against the final classifier during training. At early this is an approximation because continuing can also lead to a middle exit. Remaining cost is constant within each exit, so dividing by it preserves the within-exit ordering. Joint threshold selection enforces the budget. This experiment tests the change in prediction target, with the same budget procedure for all policies.

Only 8–16 of the 599 examples per gate showed a correct answer becoming wrong at final. The models had much less evidence about this outcome than about fixes (115–162 examples). Three-fold log-loss selection favored strong regularization. Nine of ten gain gates selected the smallest C tested, 0.001. [Checkpoints](../artifacts/gates) include class counts, cross-validation losses, weights and intercepts.

## Results across budgets

Each cell gives **actual compute / overall accuracy / typical–unusual gap**, in percent, percent and percentage points respectively. Compute measures arithmetic operations relative to direct final inference. The caps are shared, and the actual costs can differ. Values are means of five seeds. Each policy searched 169 threshold pairs per seed, maximizing raw accuracy subject to the cap.

| Cap | Confidence | Correctness | Gain |
|---:|---:|---:|---:|
| 55% | 54.76 / 57.00 / 73.34 | 54.76 / 57.00 / 73.34 | 54.76 / 57.00 / 73.34 |
| 60% | 58.98 / 61.30 / 72.34 | 59.22 / 61.63 / 67.46 | 59.21 / 62.80 / 66.22 |
| 65% | 64.77 / 67.43 / 68.39 | 63.64 / 66.43 / 61.92 | 63.73 / 66.97 / 61.41 |
| 70% | 69.38 / 71.50 / 62.10 | 68.90 / 71.50 / 56.31 | 68.25 / 71.13 / 57.08 |
| 75% | 74.25 / 75.63 / 55.39 | 73.37 / 74.93 / 54.01 | 74.07 / 75.90 / 55.26 |
| 80% | 79.09 / 79.03 / 48.32 | 78.38 / 77.83 / 52.71 | 78.45 / 78.30 / 52.78 |
| 85% | 83.76 / 80.50 / 44.47 | 83.96 / 79.90 / 46.89 | 83.39 / 79.87 / 46.93 |
| 90% | 88.43 / 81.27 / 41.89 | 88.45 / 80.87 / 42.90 | 89.49 / 81.03 / 41.65 |
| 95% | 90.28 / 81.33 / 41.40 | 93.02 / 81.43 / 40.46 | 91.45 / 81.27 / 41.12 |
| 100% | 98.14 / 81.70 / 39.17 | 97.23 / 81.73 / 39.21 | 98.10 / 81.70 / 39.17 |

The [full summary](../reports/gates/by_cap.csv) includes standard deviations across seeds, exit rates, typical, unusual and worst-group accuracy. At 60%, the gain advantage of 1.50 points over confidence had a paired 95% interval of −0.37 to +3.28 points.

## What the averages hide

![Group accuracy curves](../reports/gates/groups.png)

The 75% cap illustrates how a similar average can conceal a different allocation of computation. There are 233 landbirds on water and only 66 or 67 waterbirds on land per tuning split. Each bird has equal weight in overall accuracy. The typical–unusual gap instead averages the two matching groups and subtracts the average of the two mismatching groups.

| Policy at 75% | Landbird on land | Landbird on water | Waterbird on land | Waterbird on water |
|---|---:|---:|---:|---:|
| Confidence | 99.74% | 61.37% | 22.16% | 94.57% |
| Correctness | 100.00% | 66.70% | 8.08% | 82.80% |
| Gain | 100.00% | 67.81% | 8.69% | 87.02% |

Across the five runs, the following counts compare the **actual returned predictions** when the two policies chose different depths. They count image–seed observations, including repeated birds.

| Group | Policy that went deeper | Went deeper | Fixed | Introduced |
|---|---|---:|---:|---:|
| Landbird on water | Gain | 268 | 100 | 0 |
| Landbird on water | Confidence | 232 | 40 | 15 |
| Waterbird on land | Gain | 5 | 3 | 0 |
| Waterbird on land | Confidence | 96 | 51 | 3 |

For gain minus confidence, the paired 95% interval was −1.27 to +1.70 points overall and −20.33 to −7.40 points on waterbirds on land. A small change in the average background gap can also reflect worse performance on typical backgrounds. For example, at the 70% cap correctness matched overall confidence accuracy, with a smaller gap, while waterbirds on water fell from 93.06% to 77.96%.

- [Divergent routes](../reports/gates/divergent.csv) compare every pair of policies in both directions for all groups. [Per-image exits](../reports/gates/outcomes.csv) join to [selected points](../reports/gates/selected.csv) and [cap assignments](../reports/gates/caps.csv) by seed, policy and point.
- [Reached exits](../reports/gates/reached.csv) count only birds reaching that decision. Column n counts continuations. Fixes and introductions compare the current answer with the returned deeper answer among those continuations. [Stopped versus final](../reports/gates/stops_vs_final.csv) separately asks what the final classifier would have changed on stopped birds.
- [Paired intervals](../reports/gates/paired.csv) share each bird's weight across its appearances. They describe variation conditional on already selected models and thresholds. See the [protocol](protocol.md) for details.

## Scope and verification

[All 27 tests passed](../reports/gates/tests.xml). [Sequential GPU checks](../reports/gates/checks.json) matched exits and predictions for all 58,200 image–route checks across the 97 distinct learned selections. A first pass found an exact cutoff tie that changed one live decision. Moving cutoffs by at most one millionth preserved every validation split and resolved the mismatch on rerun.

Thresholds were selected and scored on the same 600 birds per seed. This can make validation results optimistic. The gate-fit split includes labeled examples of unusual backgrounds, so this measures learning from examples of the shift. Official test images remain unevaluated. No latency claim follows from these operation counts.

The [locked snapshot](../reports/gates/lock.json) binds the fitted models, [scores](../reports/gates/scores.csv), selected thresholds, caps, [operation counts](../reports/gates/operations.json) and confidence snapshot. The [grid](../reports/gates/grid.csv) retains every candidate. Use the live threshold columns for deployment. The [runner](../scripts/run_gates.ps1) rebuilds the comparison. Pass `-Train` to refit all gates.
