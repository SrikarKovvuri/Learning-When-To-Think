# When does a better average hide worse decisions?

Across five Waterbirds validation splits, the strongest improvement in overall accuracy at the 70% cap came from a simple correctness gate that used only classifier scores. It also made the worst group less accurate in **all five seeds**. Giving the gain gate equal training weight for both bird classes recovered many waterbird errors at moderate budgets, at a cost to overall accuracy. Adding earlier hidden features alone showed little consistent benefit.

All results below are exploratory. We investigated these variants after inspecting the [original validation results](GATE_REVIEW.md). The 70% and 75% examples illustrate different tradeoffs. Neither is a primary target. We used the same 600 birds to select and score thresholds within each seed, and images recur across seeds. Official test images remain unevaluated.

## Where the router stopped

![Validation accuracy across four backgrounds, confidence versus logits-only correctness at the 70% cap](../reports/ablations/accuracy_at_70.png)

At 69.63% of direct final compute, logits-only correctness reached 75.43% accuracy. Confidence reached 71.50% at 69.38% compute. The paired difference was +3.93 percentage points (descriptive 95% interval +2.27 to +5.63). Accuracy on waterbirds on land fell 12.57 points (−18.98 to −7.38). The typical–unusual gap shrank by 11.18 points even as worst-group accuracy fell. These metrics answer different questions.

The [early-exit counts](../reports/ablations/early_stops.csv) show how. At this cap the logits-only correctness gate accepted 1,800 of 1,829 landbird predictions and 0 of 1,171 waterbird predictions at early. All 144 waterbird-on-land observations where the early answer was wrong and the final answer right stopped at early. In contrast, **none** of the 553 recoverable landbird-on-water observations stopped at early. These counts represent image–seed observations. The pattern is consistent with a router using the predicted class to decide where to spend compute. It does not establish that the router recognized the background.

## The effect of balancing

At the 75% cap, the original gain gate spent 59.50% of direct final compute on waterbirds on land. Balancing increased that group's compute to 68.58% and reduced preventable early stops from 119 to 76 of 144. Overall mean compute moved from 74.07% to 74.24%. All five seeds improved on waterbirds on land. The paired improvement was 15.26 points (+10.23 to +21.49), with a 1.93-point overall loss (−3.12 to −0.76). Against confidence, the balanced gate's 1.79-point advantage on that group remained uncertain (−5.11 to +8.72).

| Policy at 75% cap | Compute | Overall | Landbird on land | Landbird on water | Waterbird on land | Waterbird on water | Gap (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Confidence | 74.25% | 75.63% | 99.74% | 61.37% | 22.16% | 94.57% | 55.39 |
| Original gain | 74.07% | 75.90% | 100.00% | 67.81% | 8.69% | 87.02% | 55.26 |
| Logits-only gain | 74.15% | 77.07% | 99.74% | 69.18% | 11.68% | 90.65% | 54.77 |
| Balanced gain | 74.24% | 73.97% | 99.74% | 58.71% | 23.95% | 87.02% | 52.05 |
| History gain | 73.64% | 75.33% | 99.83% | 67.38% | 8.68% | 84.01% | 53.89 |
| Prediction changes, gain | 74.40% | 76.80% | 100.00% | 69.27% | 9.88% | 88.84% | 54.84 |
| MLP gain | 74.22% | 76.23% | 99.91% | 67.21% | 11.68% | 89.44% | 55.23 |
| History + MLP gain | 74.20% | 76.03% | 99.91% | 66.95% | 11.37% | 88.83% | 55.21 |

## All ten budgets

![Accuracy and background gap for correctness and gain](../reports/ablations/tradeoff.png)

![Accuracy by bird and background for both objectives](../reports/ablations/groups.png)

See [all means and seed standard deviations](../reports/ablations/by_cap.csv), [group compute and mistakes](../reports/ablations/by_group.csv), [which decisions fixed or spoiled answers compared with confidence](../reports/ablations/divergent.csv) and [paired differences](../reports/ablations/paired.csv). Each paired interval uses 2,000 shared image-weight draws as described in the [protocol](protocol.md). Intervals condition on the fitted gates and thresholds. The many comparisons, selection on these birds and repeated reuse of validation limit generalization.

## Experimental setup

We froze the independent heads, used the original gate targets and kept the [same threshold search](protocol.md). Both objectives use the same six variants, two exits and five seeds, giving 120 new gates. For each seed we scheduled all six variants concurrently on CPU. Each model used all 599 gate-fit birds, with three stratified folds for regularization. The untouched 600-bird partition within that seed was reserved for threshold search and validation scoring. No gate uses background or labels during inference.

| Variant | Change from the original logistic gates | Early / middle width |
|---|---|---:|
| Logits only | Signed current logit and magnitude. At middle retain the signed early logit and disagreement. | 2 / 4 |
| Balanced | Weight each example by the inverse frequency of its true bird class, normalized to mean one. Compute weights inside the training fold, including for its validation loss. Final thresholds still optimize unweighted accuracy. | 129 / 259 |
| History | Add the pooled layer 1 vector at both exits and the pooled layer 2 vector at middle. Concatenate in layer order. | 193 / 451 |
| Prediction changes | At middle add absolute early logit, change in confidence, absolute logit change and disagreement times early confidence. | 129 / 263 |
| MLP | Replace logistic regression with a two-layer perceptron using 16 sigmoid hidden units. | 129 / 259 |
| History + MLP | Give the same perceptron the ordered history inputs. | 193 / 451 |

The classifiers use the [same fold-local standardization](../lwtt/ablations.py). Logistic gates use the original C grid. Both MLP variants use full-batch L-BFGS with L2 penalty alpha in 100, 30, 10, 1 and 0.1. A preliminary ReLU fit hit its iteration limit, so both MLP variants restarted with smooth sigmoid units and a 5,000-iteration limit. The reported neural results use this revised setup. A two-layer MLP can learn interactions among stages. Ordered concatenation alone gives a linear model only additive terms. These experiments do not test all possible representations of history.

Average compute equals the sum of cumulative operations on the routes taken divided by the number of input images. The direct final reference costs 3,636,782,593 operations. [Cost accounting](../lwtt/variants.py) includes all visited gates and heads, extra pooling for layer 1, and the hidden and output units. The group report includes both seed means and pooled costs, weighted by image counts. Operation counts do not establish wall-clock speed.

## Reproduction and checks

Run [the ablation script](../scripts/run_ablations.ps1) after preparing the original features and gate reports. It verifies the layer 1 cache, reloads [gate weights](../artifacts/ablations), regenerates [the grid](../reports/ablations/grid.csv), [chosen thresholds](../reports/ablations/selected.csv), [cap mapping](../reports/ablations/caps.csv), [validation scores](../reports/ablations/scores.csv), [lock](../reports/ablations/lock.json) and plots. Add `-Train -Workers 12` to repeat the fits. CUDA is needed for layer 1 extraction and live verification.

The independent report checked 10,140 new threshold pairs and the original 2,535 pairs, including cost feasibility and deterministic tie breaks. The 600 new seed, variant, objective and cap combinations produced 580 distinct selections. [Live verification](../reports/ablations/checks.json) covered eight validation birds per group per seed for every selected pair. All 18,560 CUDA checks matched replay on exits and predictions. The full replay covered 348,000 image–route checks. See the [unit test results](../reports/ablations/tests.xml).
