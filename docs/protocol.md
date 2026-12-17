# Experiment protocol

## Independent stopping and confidence baseline

The train, gate-fit, threshold-selection and test IDs are unchanged. The independent
run supersedes the shared training duration below. It uses the same frozen features,
initialization, minibatches and AdamW settings. Each exit tracks its own minimum
internal-holdout BCE. Ties keep the earlier epoch. After 30 consecutive epochs
without improvement or 500 epochs, freeze that head and restore its best weights
for the selection checkpoint. A fresh full-training refit stops each head at its
own selected epoch. Frozen parameters receive no optimizer updates. Retaining the
three-loss mean keeps the gradient scale constant as heads finish.

Each seed has 1,199 validation traces with a zero-based row index into the shared
feature cache. Only the 600 threshold-selection rows enter baseline scoring,
fixed-exit comparisons, threshold search and plots. The other 599 rows are
used only to fit gates. No official test inference is performed.

Use sigmoid(abs(logit)) and exit on equality or above. Each exit has 11 empirical
quantiles from 0 to 1 inclusive plus sentinels 0 (always) and 2 (never).
Remove duplicate numerical thresholds. Form the full Cartesian product, using
all selection images for each exit's quantiles. At each of 10 evenly spaced caps,
maximize raw accuracy, then minimize actual mean operations, then take the
lexicographically smallest threshold pair. Round the cheapest confidence route
up to the next whole percent of direct final cost for the first cap. This leaves
space for the planned small gates. Use 100% for the last cap. Reuse these same
caps for the learned comparison after checking feasibility. Keep a per-cap map
to distinct pairs so repeated selections do not become additional observations.

For a 224 x 224 input the arithmetic ledger charges two operations per convolution
or linear MAC, two for each batch-normalization affine transform, one per ReLU
or residual addition, eight comparisons per 3 x 3 max pool output, and N operations
per average of N values. The linear count includes bias. Each visited confidence
decision costs six (absolute value, negate, exponential, addition, reciprocal,
comparison). One class comparison is charged at the returned exit. This convention
assigns one operation to an exponential. It excludes preprocessing, indexing,
data movement and hardware overhead. Report normalized operations, with no
inference latency claim. A routed final image pays for both earlier exits.

## Original review checkpoint (shared durations, archived)

Official Waterbirds split: 4,795 train, 1,199 validation, 5,794 test.
For seeds 0–4, stratify validation by (bird, background) into 599 gate-fit and 600 threshold-selection images. Split official training 80/20, stratified by group, only to select head training duration. Reinitialize and refit all three heads on all official training images for the common selected duration. Never use official validation or test performance for head selection.

Pretrained torchvision ResNet18_Weights.IMAGENET1K_V1, frozen parameters and frozen batch-normalization statistics. Use the weights' deterministic preprocessing. Pooled layer2/layer3/layer4 features have dimensions 128/256/512. Three linear heads each output one logit. Prediction is logit >= 0; confidence is sigmoid(abs(logit)). Mean of three BCE losses, AdamW, learning rate 0.001, weight decay 0.0001, batch size 256, at most 200 selection epochs. Select earliest epoch attaining minimum mean internal holdout BCE, then refit from the same seed on full training. No class/background weighting or random augmentation. Cache float32 features keyed by image identity, metadata hash, preprocessing, backbone hash, and software versions.

At this checkpoint cache train and official validation features only; leave official test image inference and all official validation/test prediction metrics unopened. Gate and threshold partitions are prepared but not fitted. Report internal training-holdout metrics as development diagnostics, never as final test results.

## Learned routing on validation

Early logistic gate: early features + absolute early logit (129 inputs).
Middle logistic gate: middle features + absolute middle logit + signed early logit + disagreement (259 inputs).
For each seed, fit four independent L2 logistic models concurrently on all 599 gate-fit rows.
Middle training includes birds that an early policy might stop. Only birds that reach middle count
towards its routing outcomes. No background field, labels or future outputs enter the feature vector.
Stratify three shuffled folds by each gate's target using the seed. Fit continuous-input scaling on
each fold's training rows and leave disagreement binary. Minimize out-of-fold log loss over
C in {0.001, 0.01, 0.1, 1, 10}, breaking ties towards smaller C. Refit on gate-fit without class
weighting. Fold scaling into the saved linear weights and verify probabilities against scikit-learn.

- **Correctness** uses binary logistic regression to predict whether the current prediction is right.
  Its stop score is the estimated probability of correctness.
- **Gain** uses multinomial logistic regression to predict final correctness minus current correctness.
  The three classes are harm (−1), unchanged (0) and fix (+1). Unchanged includes two wrong answers.
  Let g = P(fix) − P(harm) and D be the remaining operations from this exit to routed final.
  The stop score is 0.5 − 0.5 × D_middle × g / D. This maps expected gain per operation into [0,1]
  with higher values favoring stopping. At early, this target approximates continuation by always
  going to final. The actual policy can exit at middle. Each exit has constant D, so rescaling by D
  preserves the ranking and quantile splits. The compute constraint acts through the joint threshold
  search. The new information relative to correctness is the estimated change in outcome.

Both policies pay for every visited gate. Charge one absolute value, three extra comparisons for
middle disagreement, two operations per input per output for the folded linear map, and a threshold
comparison. Correctness has one output and four sigmoid operations. Gain has three outputs, thirteen
stable softmax operations and three for the net gain and stop score with a precomputed multiplier.
The [ledger](../reports/gates/operations.json) includes earlier decisions on all deeper routes.

Compare learned and confidence routing using the same 11-quantile threshold grid plus always/never-stop endpoints per exit (at most 169 pairs). Choose highest validation accuracy under each of 10 shared compute caps in the overlapping feasible range, up to final-only reference compute; tie-break by lower cost then deterministic threshold order. Deduplicate repeated selections. No privileged 85% operating point. Lock thresholds before testing.

The learned [snapshot](../reports/gates/lock.json) records raw grid winners (`early`, `middle`)
and deployment thresholds (`live_early`, `live_middle`) in selected.csv. An initial live GPU check
found a single route mismatch in seed 2 at an exact maximum-score cutoff. To avoid numerical ties,
move each learned cutoff at most 0.000001 inside the interval between the highest continuing and
lowest stopping scores, limited to half the gap. Preserve endpoints and every validation comparison.
Apply this deterministic rule after selection without consulting labels or test scores. The prior
confidence snapshot remains unchanged. Use the learned live thresholds for future inference and replay.

[Paired validation intervals](../reports/gates/paired.csv) use 2,000 Bayesian bootstrap draws
(seed 42), sharing each unique image's exponential weight across all appearances, policies and caps.
Within each seed normalize weights within groups, preserve group frequencies for overall accuracy,
and recompute worst group and gap. Average across seeds within each draw before taking paired
differences and the 2.5th and 97.5th percentiles. These descriptive intervals condition on fixed
models, splits and selected thresholds. They omit selection and retraining uncertainty and have
no multiple-comparison adjustment. Compare at shared caps and show actual costs separately.

## Future test comparison

Count all executed backbone stages, pooling, heads, gates, and scoring under one documented arithmetic convention. Reference cost is backbone + final head only. Plot test accuracy and typical–unusual gap against actual test compute, plus all four group accuracies. Report fixed early/middle/final controls. Typical accuracy averages the two matching groups; unusual accuracy averages the two mismatching groups. Report worst group, exit rates, paired uncertainty, and seed variation. Keep raw average separate from training-distribution-adjusted average, and weight compute consistently for adjusted comparisons.

Compare shallower/deeper actual policy outputs on divergent routes: wrong-to-correct, correct-to-wrong, wrong-to-wrong, correct-to-correct, split by group and which policy continued. Analyze middle gate on actually reached images. Test performance must not influence thresholds or choose which points to show.

Secondary ablations: no pooled features (retain current signed logit and magnitude), no prediction history, and original signed-logit inputs without explicit magnitude/disagreement. Wall-clock speed claims require timed conditional inference, not just replay.
