# Experiment protocol

## Review checkpoint: heads only

Official Waterbirds split: 4,795 train, 1,199 validation, 5,794 test.
For seeds 0–4, stratify validation by (bird, background) into 599 gate-fit and 600 threshold-selection images. Split official training 80/20, stratified by group, only to select head training duration. Reinitialize and refit all three heads on all official training images for the common selected duration. Never use official validation or test performance for head selection.

Pretrained torchvision ResNet18_Weights.IMAGENET1K_V1, frozen parameters and frozen batch-normalization statistics. Use the weights' deterministic preprocessing. Pooled layer2/layer3/layer4 features have dimensions 128/256/512. Three linear heads each output one logit. Prediction is logit >= 0; confidence is sigmoid(abs(logit)). Mean of three BCE losses, AdamW, learning rate 0.001, weight decay 0.0001, batch size 256, at most 200 selection epochs. Select earliest epoch attaining minimum mean internal holdout BCE, then refit from the same seed on full training. No class/background weighting or random augmentation. Cache float32 features keyed by image identity, metadata hash, preprocessing, backbone hash, and software versions.

At this checkpoint cache train and official validation features only; leave official test image inference and all official validation/test prediction metrics unopened. Gate and threshold partitions are prepared but not fitted. Report internal training-holdout metrics as development diagnostics, never as final test results.

## Agreed later experiment (not run at this checkpoint)

Early logistic gate: early features + absolute early logit (129 inputs).
Middle logistic gate: middle features + absolute middle logit + signed early logit + disagreement (259 inputs).
Targets are current-head correctness. Fit gates independently/concurrently on gate-fit. Fit continuous-input scaling inside each CV fold; leave disagreement binary. Three-fold CV for C in {0.001, 0.01, 0.1, 1, 10}, selected by log loss. Refit on gate-fit. No target class balancing.

Compare learned and confidence routing using the same 11-quantile threshold grid plus always/never-stop endpoints per exit (at most 169 pairs). Choose highest validation accuracy under each of 10 shared compute caps in the overlapping feasible range, up to final-only reference compute; tie-break by lower cost then deterministic threshold order. Deduplicate repeated selections. No privileged 85% operating point. Lock thresholds before testing.

Count all executed backbone stages, pooling, heads, gates, and scoring under one documented arithmetic convention. Reference cost is backbone + final head only. Plot test accuracy and typical–unusual gap against actual test compute, plus all four group accuracies. Report fixed early/middle/final controls. Typical accuracy averages the two matching groups; unusual accuracy averages the two mismatching groups. Report worst group, exit rates, paired uncertainty, and seed variation. Keep raw average separate from training-distribution-adjusted average, and weight compute consistently for adjusted comparisons.

Compare shallower/deeper actual policy outputs on divergent routes: wrong-to-correct, correct-to-wrong, wrong-to-wrong, correct-to-correct, split by group and which policy continued. Analyze middle gate on actually reached images. Test performance must not influence thresholds or choose which points to show.

Secondary ablations: no pooled features (retain current signed logit and magnitude), no prediction history, and original signed-logit inputs without explicit magnitude/disagreement. Wall-clock speed claims require timed conditional inference, not just replay.
