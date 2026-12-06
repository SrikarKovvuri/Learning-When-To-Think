# Head-training review checkpoint

Completed 2026-12-06. All three bird heads are trained and independently verified for seeds 0–4. Gate fitting, routing threshold selection, and official test performance evaluation have not started.

## What ran

- Official Waterbirds: 4,795 training, 1,199 validation, and 5,794 test images. All 11,788 files passed image verification; no exact byte-duplicate images were found.
- Each seed uses 3,836 training images for duration selection fitting and 959 internal training-holdout images for selection, followed by a fresh refit on all 4,795 training images.
- Official validation is partitioned into 599 gate-fit and 600 threshold-selection images per seed. Those model-selection stages have not run.
- One ImageNet-pretrained ResNet-18 remained frozen, including batch-normalization buffers. Early/middle/final pooled dimensions are 128/256/512. The three linear heads contain 899 parameters in total per seed.
- GPU feature extraction processed 5,994 training/validation images in 219.7 seconds on NVIDIA GeForce RTX 4060 Laptop GPU. No official test images were processed by the model.
- Heads were fitted on CPU from float32 cached vectors with AdamW (learning rate 0.001, weight decay 0.0001, batch size 256), averaging the three BCE losses.
- 200 selection epochs were run for each seed. The common refit durations were selected by minimum mean internal-holdout BCE, with the earliest minimum winning.

## Selected refit durations

- Seed 0: 198 epochs, then refit from the initial seed on all training images.
- Seed 1: 198 epochs, then refit from the initial seed on all training images.
- Seed 2: 200 epochs, then refit from the initial seed on all training images.
- Seed 3: 200 epochs, then refit from the initial seed on all training images.
- Seed 4: 196 epochs, then refit from the initial seed on all training images.

## Development accuracy

These are accuracies of the selected internal-holdout models, not official validation/test results and not an independent estimate after model selection. Mean and sample standard deviation summarize the five runs; they are not confidence intervals.

- Early: internal holdout 89.28% (seed SD 0.25 percentage points); final refit training accuracy 90.41%.
- Middle: internal holdout 91.20% (seed SD 0.37 percentage points); final refit training accuracy 92.45%.
- Final: internal holdout 95.47% (seed SD 0.52 percentage points); final refit training accuracy 98.14%.

## Group behavior to review

Mean selected internal-holdout accuracy across seeds, in early / middle / final order:

- Landbird on land: 98.34% / 99.06% / 98.91%; 700 images per internal holdout.
- Landbird on water: 26.49% / 28.65% / 70.81%; 37 images per internal holdout.
- Waterbird on land: 0.00% / 0.00% / 49.09%; 11 images per internal holdout.
- Waterbird on water: 74.88% / 80.85% / 90.81%; 211 images per internal holdout.

The early and middle heads perform poorly on unusual backgrounds despite substantially higher aggregate accuracy. The waterbird-on-land holdout contains only 11 images per seed, so its group accuracy is especially coarse. These findings are development diagnostics for review, not evidence about the unexamined official test set.

All selected durations are close to the 200-epoch limit; seeds 2 and 3 selected epoch 200. The configured training run is complete, but this does not establish full optimization convergence. The protocol was not extended or retuned after seeing these results.

The final head reaches its own lowest internal-holdout BCE earlier than the common selected duration, while the shallow heads continue improving. The agreed common-duration selection minimizes the mean of all three losses; it does not minimize each head individually. Individual-head minimum-BCE epochs were:

- Seed 0: early 200, middle 200, final 47.
- Seed 1: early 200, middle 200, final 72.
- Seed 2: early 200, middle 200, final 65.
- Seed 3: early 200, middle 200, final 56.
- Seed 4: early 200, middle 200, final 50.

The trained checkpoints retain the agreed common-duration rule. This tradeoff is presented for review rather than silently changing the protocol.

## Verification evidence

- 14 tests passed; see [test results](../reports/tests.xml). These cover split isolation, cache validity, frozen encoder behavior, learning, and the complete synthetic selection/refit flow.
- Backbone state hashes before and after extraction match exactly.
- All five final checkpoints reload successfully; recorded training and internal-holdout metrics were independently recomputed and matched exactly.
- Selected epochs agree with the minima in the saved selection histories, and every refit ran for its selected duration.
- Checkpoint source/config/manifest/cache hashes match the current project.
- Fresh GPU features were compared with cached features on eight training images (two per group). Head predictions agreed for every seed; maximum feature discrepancies were at float32 rounding scale.
- No official validation prediction metrics or official test prediction metrics were computed.

## Files to inspect

- [Protocol](protocol.md) and [training configuration](../configs/heads.json).
- [Model implementation](../lwtt/models.py), [head fitting](../lwtt/train_heads.py), and [independent verification](../lwtt/verify_heads.py).
- [Development results CSV](../reports/head_review.csv) and [verification report](../reports/head_verification.json).
- [Seed 0 artifacts](../artifacts/heads/seed_0), with corresponding directories for seeds 1–4. Each contains final and selection checkpoints, both learning histories, and a summary.

![Internal training-holdout learning curves](../reports/head_training_curves.png)

Run the non-training review check from the repo root with:

```powershell
.\.venv\Scripts\python.exe -m lwtt.verify_heads
```

The next milestone remains the agreed confidence-versus-learned routing comparison across compute levels. It has intentionally not been started.
