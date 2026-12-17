# Learning When To Think

Compare confidence, learned correctness and expected improvement across compute levels using one frozen ImageNet ResNet-18 and three binary Waterbirds heads.

## Final report

[Read the paper (PDF)](output/pdf/Learning-When-to-Think.pdf) or [download the editable Overleaf project (ZIP)](output/Learning-When-to-Think-Overleaf.zip). The paper reports validation results across ten compute budgets. The official test split remains unevaluated.

To edit the report, upload the ZIP as a new Overleaf project and compile [main.tex](paper/main.tex). The archive includes the ICML 2027 style files, bibliography and figures. To regenerate all three figures from the saved results, run [scripts/paper_plots.py](scripts/paper_plots.py) in the project environment.

## Run an end-to-end demo

After [local setup](#local-setup-windows-powershell), run `./.venv/Scripts/python.exe -m lwtt.download` to prepare the Waterbirds data, then run the command below. The repository includes the fitted heads, routers and selected thresholds. The demo loads two validation JPEGs, runs conditional inference on CPU and prints each policy's exit, prediction and arithmetic cost. It checks the answers against saved validation replay.

```powershell
.\.venv\Scripts\python.exe -m lwtt.demo
```

Use `--cap 90` to change the mean compute budget from the default 75%. Add `--video` to export a 30-second silent clip with FFmpeg. [Demo instructions and timed narration](docs/DEMO.md) explain the two contrasting examples.

## Current milestone

**[Explore the six gate ablations](docs/ABLATIONS.md)** across ten compute budgets and both training objectives. A logits-only gate increased overall accuracy at the 70% cap while reducing accuracy on both waterbird groups. Class balancing helped the original gain gate route more waterbirds on land to deeper heads at moderate budgets. All reported comparisons use validation data. The official test split remains untouched.

![Overall and group accuracies at a 70% cap](reports/ablations/accuracy_at_70.png)

## Reproduce the ablations

With the environment, data and original feature cache prepared, run `./scripts/run_ablations.ps1` to extract layer 1 validation features if necessary and reproduce the comparisons from the saved gates. Use `./scripts/run_ablations.ps1 -Train -Workers 12` to repeat the parallel fits. This requires the independent heads and prior routing reports, which are included in this repository. See [training](lwtt/ablations.py), [inputs and inference costs](lwtt/variants.py), [reporting](lwtt/ablation_report.py) and [GPU checks](lwtt/check_ablations.py).

The [original comparison](docs/GATE_REVIEW.md) covers the confidence, correctness and gain policies shown in the demo.

## Reproduce the learned comparison

With the environment, cache, independent heads and confidence reports prepared, run `./scripts/run_gates.ps1` to regenerate validation results from [saved gates](artifacts/gates). Add `-Train` to refit all 20 gates first. The script runs full sequential checks on CUDA. Run `./.venv/Scripts/python.exe -m pytest -q` for the unit tests.

- [Training](lwtt/train_gates.py) fits four models in parallel per seed using the [gate inputs, objectives and costs](lwtt/gates.py).
- [Threshold selection](lwtt/sweep_gates.py) uses the existing confidence caps. [Verification](lwtt/check_gates.py) compares every selected learned route against live inference.
- [Paired analysis](lwtt/compare.py) and [plots](lwtt/plot_gates.py) produce the [reports](reports/gates). The [protocol](docs/protocol.md) describes data boundaries, thresholds and uncertainty.

The [confidence review](docs/CONFIDENCE_REVIEW.md) documents independent stopping and the baseline. The [original head review](docs/HEAD_REVIEW.md) covers the archived shared-duration run.

## Reproduce the confidence baseline

With the environment and feature cache prepared as below, run `./scripts/run_confidence.ps1` from PowerShell. Add `-Train` to train missing seeds. To repeat training from scratch, use a separate checkout without the generated `artifacts/independent` directory. The original shared-duration run is optional for this workflow.

- [Independent stopping](lwtt/independent.py) uses [these overrides](configs/confidence.json) on the original optimizer configuration. Checkpoints and per-epoch histories live in [artifacts/independent](artifacts/independent).
- [Trace generation](lwtt/traces.py) verifies the checkpoints and maps validation predictions back to the cached features.
- [Operation counts](lwtt/costs.py), [conditional routing](lwtt/routing.py) and [validation sweep](lwtt/sweep.py) implement the confidence baseline.
- [Verification](lwtt/check_confidence.py) checks the saved selections and live GPU routes. [Plotting](lwtt/plot_confidence.py) generates the review figures.

The runner regenerates [confidence reports](reports/confidence), including the threshold snapshot. Keep the committed snapshot for comparisons. The validation results describe threshold selection performance. Reserve the official test split for the locked comparison.

## Local setup (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install -e . --no-deps
```

Use Python 3.12. CUDA is required for the recorded extraction run. Large local data, weights, caches, and the environment are ignored by Git; small trained heads, audit reports, manifests, and training histories are tracked.

See [the protocol](docs/protocol.md) for data boundaries and the agreed later routing experiment.

## Data provenance

Use the official Waterbirds v1.0 archive linked by [WILDS](https://github.com/p-lambda/wilds/blob/main/wilds/datasets/waterbirds_dataset.py), preserving the original split. Dataset use is restricted to non-commercial research and education; the dataset is not redistributed here. [Original authors](https://github.com/kohpangwei/group_DRO#waterbirds).

The commands below reproduce the implemented stages; observed results and limitations are recorded in the review.

## Prepare the cache and optionally reproduce the original head-training milestone

After installation, run the first four commands from the repository root to prepare the cache. The last two apply only to the archived shared-duration experiment on a fresh run.

```powershell
.\.venv\Scripts\python.exe -m lwtt.download
.\.venv\Scripts\python.exe -m lwtt.data
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m lwtt.extract
.\.venv\Scripts\python.exe -m lwtt.train_heads
.\.venv\Scripts\python.exe -m lwtt.verify_heads
```

Alternatively, use `scripts/run_heads.ps1` for a fresh run. Completed seeds are protected from accidental overwriting. To finish only missing seeds, pass e.g. `--seeds 2 3 4` to `lwtt.train_heads`. Verification can be rerun without training.

The GPU extracts frozen features. The 899 total head parameters train on CPU using the cached vectors. The cache contains official train and validation images only; no official test image inference occurs at this checkpoint. No official validation prediction metrics are computed.

## Original review artifacts

- `configs/heads.json`: prespecified training settings.
- `manifests/seed_*.json`: exact per-seed image partitions.
- `reports/data_audit.json` and `reports/image_checksums.csv`: image integrity, split counts, and byte-duplicate audit.
- `reports/environment.json` and `reports/environment-lock.txt`: the observed GPU/software environment.
- `reports/feature_cache.json`: preprocessing, cache checksums, frozen-backbone fingerprint, and extraction measurements.
- `artifacts/heads/seed_*/heads.pt`: final full-training refit, including all three heads, provenance, and training IDs.
- `artifacts/heads/seed_*/selection.pt`: best internal-holdout checkpoint before the full-training refit.
- `artifacts/heads/seed_*/selection_history.csv`, `refit_history.csv`, and `summary.json`: learning curves, selected epoch, and development metrics.
- `reports/head_review.csv`, `head_training_curves.png`, and `head_verification.json`: generated review outputs.

Internal-holdout metrics are used for epoch selection and are development diagnostics, not independent performance estimates. Full-training accuracy is explicitly labeled as training accuracy. Gate fitting, routing thresholds, and official test performance are reserved for the next milestone.

## Checks

Tests cover stratified split reproducibility, data-boundary rejection, a frozen encoder even when a parent calls `train()`, unchanged BN buffers and weights after a real head update, feature dimensions, BCE semantics, learning on synthetic data, full selection/refit/checkpoint flow, cache invalidation, and safe archive extraction.

The final verifier reloads all checkpoints, independently recomputes the saved development metrics, checks selected epochs against histories, checks source/config/data provenance, and compares cached features and head predictions with fresh GPU inference on eight official training images (two from each group).
