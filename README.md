# Learning When To Think

Compare confidence routing with learned reliability across compute levels using one frozen ImageNet ResNet-18 and three binary Waterbirds heads.

## Current milestone

**Completed:** steps 1–6, including verified head training for seeds 0–4. Read the [head-training review](docs/HEAD_REVIEW.md). Work stops here for review before fitting gates or evaluating official test performance.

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

## Run the head-training milestone

After installation, run these stages from the repository root:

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

## Review artifacts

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
