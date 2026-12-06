# Learning When To Think

Compare confidence routing with learned reliability across compute levels using one frozen ImageNet ResNet-18 and three binary Waterbirds heads.

## Current milestone

Implement and run steps 1–6: environment, official data audit, saved partitions, deterministic features, and head training for seeds 0–4. Stop for review before fitting gates or evaluating official test performance.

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

Commands and observed results will be added as each stage is verified.
