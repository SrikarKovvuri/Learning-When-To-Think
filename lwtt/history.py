"""Extract pooled layer1 features for official validation images only."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib

import pandas as pd
import torch
from torch.utils.data import DataLoader

from .common import ROOT, config, sha256
from .extract import Images, load_cache
from .models import FrozenEncoder, deterministic, state_hash

PATH = ROOT / "cache/history.pt"


def validation_rows(cache, info):
    path = ROOT / "reports/image_checksums.csv"
    if sha256(path) != info["image_checksums_sha256"] or cache["backbone_sha256"] != info["backbone_sha256"]:
        raise ValueError("History source mismatch")
    audit = pd.read_csv(path)
    eligible = audit.loc[audit.split != 2].reset_index(drop=True)
    if eligible.image_id.tolist() != cache["image_ids"] or not eligible.image_id.is_unique:
        raise ValueError("Feature cache and audit IDs differ")
    val = eligible.loc[eligible.split == 1]
    if len(val) != info["split_counts"]["validation"]:
        raise ValueError("Wrong validation size")
    return val


def checksum(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def load_history(cache, info):
    """Align to load_cache() row IDs. Training rows intentionally contain NaNs."""
    val = validation_rows(cache, info)
    saved = torch.load(PATH, map_location="cpu", weights_only=True)
    if saved["source"] != info or saved["image_ids"] != val.image_id.tolist():
        raise ValueError("History provenance mismatch")
    x = saved["layer1"]
    if (x.shape != (len(val), 64) or x.dtype != torch.float32 or not torch.isfinite(x).all()
            or saved["sha256"] != checksum(x)):
        raise ValueError("Invalid layer1 features")
    history = torch.full((len(cache["image_ids"]), 64), torch.nan, dtype=torch.float32)
    history[val.index.to_list()] = x
    return history


@torch.inference_mode()
def extract(cache, info):
    val = validation_rows(cache, info)
    csv, = (ROOT / "data/raw").rglob("metadata.csv")
    if sha256(csv) != info["metadata_sha256"]:
        raise ValueError("Metadata changed")
    images = Images(val, csv.parent)
    encoder = FrozenEncoder().cuda()
    b = encoder.backbone
    if state_hash(encoder) != info["backbone_sha256"]:
        raise ValueError("The original encoder is required")
    for row in val.itertuples():
        if sha256(csv.parent / row.image_id) != row.sha256:
            raise ValueError("Validation image changed")
    features = []
    seen = 0
    for batch in DataLoader(images, batch_size=config()["extraction_batch_size"], shuffle=False):
        x = b.layer1(b.maxpool(b.relu(b.bn1(b.conv1(batch.cuda())))))
        features.append(b.avgpool(x).flatten(1).cpu())
        # Verify the image, preprocessing and row mapping against the existing cache.
        indices = val.index[seen:seen + len(batch)].to_list()
        early = b.avgpool(b.layer2(x)).flatten(1).cpu()
        torch.testing.assert_close(early, cache["early"][indices], atol=3e-5, rtol=1e-4)
        seen += len(batch)
        print(f"Layer1 validation: {seen}/{len(val)}", flush=True)
    if state_hash(encoder) != info["backbone_sha256"] or encoder.training:
        raise RuntimeError("Frozen encoder changed")
    layer1 = torch.cat(features)
    saved = dict(source=info, image_ids=images.ids, layer1=layer1, sha256=checksum(layer1))
    temporary = PATH.with_suffix(".tmp")
    torch.save(saved, temporary)
    temporary.replace(PATH)


def main():
    deterministic()
    cache, info = load_cache()
    if not PATH.exists():
        extract(cache, info)
    history = load_history(cache, info)
    print(f"Verified {torch.isfinite(history).all(dim=1).sum()} validation layer1 vectors")


if __name__ == "__main__":
    main()
