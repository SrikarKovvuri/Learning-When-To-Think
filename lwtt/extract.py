"""Cache train/validation features; do not run inference on official test images."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import platform
import subprocess
import time

import numpy as np
import torch
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from .common import ROOT, config, read_json, save_json, sha256
from .data import metadata
from .models import DIMS, EXITS, WEIGHTS, FrozenEncoder, deterministic, state_hash


class Images(Dataset):
    def __init__(self, frame, base):
        self.ids = frame.image_id.tolist()
        self.base = base
        self.transform = WEIGHTS.transforms()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        with Image.open(self.base / self.ids[index]) as picture:
            return self.transform(picture.convert("RGB"))


def load_cache():
    path = ROOT / "cache/features.pt"
    info = read_json(ROOT / "reports/feature_cache.json")
    if sha256(path) != info["cache_sha256"]:
        raise ValueError("Feature cache checksum mismatch")
    if info["transform"] != repr(WEIGHTS.transforms()) or info["weights"] != str(WEIGHTS):
        raise ValueError("Preprocessing/weights changed since extraction")
    if info["torch"] != str(torch.__version__) or info["torchvision"] != str(torchvision.__version__):
        raise ValueError("PyTorch/torchvision changed since extraction")
    frame, _, csv = metadata()
    if sha256(csv) != info["metadata_sha256"]:
        raise ValueError("Metadata changed since extraction")
    if sha256(ROOT / "reports/image_checksums.csv") != info["image_checksums_sha256"]:
        raise ValueError("Image audit changed since extraction")
    data = torch.load(path, map_location="cpu", weights_only=True)
    expected = frame.loc[frame.split != 2, "image_id"].tolist()
    if data["image_ids"] != expected or len(expected) != len(set(expected)):
        raise ValueError("Feature cache IDs/order mismatch")
    for name, dim in zip(EXITS, DIMS, strict=True):
        x = data[name]
        if x.shape != (len(expected), dim) or x.dtype != torch.float32 or not torch.isfinite(x).all():
            raise ValueError(f"Invalid {name} cache")
    if data["backbone_sha256"] != info["backbone_sha256"]:
        raise ValueError("Backbone fingerprint mismatch")
    return data, info


def main():
    cfg = config()
    if cfg["weights"] != str(WEIGHTS) or cfg["precision"] != "float32" or cfg["augmentation"]:
        raise ValueError("Unsupported extraction configuration")
    deterministic(0)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the recorded feature extraction")
    frame, base, csv = metadata()
    audit = read_json(ROOT / "reports/data_audit.json")
    if sha256(csv) != audit["metadata_sha256"] or not audit["all_images_verified"]:
        raise ValueError("Run the data audit before extraction")
    selected = frame[frame.split != 2].copy()
    images = Images(selected, base)
    loader = DataLoader(images, batch_size=cfg["extraction_batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], pin_memory=True)
    encoder = FrozenEncoder().cuda()
    before = state_hash(encoder)
    collected = {name: [] for name in EXITS}
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for batch_number, batch in enumerate(loader):
            features = encoder(batch.cuda(non_blocking=True))
            for name, value in zip(EXITS, features, strict=True):
                collected[name].append(value.cpu())
            if batch_number % 10 == 0:
                print(f"Features: {min((batch_number + 1) * cfg['extraction_batch_size'], len(images))}/{len(images)}", flush=True)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    after = state_hash(encoder)
    if before != after or any(p.requires_grad for p in encoder.parameters()) or encoder.training:
        raise AssertionError("Frozen encoder changed during extraction")
    data = {name: torch.cat(parts) for name, parts in collected.items()}
    data.update(image_ids=images.ids, backbone_sha256=before)
    path = ROOT / "cache/features.pt"
    path.parent.mkdir(exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save(data, temporary)
    temporary.replace(path)
    info = {
        "cache_sha256": sha256(path), "metadata_sha256": sha256(csv),
        "image_checksums_sha256": sha256(ROOT / "reports/image_checksums.csv"),
        "backbone_sha256": before, "backbone_after_sha256": after,
        "weights": str(WEIGHTS), "transform": repr(images.transform),
        "dtype": "float32", "n_images": len(images), "split_counts": {"train": 4795, "validation": 1199},
        "test_images_processed": 0, "dimensions": dict(zip(EXITS, DIMS, strict=True)),
        "extraction_seconds": elapsed, "batch_size": cfg["extraction_batch_size"],
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
    }
    save_json(ROOT / "reports/feature_cache.json", info)
    save_json(ROOT / "reports/environment.json", {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": str(torch.__version__), "torchvision": str(torchvision.__version__),
        "numpy": str(np.__version__), "cuda_available": True,
        "gpu": torch.cuda.get_device_name(0), "cuda_runtime": torch.version.cuda,
        "gpu_memory_bytes": torch.cuda.get_device_properties(0).total_memory,
        "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"], text=True).strip(),
    })
    load_cache()
    print(f"Verified cache: {len(images)} images, {elapsed:.1f}s, frozen state unchanged", flush=True)


if __name__ == "__main__":
    main()
