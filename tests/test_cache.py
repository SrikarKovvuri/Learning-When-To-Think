"""Reject caches that are stale, malformed, or include official test IDs."""
import pandas as pd
import pytest
import torch

import lwtt.extract as extraction
from lwtt.common import save_json, sha256
from lwtt.models import DIMS, EXITS, WEIGHTS


@pytest.fixture
def feature_cache(tmp_path, monkeypatch):
    (tmp_path / "cache").mkdir()
    (tmp_path / "reports").mkdir()
    csv = tmp_path / "metadata.csv"
    csv.write_text("fixed metadata\n", encoding="utf-8")
    checksums = tmp_path / "reports/image_checksums.csv"
    checksums.write_text("fixed image checksums\n", encoding="utf-8")
    frame = pd.DataFrame({"image_id": ["train-a", "train-b", "val-a", "test-a"], "split": [0, 0, 1, 2]})
    data = {name: torch.zeros(3, dim) for name, dim in zip(EXITS, DIMS)}
    data.update(image_ids=["train-a", "train-b", "val-a"], backbone_sha256="backbone")
    path = tmp_path / "cache/features.pt"
    torch.save(data, path)
    info = {
        "cache_sha256": sha256(path), "metadata_sha256": sha256(csv),
        "image_checksums_sha256": sha256(checksums), "backbone_sha256": "backbone",
        "transform": repr(WEIGHTS.transforms()), "weights": str(WEIGHTS),
        "torch": str(torch.__version__), "torchvision": str(extraction.torchvision.__version__),
    }
    save_json(tmp_path / "reports/feature_cache.json", info)
    monkeypatch.setattr(extraction, "ROOT", tmp_path)
    monkeypatch.setattr(extraction, "metadata", lambda: (frame, tmp_path, csv))
    return tmp_path, data, info


def test_valid_cache_preserves_order(feature_cache):
    _, _, _ = feature_cache
    loaded, _ = extraction.load_cache()
    assert loaded["image_ids"] == ["train-a", "train-b", "val-a"]


@pytest.mark.parametrize("mutation", ["test_id", "nan", "dimension", "fingerprint"])
def test_cache_rejects_invalid_content(feature_cache, mutation):
    root, data, info = feature_cache
    if mutation == "test_id":
        data["image_ids"][-1] = "test-a"
    elif mutation == "nan":
        data["early"][0, 0] = float("nan")
    elif mutation == "dimension":
        data["middle"] = torch.zeros(3, 255)
    else:
        data["backbone_sha256"] = "different-backbone"
    torch.save(data, root / "cache/features.pt")
    info["cache_sha256"] = sha256(root / "cache/features.pt")
    save_json(root / "reports/feature_cache.json", info)
    with pytest.raises(ValueError):
        extraction.load_cache()


def test_cache_rejects_changed_metadata(feature_cache):
    root, _, _ = feature_cache
    (root / "metadata.csv").write_text("changed metadata", encoding="utf-8")
    with pytest.raises(ValueError, match="Metadata changed"):
        extraction.load_cache()
