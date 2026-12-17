"""Layer1 history must line up with the existing cache, including its non-validation rows."""
import pytest
import torch

from lwtt import history
from lwtt.common import sha256


@pytest.fixture
def saved_history(tmp_path, monkeypatch):
    audit = tmp_path / "reports/image_checksums.csv"
    audit.parent.mkdir()
    audit.write_text("image_id,split\na,1\nb,0\nc,2\nd,1\n", encoding="utf-8")
    cache = dict(backbone_sha256="frozen", image_ids=["a", "b", "d"])
    info = dict(image_checksums_sha256=sha256(audit), split_counts={"validation": 2},
                backbone_sha256="frozen", cache_sha256="source")
    x = torch.arange(128, dtype=torch.float32).reshape(2, 64)
    saved = dict(source=info.copy(), image_ids=["a", "d"], layer1=x, sha256=history.checksum(x))
    monkeypatch.setattr(history, "ROOT", tmp_path)
    monkeypatch.setattr(history, "PATH", tmp_path / "history.pt")
    return cache, info, saved


def test_history_alignment(saved_history):
    cache, info, saved = saved_history
    torch.save(saved, history.PATH)
    x = history.load_history(cache, info)
    assert x.shape == (3, 64)
    assert torch.isnan(x[1]).all()
    torch.testing.assert_close(x[[0, 2]], saved["layer1"])


@pytest.mark.parametrize("change", ["test", "train", "order", "source", "checksum"])
def test_history_rejects_stale_features(saved_history, change):
    cache, info, saved = saved_history
    if change == "test":
        saved["image_ids"][0] = "c"
    elif change == "train":
        saved["image_ids"][0] = "b"
    elif change == "order":
        saved["image_ids"].reverse()
    elif change == "source":
        info["cache_sha256"] = "other"
    else:
        saved["layer1"][1, 0] += 1
    torch.save(saved, history.PATH)
    with pytest.raises(ValueError):
        history.load_history(cache, info)
