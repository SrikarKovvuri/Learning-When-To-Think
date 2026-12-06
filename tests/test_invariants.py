import io
import tarfile

import numpy as np
import pandas as pd
import pytest
import torch

from lwtt.data import make_manifest, validate_manifest
from lwtt.download import safe_extract
from lwtt.models import BirdHeads, DIMS, FrozenEncoder, confidence, deterministic, predictions, state_hash
from lwtt.train_heads import epoch, loss, subset


@pytest.fixture
def official_frame():
    counts = {0: [3498, 184, 56, 1057], 1: [467, 466, 133, 133], 2: [2255, 2255, 642, 642]}
    rows = []
    for split, groups in counts.items():
        for group, count in enumerate(groups):
            rows.extend({"image_id": f"{split}/{group}/{i}.jpg", "split": split,
                         "group": group, "y": group // 2, "place": group % 2} for i in range(count))
    return pd.DataFrame(rows)


def test_stratified_manifests_reproduce_and_do_not_leak(official_frame):
    for seed in range(5):
        manifest = make_manifest(official_frame, seed, "metadata-hash")
        assert manifest == make_manifest(official_frame, seed, "metadata-hash")
        assert len(manifest["head_fit"]) == 3836
        assert len(manifest["head_tune"]) == 959
        assert len(manifest["head_train"]) == 4795
        for name in ("head_fit", "head_tune", "gate_fit", "threshold_select"):
            counts = official_frame.set_index("image_id").loc[manifest[name]].group.value_counts()
            assert len(counts) == 4
        corrupted = {**manifest, "gate_fit": manifest["gate_fit"] + [manifest["head_fit"][0]]}
        with pytest.raises(ValueError, match="Overlapping"):
            validate_manifest(corrupted, official_frame)


def test_head_data_access_rejects_official_validation_and_test(official_frame):
    cache = {"image_ids": official_frame.image_id.tolist()}
    cache.update({name: torch.zeros(len(official_frame), dim)
                  for name, dim in zip(("early", "middle", "final"), DIMS)})
    for split in (1, 2):
        ids = official_frame.loc[official_frame.split == split, "image_id"].iloc[:1].tolist()
        with pytest.raises(ValueError, match="official training"):
            subset(cache, official_frame, ids)


def test_encoder_stays_frozen_when_parent_trains():
    deterministic(0)
    encoder = FrozenEncoder(pretrained=False)
    heads = BirdHeads()
    parent = torch.nn.ModuleDict({"encoder": encoder, "heads": heads})
    parent.train()
    assert not encoder.training
    assert not encoder.backbone.bn1.training
    before = state_hash(encoder)
    initial_heads = state_hash(heads)
    images = torch.randn(2, 3, 224, 224)
    features = encoder(images)
    assert [tuple(x.shape) for x in features] == [(2, 128), (2, 256), (2, 512)]
    assert all(not x.requires_grad for x in features)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=0.01)
    loss(heads(features), torch.tensor([0.0, 1.0])).backward()
    optimizer.step()
    assert before == state_hash(encoder)
    assert initial_heads != state_hash(heads)
    assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
    with torch.no_grad():
        torch.testing.assert_close(features[-1], encoder.backbone(images), rtol=0, atol=0)


def test_mean_bce_is_average_of_head_losses():
    z = torch.tensor([[-5.0, 0.0, 2.0], [1.0, -1.0, 3.0]], requires_grad=True)
    y = torch.tensor([0.0, 1.0])
    expected = sum(torch.nn.functional.binary_cross_entropy_with_logits(z[:, k], y) for k in range(3)) / 3
    torch.testing.assert_close(loss(z, y), expected)


def test_prediction_boundary_and_symmetric_confidence():
    logits = torch.tensor([-5.0, -0.1, 0.0, 0.1, 5.0])
    assert predictions(logits).tolist() == [0, 0, 1, 1, 1]
    assert confidence(logits)[0] == confidence(logits)[-1]
    assert confidence(logits)[2] == 0.5


def test_all_three_heads_can_learn_signal():
    deterministic(1)
    y = torch.arange(64).remainder(2).float()
    signal = 2 * y - 1
    x = tuple(torch.zeros(64, dim) for dim in DIMS)
    for part in x:
        part[:, 0] = signal
    heads = BirdHeads()
    optimizer = torch.optim.AdamW(heads.parameters(), lr=0.1)
    generator = torch.Generator().manual_seed(1)
    for _ in range(60):
        epoch(heads, optimizer, x, y, 32, generator)
    assert float(loss(heads(x), y).detach()) < 0.1
    assert torch.equal(predictions(heads(x)), y[:, None].expand(-1, 3).long())


def test_archive_rejects_paths_outside_destination(tmp_path):
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        entry = tarfile.TarInfo("../escaped.txt")
        entry.size = 1
        stream.addfile(entry, io.BytesIO(b"x"))
    with pytest.raises(ValueError, match="Unsafe archive"):
        safe_extract(archive, tmp_path / "extract")
    assert not (tmp_path / "escaped.txt").exists()
