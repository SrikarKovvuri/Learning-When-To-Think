"""Cross-check all selected validation routes and execute a stratified GPU probe."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import torch

from .common import config, read_json, save_json, sha256
from .costs import ledger
from .data import metadata
from .extract import Images
from .independent import DEST, SETTINGS
from .models import EXITS, BirdHeads, FrozenEncoder, deterministic, state_hash
from .routing import conditional
from .sweep import REPORT, selection_data


def read(name):
    return pd.read_csv(REPORT / f"{name}.csv", float_precision="round_trip")


@torch.inference_mode()
def main():
    deterministic()
    lock = read_json(REPORT / "confidence_lock.json")
    for filename, digest in lock["files"].items():
        if sha256(REPORT / filename) != digest:
            raise ValueError(f"Modified selection file: {filename}")
    costs = ledger()
    assert costs == read_json(REPORT / "operations.json")
    grid, caps, selected, outcomes, changes = map(read, ["grid", "caps", "selected", "outcomes", "changes_vs_early"])
    frame, base, _ = metadata()
    encoder = FrozenEncoder().cuda()
    before = state_hash(encoder)
    records = read_json(REPORT / "traces.json")["seeds"]
    assert [row["seed"] for row in records] == config()["seeds"]
    checks = []
    for record in records:
        seed = record["seed"]
        data = selection_data(record)
        candidates = grid[grid.seed == seed]
        chosen = selected[selected.seed == seed]
        limits = caps[caps.seed == seed]
        assert len(limits) == SETTINGS["caps"] and set(chosen.point) == set(limits.point)
        assert len(candidates) <= (SETTINGS["quantiles"] + 2) ** 2
        for cap in limits.itertuples():
            winner = candidates[candidates.compute <= cap.cap].sort_values(
                ["accuracy", "compute", "early", "middle"], ascending=[False, True, True, True]).iloc[0]
            actual = chosen[chosen.point == cap.point].iloc[0]
            assert (winner.early, winner.middle) == (actual.early, actual.middle)
        checkpoint = torch.load(DEST / f"seed_{seed}/heads.pt", map_location="cpu", weights_only=True)
        assert checkpoint["backbone_sha256"] == before
        heads = BirdHeads().eval().requires_grad_(False)
        heads.load_state_dict(checkpoint["state_dict"])
        heads.cuda()
        probe = data.groupby("group", group_keys=False).sample(n=8, random_state=seed)
        dataset = Images(probe, base)
        batch = torch.stack([dataset[i] for i in range(len(dataset))]).cuda()
        counter = 0
        for point in chosen.itertuples():
            rows = outcomes[(outcomes.seed == seed) & (outcomes.point == point.point)]
            assert rows.image_id.tolist() == data.image_id.tolist()
            names, preds = [], []
            for bird in data.itertuples():
                if bird.early_confidence >= point.early:
                    name = "early"
                elif bird.middle_confidence >= point.middle:
                    name = "middle"
                else:
                    name = "final"
                names.append(name)
                preds.append(getattr(bird, name + "_prediction"))
            assert names == rows.exit.tolist() and preds == rows.prediction.tolist()
            accuracy = (data.y == preds).mean()
            assert accuracy == point.accuracy
            compute = sum(costs["confidence"][name] for name in names) / (len(names) * costs["reference"])
            assert abs(compute - point.compute) < 1e-12
            c = changes[(changes.seed == seed) & (changes.point == point.point)]
            assert (c.continued == c.fixed + c.introduced + c.both_wrong + c.both_correct).all()
            assert c.fixed.sum() - c.introduced.sum() == (data.y == preds).sum() - data.early_correct.sum()
            exits, logits = conditional(encoder, heads, batch, point.early, point.middle)
            expected = rows.reset_index(drop=True).loc[probe.index]
            predicted = (logits >= 0).long().cpu().numpy()
            np.testing.assert_array_equal(np.asarray(EXITS)[exits.cpu().numpy()], expected.exit)
            np.testing.assert_array_equal(predicted, expected.prediction)
            expected_z = np.array([getattr(bird, name + "_logit")
                                   for bird, name in zip(probe.itertuples(), expected.exit, strict=True)])
            np.testing.assert_allclose(logits.cpu().numpy(), expected_z, atol=3e-5, rtol=1e-4)
            counter += len(probe)
        checks.append(dict(seed=seed, points=len(chosen), candidates=len(candidates),
                           replay_checks=len(chosen) * len(data), gpu_checks=counter))
        print(checks[-1], flush=True)
    assert state_hash(encoder) == before
    save_json(REPORT / "checks.json", dict(verified=checks, probe_per_group=8,
                                          gpu=torch.cuda.get_device_name(), backbone_sha256=before))


if __name__ == "__main__":
    main()
