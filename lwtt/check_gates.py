"""Verify locked selections, fit/tune provenance and live conditional GPU inference."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from .common import read_json, save_json
from .costs import ledger
from .data import metadata
from .extract import Images
from .gates import POLICIES, gate_costs
from .independent import DEST
from .models import EXITS, BirdHeads, FrozenEncoder, deterministic, state_hash
from .routing import conditional
from .sweep import metrics
from .sweep_gates import OUT, REPORT, load_gates, locked_files, read, score
from .train_gates import verified_data


@torch.inference_mode()
def main():
    deterministic()
    assert read_json(OUT / "lock.json")["files"] == locked_files()
    assert read_json(OUT / "operations.json") == {p: gate_costs(p) for p in POLICIES}
    grid, caps, selected, scores, outcomes = map(read, ["grid", "caps", "selected", "scores", "outcomes"])
    limits = read("caps", REPORT)
    encoder = FrozenEncoder().cuda()
    before = state_hash(encoder)
    _, base, _ = metadata()
    checks = []
    for seed, cache, _, data in verified_data():
        checkpoint = torch.load(DEST / f"seed_{seed}/heads.pt", weights_only=True, map_location="cpu")
        assert checkpoint["backbone_sha256"] == before
        heads = BirdHeads().eval().requires_grad_(False)
        heads.load_state_dict(checkpoint["state_dict"])
        heads.cuda()
        dataset = Images(data, base)
        images = torch.stack([dataset[i] for i in range(len(data))])
        correct = data[[n + "_correct" for n in EXITS]].to_numpy(dtype=bool)
        logits = data[[n + "_logit" for n in EXITS]].to_numpy()
        for policy in POLICIES:
            def subset(frame):
                return frame[(frame.seed == seed) & (frame.policy == policy)]
            gates = load_gates(seed, policy)
            saved = subset(scores)
            assert saved.image_id.tolist() == data.image_id.tolist()
            z = score(data, cache, gates)
            np.testing.assert_array_equal(z, saved[["early", "middle"]].to_numpy())
            candidates, chosen, mapping = map(subset, (grid, selected, caps))
            assert mapping.cap.tolist() == limits[limits.seed == seed].cap.tolist()
            assert set(chosen.point) == set(mapping.point)
            for cap in mapping.itertuples():
                best = candidates[candidates.compute <= cap.cap].sort_values(
                    ["accuracy", "compute", "early", "middle"], ascending=[False, True, True, True]).iloc[0]
                actual = chosen[chosen.point == cap.point].iloc[0]
                assert (actual.early, actual.middle) == (best.early, best.middle)
            gates = [g.cuda() for g in gates]
            for point in chosen.itertuples():
                rows = subset(outcomes)
                rows = rows[rows.point == point.point]
                assert rows.image_id.tolist() == data.image_id.tolist()
                expected = np.array([0 if a >= point.early else 1 if b >= point.middle else 2 for a, b in z])
                np.testing.assert_array_equal(z >= [point.early, point.middle],
                                              z >= [point.live_early, point.live_middle])
                expected_z = logits[np.arange(len(data)), expected]
                np.testing.assert_array_equal(rows.exit, np.array(EXITS)[expected])
                np.testing.assert_array_equal(rows.prediction, expected_z >= 0)
                costs = gate_costs(policy)["routed"]
                result = metrics(expected, correct, data.group.to_numpy(), list(costs.values()), ledger()["reference"])
                for key, value in result.items():
                    assert value == getattr(point, key)
                batches = [conditional(encoder, heads, x.cuda(), point.live_early, point.live_middle, gates)
                           for x in images.split(64)]
                exits, live_z = [torch.cat(parts).cpu().numpy() for parts in zip(*batches)]
                np.testing.assert_array_equal(exits, expected, err_msg=f"{seed} {policy} {point.point}")
                np.testing.assert_array_equal(live_z >= 0, expected_z >= 0)
                np.testing.assert_allclose(live_z, expected_z, atol=3e-5, rtol=1e-4)
            checks.append(dict(seed=seed, policy=policy, selected=len(chosen), candidates=len(candidates),
                               replay_and_gpu_checks=len(chosen) * len(data)))
            print(checks[-1], flush=True)
    assert state_hash(encoder) == before
    save_json(OUT / "checks.json", dict(verified=checks, backbone_sha256=before,
                                       gpu=torch.cuda.get_device_name(), batch_size=64))


if __name__ == "__main__":
    main()
