"""Cross-check scores on all validation rows and live routes on a fixed stratified GPU probe."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from itertools import product

import numpy as np
import torch

from .ablations import OUT, fingerprint, matrix, reload
from .common import ROOT, read_json, save_json
from .extract import Images
from .gates import POLICIES
from .history import load_history
from .independent import DEST
from .models import EXITS, BirdHeads, FrozenEncoder, deterministic, state_hash
from .routing import conditional, replay
from .sweep_gates import read
from .train_gates import verified_data
from .variants import VARIANTS, costs


@torch.inference_mode()
def main():
    deterministic()
    torch.set_num_threads(1)
    if read_json(OUT / "lock.json")["files"] != fingerprint():
        raise ValueError("Ablation snapshot changed")
    ledger = read_json(OUT / "operations.json")
    frames = [read(name, OUT).groupby(["seed", "variant", "policy"]) for name in ("scores", "selected")]
    encoder = FrozenEncoder().cuda()
    before = state_hash(encoder)
    csv, = (ROOT / "data/raw").rglob("metadata.csv")
    history = None
    checks = []
    for seed, cache, _, data in verified_data():
        if history is None:
            history = load_history(cache, read_json(ROOT / "reports/feature_cache.json"))
        saved = torch.load(DEST / f"seed_{seed}/heads.pt", weights_only=True, map_location="cpu")
        assert saved["backbone_sha256"] == before
        heads = BirdHeads().eval().requires_grad_(False)
        heads.load_state_dict(saved["state_dict"])
        heads.cuda()
        gates = reload(seed)
        probe = data.groupby("group", group_keys=False).sample(n=8, random_state=seed)
        dataset = Images(probe, csv.parent)
        images = torch.stack([dataset[i] for i in range(len(dataset))]).cuda()
        logits = probe[[n + "_logit" for n in EXITS]].to_numpy()
        for v, p in product(VARIANTS, POLICIES):
            assert ledger[v][p] == costs(v, p)
            scores, selected = [frame.get_group((seed, v, p)) for frame in frames]
            assert scores.image_id.tolist() == data.image_id.tolist()
            values = scores[["early", "middle"]].to_numpy()
            pair = []
            for i, name in enumerate(EXITS[:2]):
                gate = gates[v, p, name]
                x = torch.from_numpy(matrix(v, data, cache, history, name))
                np.testing.assert_allclose(gate.stop_score(x).numpy(), values[:, i], atol=1e-12, rtol=1e-12)
                pair.append(gate.cuda())
            for row in selected.itertuples():
                cuts = (row.live_early, row.live_middle)
                np.testing.assert_array_equal(values >= cuts, values >= (row.early, row.middle))
                expected = replay(values[probe.index], *cuts)
                routes, z = conditional(encoder, heads, images, *cuts, pair)
                np.testing.assert_array_equal(routes.cpu().numpy(), expected,
                                              err_msg=f"seed {seed} {v} {p} point {row.point}")
                want = logits[np.arange(len(probe)), expected]
                np.testing.assert_array_equal(z.cpu().numpy() >= 0, want >= 0)
                np.testing.assert_allclose(z.cpu().numpy(), want, atol=3e-5, rtol=1e-4)
            checks.append(dict(seed=seed, variant=v, policy=p, points=len(selected),
                               replay_checks=len(data) * len(selected), gpu_checks=len(probe) * len(selected)))
        print(f"Seed {seed}: verified all 12 policies", flush=True)
    assert state_hash(encoder) == before
    result = dict(gpu=torch.cuda.get_device_name(), backbone_sha256=before,
                  probe_per_group=8, verified=checks, test_images=0)
    save_json(OUT / "checks.json", result)
    print({k: sum(r[k] for r in checks) for k in ("points", "replay_checks", "gpu_checks")})


if __name__ == "__main__":
    main()
