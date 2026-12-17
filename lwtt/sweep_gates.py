"""Validation-only comparison using the locked confidence caps and the same search."""
from itertools import product

import numpy as np
import pandas as pd
import torch

from .common import ROOT, config, read_json, save_json, sha256
from .gates import Gate, POLICIES, gate_costs
from .models import EXITS, deterministic
from .routing import replay
from .sweep import choose, metrics, thresholds
from .traces import REPORT
from .train_gates import DEST, JOBS, local_features, verified_data

OUT = ROOT / "reports/gates"


def load_gates(seed, policy):
    state = read_json(DEST / f"seed_{seed}.json")
    if (state["seed"] != seed or state["manifest_sha256"] != sha256(ROOT / f"manifests/seed_{seed}.json")
            or state["traces_sha256"] != sha256(REPORT / "traces.json")
            or [(g["policy"], g["exit"]) for g in state["gates"]] != list(JOBS)
            or any(g["seed"] != seed for g in state["gates"])):
        raise ValueError("Gate provenance mismatch")
    return [Gate(g) for g in state["gates"] if g["policy"] == policy]


def score(data, cache, gates):
    return torch.stack([gate(*local_features(data, cache, gate.exit)) for gate in gates], dim=1).numpy()


def stable_cut(values, threshold):
    """Keep the quantile split but avoid exact ties with floating point GPU outputs."""
    lower = values[values < threshold]
    upper = values[values >= threshold]
    if not len(lower) or not len(upper):
        return threshold
    lo, hi = lower.max(), upper.min()
    margin = min(1e-6, (hi - lo) / 2)
    cut = np.clip(threshold, lo + margin, hi - margin)
    return cut if lo < cut <= hi else threshold


def grid_search(seed, policy, scores, correct, groups, limits, *, costs=None):
    if costs is None:
        costs = gate_costs(policy)
    grid = []
    for a, b in product(*map(thresholds, scores.T)):
        routes = replay(scores, a, b)
        result = metrics(routes, correct, groups, list(costs["routed"].values()), costs["reference"])
        grid.append(dict(seed=seed, policy=policy, early=a, middle=b, **result))
    selected, assignments = {}, []
    for limit in limits.itertuples():
        best = choose(grid, limit.cap)
        key = (best["early"], best["middle"])
        row = selected.setdefault(key, dict(point=len(selected), **best,
                                           live_early=stable_cut(scores[:, 0], key[0]),
                                           live_middle=stable_cut(scores[:, 1], key[1])))
        assignments.append(dict(seed=seed, policy=policy, cap_id=limit.cap_id, cap=limit.cap, point=row["point"]))
    return grid, list(selected.values()), assignments


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")


def read(name, directory=OUT):
    return pd.read_csv(directory / f"{name}.csv", float_precision="round_trip")


def locked_files():
    paths = [OUT / name for name in ("selected.csv", "caps.csv", "operations.json", "scores.csv")]
    paths += [DEST / f"seed_{s}.json" for s in config()["seeds"]]
    paths += [REPORT / "confidence_lock.json"]
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in paths}


def main():
    deterministic()
    OUT.mkdir(parents=True, exist_ok=True)
    limits = read("caps", REPORT)
    grid, selected, mapping, traces, outcomes = [], [], [], [], []
    for seed, cache, _, data in verified_data():
        correct = data[[n + "_correct" for n in EXITS]].to_numpy(dtype=bool)
        pred = data[[n + "_prediction" for n in EXITS]].to_numpy()
        for policy in POLICIES:
            scores = score(data, cache, load_gates(seed, policy))
            traces.append(pd.DataFrame(dict(seed=seed, policy=policy, image_id=data.image_id,
                                            early=scores[:, 0], middle=scores[:, 1])))
            rows, points, caps = grid_search(seed, policy, scores, correct, data.group.to_numpy(),
                                             limits[limits.seed == seed])
            grid.extend(rows)
            selected.extend(points)
            mapping.extend(caps)
            for row in points:
                routes = replay(scores, row["early"], row["middle"])
                outcomes.append(pd.DataFrame(dict(seed=seed, policy=policy, point=row["point"],
                                                  image_id=data.image_id, exit=np.array(EXITS)[routes],
                                                  prediction=pred[np.arange(len(data)), routes])))
            print(seed, policy, len(rows), len(points), flush=True)
    write("grid", grid)
    write("selected", selected)
    write("caps", mapping)
    write("scores", pd.concat(traces))
    write("outcomes", pd.concat(outcomes))
    save_json(OUT / "operations.json", {p: gate_costs(p) for p in POLICIES})
    save_json(OUT / "lock.json", dict(files=locked_files(), partition="threshold_select", comparison=">=",
                                      thresholds=["live_early", "live_middle"],
                                      gain_reference="final", reference="fixed_final"))


if __name__ == "__main__":
    main()
