"""Validation-only threshold selection. All reported performance uses threshold_select."""
import itertools
import math

import numpy as np
import pandas as pd

from .common import ROOT, read_json, save_json, sha256
from .costs import ledger
from .independent import DEST, SETTINGS
from .models import EXITS
from .routing import replay
from .traces import REPORT

GROUPS = ("land_land", "land_water", "water_land", "water_water")


def selection_data(record):
    seed = record["seed"]
    path = REPORT / f"validation_{seed}.csv"
    if sha256(path) != record["trace_sha256"] or sha256(DEST / f"seed_{seed}/heads.pt") != record["heads_sha256"]:
        raise ValueError("Stale validation trace")
    trace = pd.read_csv(path, float_precision="round_trip")
    use = trace.loc[trace.partition == "threshold_select"].reset_index(drop=True)
    manifest = read_json(ROOT / f"manifests/seed_{seed}.json")
    if len(use) != 600 or sorted(use.image_id) != manifest["threshold_select"]:
        raise ValueError("Unexpected tuning set")
    return use


def thresholds(values):
    # Finite sentinels keep the serialized selection portable even for saturated scores.
    quantiles = np.quantile(values, np.linspace(0, 1, SETTINGS["quantiles"]))
    return np.unique(np.r_[0., quantiles, 2.])


def choose(grid, cap):
    feasible = [row for row in grid if row["compute"] <= cap]
    if not feasible:
        raise ValueError(f"No feasible pair for cap {cap}")
    return min(feasible, key=lambda r: (-r["accuracy"], r["compute"], r["early"], r["middle"]))


def metrics(routes, correct, groups, costs, reference):
    actual = correct[np.arange(len(routes)), routes]
    result = dict(accuracy=actual.mean(), compute=np.mean(np.asarray(costs)[routes]) / reference)
    for i, name in enumerate(EXITS):
        result["exit_" + name] = np.mean(routes == i)
    for i, group in enumerate(GROUPS):
        mask = groups == i
        result[group] = actual[mask].mean()
        result[group + "_n"] = int(mask.sum())
        for j, name in enumerate(EXITS):
            result[group + "_exit_" + name] = np.mean(routes[mask] == j)
    result["typical"] = (result["land_land"] + result["water_water"]) / 2
    result["unusual"] = (result["land_water"] + result["water_land"]) / 2
    result["gap"] = result["typical"] - result["unusual"]
    result["worst"] = min(result[g] for g in GROUPS)
    return result


def changes(data, correct, routes, seed, point):
    # Compare the policy's actual deeper output with stopping at early on those same birds.
    for i, group in enumerate(GROUPS):
        for j in (1, 2):
            mask = (routes == j) & (data.group.to_numpy() == i)
            before, after = correct[mask, 0], correct[mask, j]
            yield dict(seed=seed, point=point, group=group, deeper_exit=EXITS[j], continued=int(mask.sum()),
                       fixed=int((~before & after).sum()), introduced=int((before & ~after).sum()),
                       both_wrong=int((~before & ~after).sum()), both_correct=int((before & after).sum()))


def main():
    costs = ledger()
    save_json(REPORT / "operations.json", costs)
    fixed = list(costs["fixed"].values())
    dynamic = list(costs["confidence"].values())
    reference = costs["reference"]
    # Round inward to a whole percent, leaving room for the later lightweight gate overhead.
    caps = np.linspace(math.ceil(100 * dynamic[0] / reference) / 100, 1., SETTINGS["caps"])
    all_grid, points, mapping, controls, differences, outcomes = [], [], [], [], [], []
    for record in read_json(REPORT / "traces.json")["seeds"]:
        seed = record["seed"]
        data = selection_data(record)
        scores = data[["early_confidence", "middle_confidence"]].to_numpy()
        groups = data.group.to_numpy()
        correct = data[[name + "_correct" for name in EXITS]].to_numpy(dtype=bool)
        for i, name in enumerate(EXITS):
            routes = np.full(len(data), i)
            controls.append(dict(seed=seed, policy=name, **metrics(routes, correct, groups, fixed, reference)))
        grid = []
        for early, middle in itertools.product(*map(thresholds, scores.T)):
            routes = replay(scores, early, middle)
            grid.append(dict(seed=seed, early=early, middle=middle,
                             **metrics(routes, correct, groups, dynamic, reference)))
        all_grid.extend(grid)
        seen = {}
        for cap_id, cap in enumerate(caps):
            row = choose(grid, cap)
            pair = (row["early"], row["middle"])
            if pair not in seen:
                point = seen[pair] = len(seen)
                points.append(dict(point=point, **row))
                routes = replay(scores, *pair)
                differences.extend(changes(data, correct, routes, seed, point))
                predictions = data[[name + "_prediction" for name in EXITS]].to_numpy()
                outcomes.append(pd.DataFrame(dict(seed=seed, point=point, image_id=data.image_id,
                                                  exit=np.array(EXITS)[routes],
                                                  prediction=predictions[np.arange(len(data)), routes])))
            mapping.append(dict(seed=seed, cap_id=cap_id, cap=cap, point=seen[pair]))
        print(f"Seed {seed}: {len(grid)} pairs, {len(seen)} distinct selections")
    for filename, rows in (("grid", all_grid), ("selected", points), ("caps", mapping),
                           ("fixed", controls), ("changes_vs_early", differences)):
        pd.DataFrame(rows).to_csv(REPORT / f"{filename}.csv", index=False, lineterminator="\n")
    pd.concat(outcomes).to_csv(REPORT / "outcomes.csv", index=False, lineterminator="\n")
    locked = {name: sha256(REPORT / name) for name in
              ("selected.csv", "caps.csv", "operations.json", "traces.json")}
    save_json(REPORT / "confidence_lock.json", dict(files=locked, settings=SETTINGS, comparison=">=",
                                                   reference="fixed_final", partition="threshold_select"))


if __name__ == "__main__":
    main()
