"""Paired comparisons on the threshold-selection birds at each shared cap."""
from itertools import combinations

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .common import read_json
from .gates import POLICIES
from .models import EXITS
from .sweep import GROUPS, selection_data
from .sweep_gates import OUT, REPORT, locked_files, read, write

ALL = ("confidence", *POLICIES)
MEASURES = ["compute", "accuracy", "gap", "typical", "unusual", "worst", *GROUPS,
            *["exit_" + name for name in EXITS]]
DRAWS = 2000


def combined(name):
    return pd.concat([read(name, REPORT).assign(policy="confidence"), read(name)], ignore_index=True)


def changes(before, after):
    return dict(n=len(before), fixed=int((~before & after).sum()), introduced=int((before & ~after).sum()),
                both_correct=int((before & after).sum()), both_wrong=int((~before & ~after).sum()))


def compare_routes(seed, cap, data, routes, correct):
    groups = data.group.to_numpy()
    for i, group in enumerate(GROUPS):
        for a, b in combinations(ALL, 2):
            for shallow, deep in ((a, b), (b, a)):
                mask = (groups == i) & (routes[shallow] < routes[deep])
                yield dict(seed=seed, cap=cap, group=group, shallow=shallow, deep=deep,
                           **changes(correct[shallow][mask], correct[deep][mask]))


def paired_draws(weights, groups, ok):
    # One weight per distinct bird, shared by all seed appearances, caps and policies.
    # Keep each seed's group frequencies fixed. Columns correspond to policy/cap pairs.
    acc = []
    for i in range(4):
        mask = groups == i
        w = weights[:, mask]
        acc.append((w @ ok[mask]) / w.sum(axis=1, keepdims=True))
    overall = sum(a * (groups == i).mean() for i, a in enumerate(acc))
    gap = (acc[0] + acc[3] - acc[1] - acc[2]) / 2
    return np.stack([overall, gap, np.minimum.reduce(acc), *acc], axis=-1)


def main():
    if read_json(OUT / "lock.json")["files"] != locked_files():
        raise ValueError("Selection changed")
    points = combined("caps").merge(combined("selected"), on=["seed", "policy", "point"], validate="m:1")
    outcomes = combined("outcomes").groupby(["seed", "policy", "point"])
    means = points.groupby(["cap", "policy"])[MEASURES].mean()
    write("by_cap", means.join(points.groupby(["cap", "policy"])[MEASURES].std().add_suffix("_sd")).reset_index())
    records = read_json(REPORT / "traces.json")["seeds"]
    datasets = {r["seed"]: selection_data(r) for r in records}
    ids = sorted(set().union(*(set(d.image_id) for d in datasets.values())))
    weights = np.random.default_rng(42).exponential(size=(DRAWS, len(ids)))
    weights = pd.DataFrame(weights, columns=ids)
    draws, divergent, stops, reached = [], [], [], []
    for seed, data in datasets.items():
        rows = points[points.seed == seed].set_index(["cap", "policy"]).sort_index()
        if not rows.index.equals(means.index):
            raise ValueError("Incomplete seed or different cap order")
        results = {}
        for cap, subset in rows.groupby(level="cap"):
            routes, correct = {}, {}
            for policy in ALL:
                point = subset.loc[(cap, policy), "point"]
                out = outcomes.get_group((seed, policy, point))
                assert out.image_id.tolist() == data.image_id.tolist()
                r = routes[policy] = pd.Categorical(out.exit, categories=EXITS).codes
                assert np.all(r >= 0)
                prediction = data[[x + "_prediction" for x in EXITS]].to_numpy()[np.arange(len(data)), r]
                np.testing.assert_array_equal(prediction, out.prediction)
                ok = correct[policy] = results[cap, policy] = out.prediction.to_numpy() == data.y.to_numpy()
                assert ok.mean() == subset.loc[(cap, policy), "accuracy"]
                for i, group in enumerate(GROUPS):
                    mask = (data.group.to_numpy() == i) & (r < 2)
                    stops.append(dict(seed=seed, cap=cap, policy=policy, group=group,
                                      **changes(ok[mask], data.final_correct.to_numpy(bool)[mask])))
                for i, name in enumerate(EXITS[:2]):
                    active = r >= i
                    now = data[name + "_correct"].to_numpy(bool)
                    deeper = r > i
                    reached.append(dict(seed=seed, cap=cap, policy=policy, exit=name, reached=int(active.sum()),
                                        current_correct=int(now[active].sum()), stopped_correct=int(ok[r == i].sum()),
                                        **changes(now[deeper], ok[deeper])))
            divergent.extend(compare_routes(seed, cap, data, routes, correct))
        matrix = np.column_stack([results[key] for key in rows.index])
        draws.append(paired_draws(weights[data.image_id].to_numpy(), data.group.to_numpy(), matrix))
    write("divergent", divergent)
    write("stops_vs_final", stops)
    write("reached", reached)
    average = np.mean(draws, axis=0)
    paired = []
    for cap in means.index.levels[0]:
        for a, b in combinations(ALL, 2):
            diff = average[:, means.index.get_loc((cap, b))] - average[:, means.index.get_loc((cap, a))]
            delta = means.loc[(cap, b)] - means.loc[(cap, a)]
            for j, metric in enumerate(["accuracy", "gap", "worst", *GROUPS]):
                lo, hi = np.quantile(diff[:, j], [.025, .975])
                paired.append(dict(cap=cap, policy=b, reference=a, metric=metric, delta=delta[metric],
                                   low=lo, high=hi, compute_delta=delta["compute"]))
    write("paired", paired)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
