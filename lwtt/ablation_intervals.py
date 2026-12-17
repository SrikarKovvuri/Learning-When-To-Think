"""Paired validation uncertainty against the original logistic policy and confidence."""
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .ablation_report import OUT, REPORT, load_inputs, route
from .common import read_json
from .compare import DRAWS, paired_draws
from .models import EXITS
from .sweep import GROUPS, selection_data


def main():
    points, scores, _, _ = load_inputs()
    keys = ["cap", "variant", "policy"]
    measures = ["accuracy", "gap", "worst", *GROUPS]
    means = points.groupby(keys)[measures + ["compute"]].mean()
    data = {r["seed"]: selection_data(r) for r in read_json(REPORT / "traces.json")["seeds"]}
    ids = sorted(set().union(*(set(d.image_id) for d in data.values())))
    weights = pd.DataFrame(np.random.default_rng(42).exponential(size=(DRAWS, len(ids))), columns=ids)
    average = np.zeros((DRAWS, len(means), len(measures)))
    for seed, d in data.items():
        # Use identical random weights for every appearance of a bird across all experiments.
        z = {("baseline", "confidence"): d[["early_confidence", "middle_confidence"]].to_numpy()}
        for k, sub in scores[scores.seed == seed].groupby(["variant", "policy"]):
            z[k] = sub.set_index("image_id").loc[d.image_id, ["early", "middle"]].to_numpy()
        correct = d[[n + "_correct" for n in EXITS]].to_numpy(bool)
        ordered = points[points.seed == seed].sort_values(keys)
        assert ordered.set_index(keys).index.equals(means.index)
        ok = np.column_stack([correct[np.arange(len(d)), route(z[row.variant, row.policy], row)]
                              for row in ordered.itertuples()])
        np.testing.assert_array_equal(ok.mean(axis=0), ordered.accuracy)
        average += paired_draws(weights[d.image_id].to_numpy(), d.group.to_numpy(), ok) / len(data)
    rows = []
    for j, (cap, variant, policy) in enumerate(means.index):
        if variant == "baseline":
            continue
        for ref in ("confidence", policy):
            k = means.index.get_loc((cap, "baseline", ref))
            diff = means.iloc[j] - means.iloc[k]
            lo, hi = np.quantile(average[:, j] - average[:, k], [.025, .975], axis=0)
            for m, metric in enumerate(measures):
                rows.append(dict(cap=cap, variant=variant, policy=policy, baseline=ref, metric=metric,
                                 delta=diff[metric], low=lo[m], high=hi[m], compute_delta=diff["compute"]))
    pd.DataFrame(rows).to_csv(OUT / "paired.csv", index=False, lineterminator="\n")
    print(f"Computed {len(rows)} paired validation intervals")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
