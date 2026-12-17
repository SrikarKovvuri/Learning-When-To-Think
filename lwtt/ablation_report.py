"""Replay all validation decisions, check saved metrics and compare gate ablations."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .ablations import fingerprint
from .common import ROOT, config, read_json, sha256
from .compare import MEASURES, changes, combined
from .gates import POLICIES
from .models import EXITS
from .sweep import GROUPS, selection_data
from .sweep_gates import OUT as GATES, REPORT, locked_files, read

OUT = ROOT / "reports/ablations"
LABELS = dict(confidence="Confidence", baseline="Original logistic", logits="Logits only",
              balanced="Class balanced", history="History", trajectory="Prediction changes",
              mlp="MLP", history_mlp="History + MLP")
KEY = ["variant", "policy", "cap"]
RATES = ["compute", "ops_billion", "accuracy", *["exit_" + e for e in EXITS]]
COUNTS = ["n", "total_operations", "fixed_vs_early", "introduced_vs_early", "recoverable_early",
          "missed_at_early", "missed_at_middle", "would_spoil_at_final"]


def load_inputs():
    lock = read_json(REPORT / "confidence_lock.json")["files"]
    if (read_json(OUT / "lock.json")["files"] != fingerprint()
            or read_json(GATES / "lock.json")["files"] != locked_files()
            or any(sha256(REPORT / name) != digest for name, digest in lock.items())):
        raise ValueError("A locked routing input has changed")

    def full(name):
        return pd.concat([combined(name).assign(variant="baseline"), read(name, OUT)], ignore_index=True)

    points = full("caps").merge(full("selected"), on=["variant", "policy", "seed", "point"],
                                how="outer", validate="m:1", indicator=True)
    expected = {("baseline", "confidence")} | {
        (v, p) for v in LABELS if v != "confidence" for p in POLICIES}
    if not points._merge.eq("both").all() or not (points.compute <= points.cap).all():
        raise ValueError("Unmatched or over-budget selection")
    limits = read("caps", REPORT)[["seed", "cap_id", "cap"]].sort_values(["seed", "cap_id"])
    if set(limits.seed) != set(config()["seeds"]) or limits.duplicated(["seed", "cap_id"]).any():
        raise ValueError("Invalid confidence caps")
    pairs = points.groupby(["variant", "policy"])
    if set(pairs.groups) != expected:
        raise ValueError("Incomplete set of ablations")
    for _, entries in pairs:
        pd.testing.assert_frame_equal(entries[limits.columns].sort_values(["seed", "cap_id"]).reset_index(drop=True),
                                      limits.reset_index(drop=True))
    scores = pd.concat([read("scores").assign(variant="baseline"), read("scores", OUT)])
    costs = read_json(OUT / "operations.json")
    costs["baseline"] = read_json(GATES / "operations.json")
    base = read_json(REPORT / "operations.json")
    costs["baseline"]["confidence"] = dict(reference=base["reference"], routed=base["confidence"])
    return points, scores, costs, full("grid")


def check_grid(candidates, points, values, correct, costs, reference):
    """Check the complete quantile product, recompute both objectives and break ties."""
    cuts = [np.unique(np.r_[0., np.quantile(v, np.linspace(0, 1, 11)), 2.]) for v in values.T]
    pairs = np.array([(a, b) for a in cuts[0] for b in cuts[1]])
    grid = candidates.sort_values(["early", "middle"])
    np.testing.assert_array_equal(grid[["early", "middle"]], pairs)
    routes = np.where(values[:, 0] >= pairs[:, :1], 0, np.where(values[:, 1] >= pairs[:, 1:], 1, 2))
    acc = correct[np.arange(len(correct)), routes].mean(axis=1)
    compute = np.mean(costs[routes], axis=1) / reference
    np.testing.assert_array_equal(grid.accuracy, acc)
    np.testing.assert_array_equal(grid.compute, compute)
    order = np.lexsort((pairs[:, 1], pairs[:, 0], compute, -acc))
    for point in points.itertuples():
        best = order[compute[order] <= point.cap][0]
        np.testing.assert_array_equal(pairs[best], [point.early, point.middle])


def route(scores, point):
    # Independent sequential comparison, including equality at an exit.
    idx = np.zeros(len(scores), dtype=int)
    live = scores[:, 0] < point.early
    idx[live] = np.where(scores[live, 1] >= point.middle, 1, 2)
    return idx


def summarize(routes, correct, ops, reference):
    current, final = correct[:, 0], correct[:, 2]
    actual = correct[np.arange(len(routes)), routes]
    total = ops[routes].sum()
    avg = total / len(routes)
    row = dict(compute=avg / reference, ops_billion=avg / 1e9, accuracy=actual.mean(),
               n=len(routes), total_operations=total, fixed_vs_early=(~current & actual).sum(),
               introduced_vs_early=(current & ~actual).sum(), recoverable_early=(~current & final).sum(),
               missed_at_early=((routes == 0) & ~actual & final).sum(),
               missed_at_middle=((routes == 1) & ~actual & final).sum(),
               would_spoil_at_final=(actual & ~final).sum())
    row.update({"exit_" + name: (routes == i).mean() for i, name in enumerate(EXITS)})
    return row


def replay_all(points, scores, costs, grid):
    reference = costs["baseline"]["confidence"]["reference"]
    grouped, differences, early_stops = [], [], []
    by_model = grid.groupby(["seed", "variant", "policy"])
    for record in read_json(REPORT / "traces.json")["seeds"]:
        seed = record["seed"]
        data = selection_data(record)
        correct = (data[[n + "_logit" for n in EXITS]].to_numpy() >= 0) == data.y.to_numpy()[:, None]
        inputs = {("baseline", "confidence"): data[["early_confidence", "middle_confidence"]].to_numpy()}
        for key, frame in scores[scores.seed == seed].groupby(["variant", "policy"]):
            if sorted(frame.image_id) != sorted(data.image_id):
                raise ValueError("Scores must cover each tuning bird exactly once")
            values = frame.set_index("image_id").loc[data.image_id, ["early", "middle"]].to_numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite scores")
            inputs[key] = values
        seed_points = points[points.seed == seed]
        ledgers = {}
        for (variant, policy), selected in seed_points.groupby(["variant", "policy"]):
            costs_here = costs[variant][policy]
            if costs_here["reference"] != reference:
                raise ValueError("Different direct-final references")
            ops = ledgers[variant, policy] = np.array([costs_here["routed"][n] for n in EXITS])
            check_grid(by_model.get_group((seed, variant, policy)), selected,
                       inputs[variant, policy], correct, ops, reference)
        for cap, block in seed_points.groupby("cap"):
            baseline = block[block.policy == "confidence"].iloc[0]
            confidence = route(inputs["baseline", "confidence"], baseline)
            for point in block.itertuples():
                variant, policy = point.variant, point.policy
                ops = ledgers[variant, policy]
                routes = route(inputs[variant, policy], point)
                overall = summarize(routes, correct, ops, reference)
                for y, label in enumerate(("landbird", "waterbird")):
                    mask = data.early_prediction.to_numpy() == y
                    early_stops.append(dict(seed=seed, cap=cap, variant=variant, policy=policy,
                                            prediction=label, n=mask.sum(), stopped=(mask & (routes == 0)).sum(),
                                            early_correct=correct[mask, 0].sum()))
                check = {k: overall[k] for k in RATES if k != "ops_billion"}
                for i, name in enumerate(GROUPS):
                    mask = data.group.to_numpy() == i
                    row = summarize(routes[mask], correct[mask], ops, reference)
                    keys = dict(seed=seed, cap=cap, variant=variant, policy=policy, group=name)
                    grouped.append(dict(**keys, **row))
                    check[name], check[name + "_n"] = row["accuracy"], row["n"]
                    check.update({name + "_exit_" + e: row["exit_" + e] for e in EXITS})
                    if policy != "confidence":
                        for deep, a, b in ((policy, confidence, routes), ("confidence", routes, confidence)):
                            ids = np.flatnonzero(mask & (a < b))
                            change = changes(correct[ids, a[ids]], correct[ids, b[ids]])
                            differences.append(dict(**keys, deeper=deep, **change))
                check["typical"] = (check["land_land"] + check["water_water"]) / 2
                check["unusual"] = (check["land_water"] + check["water_land"]) / 2
                check["gap"] = check["typical"] - check["unusual"]
                check["worst"] = min(check[g] for g in GROUPS)
                np.testing.assert_allclose(list(check.values()), [getattr(point, k) for k in check],
                                           atol=1e-12, rtol=0, err_msg=str((seed, cap, variant, policy)))
    points["ops_billion"] = points.compute * reference / 1e9
    return pd.DataFrame(grouped), pd.DataFrame(differences), pd.DataFrame(early_stops)


def summary(frame, keys, metrics, counts=()):
    groups = frame.groupby(keys)
    means = groups[metrics].mean().join(groups[metrics].std().add_suffix("_sd"))
    if counts:
        means = means.join(groups[counts].sum())
    return means.reset_index()


def plot(means, specs, title, filename):
    fig, axes = plt.subplots(len(specs), 2, sharex=True, sharey="row", figsize=(13, 2.2 + 3.1 * len(specs)))
    fig.subplots_adjust(left=.075, right=.975, top=1 - 1.8 / fig.get_figheight(),
                        bottom=.9 / fig.get_figheight(), hspace=.34, wspace=.11)
    fig.text(.075, 1 - .35 / fig.get_figheight(), title, fontsize=17, weight="bold")
    colors = ["#1e293b", "#727584", "#287ab8", "#ce5718", "#008567", "#985797", "#916318", "#ce3966"]
    for col, policy in enumerate(POLICIES):
        for row, (metric, label) in enumerate(specs):
            ax = axes[row, col]
            for i, (variant, name) in enumerate(LABELS.items()):
                kind, model = ("baseline", "confidence") if variant == "confidence" else (variant, policy)
                curve = means[(means.variant == kind) & (means.policy == model)].sort_values("cap")
                ax.plot(curve.compute * 100, curve[metric] * 100, color=colors[i], marker="os^DPXvh"[i],
                        ms=4.5, lw=1.7, ls="--" if i < 2 else "-", zorder=5 if i < 2 else 3,
                        markeredgecolor="white", markeredgewidth=.45, label=name)
            ax.set_title(f"{policy.capitalize()}   /   {label}", loc="left", fontsize=12, weight="bold")
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, pad=6)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#e0e4e8")
            ax.set_xticks([55, 65, 75, 85, 95, 100])
            ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            if metric != "gap":
                ax.yaxis.set_major_formatter(PercentFormatter(100))
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=4, frameon=False, loc="upper left",
               bbox_to_anchor=(.065, 1 - .47 / fig.get_figheight()))
    fig.text(.5, .42 / fig.get_figheight(), "Mean operations per image relative to direct final inference",
             ha="center", fontsize=11)
    fig.text(.5, .15 / fig.get_figheight(), "Waterbirds validation   •   600 tuning images per seed   •   "
             "5 seeds   •   10 shared caps   •   Vertical scales vary by row", ha="center", fontsize=9, color="#526072")
    fig.savefig(OUT / filename, dpi=150)
    plt.close(fig)


def plot_example(means):
    """One selected validation example for the talk, with the full curves saved separately."""
    rows = means[(means.cap * 100).round() == 70].set_index(["variant", "policy"])
    choices = [("baseline", "confidence"), ("logits", "correctness")]
    names = ["Confidence", "Logits-only correctness"]
    colors = ["#244465", "#017866"]
    metrics = ["accuracy", *GROUPS]
    labels = ["Overall", "Landbird on land", "Landbird on water", "Waterbird on land", "Waterbird on water"]
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.subplots_adjust(left=.23, right=.92, top=.74, bottom=.16)
    fig.text(.06, .89, "Higher overall accuracy hides a loss for waterbirds",
             fontsize=22, color="#142f46", weight="bold")
    fig.text(.06, .83, "Waterbirds validation   /   70% compute cap   /   Five-seed means",
             fontsize=14, color="#405871")
    y = np.array([4.5, 3, 2, 1, 0])
    for i, key in enumerate(choices):
        row = rows.loc[key]
        values = row[metrics].to_numpy() * 100
        bars = ax.barh(y + (.17 if i == 0 else -.17), values, height=.29, color=colors[i],
                       label=f"{names[i]}  ({row.compute:.2%} compute)")
        ax.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=11, color=colors[i], weight="bold")
    ax.axhline(3.75, color="#c6d4de", linewidth=1)
    ax.set_xlim(0, 112)
    ax.set_yticks(y, labels, fontsize=13, color="#142f46")
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e3e9ed")
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Classification accuracy", fontsize=12, labelpad=8)
    fig.legend(loc="upper left", bbox_to_anchor=(.05, .81), ncol=2, frameon=False, fontsize=12)
    fig.savefig(OUT / "accuracy_at_70.png", dpi=150)
    plt.close(fig)


def main():
    points, scores, costs, grid = load_inputs()
    grouped, differences, early_stops = replay_all(points, scores, costs, grid)
    means = summary(points, KEY, [*MEASURES, "ops_billion"])
    groups = summary(grouped, KEY + ["group"], RATES, COUNTS)
    # Unequal group sizes can make the pooled cost differ slightly from the five-seed mean.
    pooled = groups.total_operations / groups.n
    groups["pooled_ops_billion"] = pooled / 1e9
    groups["pooled_compute"] = pooled / costs["baseline"]["confidence"]["reference"]
    for name, data in (("by_cap", means), ("by_group", groups), ("divergent", differences),
                       ("early_stops", early_stops)):
        data.to_csv(OUT / f"{name}.csv", index=False, lineterminator="\n")
    plot_example(means)
    plot(means, [("accuracy", "Overall accuracy"), ("gap", "Typical minus unusual accuracy (pp)")],
         "Routing accuracy and background gap", "tradeoff.png")
    titles = ("Landbird on land", "Landbird on water", "Waterbird on land", "Waterbird on water")
    plot(means, list(zip(GROUPS, titles)), "Accuracy by bird and background", "groups.png")
    print(f"Verified {len(grid)} grid rows and {len(points)} selected seed, cap and policy combinations")


if __name__ == "__main__":
    main()
