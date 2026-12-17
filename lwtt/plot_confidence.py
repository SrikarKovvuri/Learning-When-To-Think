"""Review figures and seed means, with repeated cap selections preserved for alignment."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .common import config, read_json
from .independent import DEST
from .models import EXITS
from .sweep import GROUPS, REPORT

BLUE = "#155D86"
ORANGE = "#BD4E25"
LABELS = ("Landbird on land", "Landbird on water", "Waterbird on land", "Waterbird on water")


def compare_with_final():
    """Count the outcomes of continuing stopped birds to the direct final head."""
    outcomes = pd.read_csv(REPORT / "outcomes.csv")
    rows = []
    for seed, predictions in outcomes.groupby("seed"):
        trace = pd.read_csv(REPORT / f"validation_{seed}.csv")
        data = predictions.merge(trace[trace.partition == "threshold_select"],
                                 on="image_id", validate="many_to_one")
        if len(data) != len(predictions):
            raise ValueError("Missing validation trace rows")
        for (point, group), part in data.groupby(["point", "group"]):
            stopped = part[part.exit != "final"]
            wrong = stopped.prediction != stopped.y
            correct_final = stopped.final_correct.astype(bool)
            rows.append(dict(seed=seed, point=point, group=GROUPS[group], n=len(part),
                             stopped=len(stopped), stopped_wrong=wrong.sum(),
                             final_fixes=(wrong & correct_final).sum(),
                             final_spoils=(~wrong & ~correct_final).sum()))
    pd.DataFrame(rows).to_csv(REPORT / "stops_vs_final.csv", index=False, lineterminator="\n")


def plot_training():
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout="constrained")
    for seed in config()["seeds"]:
        directory = DEST / f"seed_{seed}"
        history = pd.read_csv(directory / "selection.csv")
        summary = read_json(directory / "summary.json")
        for name, ax in zip(EXITS, axes):
            epochs = summary["epochs"][name]
            line, = ax.plot(history.epoch, history[name + "_bce"], label=f"Seed {seed}", lw=1.5)
            ax.scatter(epochs, history[name + "_bce"].iloc[epochs - 1], color=line.get_color(), s=24)
            ax.set(title=f"{name.capitalize()} head", xlabel="Epoch", ylabel="Internal holdout BCE")
            ax.grid(alpha=.2)
    axes[2].legend(fontsize=8)
    fig.suptitle("Independent early stopping   /   Dots mark the selected weights for each exit", fontsize=14)
    fig.savefig(REPORT / "independent.png", dpi=150)
    plt.close(fig)


def plot_policy(points, controls, means, metrics, labels, filename, title):
    fig, axes = plt.subplots(len(metrics) // 2, 2, figsize=(12, 4.1 * (len(metrics) // 2) + 1.1), squeeze=False)
    for ax, metric, label in zip(axes.flat, metrics, labels, strict=True):
        for seed, group in points.groupby("seed"):
            group = group.sort_values("compute")
            ax.plot(group.compute * 100, group[metric] * 100, color=BLUE, alpha=.23, lw=1,
                    label="Individual seeds" if seed == 0 else None)
        ax.plot(means.compute * 100, means[metric] * 100, color=BLUE, marker="o", ms=5, lw=2,
                label="Mean at each cap")
        ax.scatter(controls.compute * 100, controls[metric] * 100, color=ORANGE, marker="D",
                   s=42, zorder=4, label="Fixed early, middle, final")
        ax.set(title=label, xlabel="Actual mean operations (% of direct final exit)",
               ylabel="Percentage points" if metric == "gap" else "Accuracy (%)", ylim=(-4, 104))
        ax.grid(alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
    fig.suptitle(title, fontsize=15, y=.98)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(.5, 1 - .43 / fig.get_figheight()))
    fig.text(.5, .017, "Waterbirds  /  600 validation birds per seed  /  Thresholds selected and scored on the same birds",
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .055, 1, 1 - .78 / fig.get_figheight()))
    fig.savefig(REPORT / filename, dpi=155)
    plt.close(fig)


def main():
    compare_with_final()
    points = pd.read_csv(REPORT / "selected.csv")
    caps = pd.read_csv(REPORT / "caps.csv")
    fixed = pd.read_csv(REPORT / "fixed.csv")
    changes = pd.read_csv(REPORT / "changes_vs_early.csv")
    changes = changes.groupby(["seed", "point"])[["fixed", "introduced", "both_wrong", "both_correct"]].sum()
    joined = caps.merge(points, on=["seed", "point"], validate="many_to_one").join(changes, on=["seed", "point"])
    fields = ["compute", "accuracy", "typical", "unusual", "gap", "worst", *GROUPS,
              "exit_early", "exit_middle", "exit_final"]
    aligned = joined.groupby(["cap_id", "cap"])
    means = aligned[fields + list(changes.columns)].mean().reset_index()
    for name in ("compute", "accuracy", "gap"):
        means[name + "_seed_sd"] = aligned[name].std().to_numpy()
    controls = fixed.groupby("policy")[fields].mean().loc[list(EXITS)]
    means.to_csv(REPORT / "by_cap.csv", index=False, lineterminator="\n")
    controls.to_csv(REPORT / "fixed_means.csv", lineterminator="\n")
    plot_policy(points, controls, means, ("accuracy", "gap"),
                ("Overall accuracy", "Typical minus unusual accuracy"), "tradeoff.png",
                "Confidence routing on validation")
    plot_policy(points, controls, means, GROUPS, LABELS, "groups.png",
                "Accuracy by bird and background")
    plot_training()


if __name__ == "__main__":
    main()
