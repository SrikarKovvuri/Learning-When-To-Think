"""Five-seed validation curves at actual mean arithmetic cost."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .compare import ALL
from .sweep import GROUPS
from .sweep_gates import OUT, REPORT, read


def figure(means, fixed, specs, title, path):
    rows = len(specs) // 2
    fig, axes = plt.subplots(rows, 2, figsize=(12, 2.1 + 3.5 * rows), squeeze=False)
    fig.subplots_adjust(left=.075, right=.975, top=1 - 1.55 / fig.get_figheight(),
                        bottom=.86 / fig.get_figheight(), hspace=.43, wspace=.24)
    fig.text(.075, .99 - .24 / fig.get_figheight(), title, fontsize=17, weight="bold", va="top")
    for ax, (metric, label) in zip(axes.flat, specs, strict=True):
        for policy, color, marker in zip(ALL, ("#273957", "#bc501b", "#007f79"), ("o", "s", "^")):
            curve = means[means.policy == policy].sort_values("cap")
            ax.plot(curve.compute * 100, curve[metric] * 100, marker=marker, ms=5,
                    lw=2, color=color, label=policy.capitalize(), markeredgecolor="white", markeredgewidth=.5)
        ax.scatter(fixed.compute * 100, fixed[metric] * 100, marker="D", s=45, zorder=4,
                   edgecolors="#454045", facecolors="white", label="Fixed exits")
        ax.set_title(label, loc="left", weight="bold", fontsize=12)
        ax.set_xlim(53, 102)
        ax.set_xticks([55, 65, 75, 85, 95, 100])
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        if metric != "gap":
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=1 if metric in ("land_land", "water_water") else 0))
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e0e4e8")
        ax.tick_params(length=0, pad=6, labelsize=9)
        ax.set_axisbelow(True)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper left", ncol=4,
               bbox_to_anchor=(.065, 1 - .60 / fig.get_figheight()), frameon=False)
    fig.text(.5, .36 / fig.get_figheight(), "Mean operations relative to direct final inference",
             ha="center", fontsize=11)
    fig.text(.5, .10 / fig.get_figheight(), "Waterbirds validation   •   600 tuning images per seed   •   "
             "5 seeds   •   10 shared caps   •   Panel scales vary", ha="center", fontsize=9, color="#526072")
    fig.savefig(OUT / path, dpi=160)
    plt.close(fig)


def main():
    means = read("by_cap")
    fixed = read("fixed", REPORT).groupby("policy").mean(numeric_only=True)
    figure(means, fixed, [("accuracy", "Overall accuracy"), ("gap", "Typical minus unusual accuracy (pp)")],
           "Accuracy and background gap across compute levels", "tradeoff.png")
    titles = ["Landbird on land", "Landbird on water", "Waterbird on land", "Waterbird on water"]
    figure(means, fixed, list(zip(GROUPS, titles)), "Accuracy by bird and background", "groups.png")


if __name__ == "__main__":
    main()
