"""Render three print-size vector figures from frozen validation reports."""
from pathlib import Path
from matplotlib.patches import FancyBboxPatch

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
data = pd.read_csv(ROOT / "reports/ablations/by_cap.csv", float_precision="round_trip")
controls = pd.read_csv(ROOT / "reports/confidence/fixed_means.csv").sort_values("compute")

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.3, "font.weight": "normal",
    "pdf.fonttype": 42, "ps.fonttype": 42, "text.color": "#182331",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": "#182331", "axes.edgecolor": "#73818D", "axes.linewidth": .55,
    "axes.axisbelow": True, "axes.titlesize": 8.6, "axes.titleweight": "semibold",
    "axes.titlepad": 4.5, "legend.frameon": False, "legend.fontsize": 8.3,
    "legend.handletextpad": .48, "legend.borderaxespad": 0, "legend.borderpad": 0,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "xtick.color": "#303F4A",
    "ytick.color": "#303F4A", "xtick.major.pad": 2.6, "ytick.major.pad": 2.7,
    "xtick.major.width": .55, "ytick.major.width": .55,
    "xtick.major.size": 2.2, "ytick.major.size": 2.2,
})

# Variant, objective, label, color, marker, line, size, open marker.
CONFIDENCE = ("baseline", "confidence", "Confidence", "#18406B", "o", "-", 3.7, False)
CORRECTNESS = ("baseline", "correctness", "Correctness", "#C44E11", "^", (0, (1, 1.5)), 4.1, True)
GAIN = ("baseline", "gain", "Gain", "#008269", "s", (0, (4, 1.8)), 3.2, False)
BALANCED = ("balanced", "gain", "Class-balanced gain", "#CB530E", "D", (0, (2, 1.6)), 3.5, True)
LOGITS = ("logits", "correctness", "Logits-only correctness", "#813A8B", "x",
          (0, (5, 1.5, 1, 1.5)), 4., True)


def plot(ax, series, metric, title, bounds, ticks, group=False):
    ax.set_title(title, loc="center")
    ax.grid(axis="y", color="#DADFE3", linewidth=.5)
    ax.set(xlim=(52.4, 101.8), xticks=[55, 70, 85, 100] if group else [55, 65, 75, 85, 95, 100],
           ylim=bounds, yticks=ticks)
    for variant, policy, label, color, marker, line, size, open_marker in series:
        rows = data[(data.variant == variant) & (data.policy == policy)].sort_values("cap")
        np.testing.assert_allclose(rows.cap, np.linspace(.55, 1., 10))
        assert (rows.compute <= rows.cap).all() and rows.compute.is_monotonic_increasing
        assert (100*rows[metric]).between(*bounds).all()
        ax.plot(rows.compute * 100, rows[metric] * 100, label=label, color=color, ls=line,
                lw=1.05, marker=marker, ms=size, mfc="white" if open_marker else color,
                mec=color if open_marker else "white", mew=.85 if open_marker else .35)
    if group:
        return
    ax.plot(controls.compute * 100, controls[metric] * 100, ls="none", marker="D", mfc="white",
            mec="#161616", mew=1, ms=4.7, zorder=6, label="Fixed exit")
    offsets = [(6, -1), (6, 0), (-5, -12)] if metric == "accuracy" else [(6, 6), (6, 0), (-6, -9)]
    for (_, row), (x, y) in zip(controls.iterrows(), offsets, strict=True):
        ax.annotate(row.policy.capitalize(), (row.compute*100, row[metric]*100),
                    xytext=(x, y), textcoords="offset points", ha="left" if x > 0 else "right",
                    va="center", fontsize=8., color="#202329", zorder=7)


def save(fig, name):
    fig.legend(*fig.axes[0].get_legend_handles_labels(), loc="upper center", ncol=4,
               bbox_to_anchor=(.5, .989), columnspacing=1.6, handlelength=2.2)
    fig.text(.5, .008, "Mean compute (% of direct final inference)", va="bottom",
             ha="center", fontsize=8.6)
    fig.savefig(OUT / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(6.75, 2.35))
fig.subplots_adjust(left=.049, right=.979, top=.79, bottom=.185, wspace=.16)
series = (CONFIDENCE, CORRECTNESS, GAIN)
plot(axes[0], series, "accuracy", "Overall accuracy (%)", (54, 84), [55, 60, 65, 70, 75, 80])
plot(axes[1], series, "gap", "Typical minus unusual accuracy (pp)", (32.5, 78), [40, 50, 60, 70])
save(fig, "curves")

fig, axes = plt.subplots(1, 4, figsize=(6.75, 2.55))
fig.subplots_adjust(left=.09, right=.979, top=.804, bottom=.17, wspace=.32)
series = (CONFIDENCE, GAIN, BALANCED, LOGITS)
specs = [
    ("land_land", "Landbird on land", (98.05, 100.14), [98.5, 99., 99.5, 100.]),
    ("land_water", "Landbird on water", (18, 76), [20, 30, 40, 50, 60, 70]),
    ("water_land", "Waterbird on land", (-1, 51), [0, 10, 20, 30, 40, 50]),
    ("water_water", "Waterbird on water", (73.5, 99), [75, 80, 85, 90, 95]),
]
for ax, spec in zip(axes, specs, strict=True):
    plot(ax, series, *spec, group=True)
axes[0].set_ylabel("Accuracy (%)", labelpad=2)
save(fig, "groups")


def network():
    fig = plt.figure(figsize=(6.75, 1.6))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 486), ylim=(0, 115.2))
    ax.axis("off")
    ink, teal, blue, history = "#292C30", "#006C58", "#215F99", "#813A8B"

    def label(x, y, value, color=ink, weight="normal", size=8.2):
        ax.text(x, y, value, color=color, fontsize=size, fontweight=weight,
                ha="center", va="center")

    def box(x, y, w, h, value, color, fill):
        ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle="round,pad=0,rounding_size=2.4",
                                    facecolor=fill, edgecolor=color, lw=.65))
        label(x, y, value, color, "semibold")

    def arrow(a, b, color=ink):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", lw=.85,
                    shrinkA=0, shrinkB=.2, mutation_scale=7.4, color=color))

    def path(xs, ys, color, dashed=False):
        ax.plot(xs, ys, color=color, lw=.85, ls="--" if dashed else "-")

    box(41, 102.5, 79, 22, "Stem + layer 1", blue, "#E6EFF7")
    arrow((81, 102.5), (95, 102.5))
    label(41, 77, "224 × 224 input")
    arrow((41, 83), (41, 91))
    for y, color, value in [(55, blue, "Frozen stage"), (40, ink, "Binary head"), (25, teal, "Exit gate")]:
        ax.plot(9, y, marker="s", ms=5, color=color)
        ax.text(17, y, value, va="center", ha="left", fontsize=8, color=color)
    for x, i, dim, name in [(136, 2, 128, "Early"), (287, 3, 256, "Middle"), (438, 4, 512, "Final")]:
        box(x, 102.5, 80, 18, f"Layer {i}", blue, "#E6EFF7")
        arrow((x, 93), (x, 85))
        label(x, 79, f"{dim} pooled features")
        arrow((x, 73), (x, 66))
        box(x, 57.5, 80, 16, name + " head", ink, "#F6F7F8")
        if i == 4:
            arrow((x, 49), (x, 15))
            label(x, 7.5, "Always return final", ink, "semibold")
            continue
        arrow((x+41, 102.5), (x+110, 102.5), blue)
        label(x+75.5, 109.7, "If continuing", blue, size=8)
        path([x-45, x-50, x-50], [79, 79, 35], teal)
        arrow((x-50, 35), (x-40.3, 35), teal)
        arrow((x, 49), (x, 40.5))
        box(x, 32, 80, 16, name + " gate", teal, "#E3F4ED")
        arrow((x, 23.5), (x, 14), teal)
        label(x, 7.5, "Return if stopped", teal, "semibold")
    path([176, 210, 210], [57.5, 57.5, 28.5], history, True)
    arrow((210, 28.5), (246.7, 28.5), history)
    label(206, 65, "Early logit", history, size=8)
    fig.savefig(OUT / "network.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


network()
