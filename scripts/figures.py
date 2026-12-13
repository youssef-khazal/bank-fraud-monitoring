"""Draw the README figures from the saved test results (no model is run here).

Usage: python scripts/figures.py
Reads results/test/*.json and blocks_*.csv, writes docs/images/*.png.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "test"
OUT = ROOT / "docs" / "images"
VERSIONS = ["Base", "V1", "V2", "V3", "V4", "V5"]

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "savefig.dpi": 160, "savefig.bbox": "tight", "figure.facecolor": "white",
})


def load(v):
    return json.loads((RES / f"{v}.json").read_text())


def silent_failure():
    """Base vs Variant V, block by block: what labels show vs what label-free signals show."""
    b = pd.read_csv(RES / "blocks_Base.csv")
    v = pd.read_csv(RES / "blocks_V5.csv")
    for d in (b, v):
        d["x"] = (d["month"] - 5) * 4 + d["block"]
    panels = [
        ("tpr", "Frauds caught (needs labels, ~1 month late)", True),
        ("input_psi_max_no_counts", "Input drift: largest PSI (trending counts excluded)", False),
        ("score_psi", "Score drift: PSI of the model's scores", False),
        ("alert_rate", "Share of applications flagged", True),
    ]
    fig, axes = plt.subplots(4, 1, figsize=(8, 10), sharex=True)
    for ax, (col, title, pct) in zip(axes, panels):
        ymax = max(b[col].max(), v[col].max())
        hi = "V" if v[col].iloc[-1] >= b[col].iloc[-1] else "B"
        for d, color, name in ((b, BLUE, "Base data"), (v, ORANGE, "Variant V")):
            dy = 0
            if abs(v[col].iloc[-1] - b[col].iloc[-1]) < 0.08 * ymax:
                dy = 6 if (name[0] == hi) else -6
            ax.plot(d["x"], d[col], color=color, ls="none", marker="o", ms=6,
                    markeredgecolor="white", markeredgewidth=1.2, zorder=3)
            for m in (5, 6, 7):  # month mean as a short bar; blocks are random splits, not weeks
                g = d[d["month"] == m]
                ax.plot([g["x"].min() - 0.3, g["x"].max() + 0.3], [g[col].mean()] * 2, color=color, lw=2,
                        alpha=0.6, zorder=2)
            ax.annotate(name, (d["x"].iloc[-1], d[col].iloc[-1]), xytext=(8, dy),
                        textcoords="offset points", va="center", color=TEXT, fontsize=9)
        for xs in (3.5, 7.5):
            ax.axvline(xs, color=GREY, lw=0.8, ls=":")
        ax.set_title(title)
        ax.set_ylim(0, ymax * 1.18)
        if pct:
            ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
        ax.set_xlim(-0.5, 12.5)
        ax.tick_params(axis="x", length=0)
    axes[-1].set_xticks([1.5, 5.5, 9.5], ["Month 5 (threshold set)", "Month 6", "Month 7"])
    axes[-1].tick_params(axis="x", length=0)
    fig.suptitle("Variant V loses half its frauds; no label-free signal looks worse than on Base",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=TEXT)
    fig.text(0.01, -0.01, "Dots: 4 random blocks per month (not weeks); bars: month average. Model and threshold fixed after month 5. "
             "Data: Feedzai BAF (CC BY-NC-SA 4.0).", fontsize=8, color=TEXT2)
    fig.tight_layout()
    fig.savefig(OUT / "silent_failure.png")
    plt.close(fig)


def month5_vs_test():
    """Share of frauds caught: month 5 (when the threshold was set) vs months 6-7, per version."""
    m5 = [load(x)["lgbm"]["month5"]["tpr"] for x in VERSIONS]
    op = [load(x)["lgbm"]["operational"]["tpr"] for x in VERSIONS]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    w, gap = 0.36, 0.02
    xs = range(len(VERSIONS))
    for off, vals, color, name in ((-w / 2 - gap / 2, m5, GREY, "Month 5"),
                                    (w / 2 + gap / 2, op, BLUE, "Months 6-7")):
        bars = ax.bar([x + off for x in xs], vals, width=w, color=color, label=name, zorder=3)
        for r, val in zip(bars, vals):
            ax.text(r.get_x() + w / 2, val + 0.012, f"{val:.0%}", ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(list(xs), ["Base", "Variant I", "Variant II", "Variant III", "Variant IV", "Variant V"])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 0.9)
    ax.yaxis.set_major_formatter(lambda y, _: f"{y:.0%}")
    ax.legend(frameon=False, loc="upper left", ncols=2)
    ax.set_title("Share of frauds caught at the threshold fixed on month 5 (LightGBM)")
    fig.savefig(OUT / "month5_vs_test.png")
    plt.close(fig)


def fairness():
    """Honest applicants wrongly flagged, by age group, Base data."""
    f = load("Base")["lgbm"]["fairness"]
    fig, ax = plt.subplots(figsize=(6, 2.4))
    labels, vals = ["Under 50", "50 and over"], [f["fpr_rest"], f["fpr_group"]]
    ax.barh(labels, vals, color=BLUE, height=0.5, zorder=3)
    for y, val in enumerate(vals):
        ax.text(val + 0.003, y, f"{val:.2%}", va="center", fontsize=9, color=TEXT)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:.0%}")
    ax.set_xlim(0, 0.17)
    ax.tick_params(axis="y", length=0)
    ax.set_title("Honest applicants wrongly flagged, months 6-7 (Base, LightGBM)")
    fig.savefig(OUT / "fairness_age.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    silent_failure()
    month5_vs_test()
    fairness()
    print("written:", sorted(p.name for p in OUT.glob("*.png")))
