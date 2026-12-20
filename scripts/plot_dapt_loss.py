"""Masked-language-model loss during domain-adaptive pretraining -> results/finberturk_dapt_loss.png

  python scripts/plot_dapt_loss.py --info results/finberturk_dapt_info.json --out results/finberturk_dapt_loss.png

Static figure sized for one IEEE column (3.5 in wide, 300 dpi). Single series: no legend; the first and
last points carry direct value labels.
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES, INK, INK_2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--info", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    info = json.load(open(args.info, encoding="utf-8"))
    steps = [p["step"] / 1000 for p in info["log"]]
    loss = [p["loss"] for p in info["log"]]

    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(3.5, 2.2), dpi=300)
    ax.plot(steps, loss, color=SERIES, linewidth=2, solid_capstyle="round", solid_joinstyle="round")
    for x, y, ha in ((steps[0], loss[0], "left"), (steps[-1], loss[-1], "right")):
        ax.scatter([x], [y], s=18, color=SERIES, edgecolors="white", linewidths=1.5, zorder=3)
        ax.annotate(f"{y:.2f}", (x, y), xytext=(0, 6), textcoords="offset points", ha=ha, va="bottom", color=INK)
    ax.set_xlabel("Training step (thousands)", color=INK_2)
    ax.set_ylabel("MLM loss", color=INK_2)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0)
    lo, hi = min(loss), max(loss)
    ax.set_ylim(lo - 0.05, hi + 0.08)
    ax.set_xlim(0, steps[-1] * 1.03)
    fig.tight_layout()
    fig.savefig(args.out, facecolor="white")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
