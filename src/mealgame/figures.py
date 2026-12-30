"""Draw the two README figures: python -m mealgame.figures"""
from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import model as m

ROOT = Path(__file__).resolve().parents[2]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": GRID,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})


def shares_over_time() -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    names = (("Consumers who buy", AQUA), ("Regulators who are strict", BLUE),
             ("Makers who upgrade", ORANGE))
    for ax, trust, title in zip(axes, (0.0, 0.3), ("No trust gain", "Trust gain of 0.3")):
        t, s = m.simulate(replace(m.Params(), trust=trust), t_end=250)
        for series, (label, color) in zip(s, names):
            ax.plot(t, 100 * series, color=color, linewidth=2, label=label)
        ax.set_title(title, loc="left", fontsize=10, color=INK)
        ax.set_xlabel("Model time")
        ax.set_xlim(0, 250)
        ax.set_ylim(0, 103)
        ax.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
    fig.suptitle("Strict oversight and upgrades keep going round unless regulators gain "
                 "something else from being strict", x=0.01, y=0.98, ha="left", fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper left", frameon=False, ncol=3,
               bbox_to_anchor=(0.005, 0.935))
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.12, top=0.78, wspace=0.08)
    fig.savefig(FIGURES / "shares_over_time.png", dpi=200)
    plt.close(fig)


def outcome_map() -> None:
    p = m.Params()
    fine, trust = m.fine_needed(p), m.trust_needed(p)
    left, right, bottom, top = 1.4, 3.1, -0.02, 0.38
    looks = {"no upgrade": ("#f1f1f1", MUTED, "s"), "cycles": ("#fdeadf", ORANGE, "o"),
             "settles": ("#e2eefb", BLUE, "D")}
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.fill_between([left, fine], bottom, top, color=looks["no upgrade"][0], linewidth=0)
    ax.fill_between([fine, right], bottom, trust, color=looks["cycles"][0], linewidth=0)
    ax.fill_between([fine, right], trust, top, color=looks["settles"][0], linewidth=0)
    ax.plot([fine, fine], [bottom, top], color="white", linewidth=3)
    ax.plot([fine, right], [trust, trust], color="white", linewidth=3)

    with open(RESULTS / "policy_grid.csv") as f:
        rows = list(csv.DictReader(f))
    for name, (_, color, marker) in looks.items():
        pts = [(float(r["strict_fine"]), float(r["trust"])) for r in rows if r["simulated"] == name]
        ax.scatter(*zip(*pts), s=55, color=color, marker=marker, edgecolor="white", linewidth=1.2, zorder=3)
    ax.text(1.55, 0.2, "Strict oversight,\nno upgrades", ha="center", va="center")
    ax.text(2.375, 0.275, "Everyone buys, regulators stay strict, makers upgrade", ha="center", va="center")
    ax.text(2.375, 0.075, "Oversight and upgrades keep going round", ha="center", va="center")
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_xticks([1.5, 1.7, 2.0, 2.5, 3.0])
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_xlabel("Fine under strict oversight")
    ax.set_ylabel("Trust gain from being strict")
    fig.suptitle("The good outcome lasts only if the fine is above 1.7 and the trust gain is above 0.2",
                 x=0.01, y=0.98, ha="left", fontsize=11)
    fig.text(0.01, 0.905, "Areas come from the equations, markers from separate simulations.",
             fontsize=9, color=MUTED)
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.115, top=0.88)
    fig.savefig(FIGURES / "outcome_map.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    shares_over_time()
    outcome_map()
