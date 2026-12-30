"""Run every calculation behind the README: python -m mealgame.run"""
from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import model as m

RESULTS = Path(__file__).resolve().parents[2] / "results"
FINES = (1.5, 1.6, 1.8, 2.0, 2.25, 2.5, 2.75, 3.0)
TRUSTS = (0.0, 0.05, 0.1, 0.15, 0.25, 0.3, 0.35)
PRICES = (1.4, 1.5, 1.6, 1.61, 1.63, 1.7)


def write(name: str, header: list[str], rows: list[list]) -> None:
    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def corners() -> None:
    rows = []
    for trust in (0.0, 0.3):
        p = replace(m.Params(), trust=trust)
        for c in m.CORNERS:
            rows.append([trust, *c, *(round(float(v), 4) + 0.0 for v in m.corner_eigenvalues(p, c)),
                         m.is_stable(p, c)])
    write("corners.csv", ["trust", "buy", "strict", "upgrade", "eig_buy", "eig_strict",
                          "eig_upgrade", "stable"], rows)


def policy_grid() -> int:
    rows = []
    for fine in FINES:
        for trust in TRUSTS:
            p = replace(m.Params(), strict_fine=fine, trust=trust)
            rows.append([fine, trust, m.predicted_outcome(p), m.simulated_outcome(p)])
    write("policy_grid.csv", ["strict_fine", "trust", "predicted", "simulated"], rows)
    return sum(r[2] != r[3] for r in rows)


def prices() -> None:
    rows = []
    for price in PRICES:
        _, s = m.simulate(replace(m.Params(), price=price), t_end=3000)
        rows.append([price, round(float(s[0, -1]), 3)])
    write("prices.csv", ["price", "final_buy_share"], rows)


def fines_when_cycling() -> None:
    rows = []
    for fine in (1.8, 2.0, 2.5, 3.0):
        p = replace(m.Params(), strict_fine=fine)
        _, s = m.simulate(p, t_end=1000, points=20001)
        rows.append([fine, *np.round(m.balance_point(p), 3), *np.round(m.cycle_average(s), 3)])
    write("fine_averages.csv", ["strict_fine", "strict_formula", "upgrade_formula",
                                "strict_simulated", "upgrade_simulated"], rows)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    p = m.Params()
    corners()
    mismatches = policy_grid()
    prices()
    fines_when_cycling()

    t, s = m.simulate(p, t_end=1000, points=20001)
    late = s[:, t > 200]
    peaks = t[m.peak_positions(s[2])]
    _, noisy = m.simulate(p, t_end=3000, points=6001, switching=0.001)
    summary = {
        "balance_point": dict(zip(("strict", "upgrade"), np.round(m.balance_point(p), 3).tolist())),
        "cycle_range": {"strict": np.round([late[1].min(), late[1].max()], 3).tolist(),
                        "upgrade": np.round([late[2].min(), late[2].max()], 3).tolist()},
        "cycle_length": round(float(np.diff(peaks).mean()), 1),
        "trust_needed": round(m.trust_needed(p), 3),
        "fine_needed": round(m.fine_needed(p), 3),
        "price_ceiling": round(m.price_ceiling(p), 3),
        "policy_grid": {"settings": len(FINES) * len(TRUSTS), "mismatches": mismatches},
        "with_random_switching_0.001": {
            "final": np.round(noisy[:, -1], 3).tolist(),
            "upgrade_range_last_500": round(float(np.ptp(noisy[2, -1000:])), 4)},
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
