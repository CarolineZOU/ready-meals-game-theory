"""The game: a payoff table, the equations that follow from it, and its rest points.

Shares are always in the order (buy, strict, upgrade): the share of consumers who buy,
of regulators who are strict, and of makers who upgrade.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.integrate import solve_ivp

START = (0.5, 0.74, 0.55)
CORNERS = list(product((0, 1), repeat=3))


@dataclass(frozen=True)
class Params:
    """Assumed values, in arbitrary money units. None of them is estimated from data."""

    # consumers
    price: float = 1.5
    value: float = 1.45            # what a meal is worth to the buyer
    buyer_subsidy: float = 0.05
    upgrade_bonus: float = 0.05    # extra value of an upgraded meal
    comfort: float = 0.1           # reassurance from strict oversight
    # government
    strict_cost: float = 1.0
    lax_cost: float = 0.8
    strict_fine: float = 2.0
    lax_fine: float = 1.5
    strict_catch: float = 0.4      # chance that a maker who has not upgraded is fined
    lax_catch: float = 0.1
    savings: float = 0.5           # handling costs saved when makers upgrade
    trust: float = 0.0             # gain from being strict while people are buying
    # makers
    production_cost: float = 0.6
    upgrade_cost: float = 0.9
    upgrade_gain: float = 0.1
    upgrade_subsidy: float = 0.08
    forced_upgrade: float = 0.1    # extra loss when caught under strict oversight


def payoff_table(p: Params) -> np.ndarray:
    """Payoffs indexed [buy, strict, upgrade, player]."""
    table = np.zeros((2, 2, 2, 3))
    for buy, strict, upgrade in CORNERS:
        catch = p.strict_catch if strict else p.lax_catch
        fine = p.strict_fine if strict else p.lax_fine

        consumer = buy * (p.value + p.buyer_subsidy - p.price
                          + p.upgrade_bonus * upgrade + p.comfort * strict)

        government = -(p.strict_cost if strict else p.lax_cost)
        government += p.trust * strict * buy - p.buyer_subsidy * buy
        government += p.savings - p.upgrade_subsidy if upgrade else catch * fine

        maker = p.price * buy - p.production_cost
        if upgrade:
            maker += p.upgrade_gain + p.upgrade_subsidy - p.upgrade_cost
        else:
            maker -= catch * (fine + p.forced_upgrade * strict)

        table[buy, strict, upgrade] = consumer, government, maker
    return table


def advantages(table: np.ndarray) -> np.ndarray:
    """How much each player gains by choosing 1 over 0, for each choice of the other two."""
    return np.stack([table[1, :, :, 0] - table[0, :, :, 0],
                     table[:, 1, :, 1] - table[:, 0, :, 1],
                     table[:, :, 1, 2] - table[:, :, 0, 2]])


def growth(adv: np.ndarray, shares) -> np.ndarray:
    """Expected advantage of buying, being strict and upgrading, given everyone's shares."""
    x, y, z = shares
    out = []
    for a, (u, v) in zip(adv, ((y, z), (x, z), (x, y))):
        out.append((1 - u) * ((1 - v) * a[0, 0] + v * a[0, 1])
                   + u * ((1 - v) * a[1, 0] + v * a[1, 1]))
    return np.array(out)


def velocity(adv: np.ndarray, shares) -> np.ndarray:
    """Replicator equation: a choice spreads when it pays more than the alternative."""
    s = np.asarray(shares, float)
    return s * (1 - s) * growth(adv, s)


def simulate(p: Params, start=START, t_end: float = 400, points: int = 4001,
             table: np.ndarray | None = None, switching: float = 0.0,
             ) -> tuple[np.ndarray, np.ndarray]:
    """Shares over time. Solved in log-odds, so they can't leave the range 0 to 1.
    `switching` is the rate at which players change their choice at random."""
    adv = advantages(payoff_table(p) if table is None else table)
    s0 = np.asarray(start, float)

    def rhs(_, u):
        s = 1 / (1 + np.exp(-u))
        change = growth(adv, s)
        if switching:
            change = change + switching * (1 - 2 * s) / (s * (1 - s))
        return change

    t = np.linspace(0, t_end, points)
    sol = solve_ivp(rhs, (0, t_end), np.log(s0 / (1 - s0)), t_eval=t,
                    method="DOP853", rtol=1e-10, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    return t, 1 / (1 + np.exp(-sol.y))


def corner_eigenvalues(p: Params, corner, table: np.ndarray | None = None) -> np.ndarray:
    """At a corner the Jacobian is diagonal, so each eigenvalue belongs to one player.
    All three must be negative for the corner to be stable."""
    adv = advantages(payoff_table(p) if table is None else table)
    c = np.asarray(corner, float)
    return (1 - 2 * c) * growth(adv, c)


def is_stable(p: Params, corner, table: np.ndarray | None = None) -> bool:
    return bool((corner_eigenvalues(p, corner, table) < -1e-12).all())


def balance_point(p: Params, buy: float = 1.0) -> tuple[float, float]:
    """The strict and upgrade shares at which neither regulators nor makers gain by switching."""
    fine_gap = p.strict_catch * p.strict_fine - p.lax_catch * p.lax_fine
    upgrade = 1 - (p.strict_cost - p.lax_cost - p.trust * buy) / fine_gap
    net_cost = p.upgrade_cost - p.upgrade_subsidy - p.upgrade_gain
    penalty_lax = p.lax_catch * p.lax_fine
    penalty_strict = p.strict_catch * (p.strict_fine + p.forced_upgrade)
    strict = (net_cost - penalty_lax) / (penalty_strict - penalty_lax)
    return strict, upgrade


def trust_needed(p: Params) -> float:
    """Above this, strict oversight pays even when every maker has upgraded."""
    return p.strict_cost - p.lax_cost


def fine_needed(p: Params) -> float:
    """Above this, upgrading is cheaper for a maker than facing strict oversight."""
    net_cost = p.upgrade_cost - p.upgrade_subsidy - p.upgrade_gain
    return net_cost / p.strict_catch - p.forced_upgrade


def price_ceiling(p: Params) -> float:
    """The highest price at which people keep buying while the other two shares go round.
    Uses the averages over a cycle, so it holds when trust is 0."""
    strict, upgrade = balance_point(p)
    return p.value + p.buyer_subsidy + p.comfort * strict + p.upgrade_bonus * upgrade


def peak_positions(series: np.ndarray) -> np.ndarray:
    inside = series[1:-1]
    return np.flatnonzero((inside > series[:-2]) & (inside >= series[2:])) + 1


def cycle_average(shares: np.ndarray) -> np.ndarray:
    """Mean strict and upgrade shares over whole cycles, from the first peak to the last."""
    peaks = peak_positions(shares[2])
    return shares[1:, peaks[0]:peaks[-1]].mean(axis=1)


def predicted_outcome(p: Params) -> str:
    """Long-run result when people keep buying, from the two conditions above."""
    if p.strict_fine < fine_needed(p):
        return "no upgrade"
    return "settles" if p.trust > trust_needed(p) else "cycles"


def simulated_outcome(p: Params, start=START, t_end: float = 3000) -> str:
    """The same three labels, read off a simulation without using the conditions.
    Cycles get slower near the thresholds, so the run has to be long."""
    _, s = simulate(p, start, t_end, points=3001)
    tail = s[:, -1000:]
    if (tail[1:] > 0.99).all():
        return "settles"
    if (tail[1] > 0.99).all() and (tail[2] < 0.01).all():
        return "no upgrade"
    return "cycles" if len(peak_positions(tail[2])) >= 3 else "unclear"
