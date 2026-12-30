from dataclasses import replace

import numpy as np
import pytest

from mealgame import model as m

P = m.Params()


def random_shares(n=20):
    return np.random.default_rng(0).uniform(0.02, 0.98, (n, 3))


def test_growth_matches_formulas_worked_out_by_hand():
    p = replace(P, trust=0.13)
    adv = m.advantages(m.payoff_table(p))
    for x, y, z in random_shares():
        buy = 1.45 + 0.05 - 1.5 + 0.05 * z + 0.1 * y
        strict = 0.8 - 1.0 + (1 - z) * (0.4 * 2 - 0.1 * 1.5) + 0.13 * x
        upgrade = 0.1 + 0.08 - 0.9 + y * 0.4 * (2 + 0.1) + (1 - y) * 0.1 * 1.5
        assert m.growth(adv, (x, y, z)) == pytest.approx([buy, strict, upgrade])


def test_corner_eigenvalues_match_numerical_jacobian():
    p = replace(P, trust=0.07)
    adv = m.advantages(m.payoff_table(p))
    h = 1e-6
    for corner in m.CORNERS:
        c = np.array(corner, float)
        jac = np.column_stack([(m.velocity(adv, c + h * e) - m.velocity(adv, c - h * e)) / (2 * h)
                               for e in np.eye(3)])
        assert sorted(np.linalg.eigvals(jac).real) == pytest.approx(
            sorted(m.corner_eigenvalues(p, corner)), abs=1e-6)


def test_nothing_is_stable_without_trust():
    assert not any(m.is_stable(P, c) for c in m.CORNERS)


def test_cycle_closes_on_itself():
    """With trust at 0 the strict and upgrade shares keep this quantity constant."""
    _, (_, y, z) = m.simulate(P, t_end=1000)
    a, c = 0.4 * 2 - 0.1 * 1.5, 0.2
    k, d = 0.9 - 0.08 - 0.1 - 0.15, 0.4 * 2.1 - 0.15
    h = (-k * np.log(y / (1 - y)) - d * np.log(1 - y)
         - (a - c) * np.log(z / (1 - z)) - a * np.log(1 - z))
    assert np.ptp(h) < 1e-6
    assert np.ptp(z) > 0.2


@pytest.mark.parametrize("start", [m.START, (0.2, 0.3, 0.3), (0.9, 0.6, 0.9)])
def test_cycle_averages_equal_the_balance_point(start):
    _, s = m.simulate(P, start, t_end=1000, points=20001)
    assert m.cycle_average(s) == pytest.approx(m.balance_point(P), abs=0.001)


def test_random_switching_shrinks_the_cycle_to_the_balance_point():
    _, s = m.simulate(P, t_end=3000, points=6001, switching=0.001)
    assert np.ptp(s[2, -1000:]) < 0.001
    assert s[1:, -1] == pytest.approx(m.balance_point(P), abs=0.02)


def test_trust_threshold():
    need = m.trust_needed(P)
    assert need == pytest.approx(0.2)
    assert not m.is_stable(replace(P, trust=need - 0.01), (1, 1, 1))
    assert m.is_stable(replace(P, trust=need + 0.01), (1, 1, 1))


def test_fine_threshold():
    need = m.fine_needed(P)
    assert need == pytest.approx(1.7)
    high_trust = replace(P, trust=0.3)
    assert not m.is_stable(replace(high_trust, strict_fine=need - 0.01), (1, 1, 1))
    assert m.is_stable(replace(high_trust, strict_fine=need + 0.01), (1, 1, 1))
    assert m.is_stable(replace(high_trust, strict_fine=need - 0.01), (1, 1, 0))


def test_price_ceiling():
    top = m.price_ceiling(P)
    _, below = m.simulate(replace(P, price=top - 0.01), t_end=3000)
    _, above = m.simulate(replace(P, price=top + 0.01), t_end=3000)
    assert below[0, -1] > 0.99
    assert above[0, -1] < 0.01


@pytest.mark.parametrize("fine", [1.5, 1.6, 1.9, 2.5, 3.0])
@pytest.mark.parametrize("trust", [0.0, 0.1, 0.3])
def test_simulation_agrees_with_the_conditions(fine, trust):
    p = replace(P, strict_fine=fine, trust=trust)
    assert m.simulated_outcome(p) == m.predicted_outcome(p)


def test_sign_slip_makes_the_ideal_outcome_look_stable():
    """The original paper added the oversight cost instead of subtracting it when people buy
    and makers upgrade. That alone turns the all-ones corner stable."""
    table = m.payoff_table(P)
    table[1, 1, 1, 1] += 2 * P.strict_cost
    table[1, 0, 1, 1] += 2 * P.lax_cost
    assert m.is_stable(P, (1, 1, 1), table)
    assert not m.is_stable(P, (1, 1, 1))
