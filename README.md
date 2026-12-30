# When do strict oversight and better ready meals last?

A small game-theory model of the ready-meal market in China. Three groups keep adjusting to
each other: consumers buy or don't, regulators are strict or lax, and makers upgrade their
products or don't. I wanted to know when the good outcome can last: people buy, regulators
stay strict and makers upgrade.

It started as an undergraduate course paper with simulations in MATLAB. When I rebuilt it in
Python straight from the payoff table, I found a sign error in the paper's algebra: in one
step, the cost of oversight was added instead of subtracted. The paper said the good outcome
was stable. With the sign fixed, it only lasts if regulators gain something from being strict
besides the fines.

## Results

**Fines alone don't keep the good outcome going.** Once most makers have upgraded, there is
little left to fine, and strict oversight costs more than lax oversight. Regulators relax,
makers stop upgrading, and the whole thing starts again. With my baseline numbers, the share
of makers who upgrade moves between 52% and 84%, and the share of strict regulators between
67% and 93%. How wide the swings are depends on where the shares start; the averages don't.

![Shares over time, without and with a trust gain](figures/shares_over_time.png)

**It lasts when two conditions hold:**

- The fine is above 1.7. Below that, paying the fine is cheaper than upgrading, even under
  strict oversight.
- Regulators gain more than 0.2 from being strict while people are buying. I call this the
  trust gain. The 0.2 is the extra cost of strict oversight.

![Long-run outcome for each fine and trust gain](figures/outcome_map.png)

**Without the trust gain, a bigger fine still helps on average,** even though the shares keep
going round:

| Fine | Makers who upgrade, average | Strict regulators, average |
|---:|---:|---:|
| 1.8 | 65% | 93% |
| 2.0 (baseline) | 69% | 83% |
| 2.5 | 76% | 64% |
| 3.0 | 81% | 52% |

**Price matters too.** The baseline price is 1.5. Without the trust gain, consumers stop buying
once it goes above about 1.62.

## How far to trust the numbers

Every value in the model is assumed, in arbitrary units. None comes from market data, so the
conditions matter more than the exact 1.7 and 0.2:

- fine needed = (upgrade cost − upgrade gain − upgrade subsidy) ÷ chance of being caught −
  extra loss when caught
- trust gain needed = cost of strict oversight − cost of lax oversight

Three assumptions to keep in mind:

- Fines count as income for the regulator. This is part of why oversight weakens when makers
  behave well.
- The endless cycle needs players who never switch at random. When I let a few of them do so,
  it died out and the shares settled near the averages above (83% strict, 69% upgrading).
- Everyone in a group is the same. Real makers differ in size, and real buyers in how much
  they care about safety.

## Method

- **Payoffs:** one table gives each group's payoff for all eight combinations of choices. The
  code gets the equations from the table, so there is no algebra by hand to get wrong.
- **Dynamics:** replicator equations. A choice spreads when it pays more than the alternative.
- **Stability:** eigenvalues at the eight corners, checked against a numerical Jacobian.
- **Check:** I simulated 56 combinations of fine and trust gain. All of them ended where the
  two conditions say they should.

The paper's payoff table had an extra gain for strict regulators that was never explained, and
its equations left it out. I put it back as the trust gain, with a baseline of 0.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest                       # 27 tests
python -m mealgame.run       # writes results/, about 20 seconds
python -m mealgame.figures   # writes figures/
```

## Files

```
src/mealgame/  model.py, run.py, figures.py
tests/         test_model.py
results/       corner stability, the 56 settings, fine and price checks
figures/       the two charts above
```

I used AI coding tools for much of the rewrite.

## What I'd try next

- Estimate the fine, the chance of being caught and the cost of upgrading from public
  inspection records.
- Give makers different sizes, so a fine of 2 hurts some more than others.
- Send the fines somewhere other than the regulator and see whether oversight holds up better.
