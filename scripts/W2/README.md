# Week 2. What changes between visits?

I split the drop in LVEF into a part that recovers, `R`, and a part that
stays over the follow-up, `P`. Both start at zero.

```text
dR/dt = b_R E(t) - kR
dP/dt = b_P E(t)
LVEF  = L0 - R - P
```

I used eight weekly doses of 1.25 mg/kg starting at week 0. The
[input](../../src/doxo_lvef/inputs.py) from each dose decays with an
assumed time constant of 0.25 weeks. I divided each dose by 2 mg/kg,
so the eight doses add up to 5 in the model.

For the mixed curve on the left, I used a total amplitude of 4 and a
persistent fraction of 0.3. That gives a lasting drop of
`4 × 0.3 × 5 = 6` percentage points. The curve settles at 69% from a
baseline of 75%.

![Simulated LVEF and the two parts of the drop](trajectories.png)

The right panel uses an amplitude of 2. At week 6, the half-week and
two-week curves give 72.3% and 70.8%. By week 20 they both round to
72.0%. A measurement at week 6 tells me more about the difference between
these two recovery rates.

[models.py](../../src/doxo_lvef/models.py) adds the response from each dose.

```sh
python scripts/W2/trajectories.py
```
