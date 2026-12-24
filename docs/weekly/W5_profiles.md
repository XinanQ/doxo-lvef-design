# Week 5. Two fits with very different profiles

I used the first replicate of the treatment schedule in cases 0 and 2.
For each half-life I fitted the baseline and both amplitudes again.

![Two profiles from the pilot](../../outputs/W5_profiles.png)

In case 0 the curve crosses the cutoff on both sides. Even so, the set
runs from 0.32 to 42.1 weeks.

In case 2 I used an eight-week half-life to generate the data. The minimum
is near one week, but the largest rise in scaled RSS is only 3.60. Every
half-life I tried is below the cutoff of 3.84.

## What makes the fit difficult?

At a fixed recovery rate `k`, the three columns in the fit are
`1`, `-G_k` and `-H`. I tried taking all five measurements after dosing,
at weeks 12, 14, 16, 18 and 20. By then `H` is almost constant, so a
change in baseline can offset a change in the persistent drop.

For a two-week half-life, the ratio of the smallest to the largest
singular value fell from 0.097 on the uniform schedule to `8.9e-12`
in this example. The usual late schedule still has a baseline visit.

There are two other ways to lose information. If `b_R = 0`, changing
`k` has no effect. If `k` is very small, `G_k` is close to `H` and
the two parts of the drop look similar over the weeks we observe.
