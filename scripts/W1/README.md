# Week 1. Why did I keep getting 52 weeks?

I started with three cases, three schedules and three draws of the noise.
Each schedule had a baseline visit and four follow-ups. When two schedules
shared a visit, I used the same noisy value for both.

| Case | Amplitude | Persistent fraction | Half-life (weeks) | Noise SD (pp) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 2 | 0.3 | 2 | 1 |
| 1 | 4 | 0.7 | 8 | 1 |
| 2 | 1 | 0.3 | 8 | 3 |

For each of 60 half-lives from 0.1 to 52 weeks, I fitted the baseline and
both amplitudes by bounded least squares. On dose days I used the LVEF
value just before the dose.

![First replicate of the three cases and schedules](fits.png)

In the middle row I used an eight-week half-life to make the data.
All three fits picked 52 weeks, the last point on the grid. I checked
how much the residual sum of squares (RSS) changed across the grid.
Even the largest increase divided by the noise variance was only 3.72,
below the 95% cutoff of 3.84.

Only three of the [27 fits](fits.csv) gave me a bound on the half-life.

| Case | Replicate | Schedule | Half-life in weeks |
| --- | --- | --- | --- |
| 2 | 0 | uniform | 6.24, with bounds 1.42 to 22.3 |
| 1 | 1 | uniform | at least 0.83 |
| 1 | 2 | late | at most 7.72 |

This week I left a side open if the first excluded point was at the edge
of the grid or the fit there hit a cap. I revisited that rule in [Week 3](../W3/).

```sh
python scripts/W1/simulation.py
```
