# Week 4. Comparing three visit schedules

I ran 20 replicates for each of the three [pilot cases](../W1/). Each
schedule used the same observation at any visit it shared with another
schedule. All 180 fits finished.

I wanted to see if the schedule with the smallest residual sum of squares
(RSS) also gave the best estimates of the two amplitudes. For the second
comparison I divided each amplitude error by the true total amplitude,
squared the two errors and took their average.

| Follow-up weeks | Schedule | Mean RSS | Mean amplitude loss |
| --- | --- | ---: | ---: |
| 4, 10, 16, 20 | uniform | 7.77 | 2.05 |
| 2, 6, 8, 20 | treatment | 7.41 | 3.43 |
| 6, 12, 16, 20 | late | 7.94 | 2.01 |

![Amplitude loss for the same replicates across schedules](outputs/comparison.png)

The treatment schedule fit its five observations most closely on average,
yet it had the largest amplitude error. Most of the difference came from
case 2. There the mean loss was 9.07 for treatment and 4.35 for late.
Uniform had the lowest loss in cases 0 and 1.

## How much did the fits tell me about the half-life?

The 95% profile set included the true half-life in 177 of 180 fits.
In 116 fits it also included every other value on the grid. Another
27 sets were open above and 37 were closed on both sides.

![Curves in the 95% profile set for the first replicate](outputs/bands.png)

I repeated the 35 fits where `b_R` reached 6 with the bound raised to 12.
The lower endpoint or the profile label changed in 12 of them. Those
35 extra rows are marked `b_R_cap = 12` in [fits.csv](outputs/fits.csv).
The [pilot summary](outputs/summary.csv) uses the original fits.

[Paired results](outputs/comparison.csv) · [Case averages](outputs/comparison_summary.csv) · [Failed fits](outputs/failures.csv)

```sh
python scripts/W4/pilot.py
python scripts/W4/comparison.py
```
