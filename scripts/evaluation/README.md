# Checking the four schedules on new simulations

The [Week 7 search](../W7/) used six cases. I kept the selected weeks
fixed and compared them with the original three schedules across 54
conditions. I used a separate seed (`20261207`) and 200 replicates per
condition. Schedules shared the same noise at common visits.

| Schedule | Follow-up weeks | Mean amplitude loss |
| --- | --- | ---: |
| uniform | 4, 10, 16, 20 | 1.924 |
| treatment | 2, 6, 8, 20 | 1.913 |
| late | 6, 12, 16, 20 | 1.755 |
| selected | 6, 10, 12, 20 | 1.854 |

## Week 10 or week 16?

For estimating the two amplitudes I would keep week 16 on this grid.
The mean paired difference in loss (selected minus late) was 0.099,
with a 95% Monte Carlo interval of 0.029 to 0.169. For selected minus
uniform the difference was -0.070, with an interval of -0.147 to 0.006.
I calculated these intervals by varying the noise within each condition.

For the selected schedule, 10,658 of 10,800 profile sets included the
true half-life. In 8,234 fits the set included every grid point from 0.1
to 52 weeks. That helped explain why coverage was high even when I could
say very little about the half-life.

[Summary](outputs/summary.csv) · [Paired differences](outputs/paired.csv) · [Results by condition](outputs/conditions.csv)

## Could I detect recovery?

I used the [Week 8 screen](../W8/) for the model comparisons. With known
noise SD, I calculated AIC as `RSS / sigma² + 2p`. Including the baseline,
`p` is 2 for persistent only, 3 for recovery only and 4 for the mixed model.

I counted support for recovery if the better of the two models with
recovery lowered AIC by more than 2 compared with persistent only.
For persistence I used the same rule for mixed versus recovery only.

Late and selected shared eight eligible recovery conditions. The AIC
rule supported recovery in 1,331 of 1,600 fits for late and 1,341 for
selected. Both counts stayed the same when I increased the upper bound
on the half-life from 52 to 104 weeks.

On the selected schedule I counted 35 false positives for recovery out
of 1,200 controls and 20 for persistence out of 3,600. No mixed case
passed the screen for persistence, so I couldn't estimate its sensitivity.

[Model comparisons](outputs/evidence_summary.csv) · [Paired differences on shared conditions](outputs/evidence_paired.csv)

The script repeats the noiseless screen from the same settings before
drawing the new observations.

```sh
python scripts/evaluation/compare.py
```
