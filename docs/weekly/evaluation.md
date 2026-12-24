# Checking the schedule on new simulations

I kept the weeks I picked in [Week 7](W7.md) and changed the seed from
`20261019` to `20261207`. For each of the 54 conditions I simulated
200 datasets. I used the same error at a shared visit across schedules.
The six persistent-only controls are listed separately.

## Would I move the week 16 visit to week 10?

For estimating the two amplitudes, I would keep week 16 on this grid.
The mean loss was 1.755 for late and 1.854 for selected. The paired
difference (selected minus late) was 0.099, with a 95% Monte Carlo
interval of 0.029 to 0.169. I calculated the interval by varying the
noise within each of the 54 conditions.

For selected minus uniform the difference was -0.070, with an interval
from -0.147 to 0.006. This interval includes zero.

For the selected schedule, 10,658 of 10,800 profile sets included the
true half-life. Of those, 8,234 included every grid point. This explains
why coverage was high even when the fit gave little information about
the half-life.

[Summary](../../outputs/evaluation_summary.csv) ·
[Paired differences](../../outputs/evaluation_paired.csv) ·
[Results by condition](../../outputs/evaluation_conditions.csv)

## Checking for recovery

I used the [Week 8 screen](W8.md) for the model comparisons. With known
noise SD, I calculated AIC as `RSS / sigma^2 + 2p`. Counting the baseline,
`p` is 2 for persistent only, 3 for recovery only and 4 for the mixed model.

I counted support for recovery if the better of the two models with
recovery lowered AIC by more than 2 compared with persistent only.
For persistence I used the same rule for mixed versus recovery only.

Late and selected shared eight eligible recovery conditions. The AIC rule
supported recovery in 1,331 of 1,600 fits for late and 1,341 for selected. With the upper limit
raised from 52 to 104 weeks, these two counts stayed the same.

On the selected schedule I also counted 35 false calls for recovery out
of 1,200 controls and 20 for persistence out of 3,600. There were no
eligible mixed cases to estimate sensitivity for persistence.

[Model comparisons](../../outputs/evaluation_evidence_summary.csv) ·
[Paired differences on shared conditions](../../outputs/evaluation_evidence_paired.csv)
