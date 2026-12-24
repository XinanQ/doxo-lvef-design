# Week 4. Comparing the three schedules

I used the same 180 fits as in [the pilot](W4.md) and checked two things.
How close was each fitted curve to the five observations? How close were
the fitted amplitudes to the values I used to simulate the data?

I used the residual sum of squares (RSS) for the first question. For the
second, I divided each amplitude error by the true total amplitude `a`,
squared the two values and took their average.

| Schedule | Mean RSS | Mean amplitude loss |
| --- | ---: | ---: |
| uniform | 7.77 | 2.05 |
| treatment | 7.41 | 3.43 |
| late | 7.94 | 2.01 |

![Paired amplitude losses by case](../../outputs/W4_comparison.png)

The treatment schedule had the smallest mean RSS and the largest amplitude
error. Most of the difference came from case 2, where the signal was small
and the noise SD was 3 percentage points. In that case the mean loss was
9.07 for treatment and 4.35 for late.

Uniform had the lowest loss in cases 0 and 1. Averaged over all three
cases, late came out ahead of uniform by 0.04.

The [individual fits](../../outputs/W4_comparison.csv) are paired by case
and replicate. The [case averages](../../outputs/W4_comparison_summary.csv)
include all 20 repeats.
