# Week 7. Picking four follow-up weeks

I kept the baseline at week 0 and chose four more visits from weeks
1, 2, 4, 6, 8, 10, 12, 16 and 20. Of the 126 combinations, 106 had
a follow-up by week 6 and another at or after week 12.

For the search I fixed the amplitude at 2 and the persistent fraction
at 0.3. I tried three half-lives (0.5, 2 and 8 weeks) and two noise
SDs (1 and 3 percentage points). Within each replicate I drew the
noise once for all the visit weeks.

I ranked the schedules by the [amplitude loss from Week 4](../W4/),
using 20 repeats per case. Then I took the top five and ran 100 new
repeats per case.

| Follow-up weeks | [First run](outputs/ranking.csv) | [Second run](outputs/rerank.csv) |
| --- | ---: | ---: |
| 6, 10, 12, 20 | 0.632515 | 0.843032 |
| 6, 10, 16, 20 | 0.658457 | 0.844284 |

The same schedule came first both times. What stood out to me was how
close the top two were in the second run. Moving the week 16 visit to
week 12 lowered the mean loss by only 0.00125.

I kept weeks 6, 10, 12 and 20 in [design.toml](../../configs/design.toml)
for the [independent comparison](../evaluation/). I also ran the
[noiseless check](outputs/screen.csv) on all 126 combinations.

```sh
python scripts/W7/search.py
```
