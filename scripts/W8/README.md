# Week 8. Can a simpler model fit the same five points?

I tried this first without adding noise. For a curve with recovery,
I fitted a model with only a persistent drop. For a curve with both
parts, I also tried fitting recovery alone.

I divided the simpler model's minimum RSS by the assumed noise variance
to get `lambda`. I used the [cutoff of 4](../../configs/design.toml) to
choose which comparisons to repeat with noise.

| Schedule | Recovery, out of 54 | Persistent part, out of 36 |
| --- | ---: | ---: |
| uniform | 8 | 0 |
| treatment | 9 | 0 |
| late | 8 | 0 |
| selected | 8 | 0 |

I had included a persistent part in all 36 mixed curves. With only five
visits, recovery alone still fit closely enough that the largest `lambda`
was 2.35. That explains the zeros in the last column.

I kept six persistent-only cases as controls for recovery and 18
recovery-only cases as controls for persistence. I recorded the visit
weeks, cutoff and random seed in [design.toml](../../configs/design.toml).

[screen_table.csv](outputs/screen_table.csv) puts the four schedules side
by side. [ledger.csv](outputs/ledger.csv) gives the competing model, RSS
and decision for each comparison.

```sh
python scripts/W8/screen.py
```
