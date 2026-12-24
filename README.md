# When should we measure LVEF after doxorubicin?

If left ventricular ejection fraction (LVEF) is still low at week 20,
can we tell slow recovery from a lasting drop?

For our group project, I compared four ways to schedule LVEF measurements
in a simulated rat study. Each schedule has a baseline at week 0 and four
follow-ups. I used simulated data so I knew the true size of each part
of the drop.

| Schedule | Follow-up weeks | Mean loss on new simulations |
| --- | --- | ---: |
| uniform | 4, 10, 16, 20 | 1.924 |
| treatment | 2, 6, 8, 20 | 1.913 |
| late | 6, 12, 16, 20 | 1.755 |
| selected | 6, 10, 12, 20 | 1.854 |

The loss measures how far off the estimates were for the recovering and
persistent parts of the drop. Lower is better.

The last two schedules differ by just one visit. The schedule with week 10
came first in the [search](docs/weekly/W7.md). When I tried all 54 conditions
with new noise, keeping the week 16 visit gave a lower mean loss.

The recovery half-life was still hard to estimate. For the selected
schedule, about 76% of the profile sets covered the whole range I tried,
from 0.1 to 52 weeks. The [evaluation notes](docs/weekly/evaluation.md)
show the paired differences between schedules.

## Running the code

I used Python 3.13. From the project folder, with a virtual environment active, run

```sh
python -m pip install -r requirements.txt
python scripts/W3.py
```

This fits a curve with a known two-week half-life and saves
[the check plot](outputs/W3_check.png). The [walkthrough](docs/walkthrough.md)
has the full run order. The scripts save their results in `outputs/`.

The [weekly notes](docs/weekly/) follow the code in `scripts/`.
The model and fitting functions are in `src/doxo_lvef/`, and the simulation
settings are in `configs/`.
