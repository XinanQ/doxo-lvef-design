# When should we measure LVEF after doxorubicin?

If left ventricular ejection fraction (LVEF) is still low at week 20, how
well can we tell slow recovery from a lasting drop? For our group project,
I simulated LVEF in rats at baseline and at four follow-up visits.

The schedule I picked in [Week 7](scripts/W7/) used weeks 6, 10, 12 and 20.
When I [tested it on 54 conditions](scripts/evaluation/) with new noise,
moving the week 10 visit to week 16 lowered the mean loss from 1.854 to
1.755. This loss measures how far off my estimates were for the recovering
and persistent parts of the drop. The recovery half-life was hard to
estimate with either schedule.

## Weekly notes

| Week | What I worked on |
| --- | --- |
| [W1](scripts/W1/) | Fitting five measurements |
| [W2](scripts/W2/) | Simulating recovery and persistence |
| [W3](scripts/W3/) | Checking the formula and fitting a known half-life |
| [W4](scripts/W4/) | Comparing three fixed schedules |
| [W5](scripts/W5/) | Why different half-lives can fit the same data |
| [W7](scripts/W7/) | Choosing four follow-up weeks |
| [W8](scripts/W8/) | Checking what the visits can distinguish before adding noise |
| [Evaluation](scripts/evaluation/) | Comparing four schedules on new simulations |

Week 6 was the handoff week. I kept the pilot settings in
[configs](configs/) and the shared model and fitting code in [src](src/doxo_lvef/).

## Running the code

I used Python 3.13. From the project folder, with a virtual environment active, run

```sh
python -m pip install -r requirements.txt
python -m pytest
```

Each weekly folder has its own commands and results. To repeat the full run
in the same order, use

```sh
python scripts/W1/simulation.py
python scripts/W2/trajectories.py
python scripts/W3/verification.py
python scripts/W4/pilot.py
python scripts/W4/comparison.py
python scripts/W5/profiles.py
python scripts/W7/search.py
python scripts/W8/screen.py
python scripts/evaluation/compare.py
```
