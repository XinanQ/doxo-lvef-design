# When should we measure LVEF after doxorubicin?

If left ventricular ejection fraction (LVEF) is still low at week 20, how
well can we tell slow recovery from a lasting drop? For our group project,
I simulated LVEF in rats at baseline and at four follow-up visits.

In the [pilot](scripts/W4/), 116 of the 180 fits left the whole range
of half-lives open, from 0.1 to 52 weeks. I wanted to see whether changing
the visit weeks would help me estimate the two parts of the drop.

I tried 106 schedules in [Week 7](scripts/W7/). Weeks 6, 10, 12 and 20
came first on the six cases I used for the search, with a close second
when I moved the week 12 visit to week 16. In [Week 8](scripts/W8/),
I checked how well a simpler model could fit the same five visits
before adding noise.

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
```
