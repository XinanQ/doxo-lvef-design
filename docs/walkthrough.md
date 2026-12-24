# Running the simulations

For a full run, install the [pinned packages](../requirements.txt) in a
Python 3.13 environment and run these commands from the project folder.

```sh
python -m pytest
python scripts/W1.py
python scripts/W2.py
python scripts/W3.py
python scripts/W4.py
python scripts/W4_compare.py
python scripts/W5_profiles.py
python scripts/W7.py
python scripts/W8.py
python scripts/evaluation.py
```

The tests compare the new fits with the saved results in `outputs/`.
The scripts then regenerate the tables and figures.

- [W1](weekly/W1.md) keeps the original fit. [W2](weekly/W2.md) and [W3](weekly/W3.md)
  check the model and recover a known two-week half-life in a noiseless example.
- [W4](weekly/W4.md) and the [schedule comparison](weekly/W4_comparison.md)
  use the same simulated observations. The [W5 plots](weekly/W5_profiles.md)
  show two of the fits. I kept the [pilot settings](weekly/W5.md) fixed.
- [W7](weekly/W7.md) ranks the schedules. I used the first schedule from
  [the second run](../outputs/W7_rerank.csv) in [design.toml](../configs/design.toml).
- [W8](weekly/W8.md) writes [the screening results](../outputs/W8_ledger.csv).
  The [evaluation](weekly/evaluation.md) reads this file for the model
  comparisons. It uses all 54 primary conditions to compare estimation error.
