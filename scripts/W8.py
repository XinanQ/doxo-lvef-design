"""Week 8: the noiseless lambda screen for all 54 + 6 baseline conditions.

For every generating condition and each of four schedules (the three fixed ones and the
selected one), fit the competing model to the noiseless truth at the visits:

    recovery question    truth with recovery  vs  persistent-only
    persistent question  mixed truth          vs  recovery-only

lambda = RSS(best competing fit) / sigma^2. A cell is eligible for the discrimination
Monte Carlo if lambda >= 4 (configs/design.toml), otherwise screen-unresolved. The
simple-null truths of each question are its null controls and aren't screened.

Run from the repo root:  python scripts/W8.py   It writes
    W8_ledger.csv        one row per truth x schedule x question
    W8_screen_table.csv  one row per condition, lambda and status for each schedule
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))   # so we can import the package without installing it
sys.path.insert(0, str(REPO / "scripts"))   # for save_csv from W4.py

from W4 import save_csv   # noqa: E402
from doxo_lvef.design import QUESTIONS, conditions, load_design, screen   # noqa: E402
from doxo_lvef.inputs import load_config   # noqa: E402

OUT_DIR = REPO / "outputs"


def main():
    cfg, design = load_config(), load_design()
    schedules = {**cfg["schedules"], "selected": design["selected"]["schedule"]}
    truths = conditions(design, cfg["truth"]["L0"])
    rows = screen(cfg, design, truths, schedules)

    header = f"# lambda_min={design['screen']['lambda_min']:g} half_life_max={cfg['fit']['half_life_max_weeks']:g}"
    OUT_DIR.mkdir(exist_ok=True)
    save_csv(OUT_DIR / "W8_ledger.csv", rows, list(rows[0]), header)

    table = {}
    for row in rows:
        line = table.setdefault(row["condition"], {key: row[key] for key in
                                                   ("condition", "a", "f_P", "half_life_true", "sigma", "family")})
        line[f"lambda_{row['question']}_{row['schedule']}"] = row["lambda"]
        line[f"status_{row['question']}_{row['schedule']}"] = row["status"]
    table = list(table.values())
    save_csv(OUT_DIR / "W8_screen_table.csv", table, list(table[0]), header)

    print(f"{len(truths)} conditions x {len(schedules)} schedules x {len(QUESTIONS)} questions = {len(rows)} rows")
    for question in QUESTIONS:
        print(f"\n{question} question, cells per status:")
        for name in schedules:
            cells = [r["status"] for r in rows if r["question"] == question and r["schedule"] == name]
            counts = ", ".join(f"{status} {cells.count(status)}" for status in sorted(set(cells)))
            print(f"  {name:<10} {counts}")
    print(f"\nSaved in {OUT_DIR}")


if __name__ == "__main__":
    main()
