"""Fit simpler models to the noiseless curves at the five visits."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from doxo_lvef.results import save_csv
from doxo_lvef.design import QUESTIONS, conditions, load_design, screen
from doxo_lvef.inputs import load_config

OUT_DIR = HERE / "outputs"


def main():
    cfg, design = load_config(), load_design()
    schedules = {**cfg["schedules"], "selected": design["selected"]["schedule"]}
    truths = conditions(design, cfg["truth"]["L0"])
    rows = screen(cfg, design, truths, schedules)

    header = f"# lambda_min={design['screen']['lambda_min']:g} half_life_max={cfg['fit']['half_life_max_weeks']:g}"
    OUT_DIR.mkdir(exist_ok=True)
    save_csv(OUT_DIR / "ledger.csv", rows, list(rows[0]), header)

    table = {}
    for row in rows:
        line = table.setdefault(row["condition"], {key: row[key] for key in
                                                   ("condition", "a", "f_P", "half_life_true", "sigma", "family")})
        line[f"lambda_{row['question']}_{row['schedule']}"] = row["lambda"]
        line[f"status_{row['question']}_{row['schedule']}"] = row["status"]
    table = list(table.values())
    save_csv(OUT_DIR / "screen_table.csv", table, list(table[0]), header)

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
