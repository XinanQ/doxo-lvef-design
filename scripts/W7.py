"""Week 7: enumerate all 126 schedules, rank the feasible ones, re-rank the top five.

The search fits every feasible schedule on the six development cases with 20 paired
replicates each (plain grid) and ranks by mean normalized amplitude loss. The top five
are ranked again on 100 fresh replicates per case, and the best of those is the selected
schedule. Settings are in configs/design.toml; the model, bounds and grid are the pilot's.

Run from the repo root:  python scripts/W7.py   (about a minute and a half). It writes
    W7_ranking.csv   all 126 schedules: feasible or not, mean loss, rank
    W7_rerank.csv    the top five on the fresh replicates
    W7_screen.csv    the noiseless screen for every development case x schedule
"""
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))   # so we can import the package without installing it
sys.path.insert(0, str(REPO / "scripts"))   # for save_csv from W4.py

from W4 import save_csv   # noqa: E402
from doxo_lvef.design import (RERANK, SEARCH, all_schedules, is_feasible, label, load_design,   # noqa: E402
                              rank_schedules, screen)
from doxo_lvef.inputs import load_config   # noqa: E402
from doxo_lvef.models import params_from_case   # noqa: E402

OUT_DIR = REPO / "outputs"


def main():
    cfg, design = load_config(), load_design()
    search = design["search"]
    schedules = all_schedules(cfg)
    feasible = [s for s in schedules if is_feasible(s, design["constraints"])]
    print(f"{len(schedules)} schedules, {len(feasible)} feasible "
          f"(a follow-up by week {design['constraints']['early_by_week']:g} and one at or after week "
          f"{design['constraints']['late_from_week']:g})")

    start = time.perf_counter()
    ranking = rank_schedules(cfg, design, feasible, SEARCH, search["n_reps"])
    seconds = time.perf_counter() - start
    n_fits = len(feasible) * len(search["cases"]) * search["n_reps"]
    print(f"Search: {n_fits} grid fits in {seconds:.0f} s ({1000 * seconds / n_fits:.1f} ms per fit)")

    top = [row["schedule"] for row in ranking[:search["n_top"]]]
    rerank = rank_schedules(cfg, design, top, RERANK, search["n_reps_rerank"])

    header = (f"# seed={cfg['seeds']['development']} cases={len(search['cases'])} "
              f"n_reps={search['n_reps']} n_reps_rerank={search['n_reps_rerank']}")
    rank_of = {row["schedule"]: i + 1 for i, row in enumerate(ranking)}
    by_schedule = {row["schedule"]: row for row in ranking}
    empty = {key: None for key in ranking[0] if key != "schedule"}
    table = [{"rank": rank_of.get(s), **by_schedule.get(s, empty), "schedule": label(s), "feasible": s in rank_of}
             for s in sorted(schedules, key=lambda s: (rank_of.get(s, len(schedules)), s))]
    OUT_DIR.mkdir(exist_ok=True)
    save_csv(OUT_DIR / "W7_ranking.csv", table, ["rank", "schedule", "feasible", *empty], header)
    save_csv(OUT_DIR / "W7_rerank.csv",
             [{"rank": i + 1, **row, "schedule": label(row["schedule"]), "search_rank": rank_of[row["schedule"]]}
              for i, row in enumerate(rerank)],
             ["rank", *rerank[0], "search_rank"], header)

    truths = [{**case, "family": "mixed",
               "truth": params_from_case(case["a"], case["f_P"], case["half_life_weeks"], cfg["truth"]["L0"])}
              for case in search["cases"]]
    rows = screen(cfg, design, truths, {label(s): s for s in schedules})
    save_csv(OUT_DIR / "W7_screen.csv", rows, list(rows[0]), header)

    print("\nTop of the search (mean loss over 6 cases x 20 replicates):")
    for row in ranking[:search["n_top"]]:
        print(f"  {label(row['schedule']):<12} {row['mean_loss']:.4f}")
    print(f"\nRe-ranking on {search['n_reps_rerank']} fresh replicates per case:")
    for row in rerank:
        print(f"  {label(row['schedule']):<12} {row['mean_loss']:.4f}")
    fixed = {name: tuple(map(float, s)) for name, s in cfg["schedules"].items()}
    print("\nThe three fixed pilot schedules in the search:")
    for name, s in fixed.items():
        print(f"  {name:<10} {label(s):<12} rank {rank_of[s]:>3} of {len(feasible)}, mean loss {by_schedule[s]['mean_loss']:.4f}")
    print(f"\nSelected: {label(rerank[0]['schedule'])}. Saved in {OUT_DIR}")


if __name__ == "__main__":
    main()
