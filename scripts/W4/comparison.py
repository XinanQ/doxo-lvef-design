"""Compare residuals and amplitude errors on the same pilot observations."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

from doxo_lvef.results import save_csv
from doxo_lvef.design import compare_fixed, load_design, summarize_comparison
from doxo_lvef.inputs import load_config

OUT_DIR = HERE / "outputs"


def main():
    cfg = load_config()
    rows = compare_fixed(cfg, load_design()["search"]["failed_loss"])
    summary = summarize_comparison(rows)

    OUT_DIR.mkdir(exist_ok=True)
    header = f"# seed={cfg['seeds']['development']} n_reps={cfg['pilot']['n_reps']}"
    save_csv(OUT_DIR / "comparison.csv", rows, list(rows[0]), header)
    save_csv(OUT_DIR / "comparison_summary.csv", summary, list(summary[0]), header)
    plot(cfg, rows)

    print("case  schedule   failed  mean RSS  mean loss")
    for s in summary:
        print(f"{s['case']!s:>4}  {s['schedule']:<9}  {s['failed']:>6}  {s['mean_rss']:>8.3f}  {s['mean_norm_amp_loss']:>9.3f}")
    print(f"Saved in {OUT_DIR}")


def plot(cfg, rows):
    """One panel per case. Grey lines join the three schedules of one replicate (same noise),
    the black bars are the means."""
    names = list(cfg["schedules"])
    fig, axes = plt.subplots(1, len(cfg["cases"]), figsize=(10, 3.6), sharey=True)
    for case_id, (ax, case) in enumerate(zip(axes, cfg["cases"])):
        loss = np.array([[r["norm_amp_loss"] for r in rows if r["case"] == case_id and r["schedule"] == name]
                         for name in names])                    # (schedule, replicate)
        ax.plot(range(len(names)), loss, "-", color="0.75", lw=0.7)
        ax.plot(range(len(names)), loss, "o", color="C0", ms=3)
        ax.plot(range(len(names)), loss.mean(axis=1), "k_", ms=22, mew=2)
        ax.set_yscale("log")
        ax.set_xticks(range(len(names)), names)
        ax.set_xlim(-0.5, len(names) - 0.5)
        ax.set_title(f"case {case_id}: a = {case['a']:g}, f_P = {case['f_P']:g}, "
                     f"half-life {case['half_life_weeks']:g} wk, SD {case['noise_sd']:g}", fontsize=9)
    axes[0].set_ylabel("normalized amplitude loss")
    fig.suptitle(f"Fixed-schedule comparison, {cfg['pilot']['n_reps']} paired replicates per case "
                 f"(seed {cfg['seeds']['development']}); bars are means", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "comparison.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()
