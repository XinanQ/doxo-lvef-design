"""Week 5 profiles: one flat profile explained, and the identifiability examples.

The profile of a fit is (RSS(h) - RSS_min) / sigma^2 against the half-life h, with L0,
b_R and b_P refitted at every h. The script draws two profiles from the pilot data
(replicate 0, treatment schedule): case 0, where the profile rises on both sides, and
case 2, where it's flat. Then it prints three small examples of why a profile goes flat:

    1. the rank condition: for a fixed k, L0, b_R and b_P need {1, G_k, H} to be
       linearly independent on the visits
    2. b_R = 0: k isn't in the model any more, so the profile is exactly flat
    3. k -> 0: G_k turns into H, so b_R and b_P can't be split

Run from the repo root:  python scripts/W5_profiles.py   It writes outputs/W5_profiles.png
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                 # just save the figure, don't open a window
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import chi2

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))   # so we can import the package without installing it

from doxo_lvef.evaluate import pick_visits, pilot_data   # noqa: E402
from doxo_lvef.fit import fit_lvef, fit_settings   # noqa: E402
from doxo_lvef.inputs import dosing_from_config, load_config, visit_times   # noqa: E402
from doxo_lvef.models import response_basis, simulate_lvef   # noqa: E402

OUT_DIR = REPO / "outputs"
SCHEDULE, REP = "treatment", 0


def main():
    cfg = load_config()
    dosing = dosing_from_config(cfg)
    settings = fit_settings(cfg)
    OUT_DIR.mkdir(exist_ok=True)
    plot_profiles(cfg, dosing, settings)
    rank_example(cfg, dosing)
    zero_b_R_example(cfg, dosing, settings)
    slow_k_example(cfg, dosing)
    print(f"Saved the figure in {OUT_DIR}")


def plot_profiles(cfg, dosing, settings):
    threshold = chi2.ppf(settings["level"], 1)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    print(f"Profiles, replicate {REP}, {SCHEDULE} schedule:")
    for ax, case_id in zip(axes, (0, 2)):
        case = cfg["cases"][case_id]
        t_all, y_all, _ = pilot_data(cfg, dosing, case_id, REP)
        t, y = pick_visits(cfg, dosing, t_all, y_all, SCHEDULE)
        fit = fit_lvef(t, y, dosing, case["noise_sd"], **settings)
        profile = fit["profile"]
        ax.semilogx(profile["half_lives"], profile["delta"], "C0.-")
        ax.axhline(threshold, color="C3", ls="--", lw=1, label=f"{threshold:.2f} (95%)")
        ax.axvline(case["half_life_weeks"], color="k", ls=":", lw=1, label="true half-life")
        ax.set_xlabel("half-life held fixed (weeks)")
        ax.set_title(f"case {case_id} (SD {case['noise_sd']:g}): {fit['half_life_class']}", fontsize=10)
        print(f"  case {case_id}: {fit['half_life_class']}, 95% set {fit['set_low']:.3g} to {fit['set_high']:.3g} wk, "
              f"largest rise {profile['delta'].max():.2f}")
    axes[0].set_ylabel("(RSS - min RSS) / sigma^2")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "W5_profiles.png", dpi=120)
    plt.close(fig)


def rank_example(cfg, dosing):
    """Singular values of [1, G_k, H] on the visits, at a half-life of 2 weeks."""
    print("\n1. Rank of [1, G_k, H] on the visits (half-life 2 weeks):")
    schedules = {**cfg["schedules"], "after dosing only": [12.0, 14.0, 16.0, 18.0, 20.0]}
    for name, schedule in schedules.items():
        t = np.asarray(schedule, dtype=float)
        H, G = response_basis(t, np.log(2) / 2.0, dosing)
        sv = np.linalg.svd(np.column_stack([np.ones(t.size), G, H]), compute_uv=False)
        print(f"  {name:<18} smallest / largest singular value = {sv[-1] / sv[0]:.1e}")


def zero_b_R_example(cfg, dosing, settings):
    """A noiseless persistent-only truth: the profile doesn't move at all."""
    t = visit_times(cfg["schedules"][SCHEDULE], cfg["visits"]["offset_weeks"], dosing.times[0])
    y = simulate_lvef(t, cfg["truth"]["L0"], 0.0, 2.0, 1.0, dosing)
    fit = fit_lvef(t, y, dosing, 1.0, **settings)
    print(f"\n2. b_R = 0 (noiseless, b_P = 2): largest rise of the profile = {fit['profile']['delta'].max():.1e}, "
          f"class {fit['half_life_class']}")


def slow_k_example(cfg, dosing):
    """G_k - H on the visits shrinks as the half-life grows."""
    t = visit_times(cfg["schedules"][SCHEDULE], cfg["visits"]["offset_weeks"], dosing.times[0])
    print("\n3. k -> 0: largest |G_k - H| on the visits, and the same singular-value ratio:")
    for half_life in (2.0, 52.0, 520.0, 5200.0):
        H, G = response_basis(t, np.log(2) / half_life, dosing)
        sv = np.linalg.svd(np.column_stack([np.ones(t.size), G, H]), compute_uv=False)
        print(f"  half-life {half_life:>6g} wk: {np.abs(G - H).max():.4f}, {sv[-1] / sv[0]:.1e}")


if __name__ == "__main__":
    main()
