"""Compare visit schedules and screen noiseless curves.

Use the pilot data for the fixed schedules. For the search, each
(stage, case, replicate) has a separate random stream. Schedules in
the same replicate share their observations at common visits.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, minimize_scalar

from doxo_lvef.evaluate import pick_visits, pilot_data, pilot_times
from doxo_lvef.fit import fit_lvef, fit_settings
from doxo_lvef.inputs import dosing_from_config, load_config, visit_times
from doxo_lvef.models import params_from_case, response_basis, simulate_lvef

DESIGN_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "design.toml"
SEARCH, RERANK = 1, 2            # stage numbers for the random streams
QUESTIONS = ("recovery", "persistent")


def amplitude_loss(b_R_hat, b_P_hat, truth, a):
    """Normalized squared amplitude error of one fit: the mean of the squared errors in
    b_R/a and b_P/a."""
    return float((((b_R_hat - truth["b_R"]) / a) ** 2 + ((b_P_hat - truth["b_P"]) / a) ** 2) / 2)


# ---------- Week 4: the three fixed schedules ----------

def compare_fixed(cfg, failed_loss):
    """Fit every pilot case x replicate x fixed schedule on the plain grid.

    returns one row per fit: the fit error (RSS at the five visits) and the known-truth
    parameter error (the loss above). Rows with the same case and rep share their noise,
    so the three schedules are paired.
    """
    dosing = dosing_from_config(cfg)
    settings = fit_settings(cfg)
    rows = []
    for case_id, case in enumerate(cfg["cases"]):
        for rep in range(cfg["pilot"]["n_reps"]):
            t_all, y_all, truth = pilot_data(cfg, dosing, case_id, rep)
            for schedule in cfg["schedules"]:
                t, y = pick_visits(cfg, dosing, t_all, y_all, schedule)
                fit = fit_lvef(t, y, dosing, case["noise_sd"], **settings)
                ok = fit["status"] == "ok"
                loss = amplitude_loss(fit["b_R"], fit["b_P"], truth, case["a"]) if ok else failed_loss
                rows.append({"case": case_id, "rep": rep, "schedule": schedule, "status": fit["status"],
                             "rss": fit["rss"], "b_R_true": truth["b_R"], "b_R_hat": fit["b_R"],
                             "b_P_true": truth["b_P"], "b_P_hat": fit["b_P"], "norm_amp_loss": loss})
    return rows


def summarize_comparison(rows):
    """Mean fit error and mean loss for each (case, schedule), then one "all" row per
    schedule: the loss averaged equally over cases and replicates."""
    groups = {}
    for row in rows:
        groups.setdefault((row["case"], row["schedule"]), []).append(row)
        groups.setdefault(("all", row["schedule"]), []).append(row)
    out = []
    for (case, schedule), group in sorted(groups.items(), key=lambda item: str(item[0][0])):
        ok = [r for r in group if r["status"] == "ok"]
        out.append({"case": case, "schedule": schedule, "n": len(group), "failed": len(group) - len(ok),
                    "mean_rss": float(np.mean([r["rss"] for r in ok])) if ok else None,
                    "mean_norm_amp_loss": float(np.mean([r["norm_amp_loss"] for r in group]))})
    return out


# ---------- Week 7: all 126 schedules ----------

def all_schedules(cfg):
    """Every schedule with the baseline plus four candidate weeks, in lexicographic order."""
    v = cfg["visits"]
    return [(float(v["baseline_week"]), *map(float, combo))
            for combo in combinations(sorted(v["candidate_weeks"]), 4)]


def is_feasible(schedule, constraints):
    """At least one follow-up by early_by_week and one at or after late_from_week."""
    follow_ups = schedule[1:]
    return min(follow_ups) <= constraints["early_by_week"] and max(follow_ups) >= constraints["late_from_week"]


def label(schedule):
    """The follow-up weeks as text, e.g. "4 10 16 20"."""
    return " ".join(f"{week:g}" for week in schedule[1:])


def _times(cfg, dosing, schedule):
    """The visit times of a schedule, with the config's offset."""
    return visit_times(schedule, cfg["visits"]["offset_weeks"], dosing.times[0])


def search_data(cfg, case, stage, case_id, rep):
    """One simulated dataset for the search: (y on pilot_times, truth)."""
    dosing = dosing_from_config(cfg)
    truth = params_from_case(case["a"], case["f_P"], case["half_life_weeks"], cfg["truth"]["L0"])
    t = pilot_times(cfg, dosing)
    rng = np.random.default_rng([cfg["seeds"]["development"], stage, case_id, rep])
    return simulate_lvef(t, dosing=dosing, **truth) + rng.normal(0.0, case["noise_sd"], t.size), truth


def grid_matrices(t, half_lives, dosing):
    """The design matrix at every grid half-life, shape (n_grid, n_times, 3), columns
    L0, b_R, b_P. It only depends on the times, so the search builds it once on the
    baseline plus the candidate weeks and every schedule takes its rows out of it."""
    X = np.empty((half_lives.size, t.size, 3))
    for i, half_life in enumerate(half_lives):
        H, G = response_basis(t, np.log(2) / half_life, dosing)
        X[i] = np.column_stack([np.ones(t.size), -G, -H])
    return X


def _solve(X, y, lower, upper):
    """One bounded linear least-squares problem, the same call as fit.solve_at_k."""
    sol = lsq_linear(X, y, bounds=(lower, upper), method="bvls", max_iter=50)
    coefs = np.clip(sol.x, lower, upper)
    rss = float(np.sum((y - X @ coefs) ** 2))
    return coefs, rss, bool(sol.status > 0 and np.isfinite(rss))


def grid_fit(X, y, lower, upper):
    """The plain grid fit on ready-made matrices: (coefs, rss, ok) at the best grid point.

    It's what fit_lvef(refine=False) gives for L0, b_R, b_P and the RSS (checked in the
    tests), without the 95% set and the rest. ok is False if any grid point failed.
    """
    solved = [_solve(X_k, y, lower, upper) for X_k in X]
    if not all(ok for _, _, ok in solved):
        return None, float("nan"), False
    coefs, rss, _ = solved[int(np.argmin([r for _, r, _ in solved]))]
    return coefs, rss, True


def rank_schedules(cfg, design, schedules, stage, n_reps):
    """Mean loss of each schedule over the development cases and n_reps replicates.

    returns one row per schedule, best first: the schedule, its mean loss, the mean loss
    in each case and the number of failed fits. Ties are broken lexicographically.
    """
    dosing = dosing_from_config(cfg)
    settings = fit_settings(cfg)
    t_all = pilot_times(cfg, dosing)
    X_all = grid_matrices(t_all, settings["half_lives"], dosing)
    picks = [np.searchsorted(t_all, _times(cfg, dosing, schedule)) for schedule in schedules]
    cases = design["search"]["cases"]
    loss = np.empty((len(schedules), len(cases), n_reps))
    failed = np.zeros(len(schedules), dtype=int)
    for case_id, case in enumerate(cases):
        for rep in range(n_reps):
            y_all, truth = search_data(cfg, case, stage, case_id, rep)
            for s, idx in enumerate(picks):
                coefs, _, ok = grid_fit(X_all[:, idx, :], y_all[idx], settings["lower"], settings["upper"])
                if ok:
                    loss[s, case_id, rep] = amplitude_loss(coefs[1], coefs[2], truth, case["a"])
                else:
                    loss[s, case_id, rep] = design["search"]["failed_loss"]
                    failed[s] += 1
    rows = [{"schedule": schedule, "mean_loss": float(loss[s].mean()),
             **{f"loss_case{c}": float(loss[s, c].mean()) for c in range(len(cases))},
             "failed": int(failed[s])} for s, schedule in enumerate(schedules)]
    return sorted(rows, key=lambda row: (row["mean_loss"], row["schedule"]))


# ---------- Week 8: the noiseless screen ----------

def conditions(design, L0):
    """The 54 primary conditions and the 6 persistent-only controls.

    returns a list of dicts: a, f_P, half_life_weeks (None for the controls), noise_sd,
    family (recovery-only, mixed or persistent-only) and truth (L0, b_R, b_P, k).
    """
    c = design["conditions"]
    out = []
    for a in c["amplitudes"]:
        for f_P in c["persistent_fractions"]:
            for half_life in c["half_lives_weeks"]:
                for sigma in c["noise_sds"]:
                    out.append({"a": a, "f_P": f_P, "half_life_weeks": half_life, "noise_sd": sigma,
                                "family": "recovery-only" if f_P == 0 else "mixed",
                                "truth": params_from_case(a, f_P, half_life, L0)})
    for a in c["amplitudes"]:
        for sigma in c["noise_sds"]:
            # b_R = 0, so k isn't in the model; the 1.0 is never used.
            out.append({"a": a, "f_P": 1.0, "half_life_weeks": None, "noise_sd": sigma,
                        "family": "persistent-only", "truth": params_from_case(a, 1.0, 1.0, L0)})
    return out


def fit_persistent_only(t, y, dosing, lower, upper):
    """Best bounded fit of L = L0 - b_P H. returns (rss, ok)."""
    H, _ = response_basis(t, 0.0, dosing)
    _, rss, ok = _solve(np.column_stack([np.ones(t.size), -H]), y, lower[[0, 2]], upper[[0, 2]])
    return rss, ok


def fit_recovery_only(t, y, dosing, half_lives, lower, upper):
    """Best bounded fit of L = L0 - b_R G_k over the half-life grid, refined in log k
    between the grid neighbours of the best point. returns (rss, ok)."""
    def rss_at(k):
        _, G = response_basis(t, k, dosing)
        _, rss, ok = _solve(np.column_stack([np.ones(t.size), -G]), y, lower[:2], upper[:2])
        return rss, ok

    k_grid = np.log(2) / half_lives
    solved = [rss_at(k) for k in k_grid]
    if not all(ok for _, ok in solved):
        return float("nan"), False
    rss = np.array([r for r, _ in solved])
    i = int(np.argmin(rss))
    best = float(rss[i])
    # Only the RSS matters here, so a best point at the grid end is refined too, towards its
    # one neighbour: the minimum can sit between the last two grid points.
    fast, slow = k_grid[max(i - 1, 0)], k_grid[min(i + 1, half_lives.size - 1)]
    opt = minimize_scalar(lambda log_k: rss_at(np.exp(log_k))[0], method="bounded",
                          bounds=(np.log(slow), np.log(fast)), options={"xatol": 1e-8})
    return min(best, rss_at(float(np.exp(opt.x)))[0]), True


def screen_status(family, question, lam, ok, lambda_min):
    """eligible, screen-unresolved, null control, not screened or failed.

    recovery question   : truths with recovery are screened against persistent-only;
                          persistent-only truths are its null controls.
    persistent question : mixed truths are screened against recovery-only; recovery-only
                          truths are its null controls; persistent-only truths aren't
                          screened for this question.
    """
    if family == ("persistent-only" if question == "recovery" else "recovery-only"):
        return "null control"
    if family == "persistent-only":
        return "not screened"
    if not (ok and np.isfinite(lam)):
        return "failed"
    return "eligible" if lam >= lambda_min else "screen-unresolved"


def screen(cfg, design, truths, schedules):
    """The noiseless screen: fit each competing model to the noiseless truth at the visits.

    truths    : list of dicts like the ones from conditions()
    schedules : dict name -> schedule (baseline first)
    returns one row per truth x schedule x question, with
        lambda = RSS(best competing fit to the noiseless truth) / sigma^2
    and its status. The RSS is summed over the visit times only.
    """
    dosing = dosing_from_config(cfg)
    settings = fit_settings(cfg)
    lower, upper = settings["lower"], settings["upper"]
    rows = []
    for number, cond in enumerate(truths):
        for name, schedule in schedules.items():
            t = _times(cfg, dosing, schedule)
            y = simulate_lvef(t, dosing=dosing, **cond["truth"])
            fits = {"recovery": ("persistent-only", *fit_persistent_only(t, y, dosing, lower, upper)),
                    "persistent": ("recovery-only", *fit_recovery_only(t, y, dosing, settings["half_lives"],
                                                                       lower, upper))}
            for question in QUESTIONS:
                competitor, rss, ok = fits[question]
                lam = rss / cond["noise_sd"] ** 2
                rows.append({"condition": number, "a": cond["a"], "f_P": cond["f_P"],
                             "half_life_true": cond["half_life_weeks"], "sigma": cond["noise_sd"],
                             "family": cond["family"], "schedule": name, "question": question,
                             "competitor": competitor, "rss": rss, "lambda": lam,
                             "status": screen_status(cond["family"], question, lam, ok,
                                                     design["screen"]["lambda_min"])})
    return rows


def load_design(path=None):
    """Read configs/design.toml (or another TOML file)."""
    return load_config(path or DESIGN_CONFIG)
