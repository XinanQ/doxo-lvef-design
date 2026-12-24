"""Fit L = L0 - b_R G_k - b_P H by bounded least squares at each k.

The pilot uses a grid of half-lives. For the noiseless check I also
refine the minimum in log k between neighboring grid points.
"""
import numpy as np
from scipy.optimize import lsq_linear, minimize_scalar
from scipy.stats import chi2

from doxo_lvef.identifiability import profile_set
from doxo_lvef.inputs import check_times
from doxo_lvef.models import response_basis, simulate_lvef

NAMES = ("L0", "b_R", "b_P")
# Oct 29 reply: a second local minimum within about 2 units of RSS/sigma^2 gets refined and kept too.
NEAR_OPTIMAL_DELTA = 2.0
# Neighbouring profile values closer than this (in units of sigma^2) count as tied (see local_minima).
TIE_TOL = 1e-9
# A coefficient within 1e-9 of its bound's range counts as on the bound (the same tolerance as W1).
BOUND_TOL = 1e-9
# The nadir is looked for on this many evenly spaced times between the first and last visit.
NADIR_POINTS = 4001


def fit_settings(cfg):
    """Read the grid, parameter bounds and profile level for fit_lvef."""
    f = cfg["fit"]
    bounds = np.array([f["L0_bounds"], f["b_R_bounds"], f["b_P_bounds"]], dtype=float)
    return {"half_lives": np.geomspace(f["half_life_min_weeks"], f["half_life_max_weeks"], f["n_grid"]),
            "lower": bounds[:, 0], "upper": bounds[:, 1], "level": float(f["profile_ci_level"])}


def solve_at_k(t, y, k, dosing, lower, upper):
    """Solve for L0, b_R and b_P at a fixed rate. Return coefficients, RSS and solver status."""
    H, G = response_basis(t, k, dosing)
    X = np.column_stack([np.ones(t.size), -G, -H])          # columns: L0, b_R, b_P
    sol = lsq_linear(X, y, bounds=(lower, upper), method="bvls", max_iter=50)
    coefs = np.clip(sol.x, lower, upper)
    rss = float(np.sum((y - X @ coefs) ** 2))
    return coefs, rss, bool(sol.status > 0 and np.isfinite(rss))


def local_minima(delta, tie_tol=TIE_TOL):
    """Return the lowest point in each local minimum, treating adjacent ties as one."""
    delta = np.asarray(delta, dtype=float)
    runs = np.split(np.arange(delta.size), np.flatnonzero(np.abs(np.diff(delta)) > tie_tol) + 1)
    minima = []
    for r, run in enumerate(runs):
        lowest = delta[run].min()
        left = delta[runs[r - 1][-1]] if r > 0 else np.inf
        right = delta[runs[r + 1][0]] if r + 1 < len(runs) else np.inf
        if left > lowest and right > lowest:
            minima.append(int(run[np.argmin(delta[run])]))
    return minima


def refine_between(t, y, dosing, lower, upper, k_low, k_high):
    """Minimize RSS over log k between two grid points."""
    def objective(log_k):
        _, r, ok = solve_at_k(t, y, np.exp(log_k), dosing, lower, upper)
        return r if ok else np.inf
    # xatol is in log k, so it's about 1e-8 relative in the half-life.
    opt = minimize_scalar(objective, bounds=(np.log(k_low), np.log(k_high)), method="bounded",
                          options={"xatol": 1e-8})
    k = float(np.exp(opt.x))
    coefs, rss, ok = solve_at_k(t, y, k, dosing, lower, upper)
    return k, coefs, rss, ok


def nadir_depth(L0, b_R, b_P, k, dosing, t_from, t_to):
    """Drop from baseline to the lowest fitted LVEF between visits."""
    t = np.linspace(t_from, t_to, NADIR_POINTS)
    return float(L0 - simulate_lvef(t, L0, b_R, b_P, k, dosing).min())


def fit_lvef(t, y, dosing, sigma, *, half_lives, lower, upper, level=0.95, refine=False):
    """Fit the observations and return the best fit, nearby minima and RSS profile.

    Bounds follow the order (L0, b_R, b_P). With refine=True, the search
    includes interior minima within two scaled RSS units of the best fit.
    At b_R = 0 the curve is independent of k, so half_life is None.
    """
    t = check_times(t)
    y = np.asarray(y, dtype=float)
    if y.shape != t.shape or not np.all(np.isfinite(y)):
        raise ValueError("y has to be 1-D, the same length as t, and free of NaN/inf")
    if not (np.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma has to be a finite positive number, got {sigma}")
    half_lives = np.asarray(half_lives, dtype=float)
    if (half_lives.ndim != 1 or half_lives.size < 3 or not np.all(np.isfinite(half_lives))
            or not np.all(half_lives > 0) or not np.all(np.diff(half_lives) > 0)):
        raise ValueError("half_lives should be a strictly increasing 1-D grid of at least 3 positive numbers")
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if lower.shape != (3,) or upper.shape != (3,) or not np.all(lower < upper):
        raise ValueError("lower and upper should be 3 numbers each (L0, b_R, b_P) with lower < upper")

    last = half_lives.size - 1
    k_grid = np.log(2) / half_lives                  # fast -> slow, so k goes DOWN along the grid
    solved = [solve_at_k(t, y, k, dosing, lower, upper) for k in k_grid]
    coefs = np.array([c for c, _, _ in solved])
    rss = np.array([r for _, r, _ in solved])
    solver_ok = np.array([ok for _, _, ok in solved])
    tol = BOUND_TOL * (upper - lower)

    def capped(c):
        # Zero amplitude is a model boundary. Only the upper bounds count as caps.
        return [name for name, value, lo, hi, tol_ in zip(NAMES, c, lower, upper, tol)
                if value >= hi - tol_ or (name == "L0" and value <= lo + tol_)]

    profile = {"half_lives": half_lives, "rss": rss, "coefs": coefs,
               "at_cap": np.array([bool(capped(c)) for c in coefs]), "solver_ok": solver_ok}
    if not solver_ok.all():
        nan = float("nan")
        return {"status": "failed", "L0": nan, "b_R": nan, "b_P": nan, "k": nan, "rss": nan,
                "half_life": nan, "half_life_grid": nan, "refined": False, "half_life_class": "failed",
                "set_low": None, "set_high": None, "set_has_gap": False, "nadir_depth": nan,
                "at_grid_end": False, "on_cap": False, "coef_at_bound": "",
                "notes": f"lsq_linear failed at {np.sum(~solver_ok)} grid point(s)",
                "near_optimal": [], "profile": profile}

    delta = (rss - rss.min()) / sigma ** 2
    grid_best = int(np.argmin(rss))
    candidates = [i for i in local_minima(delta) if delta[i] <= NEAR_OPTIMAL_DELTA]

    near_optimal = []
    for i in candidates:
        entry = {"grid_index": i, "half_life": float(half_lives[i]), "k": float(k_grid[i]),
                 **dict(zip(NAMES, coefs[i].tolist())), "rss": float(rss[i]), "refined": False}
        if refine and 0 < i < last and abs(coefs[i, 1]) > tol[1] and not profile["at_cap"][i]:
            k, c, r, ok = refine_between(t, y, dosing, lower, upper, k_grid[i + 1], k_grid[i - 1])
            if ok and r < rss[i]:                     # keep whichever is lower
                entry.update(half_life=float(np.log(2) / k), k=k, **dict(zip(NAMES, c.tolist())),
                             rss=r, refined=True)
        near_optimal.append(entry)
    near_optimal.sort(key=lambda e: e["rss"])
    for entry in near_optimal:
        entry["delta"] = (entry["rss"] - near_optimal[0]["rss"]) / sigma ** 2
    best = near_optimal[0]

    # With refinement, the refined points go into the profile too, so the rise is measured from
    # the refined minimum (and a very narrow set still has its best point in it).
    extra = [e for e in near_optimal if e["refined"]]
    hl_all = np.append(half_lives, [e["half_life"] for e in extra])
    rss_all = np.append(rss, [e["rss"] for e in extra])
    order = np.argsort(hl_all)
    pset = profile_set(hl_all[order], rss_all[order], sigma, level)
    profile["delta"] = (rss - rss_all.min()) / sigma ** 2
    profile["in_set"] = profile["delta"] <= pset["threshold"]

    best_coefs = np.array([best[name] for name in NAMES])
    b_R_zero = bool(abs(best["b_R"]) <= tol[1])
    # A flat profile picks the first grid point by convention.
    at_grid_end = best["grid_index"] in (0, last) and not b_R_zero
    caps = capped(best_coefs)
    depth = nadir_depth(*best_coefs, best["k"], dosing, t.min(), t.max())
    notes = []
    if b_R_zero:
        notes.append("b_R = 0, so k drops out of the model")
    if at_grid_end:
        notes.append("bound hit: half-life at the grid end")
    notes += [f"bound hit: {name} at {best[name]:g}" for name in caps]
    if pset["has_gap"]:
        notes.append(f"{level:.0%} set has a gap")
    hit = (best_coefs <= lower + tol) | (best_coefs >= upper - tol)
    return {"status": "ok", **{name: best[name] for name in NAMES}, "k": best["k"], "rss": best["rss"],
            "half_life": None if b_R_zero else best["half_life"],
            "half_life_grid": None if b_R_zero else float(half_lives[grid_best]),
            "refined": best["refined"], "half_life_class": pset["class"],
            "set_low": pset["low"], "set_high": pset["high"], "set_has_gap": pset["has_gap"],
            "nadir_depth": depth, "at_grid_end": at_grid_end, "on_cap": bool(caps),
            "coef_at_bound": " ".join(name for name, h in zip(NAMES, hit) if h),
            "notes": "; ".join(notes), "near_optimal": near_optimal, "profile": profile}


def covers_truth(t, y, dosing, sigma, result, true_half_life, *, lower, upper, level=0.95):
    """Check coverage at the true simulated half-life, which can fall between grid points.

    Refine an interior grid minimum and include the fit at the true rate
    when taking the minimum RSS. A failed fit has no coverage result.
    """
    if result["status"] != "ok":
        return None
    t = check_times(t)
    y = np.asarray(y, dtype=float)
    half_lives, rss = result["profile"]["half_lives"], result["profile"]["rss"]
    i = int(np.argmin(rss))
    rss_min = float(rss[i])
    if 0 < i < half_lives.size - 1:
        k_grid = np.log(2) / half_lives
        _, _, refined, ok = refine_between(t, y, dosing, lower, upper, k_grid[i + 1], k_grid[i - 1])
        if ok:
            rss_min = min(rss_min, refined)
    _, rss_true, ok = solve_at_k(t, y, np.log(2) / true_half_life, dosing, lower, upper)
    if not ok:
        return None
    rss_min = min(rss_min, rss_true)
    return bool((rss_true - rss_min) / sigma ** 2 <= chi2.ppf(level, 1))
