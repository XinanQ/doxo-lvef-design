"""Compare the four schedules on fresh simulations. Run W8.py first."""
import csv
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from doxo_lvef.batch import Profile, basis, solve
from doxo_lvef.design import conditions, load_design
from doxo_lvef.inputs import load_config, dosing_from_config
from doxo_lvef.fit import fit_settings
from doxo_lvef.models import simulate_lvef

OUT = ROOT / "outputs"
cfg, design = load_config(), load_design()
plan = load_config(ROOT / "configs" / "evaluation.toml")
schedules = {**cfg["schedules"], "selected": design["selected"]["schedule"]}
cases = conditions(design, cfg["truth"]["L0"])
times = np.unique(list(schedules.values()))
seed, N = design["seeds"]["evaluation"], plan["n"]
h = fit_settings(cfg)["half_lives"]
limit = chi2.ppf(cfg["fit"]["profile_ci_level"], 1)
steps = plan["refinement_steps"]
sens = design["evidence"]["half_life_max_sensitivity_weeks"]
grid104 = np.geomspace(h[0], sens, len(h))


def load_screen():
    with (OUT / "W8_ledger.csv").open(encoding="utf-8") as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        return {(int(r["condition"]), r["schedule"], r["question"]): r["status"]
                for r in rows}


def save(name, rows):
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else format(x, ".10g")
        return x

    with (OUT / ("evaluation_" + name)).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(x) for key, x in row.items()})


def wilson(k, n):
    if not n:
        return np.nan, np.nan
    z = 1.95996398454
    mid, rad = k+z*z/2, z*np.sqrt(k*(1-k/n)+z*z/4)
    return max(0., (mid-rad)/(n+z*z)), min(1., (mid+rad)/(n+z*z))


def interval_stats(rss, sigma):
    mask = rss - rss.min(1, keepdims=True) <= limit*sigma**2
    left, right = mask.argmax(1), len(h)-1-mask[:, ::-1].argmax(1)
    gap = (right-left+1) > mask.sum(1)
    label = np.array(["closed", "upper open", "lower open", "both open"])
    return h[left], h[right], label[2*mask[:, 0].astype(int)+mask[:, -1]], gap


def error_stats(y, case, pr, grid, full_times, truth_path):
    s, a = case["noise_sd"], case["a"]
    b, d = case["truth"]["b_R"], case["truth"]["b_P"]
    rss, j, baseline, r, p = grid
    low, high, kind, gap = interval_stats(rss, s)
    H = h[j]
    x, z = basis(full_times, H, pr.dose)
    pred = baseline[:, None] + r[:, None]*x + p[:, None]*z
    err = pred-truth_path
    # Persistent-only controls have no true recovery half-life.
    covered = np.full(len(j), np.nan)
    kerr = covered.copy()
    if b > 0:
        rt = pr.at(y, case["half_life_weeks"])
        best, _ = pr.refine(y, grid, steps)
        covered = ((rt-best) <= limit*s*s).astype(float)
        kerr = np.where(r > 1e-8, np.log(2)/H-case["truth"]["k"], np.nan)
    edge = ((j == 0) | (j == len(h)-1)) & (r > 1e-8)
    # The cap refit is a check. Only the original fit contributes to loss.
    caphit = r >= 6-1e-8
    changed = np.zeros(len(j), bool)
    if caphit.any():
        wide = pr.grid(y[caphit], cap=12)[0]
        lo2, _, kind2, _ = interval_stats(wide, s)
        changed[caphit] = (kind[caphit] != kind2) | (low[caphit] != lo2)
    loss = ((r-b)**2+(p-d)**2)/(2*a*a)
    ok = np.isfinite(rss).all(1) & np.isfinite(loss) & np.isfinite(pred).all(1)
    return dict(ok=ok.astype(int), loss=np.where(ok, loss, design["search"]["failed_loss"]),
                err_R=r-b, err_P=p-d,
                k_error=kerr, profile=kind, gap=gap.astype(int),
                width_log2=np.log2(high/low), coverage=covered, rate_edge=edge.astype(int),
                bR_zero=(r <= 1e-8).astype(int), bR_cap=caphit.astype(int),
                cap_sensitive=changed.astype(int),
                any_bound=(edge | caphit | (baseline <= 50+1e-8) | (baseline >= 95-1e-8) | (r <= 1e-8)
                           | (p < 1e-8) | (p > 6-1e-8)).astype(int),
                mse20=(err[:, :-2]**2).mean(1), err30=err[:, -2], err40=err[:, -1],
                implausible=((pred[:, -2:] < plan["minimum_lvef"]) |
                             (pred[:, -2:] > plan["maximum_lvef"])).any(1).astype(int))


def describe(data):
    ok = data["ok"] == 1

    def mean(k):
        x = data[k][ok]
        return x.mean() if len(x) else np.nan

    rate = data["k_error"][ok]
    rate = rate[np.isfinite(rate)]
    cover = data["coverage"][ok]
    cover = cover[np.isfinite(cover)]
    lo, hi = wilson(cover.sum(), len(cover))
    return dict(n=len(ok), failed=int((~ok).sum()), loss=data["loss"].mean(),
                bias_R=mean("err_R"), bias_P=mean("err_P"),
                k_n=len(rate), mae_k=np.abs(rate).mean() if len(rate) else np.nan,
                coverage_n=len(cover), coverage=cover.mean() if len(cover) else np.nan,
                cover_low=lo, cover_high=hi, median_width_log2=np.median(data["width_log2"][ok]),
                closed=(data["profile"][ok] == "closed").mean(),
                both_open=(data["profile"][ok] == "both open").mean(),
                gap=mean("gap"), bR_zero=mean("bR_zero"), bR_cap=mean("bR_cap"),
                cap_sensitive=mean("cap_sensitive"), boundary=mean("any_bound"), rate_edge=mean("rate_edge"),
                rmse20=np.sqrt(mean("mse20")),
                rmse30=np.sqrt(np.mean(data["err30"][ok]**2)),
                rmse40=np.sqrt(np.mean(data["err40"][ok]**2)),
                implausible=int(data["implausible"][ok].sum()))


def paired(differences):
    x = np.asarray(differences)
    # The condition grid is fixed. Only noise is resampled in this MC interval.
    se = np.sqrt(x.var(axis=1, ddof=1).sum()/x.shape[1])/len(x)
    return dict(cells=len(x), pairs=x.size, difference=x.mean(), se=se,
                lower=x.mean()-1.96*se, upper=x.mean()+1.96*se)


def evidence(y, pr, grid, s, question):
    rgrid = pr.grid(y, "R")
    rr, hr = pr.refine(y, rgrid, steps, "R")
    mm, _ = pr.refine(y, grid, steps)
    # The mixed fit can always set b_P to zero at the recovery-only optimum.
    mm = np.minimum(mm, pr.at(y, hr))
    if np.any(mm > rr+1e-7):
        raise ArithmeticError("Mixed family failed to nest recovery-only")
    e = design["evidence"]
    ar = rr/s**2 + 2*e["n_params_recovery_only"]
    am = mm/s**2 + 2*e["n_params_mixed"]
    if question == "persistent":
        return ar-am
    pp = solve(y, pr.x[0], pr.z, "P")[0]
    return pp/s**2 + 2*e["n_params_persistent_only"] - np.minimum(ar, am)


def decisions(delta):
    threshold = design["evidence"]["aic_threshold"]
    ok = np.isfinite(delta)
    support = (delta > threshold) & ok
    flag = (delta < -threshold-1e-8) & ok
    success, n, k = int(ok.sum()), len(ok), int(support.sum())
    lo, hi = wilson(k, success)
    la, ha = wilson(k, n)
    return dict(planned=n, success=success, failed=n-success, support=k,
                unresolved=success-k, flag=int(flag.sum()),
                rate_success=k/success if success else np.nan,
                lower=lo, upper=hi, rate_all=k/n, lower_all=la, upper_all=ha)


def main():
    screen = load_screen()
    if "failed" in screen.values():
        raise ValueError("Check W8_ledger.csv before running the comparisons")
    bounds = [cfg["fit"][key] for key in ("L0_bounds", "b_R_bounds", "b_P_bounds")]
    if cfg["visits"]["offset_weeks"] != 0 or bounds != [[50, 95], [0, 6], [0, 6]]:
        raise ValueError("The batch fit assumes the pilot visit offset and parameter bounds")
    dose = dosing_from_config(cfg)
    full_times = np.r_[np.arange(0, 20.0001, plan["trajectory_step"]), plan["prediction_weeks"]]
    groups = {"primary": [], "controls": [], "all": list(range(len(cases)))}
    for i, case in enumerate(cases):
        group = "controls" if case["family"] == "persistent-only" else "primary"
        groups[group].append(i)
    for sd in design["conditions"]["noise_sds"]:
        groups[f"sd{sd:g}"] = [i for i in groups["primary"] if cases[i]["noise_sd"] == sd]
    stats = []
    results, scores = {}, {}
    profiles = {name: Profile(t, h, dose) for name, t in schedules.items()}
    wide_profiles = {name: Profile(t, grid104, dose) for name, t in schedules.items()}
    for c, case in enumerate(cases):
        s = case["noise_sd"]
        truth = simulate_lvef(times, dosing=dose, **case["truth"])
        path = simulate_lvef(full_times, dosing=dose, **case["truth"])
        # At a shared visit, each schedule sees exactly the same error.
        noise = np.random.default_rng([seed, 0, c]).normal(size=(N, len(times)))
        for name, pr in profiles.items():
            y = (truth+s*noise)[:, np.searchsorted(times, pr.t)]
            grid = pr.grid(y)
            vals = error_stats(y, case, pr, grid, full_times, path)
            results[c, name] = vals
            row = dict(condition=c, schedule=name, a=case["a"], f=case["f_P"],
                       half_life=case["half_life_weeks"], sigma=s, family=case["family"])
            stats.append({**row, **describe(vals)})
            for q in ["recovery", "persistent"]:
                status = screen[c, name, q]
                if status not in ("eligible", "null control"):
                    continue
                wide = wide_profiles[name]
                v1 = evidence(y, pr, grid, s, q)
                v2 = evidence(y, wide, wide.grid(y), s, q)
                for b, v in [(int(h[-1]), v1), (int(sens), v2)]:
                    scores[c, name, q, status, b] = v

    summary, diffs = [], []
    for group, idx in groups.items():
        for name in schedules:
            combined = {k: np.concatenate([results[c, name][k] for c in idx]) for k in results[0, name]}
            summary.append(dict(group=group, schedule=name, **describe(combined)))
        for a, b in combinations(schedules, 2):
            data = [results[c, b]["loss"]-results[c, a]["loss"] for c in idx]
            diffs.append(dict(group=group, contrast=b+" - "+a, **paired(data)))
    save("summary.csv", summary)
    save("paired.csv", diffs)
    save("conditions.csv", stats)

    threshold = design["evidence"]["aic_threshold"]
    totals, contrasts = [], []
    for q in ("recovery", "persistent"):
        for state in ("eligible", "null control"):
            for b in (int(h[-1]), int(sens)):
                by_name = {}
                for name in schedules:
                    x = {i: d for (i, sch, question, status, upper), d in scores.items()
                         if (sch, question, status, upper) == (name, q, state, b)}
                    by_name[name] = x
                    if not x:
                        continue
                    totals.append(dict(question=q, status=state, bound=b, schedule=name, cells=len(x),
                                       **decisions(np.concatenate(list(x.values())))))
                for a, z in combinations(schedules, 2):
                    common = sorted(by_name[a].keys() & by_name[z].keys())
                    if not common:
                        continue
                    diff = [(by_name[z][i] > threshold).astype(float)
                            - (by_name[a][i] > threshold).astype(float) for i in common]
                    contrasts.append(dict(question=q, status=state, bound=b, contrast=z+" - "+a,
                                          **paired(diff)))
    save("evidence_summary.csv", totals)
    save("evidence_paired.csv", contrasts)


if __name__ == "__main__":
    main()
