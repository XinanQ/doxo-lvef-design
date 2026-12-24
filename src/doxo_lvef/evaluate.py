"""Week 4 pilot runs.

Draw errors once per case and replicate so schedules share the same
observations at common visits. Keep cap refits separate from the main fits.
"""
import numpy as np

from doxo_lvef.fit import BOUND_TOL, covers_truth, fit_lvef, fit_settings
from doxo_lvef.inputs import dosing_from_config, load_config, visit_times
from doxo_lvef.models import params_from_case, simulate_lvef

CLASSES = ("identified", "open above", "open below", "uninformative")


def pilot_times(cfg, dosing):
    """The baseline plus every candidate week: the times the noise is drawn on."""
    v = cfg["visits"]
    return visit_times([v["baseline_week"], *v["candidate_weeks"]], v["offset_weeks"], dosing.times[0])


def noise_stream(seed, case_id, rep):
    """One stream per case and replicate."""
    return np.random.default_rng([seed, case_id, rep])


def pilot_data(cfg, dosing, case_id, rep):
    """Simulate LVEF at every candidate week before selecting the visits."""
    case = cfg["cases"][case_id]
    truth = params_from_case(case["a"], case["f_P"], case["half_life_weeks"], cfg["truth"]["L0"])
    t = pilot_times(cfg, dosing)
    noise = noise_stream(cfg["seeds"]["development"], case_id, rep).normal(0.0, case["noise_sd"], t.size)
    return t, simulate_lvef(t, dosing=dosing, **truth) + noise, truth


def pick_visits(cfg, dosing, t_all, y_all, schedule):
    """The (t, y) of one schedule, taken out of a dataset from pilot_data."""
    t = visit_times(cfg["schedules"][schedule], cfg["visits"]["offset_weeks"], dosing.times[0])
    idx = np.searchsorted(t_all, t)
    if not np.array_equal(t_all[idx], t):
        raise ValueError(f"schedule {schedule!r} has a visit that isn't the baseline or a candidate week")
    return t, y_all[idx]


def _row(case_id, case, rep, schedule, truth, t, y, dosing, result, settings):
    """One output row for one fit. settings holds the bounds this fit actually used."""
    ok = result["status"] == "ok"
    half_life = case["half_life_weeks"]
    covered = covers_truth(t, y, dosing, case["noise_sd"], result, half_life, lower=settings["lower"],
                           upper=settings["upper"], level=settings["level"])
    return {"case": case_id, "a": case["a"], "f_P": case["f_P"], "half_life_true": half_life,
            "sigma": case["noise_sd"], "rep": rep, "schedule": schedule,
            "b_R_cap": float(settings["upper"][1]), "status": result["status"],
            "L0_hat": result["L0"], "b_R_true": truth["b_R"], "b_R_hat": result["b_R"],
            "b_P_true": truth["b_P"], "b_P_hat": result["b_P"],
            "half_life_hat": result["half_life"] if ok else None,
            "half_life_class": result["half_life_class"],
            "set_low": result["set_low"], "set_high": result["set_high"],
            "set_has_gap": result["set_has_gap"], "covered": covered,
            "nadir_depth_hat": result["nadir_depth"],
            "at_grid_end": result["at_grid_end"], "on_cap": result["on_cap"],
            "cap_dependent": None, "notes": result["notes"]}


def run_pilot(cfg=None, n_reps=None):
    """Fit each schedule. Repeat fits at the b_R cap with the higher bound."""
    cfg = load_config() if cfg is None else cfg
    n_reps = cfg["pilot"]["n_reps"] if n_reps is None else n_reps
    dosing = dosing_from_config(cfg)
    settings = fit_settings(cfg)
    wider = dict(settings, upper=settings["upper"].copy())
    wider["upper"][1] = cfg["fit"]["b_R_refit_cap"]
    cap, floor = settings["upper"][1], settings["lower"][1]

    rows = []
    for case_id, case in enumerate(cfg["cases"]):
        for rep in range(n_reps):
            t_all, y_all, truth = pilot_data(cfg, dosing, case_id, rep)
            for schedule in cfg["schedules"]:
                t, y = pick_visits(cfg, dosing, t_all, y_all, schedule)
                fit = fit_lvef(t, y, dosing, case["noise_sd"], **settings)
                row = _row(case_id, case, rep, schedule, truth, t, y, dosing, fit, settings)
                rows.append(row)
                if fit["status"] == "ok" and fit["b_R"] >= cap - BOUND_TOL * (cap - floor):
                    refit = fit_lvef(t, y, dosing, case["noise_sd"], **wider)
                    again = _row(case_id, case, rep, schedule, truth, t, y, dosing, refit, wider)
                    changed = (refit["half_life_class"] != fit["half_life_class"]
                               or refit["set_low"] != fit["set_low"])
                    row["cap_dependent"] = again["cap_dependent"] = bool(changed)
                    rows.append(again)
    return rows


def summarize(rows, declared_cap):
    """Summarize the original fits by case and schedule.

    Coverage uses fits with a known coverage result. Half-life errors use
    the identified fits. Width is log2(high / low).
    """
    groups = {}
    for row in rows:
        if row["b_R_cap"] == declared_cap:
            groups.setdefault((row["case"], row["schedule"]), []).append(row)
    out = []
    for (case_id, schedule), group in groups.items():
        ok = [r for r in group if r["status"] == "ok"]
        identified = [r for r in ok if r["half_life_class"] == "identified" and r["half_life_hat"] is not None]
        errors = [abs(np.log2(r["half_life_hat"] / r["half_life_true"])) for r in identified]
        widths = [np.log2(r["set_high"] / r["set_low"]) for r in ok]
        out.append({"case": case_id, "schedule": schedule, "n": len(group), "failed": len(group) - len(ok),
                    **{c.replace(" ", "_"): sum(r["half_life_class"] == c for r in ok) for c in CLASSES},
                    "covered": sum(r["covered"] is True for r in ok),
                    "covered_of": sum(r["covered"] is not None for r in ok),
                    "median_width_log2": float(np.median(widths)) if widths else None,
                    "n_identified": len(identified),
                    "median_abs_log2_error": float(np.median(errors)) if errors else None,
                    "b_R_on_cap": sum(r["cap_dependent"] is not None for r in group),
                    "cap_dependent": sum(r["cap_dependent"] is True for r in group)})
    return out
