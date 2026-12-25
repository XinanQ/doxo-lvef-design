"""Tests for design.py: the fixed-schedule comparison, the 126 schedules and their ranking,
the 54 + 6 conditions and the noiseless screen.
"""
import copy
import csv
from pathlib import Path

import numpy as np
import pytest

from doxo_lvef import design as design_module
from doxo_lvef.design import (RERANK, SEARCH, all_schedules, amplitude_loss, compare_fixed, conditions,
                              fit_persistent_only, fit_recovery_only, grid_fit, grid_matrices, is_feasible,
                              label, load_design, rank_schedules, screen, screen_status, search_data,
                              summarize_comparison)
from doxo_lvef.evaluate import pilot_data, pilot_times
from doxo_lvef.fit import fit_lvef, fit_settings
from doxo_lvef.inputs import dosing_from_config, load_config
from doxo_lvef.models import simulate_lvef

REPO = Path(__file__).resolve().parents[1]
CFG = load_config()
DESIGN = load_design()
DOSING = dosing_from_config(CFG)
SETTINGS = fit_settings(CFG)


def small_pilot(n_reps=2):
    cfg = copy.deepcopy(CFG)
    cfg["pilot"]["n_reps"] = n_reps
    return cfg


# ---------- configuration ----------

def test_design_settings_are_the_proposals():
    assert DESIGN["constraints"] == {"early_by_week": 6.0, "late_from_week": 12.0}
    search = DESIGN["search"]
    assert (search["n_reps"], search["n_top"], search["n_reps_rerank"], search["failed_loss"]) == (20, 5, 100, 100.0)
    # Six development cases: a = 2, f_P = 0.3, half-lives 0.5 / 2 / 8, noise SD 1 and 3.
    assert {(c["a"], c["f_P"]) for c in search["cases"]} == {(2.0, 0.3)}
    assert sorted((c["noise_sd"], c["half_life_weeks"]) for c in search["cases"]) == \
           [(sd, h) for sd in (1.0, 3.0) for h in (0.5, 2.0, 8.0)]
    assert DESIGN["screen"]["lambda_min"] == 4.0
    e = DESIGN["evidence"]
    assert (e["n_params_persistent_only"], e["n_params_recovery_only"], e["n_params_mixed"]) == (2, 3, 4)


def test_evaluation_seed_is_not_the_development_seed():
    assert DESIGN["seeds"]["evaluation"] != CFG["seeds"]["development"]


def test_selected_schedule_is_the_top_of_the_saved_reranking():
    lines = (REPO / "scripts" / "W7" / "outputs" / "rerank.csv").read_text(encoding="utf-8").splitlines()
    first = next(csv.DictReader(line for line in lines if not line.startswith("#")))
    assert first["rank"] == "1" and first["schedule"] == label(DESIGN["selected"]["schedule"])


# ---------- the loss and the fixed-schedule comparison ----------

def test_amplitude_loss_is_the_proposals_formula():
    truth = {"b_R": 1.4, "b_P": 0.6}
    assert amplitude_loss(1.4, 0.6, truth, 2.0) == 0.0
    # errors of 0.4 and -0.2 in units of a = 2: (0.2^2 + 0.1^2) / 2
    assert amplitude_loss(1.8, 0.4, truth, 2.0) == pytest.approx((0.04 + 0.01) / 2)


def test_comparison_has_every_fit_once_and_scores_it():
    cfg = small_pilot()
    rows = compare_fixed(cfg, 100.0)
    assert {(r["case"], r["rep"], r["schedule"]) for r in rows} == \
           {(c, r, s) for c in range(3) for r in range(2) for s in cfg["schedules"]}
    assert len(rows) == 3 * 2 * 3
    for r in rows:
        a = cfg["cases"][r["case"]]["a"]
        errors = [(r["b_R_hat"] - r["b_R_true"]) / a, (r["b_P_hat"] - r["b_P_true"]) / a]
        assert r["norm_amp_loss"] == pytest.approx(sum(e ** 2 for e in errors) / 2)
        assert r["rss"] >= 0


def test_comparison_uses_the_pilots_data():
    # Same data as the pilot runner, so the rss is the plain grid fit of that dataset.
    row = compare_fixed(small_pilot(1), 100.0)[0]
    t_all, y_all, _ = pilot_data(CFG, DOSING, 0, 0)
    t, y = design_module.pick_visits(CFG, DOSING, t_all, y_all, row["schedule"])
    assert row["rss"] == fit_lvef(t, y, DOSING, CFG["cases"][0]["noise_sd"], **SETTINGS)["rss"]


def test_failed_fits_count_as_100_in_the_comparison(monkeypatch):
    real = design_module.fit_lvef

    def fails_on_late(t, y, *args, **kwargs):
        result = real(t, y, *args, **kwargs)
        if t[1] == 6.0 and t[2] == 12.0:                     # the late schedule
            result = dict(result, status="failed", rss=float("nan"), b_R=float("nan"), b_P=float("nan"))
        return result

    monkeypatch.setattr(design_module, "fit_lvef", fails_on_late)
    rows = compare_fixed(small_pilot(), 100.0)
    assert all(r["norm_amp_loss"] == 100.0 for r in rows if r["schedule"] == "late")
    summary = {(s["case"], s["schedule"]): s for s in summarize_comparison(rows)}
    assert summary[(0, "late")]["failed"] == 2 and summary[(0, "late")]["mean_norm_amp_loss"] == 100.0
    assert summary[(0, "late")]["mean_rss"] is None
    assert summary[("all", "late")]["n"] == 6 and summary[("all", "uniform")]["failed"] == 0


def test_summary_all_row_averages_equally_over_cases_and_replicates():
    rows = compare_fixed(small_pilot(), 100.0)
    summary = {(s["case"], s["schedule"]): s for s in summarize_comparison(rows)}
    for schedule in CFG["schedules"]:
        losses = [r["norm_amp_loss"] for r in rows if r["schedule"] == schedule]
        assert summary[("all", schedule)]["mean_norm_amp_loss"] == pytest.approx(np.mean(losses))


# ---------- the 126 schedules ----------

def test_there_are_126_schedules_in_lexicographic_order():
    schedules = all_schedules(CFG)
    assert len(schedules) == 126 and len(set(schedules)) == 126
    assert schedules == sorted(schedules)
    assert all(len(s) == 5 and s[0] == 0.0 for s in schedules)
    for fixed in CFG["schedules"].values():
        assert tuple(fixed) in schedules


def test_feasibility_needs_an_early_and_a_late_visit():
    c = DESIGN["constraints"]
    assert is_feasible((0.0, 6.0, 8.0, 10.0, 12.0), c)          # week 6 and week 12 both count
    assert not is_feasible((0.0, 8.0, 10.0, 12.0, 16.0), c)     # nothing by week 6
    assert not is_feasible((0.0, 1.0, 2.0, 4.0, 10.0), c)       # nothing from week 12 on
    # 5 schedules have no early visit and 15 have no late one.
    assert sum(is_feasible(s, c) for s in all_schedules(CFG)) == 126 - 5 - 15
    assert all(is_feasible(tuple(s), c) for s in CFG["schedules"].values())


# ---------- the search ----------

def test_grid_fit_gives_the_same_fit_as_fit_lvef():
    t_all = pilot_times(CFG, DOSING)
    X_all = grid_matrices(t_all, SETTINGS["half_lives"], DOSING)
    for case_id, case in enumerate(DESIGN["search"]["cases"]):
        y_all, _ = search_data(CFG, case, SEARCH, case_id, 0)
        for schedule in ((0.0, 4.0, 10.0, 16.0, 20.0), (0.0, 1.0, 2.0, 6.0, 12.0)):
            idx = np.searchsorted(t_all, schedule)
            coefs, rss, ok = grid_fit(X_all[:, idx, :], y_all[idx], SETTINGS["lower"], SETTINGS["upper"])
            fit = fit_lvef(t_all[idx], y_all[idx], DOSING, case["noise_sd"], **SETTINGS)
            assert ok and rss == pytest.approx(fit["rss"], rel=1e-12, abs=1e-12)
            assert coefs == pytest.approx([fit["L0"], fit["b_R"], fit["b_P"]], rel=1e-12, abs=1e-12)


def test_search_streams_are_separate_and_repeatable():
    case = DESIGN["search"]["cases"][0]
    first, _ = search_data(CFG, case, SEARCH, 0, 0)
    assert np.array_equal(first, search_data(CFG, case, SEARCH, 0, 0)[0])
    others = [search_data(CFG, case, RERANK, 0, 0)[0], search_data(CFG, case, SEARCH, 1, 0)[0],
              search_data(CFG, case, SEARCH, 0, 1)[0]]
    for other in others:
        assert not np.allclose(first, other)
    # ... and it's not the pilot's stream for (case 0, rep 0) either.
    truth = search_data(CFG, case, SEARCH, 0, 0)[1]
    t = pilot_times(CFG, DOSING)
    pilot_noise = pilot_data(CFG, DOSING, 0, 0)[1] - simulate_lvef(t, dosing=DOSING, **pilot_data(CFG, DOSING, 0, 0)[2])
    assert not np.allclose(first - simulate_lvef(t, dosing=DOSING, **truth), pilot_noise)


def test_ranking_is_sorted_and_averages_the_cases_equally():
    schedules = [tuple(s) for s in CFG["schedules"].values()]
    rows = rank_schedules(CFG, DESIGN, schedules, SEARCH, 2)
    assert [r["mean_loss"] for r in rows] == sorted(r["mean_loss"] for r in rows)
    assert {r["schedule"] for r in rows} == set(schedules)
    for r in rows:
        assert r["mean_loss"] == pytest.approx(np.mean([r[f"loss_case{c}"] for c in range(6)]))
        assert r["failed"] == 0


def test_ranking_does_not_depend_on_which_schedules_are_ranked_together():
    # The noise belongs to the (case, replicate), not to the list of schedules.
    schedules = [tuple(s) for s in CFG["schedules"].values()]
    together = {r["schedule"]: r["mean_loss"] for r in rank_schedules(CFG, DESIGN, schedules, SEARCH, 2)}
    alone = rank_schedules(CFG, DESIGN, schedules[:1], SEARCH, 2)[0]
    assert alone["mean_loss"] == together[schedules[0]]


def test_ties_are_broken_lexicographically_and_failed_fits_count_as_100(monkeypatch):
    monkeypatch.setattr(design_module, "grid_fit", lambda X, y, lower, upper: (None, float("nan"), False))
    schedules = [(0.0, 6.0, 12.0, 16.0, 20.0), (0.0, 2.0, 6.0, 8.0, 20.0), (0.0, 4.0, 10.0, 16.0, 20.0)]
    rows = rank_schedules(CFG, DESIGN, schedules, SEARCH, 2)
    assert [r["schedule"] for r in rows] == sorted(schedules)
    assert all(r["mean_loss"] == 100.0 and r["failed"] == 6 * 2 for r in rows)


# ---------- the 54 + 6 conditions ----------

def test_there_are_54_primary_conditions_and_6_controls():
    conds = conditions(DESIGN, CFG["truth"]["L0"])
    families = [c["family"] for c in conds]
    assert len(conds) == 60
    assert (families.count("recovery-only"), families.count("mixed"), families.count("persistent-only")) == (18, 36, 6)
    keys = {(c["a"], c["f_P"], c["half_life_weeks"], c["noise_sd"]) for c in conds}
    assert len(keys) == 60                                   # no duplicate controls
    for c in conds:
        if c["family"] == "persistent-only":
            assert c["truth"]["b_R"] == 0.0 and c["truth"]["b_P"] == c["a"] and c["half_life_weeks"] is None
        else:
            assert c["truth"]["b_R"] == pytest.approx(c["a"] * (1 - c["f_P"]))
            assert c["truth"]["b_P"] == pytest.approx(c["a"] * c["f_P"])
    # The three pilot cases are among the primary conditions.
    for case in CFG["cases"]:
        assert (case["a"], case["f_P"], case["half_life_weeks"], case["noise_sd"]) in keys


# ---------- the noiseless screen ----------

T = np.array(CFG["schedules"]["uniform"])
LOWER, UPPER = SETTINGS["lower"], SETTINGS["upper"]


def test_each_competitor_fits_its_own_truth_exactly():
    y = simulate_lvef(T, 75.0, 0.0, 2.0, 1.0, DOSING)                     # persistent-only
    rss, ok = fit_persistent_only(T, y, DOSING, LOWER, UPPER)
    assert ok and rss < 1e-20
    # A recovery-only truth whose half-life (3 weeks) is between two grid points: the
    # refinement has to find it.
    y = simulate_lvef(T, 75.0, 2.0, 0.0, np.log(2) / 3.0, DOSING)
    assert not np.any(np.isclose(SETTINGS["half_lives"], 3.0))
    rss, ok = fit_recovery_only(T, y, DOSING, SETTINGS["half_lives"], LOWER, UPPER)
    assert ok and rss < 1e-12


def test_persistent_only_fit_matches_plain_least_squares():
    # For this truth the bounds aren't active, so it's ordinary least squares on [1, -H].
    y = simulate_lvef(T, 75.0, 2.8, 1.2, np.log(2) / 2.0, DOSING)
    H = design_module.response_basis(T, 0.0, DOSING)[0]
    X = np.column_stack([np.ones(T.size), -H])
    coefs, residual = np.linalg.lstsq(X, y, rcond=None)[:2]
    assert LOWER[0] < coefs[0] < UPPER[0] and LOWER[2] < coefs[1] < UPPER[2]
    assert fit_persistent_only(T, y, DOSING, LOWER, UPPER)[0] == pytest.approx(residual[0], rel=1e-9)


def test_recovery_only_fit_is_at_least_as_good_as_a_dense_scan():
    y = simulate_lvef(T, 75.0, 1.2, 2.8, np.log(2) / 8.0, DOSING)         # mixed truth
    rss, ok = fit_recovery_only(T, y, DOSING, SETTINGS["half_lives"], LOWER, UPPER)
    dense = np.geomspace(0.1, 52.0, 2000)
    scan = min(design_module._solve(np.column_stack([np.ones(T.size),
                                                     -design_module.response_basis(T, np.log(2) / h, DOSING)[1]]),
                                    y, LOWER[:2], UPPER[:2])[1] for h in dense)
    assert ok and rss <= scan * (1 + 1e-6) and rss == pytest.approx(scan, rel=1e-3)


def test_screen_status_rules():
    assert screen_status("mixed", "recovery", 4.0, True, 4.0) == "eligible"
    assert screen_status("mixed", "recovery", 3.99, True, 4.0) == "screen-unresolved"
    assert screen_status("recovery-only", "recovery", 9.0, True, 4.0) == "eligible"
    assert screen_status("persistent-only", "recovery", 0.0, True, 4.0) == "null control"
    assert screen_status("recovery-only", "persistent", 0.0, True, 4.0) == "null control"
    assert screen_status("persistent-only", "persistent", 0.0, True, 4.0) == "not screened"
    assert screen_status("mixed", "persistent", float("nan"), True, 4.0) == "failed"
    assert screen_status("mixed", "persistent", 9.0, False, 4.0) == "failed"


def test_screen_has_one_row_per_truth_schedule_and_question():
    conds = conditions(DESIGN, CFG["truth"]["L0"])
    schedules = {"uniform": CFG["schedules"]["uniform"], "selected": DESIGN["selected"]["schedule"]}
    rows = screen(CFG, DESIGN, conds, schedules)
    assert len(rows) == 60 * 2 * 2
    by_key = {(r["condition"], r["schedule"], r["question"]): r for r in rows}
    assert len(by_key) == len(rows)
    for r in rows:
        assert r["lambda"] == pytest.approx(r["rss"] / r["sigma"] ** 2)
        if r["status"] == "null control":
            assert r["lambda"] < 1e-10                      # the null model fits its own truth
        if r["status"] in ("eligible", "screen-unresolved"):
            assert (r["lambda"] >= 4.0) == (r["status"] == "eligible")
    # Same truth with noise SD 3 instead of 1: lambda is 9 times smaller.
    pairs = {}
    for r in rows:
        pairs.setdefault((r["a"], r["f_P"], r["half_life_true"], r["schedule"], r["question"]), {})[r["sigma"]] = r
    for pair in pairs.values():
        assert pair[3.0]["lambda"] == pytest.approx(pair[1.0]["lambda"] / 9, abs=1e-12)
