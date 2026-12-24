"""Run the weekly scripts in temporary folders and compare with the saved results."""
import csv
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")      # no windows popping up during tests
import matplotlib.pyplot as plt
import pytest

REPO = Path(__file__).resolve().parents[1]
STATUSES = {"identified", "disjoint", "lower bound only", "upper bound only", "not identified"}


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def csv_rows(path):
    """Skip the seed and version comments above the column names."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return list(csv.DictReader(line for line in lines if not line.startswith("#")))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def w1_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("w1")
    w1 = load_script("W1")
    w1.OUT_DIR = out
    w1.main()
    return w1, out


def test_w1_runs_and_writes_its_outputs(w1_run):
    w1, out = w1_run
    assert (out / "W1_fits.png").exists()
    assert len(csv_rows(out / "W1_fits.csv")) == len(w1.CASES) * w1.N_REPS * len(w1.SCHEDULES)
    raw = (out / "W1_fits.csv").read_bytes()
    assert b"\r" not in raw and raw.split(b"\n")[1].startswith(b"# env: python=")


def test_w1_output_matches_the_committed_csv(w1_run):
    _, out = w1_run
    same_as_committed(out, ["W1_fits.csv"])


def test_w1_rows_follow_the_reporting_rules(w1_run):
    w1, out = w1_run
    b_R_zero = w1.LOWER[1] + 1e-9 * (w1.UPPER[1] - w1.LOWER[1])      # same tolerance fit_grid uses
    for r in csv_rows(out / "W1_fits.csv"):
        assert r["half_life_status"] in STATUSES
        # A half-life only when it's identified, and then both interval ends are there too.
        assert (r["half_life_hat"] != "") == (r["half_life_status"] == "identified")
        if r["half_life_status"] == "identified":
            assert r["half_life_ci_low"] and r["half_life_ci_high"]
        # At b_R = 0 the fitted curve has no recovery rate.
        assert ("b_R = 0" in r["notes"]) == (float(r["b_R_hat"]) <= b_R_zero)
        if "b_R = 0" in r["notes"]:
            assert r["k_at_grid_edge"] == "False" and r["half_life_grid_raw"] == ""
        # The ranking loss is the proposal's formula, worked out again from the row itself.
        a = float(r["a"])
        errors = [(float(r[f"{b}_hat"]) - float(r[f"{b}_true"])) / a for b in ("b_R", "b_P")]
        assert float(r["norm_amp_loss"]) == pytest.approx(sum(e ** 2 for e in errors) / 2, rel=1e-3, abs=1e-6)


def test_w1_labels_match_what_the_notes_say(w1_run):
    _, out = w1_run
    rows = csv_rows(out / "W1_fits.csv")
    labeled = {(r["case"], r["rep"], r["schedule"]): r["half_life_status"]
               for r in rows if r["half_life_status"] != "not identified"}
    assert labeled == {("2", "0", "uniform"): "identified", ("1", "1", "uniform"): "lower bound only",
                       ("1", "2", "late"): "upper bound only"}
    assert sum(r["notes"] == "short side counted open (first ruled-out point is on a cap)" for r in rows) == 7


def test_w2_runs_and_writes_its_figure(tmp_path):
    w2 = load_script("W2")
    w2.OUT_DIR = tmp_path
    w2.main()
    assert (tmp_path / "W2_trajectories.png").exists()


def test_w3_runs_and_the_two_paths_agree(tmp_path, capsys):
    w3 = load_script("W3")
    w3.OUT_DIR = tmp_path
    w3.main()
    assert (tmp_path / "W3_check.png").exists()
    printed = capsys.readouterr().out
    assert "so they agree" in printed and "so the class is identified" in printed


def test_w4_runs_and_matches_the_committed_results(tmp_path):
    w4 = load_script("W4")
    w4.OUT_DIR = tmp_path
    w4.main()
    assert (tmp_path / "W4_bands.png").exists()
    same_as_committed(tmp_path, ["W4_fits.csv", "W4_failures.csv", "W4_summary.csv"])
    rows = csv_rows(tmp_path / "W4_fits.csv")
    assert sum(r["b_R_cap"] == "6" for r in rows) == 3 * 20 * 3
    assert {r["b_R_cap"] for r in rows} == {"6", "12"}


def same_as_committed(folder, names):
    def lines(path):
        return [s for s in path.read_text(encoding="utf-8").splitlines()
                if not s.startswith("# env:")]

    for name in names:
        assert lines(folder / name) == lines(REPO / "outputs" / name), name


def test_w4_compare_runs_and_matches_the_committed_results(tmp_path):
    compare = load_script("W4_compare")
    compare.OUT_DIR = tmp_path
    compare.main()
    assert (tmp_path / "W4_comparison.png").exists()
    same_as_committed(tmp_path, ["W4_comparison.csv", "W4_comparison_summary.csv"])
    assert len(csv_rows(tmp_path / "W4_comparison.csv")) == 3 * 20 * 3


def test_w5_profiles_runs_and_shows_a_flat_profile(tmp_path, capsys):
    profiles = load_script("W5_profiles")
    profiles.OUT_DIR = tmp_path
    profiles.main()
    assert (tmp_path / "W5_profiles.png").exists()
    printed = capsys.readouterr().out
    assert "case 0: identified" in printed and "case 2: uninformative" in printed


def test_w8_runs_and_matches_the_committed_results(tmp_path):
    w8 = load_script("W8")
    w8.OUT_DIR = tmp_path
    w8.main()
    same_as_committed(tmp_path, ["W8_ledger.csv", "W8_screen_table.csv"])
    assert len(csv_rows(tmp_path / "W8_ledger.csv")) == 60 * 4 * 2
    assert len(csv_rows(tmp_path / "W8_screen_table.csv")) == 60


def test_evaluation_uses_the_same_cases_for_each_schedule():
    run = load_script("evaluation")
    assert run.seed != run.cfg["seeds"]["development"]
    assert len(run.load_screen()) == 60 * 4 * 2
    rows = csv_rows(REPO / "outputs" / "evaluation_conditions.csv")
    primary = [row for row in rows if row["family"] != "persistent-only"]
    losses = {(int(r["condition"]), r["schedule"]): float(r["loss"]) for r in primary}
    assert len(losses) == len(primary) == 54 * 4
    assert all(int(r["n"]) == run.N for r in rows)

    for row in csv_rows(REPO / "outputs" / "evaluation_paired.csv"):
        if row["group"] == "primary":
            a, b = row["contrast"].split(" - ")
            diff = sum(losses[i, a] - losses[i, b] for i in range(54)) / 54
            assert float(row["difference"]) == pytest.approx(diff, abs=1e-8)
            assert int(row["pairs"]) == 54 * run.N


def test_w7_runs_as_a_command_and_matches_the_committed_results(tmp_path):
    # The whole search again (about a minute and a half), as a real command on a copy of the repo.
    copy = tmp_path / "repo"
    for folder in ("scripts", "src", "configs"):
        shutil.copytree(REPO / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, "-I", "-B", str(copy / "scripts" / "W7.py")], cwd=tmp_path, check=True,
                   timeout=900)
    same_as_committed(copy / "outputs", ["W7_ranking.csv", "W7_rerank.csv", "W7_screen.csv"])
    assert len(csv_rows(copy / "outputs" / "W7_ranking.csv")) == 126


@pytest.mark.parametrize("name, files", [("W1", ["W1_fits.csv", "W1_fits.png"]),
                                         ("W2", ["W2_trajectories.png"]),
                                         ("W3", ["W3_check.png"]),
                                         ("W4", ["W4_fits.csv", "W4_failures.csv", "W4_summary.csv",
                                                 "W4_bands.png"]),
                                         ("W4_compare", ["W4_comparison.csv", "W4_comparison_summary.csv",
                                                         "W4_comparison.png"]),
                                         ("W5_profiles", ["W5_profiles.png"]),
                                         ("W8", ["W8_ledger.csv", "W8_screen_table.csv"])],
                         ids=["W1", "W2", "W3", "W4", "W4_compare", "W5_profiles", "W8"])
def test_script_runs_as_a_command(name, files, tmp_path):
    # Start with scripts, source and settings only.
    copy = tmp_path / "repo"
    for folder in ("scripts", "src", "configs"):
        shutil.copytree(REPO / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__"))
    subprocess.run([sys.executable, "-I", "-B", str(copy / "scripts" / f"{name}.py")],
                   cwd=tmp_path, check=True, timeout=120)
    for f in files:
        assert (copy / "outputs" / f).exists()
