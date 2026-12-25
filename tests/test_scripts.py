"""Run the weekly scripts in temporary folders and compare with the saved results."""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")      # no windows popping up during tests
import matplotlib.pyplot as plt
import pytest

from scripts.W2 import trajectories
from scripts.W3 import verification
from scripts.W4 import pilot, comparison
from scripts.W5 import profiles
from scripts.W8 import screen
from scripts.evaluation import compare

REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
STATUSES = {"identified", "disjoint", "lower bound only", "upper bound only", "not identified"}


def csv_rows(path):
    """Skip the seed and version comments above the column names."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return list(csv.DictReader(line for line in lines if not line.startswith("#")))


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def w1_run(tmp_path_factory, w1):
    out = tmp_path_factory.mktemp("w1")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(w1, "OUT_DIR", out)
        w1.main()
    return w1, out


def test_w1_runs_and_writes_its_outputs(w1_run):
    w1, out = w1_run
    assert (out / "fits.png").exists()
    assert len(csv_rows(out / "fits.csv")) == len(w1.CASES) * w1.N_REPS * len(w1.SCHEDULES)
    raw = (out / "fits.csv").read_bytes()
    assert b"\r" not in raw and raw.split(b"\n")[1].startswith(b"# env: python=")


def test_w1_output_matches_the_committed_csv(w1_run):
    _, out = w1_run
    same_as_committed(out, "W1", ["fits.csv"])


def test_w1_rows_follow_the_reporting_rules(w1_run):
    w1, out = w1_run
    b_R_zero = w1.LOWER[1] + 1e-9 * (w1.UPPER[1] - w1.LOWER[1])      # same tolerance fit_grid uses
    for r in csv_rows(out / "fits.csv"):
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
    rows = csv_rows(out / "fits.csv")
    labeled = {(r["case"], r["rep"], r["schedule"]): r["half_life_status"]
               for r in rows if r["half_life_status"] != "not identified"}
    assert labeled == {("2", "0", "uniform"): "identified", ("1", "1", "uniform"): "lower bound only",
                       ("1", "2", "late"): "upper bound only"}
    assert sum(r["notes"] == "short side counted open (first ruled-out point is on a cap)" for r in rows) == 7


def test_w2_runs_and_writes_its_figure(tmp_path, monkeypatch):
    monkeypatch.setattr(trajectories, "OUT_DIR", tmp_path)
    trajectories.main()
    assert (tmp_path / "trajectories.png").exists()


def test_w3_runs_and_the_two_paths_agree(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(verification, "OUT_DIR", tmp_path)
    verification.main()
    assert (tmp_path / "verification.png").exists()
    printed = capsys.readouterr().out
    assert "so they agree" in printed and "so the class is identified" in printed


def test_w4_runs_and_matches_the_committed_results(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "OUT_DIR", tmp_path)
    pilot.main()
    assert (tmp_path / "bands.png").exists()
    same_as_committed(tmp_path, "W4/outputs", ["fits.csv", "failures.csv", "summary.csv"])
    rows = csv_rows(tmp_path / "fits.csv")
    assert sum(r["b_R_cap"] == "6" for r in rows) == 3 * 20 * 3
    assert {r["b_R_cap"] for r in rows} == {"6", "12"}


def same_as_committed(folder, saved, names):
    def lines(path):
        return [s for s in path.read_text(encoding="utf-8").splitlines()
                if not s.startswith("# env:")]

    for name in names:
        assert lines(folder / name) == lines(SCRIPTS / saved / name), name


def test_w4_compare_runs_and_matches_the_committed_results(tmp_path, monkeypatch):
    monkeypatch.setattr(comparison, "OUT_DIR", tmp_path)
    comparison.main()
    assert (tmp_path / "comparison.png").exists()
    same_as_committed(tmp_path, "W4/outputs", ["comparison.csv", "comparison_summary.csv"])
    assert len(csv_rows(tmp_path / "comparison.csv")) == 3 * 20 * 3


def test_w5_profiles_runs_and_shows_a_flat_profile(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(profiles, "OUT_DIR", tmp_path)
    profiles.main()
    assert (tmp_path / "profiles.png").exists()
    printed = capsys.readouterr().out
    assert "case 0: identified" in printed and "case 2: uninformative" in printed


def test_w8_runs_and_matches_the_committed_results(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "OUT_DIR", tmp_path)
    screen.main()
    same_as_committed(tmp_path, "W8/outputs", ["ledger.csv", "screen_table.csv"])
    assert len(csv_rows(tmp_path / "ledger.csv")) == 60 * 4 * 2
    assert len(csv_rows(tmp_path / "screen_table.csv")) == 60


def test_evaluation_uses_the_same_cases_for_each_schedule():
    assert compare.seed != compare.cfg["seeds"]["development"]
    ledger = csv_rows(SCRIPTS / "W8/outputs/ledger.csv")
    expected = {(int(r["condition"]), r["schedule"], r["question"]): r["status"] for r in ledger}
    assert len(expected) == 60 * 4 * 2
    assert compare.screen_statuses() == expected
    rows = csv_rows(SCRIPTS / "evaluation/outputs" / "conditions.csv")
    primary = [row for row in rows if row["family"] != "persistent-only"]
    losses = {(int(r["condition"]), r["schedule"]): float(r["loss"]) for r in primary}
    assert len(losses) == len(primary) == 54 * 4
    assert all(int(r["n"]) == compare.N for r in rows)

    for row in csv_rows(SCRIPTS / "evaluation/outputs" / "paired.csv"):
        if row["group"] == "primary":
            a, b = row["contrast"].split(" - ")
            diff = sum(losses[i, a] - losses[i, b] for i in range(54)) / 54
            assert float(row["difference"]) == pytest.approx(diff, abs=1e-8)
            assert int(row["pairs"]) == 54 * compare.N


def run_script(tmp_path, relative_path):
    for folder in ("src", "configs"):
        shutil.copytree(REPO / folder, tmp_path / folder, ignore=shutil.ignore_patterns("__pycache__"))
    script = tmp_path / "scripts" / relative_path
    script.parent.mkdir(parents=True)
    shutil.copyfile(SCRIPTS / relative_path, script)
    subprocess.run([sys.executable, "-I", "-B", str(script)], cwd=tmp_path, check=True, timeout=900)
    return script.parent


def test_w7_runs_as_a_command_and_matches_the_committed_results(tmp_path):
    out = run_script(tmp_path, "W7/search.py") / "outputs"
    same_as_committed(out, "W7/outputs", ["ranking.csv", "rerank.csv", "screen.csv"])
    assert len(csv_rows(out / "ranking.csv")) == 126


def test_evaluation_runs_without_saved_results(tmp_path):
    out = run_script(tmp_path, "evaluation/compare.py") / "outputs"
    same_as_committed(out, "evaluation/outputs", [
        "conditions.csv", "summary.csv", "paired.csv", "evidence_summary.csv", "evidence_paired.csv"
    ])


@pytest.mark.parametrize("script, files", [
    ("W1/simulation.py", ["fits.csv", "fits.png"]),
    ("W2/trajectories.py", ["trajectories.png"]),
    ("W3/verification.py", ["verification.png"]),
    ("W4/pilot.py", ["outputs/fits.csv", "outputs/failures.csv", "outputs/summary.csv", "outputs/bands.png"]),
    ("W4/comparison.py", ["outputs/comparison.csv", "outputs/comparison_summary.csv", "outputs/comparison.png"]),
    ("W5/profiles.py", ["profiles.png"]),
    ("W8/screen.py", ["outputs/ledger.csv", "outputs/screen_table.csv"]),
], ids=["W1", "W2", "W3", "W4", "W4_compare", "W5_profiles", "W8"])
def test_script_runs_as_a_command(script, files, tmp_path):
    folder = run_script(tmp_path, script)
    for file in files:
        assert (folder / file).is_file()
