"""Dose and visit times in weeks. LVEF is in percentage points."""
from dataclasses import dataclass
from pathlib import Path
import tomllib

import numpy as np

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "pilot.toml"


@dataclass(frozen=True)
class Dosing:
    """Dose times, normalized amounts q and input time constant tau."""
    times: np.ndarray
    q: np.ndarray
    tau: float

    def __post_init__(self):
        times = np.array(self.times, dtype=float, ndmin=1)
        q = np.array(self.q, dtype=float, ndmin=1)
        if times.shape != q.shape or times.ndim != 1:
            raise ValueError(f"times and q need the same 1-D shape, got {times.shape} and {q.shape}")
        if not (np.all(np.isfinite(times)) and np.all(np.isfinite(q))):
            raise ValueError("dose times and amounts have to be finite numbers (no NaN/inf)")
        if np.any(np.diff(times) < 0):
            raise ValueError("dose times have to be sorted")
        if np.any(q < 0):
            raise ValueError("dose amounts can't be negative")
        if not (np.isfinite(self.tau) and self.tau > 0):
            raise ValueError(f"tau has to be a finite positive number, got {self.tau}")
        times.setflags(write=False)
        q.setflags(write=False)
        object.__setattr__(self, "times", times)
        object.__setattr__(self, "q", q)
        object.__setattr__(self, "tau", float(self.tau))

    @property
    def total(self):
        """Sum of the normalized doses (5.0 for the pilot: 8 x 0.625)."""
        return float(self.q.sum())


def weekly_dosing(dose_mg_per_kg, n_doses, first_dose_week=0.0, interval_weeks=1.0,
                  reference_mg_per_kg=2.0, tau_weeks=0.25):
    """Build a regular dosing schedule, e.g. the pilot's 8 weekly doses of 1.25 mg/kg."""
    times = first_dose_week + interval_weeks * np.arange(n_doses, dtype=float)
    q = np.full(n_doses, dose_mg_per_kg / reference_mg_per_kg)
    return Dosing(times=times, q=q, tau=tau_weeks)


def no_dosing(tau_weeks=0.25):
    """No treatment at all. LVEF should just stay at L0."""
    return Dosing(times=np.array([]), q=np.array([]), tau=tau_weeks)


def check_times(t):
    """Return one time per row, including for a single visit."""
    t = np.atleast_1d(np.asarray(t, dtype=float))
    if t.ndim != 1:
        raise ValueError(f"t should be 1-D (or a single number), got shape {t.shape}")
    if not np.all(np.isfinite(t)):
        raise ValueError("visit times contain NaN or inf")
    return t


def effective_input(t, dosing):
    """Effective input E(t) in normalized doses per week.

    E jumps by q/tau at each dose. Its integral is continuous, so the
    dose at a visit contributes zero to the LVEF drop at that visit.
    """
    t = check_times(t)
    s = t[:, None] - dosing.times[None, :]          # time since each dose, shape (n_t, n_doses)
    given = s >= 0
    s = np.where(given, s, 0.0)                     # avoids exp overflow for doses in the future
    return (dosing.q * given * np.exp(-s / dosing.tau) / dosing.tau).sum(axis=1)


def visit_times(schedule, offset_weeks=0.0, first_dose_week=0.0):
    """Apply the visit offset to follow-ups only. Week 0 is the baseline."""
    t = np.asarray(schedule, dtype=float).copy()
    if t.ndim != 1 or t.size == 0:
        raise ValueError("schedule should be a non-empty 1-D list of weeks")
    if not (np.all(np.isfinite(t)) and np.isfinite(offset_weeks)):
        raise ValueError("visit weeks and the offset have to be finite numbers")
    t[1:] += offset_weeks
    if t[0] > first_dose_week:
        raise ValueError("the baseline visit has to be before (or at) the first dose")
    if np.any(np.diff(t) <= 0):
        raise ValueError("visit times have to be strictly increasing")
    return t


def load_config(path=None):
    """Read configs/pilot.toml (or another TOML file) into a plain dict."""
    with open(path or DEFAULT_CONFIG, "rb") as f:
        return tomllib.load(f)


def dosing_from_config(cfg):
    """Make the Dosing object described in the [dosing] section of the config."""
    d = cfg["dosing"]
    return weekly_dosing(d["dose_mg_per_kg"], d["n_doses"], d["first_dose_week"],
                         d["interval_weeks"], d["reference_mg_per_kg"], d["tau_weeks"])
