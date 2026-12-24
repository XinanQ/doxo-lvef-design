"""Half-life profiles for a known noise SD (Raue et al., 2009).

The nominal 95% set uses the one-degree-of-freedom chi-square cutoff.
Week 1 brackets the set with the first excluded points. From Week 3 on,
we report the included points and flag bound hits separately.
"""
import numpy as np
from scipy.stats import chi2


def _check_profile(half_lives, rss, sigma, level):
    """Check the half-life grid and its RSS values."""
    half_lives = np.asarray(half_lives, dtype=float)
    rss = np.asarray(rss, dtype=float)
    if half_lives.ndim != 1 or half_lives.size < 3:
        raise ValueError("half_lives should be a 1-D grid with at least 3 points")
    if not (np.all(np.isfinite(half_lives)) and np.all(half_lives > 0) and np.all(np.diff(half_lives) > 0)):
        raise ValueError("half_lives have to be finite, positive and strictly increasing")
    if rss.shape != half_lives.shape or not np.all(np.isfinite(rss)):
        raise ValueError("rss has to be finite and the same shape as half_lives")
    if not (np.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma has to be a finite positive number, got {sigma}")
    if not 0 < level < 1:
        raise ValueError(f"level has to be between 0 and 1, got {level}")
    return half_lives, rss


def profile_set(half_lives, rss, sigma, level=0.95):
    """Classify the set by which ends of the grid it includes.

    The low and high values are grid points in the set. A gap means some
    points between them lie above the cutoff.
    """
    half_lives, rss = _check_profile(half_lives, rss, sigma, level)
    threshold = chi2.ppf(level, 1)
    delta = (rss - rss.min()) / sigma ** 2
    inside = delta <= threshold
    first, last = np.flatnonzero(inside)[[0, -1]]
    reaches_bottom, reaches_top = bool(inside[0]), bool(inside[-1])
    label = {(False, False): "identified", (False, True): "open above",
             (True, False): "open below", (True, True): "uninformative"}[reaches_bottom, reaches_top]
    return {"class": label, "low": float(half_lives[first]), "high": float(half_lives[last]),
            "has_gap": bool(not inside[first:last + 1].all()), "threshold": threshold,
            "delta": delta, "inside": inside}


def profile_interval(half_lives, rss, sigma, level=0.95, at_cap=None):
    """Week 1 interval using the first excluded point on each side.

    Leave a side open if that point is on the grid edge or a coefficient cap.
    """
    result = profile_set(half_lives, rss, sigma, level)
    inside = result["inside"]
    n = inside.size
    at_cap = np.zeros(n, dtype=bool) if at_cap is None else np.asarray(at_cap)
    if at_cap.shape != inside.shape or at_cap.dtype != bool:
        raise ValueError("at_cap has to be a bool array with the same shape as half_lives")

    first, last = np.flatnonzero(inside)[[0, -1]]
    disjoint = result["has_gap"]
    i, j = first - 1, last + 1
    low_set_by_cap = bool(i >= 1 and at_cap[i])
    high_set_by_cap = bool(j <= n - 2 and at_cap[j])
    low = float(half_lives[i]) if i >= 1 and not at_cap[i] else None
    high = float(half_lives[j]) if j <= n - 2 and not at_cap[j] else None

    if low is not None and high is not None:
        status = "disjoint" if disjoint else "identified"
    elif low is not None:
        status = "lower bound only"
    elif high is not None:
        status = "upper bound only"
    else:
        status = "not identified"
    return {"status": status, "low": low, "high": high, "low_set_by_cap": low_set_by_cap,
            "high_set_by_cap": high_set_by_cap, "disjoint": bool(disjoint), "threshold": result["threshold"],
            "delta": result["delta"], "inside": inside}
