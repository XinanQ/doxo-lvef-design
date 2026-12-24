"""LVEF after repeated dosing.

R and P are the recovering and persistent parts of the drop.
Both start at zero. The model is

    dR/dt = b_R E(t) - k R
    dP/dt = b_P E(t)
    L(t)  = L0 - R(t) - P(t)
"""
import numpy as np
from scipy.integrate import solve_ivp

from doxo_lvef.inputs import check_times

# Below this, we treat k*tau as exactly 1 and use the limit formula (see response_basis).
_REPEATED_ROOT_TOL = 1e-10


def _times_and_rate(t, k):
    if np.ndim(k) != 0 or not np.isfinite(k) or k < 0:
        raise ValueError("k must be a finite nonnegative rate")
    return check_times(t), float(k)


def response_basis(t, k, dosing):
    """Return H and G in L(t) = L0 - b_R G(t) - b_P H(t).

    At time s after a dose q, its contributions are
        H = q (1 - exp(-s/tau))
        G = q (exp(-k s) - exp(-s/tau)) / (1 - k tau).

    For k tau = 1, G tends to q (s/tau) exp(-s/tau). Factoring out
    the slower exponential lets us use expm1 near this limit.
    """
    t, k = _times_and_rate(t, k)
    tau = dosing.tau

    # Both contributions are zero at and before the dose.
    s = np.maximum(t[:, None] - dosing.times, 0.0)
    H = (dosing.q * -np.expm1(-s / tau)).sum(axis=1)

    m = min(k, 1.0 / tau)
    d = abs(1.0 / tau - k)
    if d < _REPEATED_ROOT_TOL:
        ratio = s                                        # the k*tau = 1 limit
    else:
        ratio = -np.expm1(-d * s) / d
    G = (dosing.q * np.exp(-m * s) * ratio / tau).sum(axis=1)
    return H, G


def simulate_states(t, L0, b_R, b_P, k, dosing):
    """Return the two parts of the drop and the LVEF curve."""
    H, G = response_basis(t, k, dosing)
    R = b_R * G
    P = b_P * H
    return {"R": R, "P": P, "L": L0 - R - P}


def simulate_lvef(t, L0, b_R, b_P, k, dosing):
    """LVEF in percentage points at the requested times."""
    H, G = response_basis(t, k, dosing)
    return L0 - b_R * G - b_P * H


def simulate_states_ode(t, L0, b_R, b_P, k, dosing, rtol=1e-10, atol=1e-12):
    """Check the formula by integrating the ODEs between doses.

    Each interval starts from the previous R and P. Only doses given by
    the start of that interval contribute to its input.
    """
    t, k = _times_and_rate(t, k)
    times, q, tau = dosing.times, dosing.q, dosing.tau
    R, P = np.zeros(t.size), np.zeros(t.size)          # stays 0 before the first dose
    if times.size:
        # Piece j runs from dose j to dose j + 1. The last one runs to the last time we need.
        ends = np.append(times[1:], max(t.max(), times[-1]))
        state = np.zeros(2)
        for j, (start, end) in enumerate(zip(times, ends)):
            last = j == times.size - 1
            here = (t >= start) & ((t <= end) if last else (t < end))
            if end == start:
                # Two doses at the same time: nothing to integrate, the state just carries on.
                R[here], P[here] = state
                continue

            def rhs(s, y, t_on=times[:j + 1], q_on=q[:j + 1]):
                E = np.sum(q_on * np.exp(-(s - t_on) / tau)) / tau     # doses 0..j only
                return [b_R * E - k * y[0], b_P * E]

            sol = solve_ivp(rhs, (start, end), state, method="DOP853", rtol=rtol, atol=atol,
                            dense_output=True)
            if not sol.success:
                raise RuntimeError(f"solve_ivp failed between t = {start} and {end}: {sol.message}")
            if here.any():
                R[here], P[here] = sol.sol(t[here])
            state = sol.y[:, -1]
    return {"R": R, "P": P, "L": L0 - R - P}


def params_from_case(a, f_P, half_life_weeks, L0=75.0):
    """Split amplitude a using f_P and convert the half-life in weeks to k."""
    if not (np.isfinite(a) and a >= 0):
        raise ValueError("a must be finite and nonnegative")
    if not 0 <= f_P <= 1:
        raise ValueError("f_P must be between 0 and 1")
    if not (np.isfinite(half_life_weeks) and half_life_weeks > 0):
        raise ValueError(f"half-life has to be a positive number of weeks, got {half_life_weeks}")
    return {"L0": L0, "b_R": a * (1 - f_P), "b_P": a * f_P, "k": np.log(2) / half_life_weeks}
