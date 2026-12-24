import numpy as np
from scipy.optimize import lsq_linear
from doxo_lvef.inputs import load_config, dosing_from_config
from doxo_lvef.design import load_design, grid_matrices, fit_recovery_only
from doxo_lvef.batch import Profile, basis, solve


def test_batch_fits_against_scipy():
    cfg, dc = load_config(), load_design()
    dose = dosing_from_config(cfg)
    rng = np.random.default_rng(806)
    # Include the repeated rate k * tau = 1 as well as the wider grid.
    h = np.r_[np.geomspace(.1, 104, 60), np.log(2)*dose.tau]
    residuals = []
    ref = []
    for times in [*cfg["schedules"].values(), dc["selected"]["schedule"]]:
        t = np.array(times)
        m = grid_matrices(t, h, dose)
        X, Z = basis(t, h, dose)
        np.testing.assert_allclose(X, m[:, :, 1], atol=1e-11)
        np.testing.assert_allclose(Z, m[0, :, 2], atol=1e-11)
        y = rng.normal(np.array([75, 55, 100, 42, 72, 71])[:, None], 6, (6, 5))
        for family, ix in [("M", [0, 1, 2]), ("R", [0, 1]), ("P", [0, 2])]:
            for cap in (6, 12):
                rss, baseline, r, p = solve(y[:, None, :], X, Z, family, cap)
                for i, row in enumerate(y):
                    for j in range(0, len(h), 5):
                        ans = lsq_linear(m[j][:, ix], row, method="bvls",
                                         bounds=(np.array([50, 0, 0])[ix], np.array([95, cap, 6])[ix]))
                        assert ans.success
                        residuals.append(abs(rss[i, j]-2*ans.cost))
                        np.testing.assert_allclose(np.array([baseline[i, j], r[i, j], p[i, j]])[ix],
                                                   ans.x, atol=1e-6)
        pr = Profile(t, h[:-1], dose)
        ar, _ = pr.refine(y, pr.grid(y, "R"), 22, "R")
        for yi, val in zip(y, ar):
            score, ok = fit_recovery_only(t, yi, dose, h[:-1], np.array([50, 0, 0]), np.array([95, 6, 6]))
            assert ok
            ref.append(abs(score-val))
    assert max(residuals) < 1e-7
    assert max(ref) < 1e-5
