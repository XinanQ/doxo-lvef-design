"""Batch linear fits for the final simulation. Arrays end in the visit dimension.

For a fixed half-life the intercept can be profiled out by centering. A convex
quadratic on the amplitude rectangle has an interior minimum or a minimum on
one of its four edges. When the recovered intercept is outside its interval,
fix it to the nearer end and solve the two-amplitude problem again. The
profiled objective in the intercept is convex. See tests/test_batch.py
for comparisons with the original scipy solver.
"""
import numpy as np


def dot(x, y):
    return (x * y).sum(-1)


def slopes(x, z, y, cap):
    xx, zz, xz = dot(x, x), dot(z, z), dot(x, z)
    xy, zy = dot(x, y), dot(z, y)
    det = xx * zz - xz * xz
    good = det > 1e-14 * xx * zz
    r = (xy * zz - zy * xz) / np.where(good, det, 1)
    p = (zy * xx - xy * xz) / np.where(good, det, 1)
    valid = good & (r >= 0) & (p >= 0) & (r <= cap) & (p <= 6)
    # The common y'y term cancels when choosing an edge.
    best = np.where(valid, -r * xy - p * zy, np.inf)
    for a, b in [(0, np.clip(zy/zz, 0, 6)),
                 (cap, np.clip((zy-cap*xz)/zz, 0, 6)),
                 (np.clip(xy/xx, 0, cap), 0),
                 (np.clip((xy-6*xz)/xx, 0, cap), 6)]:
        value = a*a*xx + b*b*zz + 2*(a*b*xz - a*xy - b*zy)
        take = value < best
        r, p = np.where(take, a, r), np.where(take, b, p)
        best = np.minimum(best, value)
    return r, p


def solve(y, x, z, family="M", cap=6):
    """x = -G, z = -H. M = mixed, R = recovery only, P = persistent only."""
    mx, mz, my = (u.mean(-1, keepdims=True) for u in (x, z, y))
    xc, zc, yc = x-mx, z-mz, y-my

    def fit(a, b, w):
        if family == "M":
            return slopes(a, b, w, cap)
        if family == "R":
            r = np.clip(dot(a, w)/dot(a, a), 0, cap)
            return r, np.zeros_like(r)
        if family == "P":
            p = np.clip(dot(b, w)/dot(b, b), 0, 6)
            return np.zeros_like(p), p
        raise ValueError(family)

    r, p = fit(xc, zc, yc)
    if family == 'P':
        r = np.zeros(np.broadcast_shapes(r.shape, mx.shape[:-1]))
        p = np.broadcast_to(p, r.shape).copy()
    l = my[..., 0] - mx[..., 0]*r - mz[..., 0]*p
    out = (l < 50) | (l > 95)
    if np.any(out):
        l = l.clip(50, 95)
        xb, zb, yb = np.broadcast_arrays(x, z, y)
        r[out], p[out] = fit(xb[out], zb[out], yb[out] - l[out, None])
    err = y - (l[..., None] + x*r[..., None] + z*p[..., None])
    return dot(err, err), l, r, p


def basis(t, h, dose):
    """Vectorized form of models.response_basis. h is in weeks."""
    k = np.log(2)/np.asarray(h)[..., None, None]
    s = np.maximum(0., np.asarray(t)[:, None]-dose.times)
    d = abs(1/dose.tau - k)
    ratio = np.where(d < 1e-10, s, -np.expm1(-d*s)/np.maximum(d, 1e-10))
    g = (dose.q*np.exp(-np.minimum(k, 1/dose.tau)*s)*ratio/dose.tau).sum(-1)
    H = (dose.q * -np.expm1(-s/dose.tau)).sum(-1)
    return -g, -H


class Profile:
    def __init__(self, t, h, dose):
        self.t, self.h, self.dose = np.asarray(t), h, dose
        self.x, self.z = basis(self.t, h, dose)

    def at(self, y, h, family="M"):
        x, z = basis(self.t, h, self.dose)
        return solve(y, x, z, family)[0]

    def grid(self, y, family="M", cap=6):
        rss, l, r, p = solve(y[:, None, :], self.x, self.z, family, cap)
        ii = np.arange(len(y))
        j = rss.argmin(1)
        # Keep the first grid point on a numerically flat zero-amplitude profile.
        j = np.where((r[ii, j] < 1e-10) & (rss[:, 0]-rss[ii, j] < 1e-10), 0, j)
        return rss, j, l[ii, j], r[ii, j], p[ii, j]

    def refine(self, y, grid, steps, family="M"):
        rss, j = grid[:2]
        low = np.log(self.h[np.maximum(0, j-1)])
        high = np.log(self.h[np.minimum(len(self.h)-1, j+1)])
        # Fold both probes into the search. The grid optimum is a candidate too.
        best = rss[np.arange(len(y)), j].copy()
        hbest = self.h[j].copy()
        for _ in range(steps):
            a, b = (2*low+high)/3, (low+2*high)/3
            f, g = (self.at(y, np.exp(log_h), family) for log_h in (a, b))
            for probe, score in ((a, f), (b, g)):
                hbest = np.where(score < best, np.exp(probe), hbest)
                best = np.minimum(best, score)
            low, high = np.where(f > g, a, low), np.where(f > g, high, b)
        return best, hbest
