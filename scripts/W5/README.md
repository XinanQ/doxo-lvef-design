# Week 5. Why was the half-life so hard to estimate?

I went back to two [Week 4 fits](../W4/) on the treatment schedule.
These are both from replicate 0. Each point on a profile comes from
fitting the baseline and both amplitudes at a fixed half-life.

![Half-life profiles for cases 0 and 2](profiles.png)

In case 0 the profile crosses the cutoff on both sides, but the set
still runs from 0.32 to 42.1 weeks. In case 2 the minimum is near one
week. I had used eight weeks to generate the data. The largest rise in
scaled RSS was 3.60, so the entire grid stayed below the cutoff of 3.84.

## What happens if I leave out the baseline?

I tried taking all five measurements after dosing, at weeks 12, 14, 16,
18 and 20. By then `H` is nearly constant. A change in baseline can
offset a change in the persistent drop.

For a two-week half-life, the ratio of the smallest to the largest
singular value of the matrix `[1, -G_k, -H]` was 0.097 on the uniform
schedule. It fell to `8.9e-12` with these five late visits.

Even with a baseline there are two difficult cases. At `b_R = 0`, the
curve is independent of `k`. When `k` is close to zero, `G_k` and
`H` look almost the same over the follow-up.

I kept the [pilot settings](../../configs/pilot.toml) from commit
`20867fc` for the [schedule search](../W7/).

```sh
python scripts/W5/profiles.py
```
