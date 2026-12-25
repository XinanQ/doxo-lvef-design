# Week 3. Checking the simulator and the fit

I solved the equations with `solve_ivp`, starting a new interval at each
dose. I compared this with the [formula](../../src/doxo_lvef/models.py)
at 801 time points for 62 recovery rates, including `k = 0` and
`k × tau = 1`. The largest difference was `2.6e-9` percentage points.

Then I gave the fitter five noiseless measurements from a curve with a
two-week half-life. The grid fit gave 1.945 weeks. Searching between the
neighboring points on the log scale brought it to 2.000 weeks.

![Numerical solution and fit to a known two-week half-life](verification.png)

## Going back to the 27 fits

For each half-life I refit the other three parameters. I kept the points
where the increase in RSS divided by the noise variance was at most 3.84.
This gives a nominal 95% profile set.

I classified the [Week 1 fits](../W1/fits.csv) by which ends of the grid
were in the set and recorded coefficient bounds separately.

| Ends included | Label | Fits |
| --- | --- | ---: |
| Neither | identified | 3 |
| 52 weeks only | open above | 6 |
| 0.1 weeks only | open below | 0 |
| Both | uninformative | 18 |

The [Week 1 rule](../W1/) counted one fit as identified. This rule
counts three. One of those three, case 0 on the treatment schedule in
replicate 2, still spans 0.21 to 46.8 weeks.

```sh
python scripts/W3/verification.py
```
