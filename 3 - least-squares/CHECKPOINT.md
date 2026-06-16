# Module 3 Checkpoint — You've Earned a Break

## What you just built

You implemented the full nonlinear optimization stack from scratch:

- **Linear LS** → closed-form normal equations, weighted, constrained
- **Gauss-Newton** → linearize, solve, repeat — the workhorse of SLAM
- **Levenberg-Marquardt** → the actual algorithm inside `scipy.optimize.least_squares`
- **Robust LS** → Huber loss, IRLS — handles outliers the right way
- **RANSAC** → consensus-based outlier rejection

You now understand what every optimizer you'll ever call is doing under the hood.

## Why this matters for what's coming

| Module | What you built here that it uses |
|--------|----------------------------------|
| 4 — 3D Geometry | 8-point algorithm, triangulation, PnP — all are least squares problems |
| 5 — Lie Groups NB06–07 | Bundle adjustment = LM on camera poses + 3D points |
| 6 — Kalman Filter | KF update step = weighted LS with a Gaussian prior |
| 7 — IMU Preintegration | IMU factor = nonlinear residual in a larger LS problem |
| 8 — LiDAR | NDT/GICP = Gauss-Newton on SE(3) |
| 9 — MAP + Factor Graphs | Everything is MAP = weighted LS over a graph |

Every module from here on is an instance of what you just implemented.

## Before you move on — quick sanity check

Run this in a fresh cell. If it gives the right answer, you're ready:

```python
import numpy as np, scipy.optimize

# Fit: y = A * exp(-k * x) to noisy data
np.random.seed(0)
x = np.linspace(0, 5, 30)
y = 2.5 * np.exp(-0.4 * x) + np.random.randn(30) * 0.1

result = scipy.optimize.least_squares(
    fun=lambda p: y - p[0] * np.exp(-p[1] * x),
    x0=[1.0, 1.0]
)
print(f'A = {result.x[0]:.3f} (true: 2.5)')
print(f'k = {result.x[1]:.3f} (true: 0.4)')
```

If you can look at that code and explain every line — what `fun` returns, why `x0` is a starting point, what the algorithm is doing internally — you're ready for Module 4.
