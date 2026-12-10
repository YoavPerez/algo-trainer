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

## Gate — your own solver, from memory, fresh file (must pass before Module 4)

No `scipy.optimize` and no copying from your notebooks. Write two functions:

- `gauss_newton(r, J, x0, iters=20)` — returns `(x, costs)`
- `levenberg_marquardt(r, J, x0, lam0=1e-3, iters=100)` — returns `(x, costs)`; accept a step only if
  the cost drops (λ ← λ/10), otherwise reject it and λ ← λ·10

`r(x)` returns the residual vector, `J(x)` its Jacobian. Then run:

```python
import numpy as np
rng = np.random.default_rng(0)

# --- Test 1: exponential decay, good start → GN must converge fast and monotonically
t = np.linspace(0, 5, 40)
y = 2.5 * np.exp(-0.4 * t) + rng.normal(0, 0.02, t.size)
r1 = lambda p: p[0] * np.exp(-p[1] * t) - y
J1 = lambda p: np.column_stack([np.exp(-p[1] * t), -p[0] * t * np.exp(-p[1] * t)])
x, costs = gauss_newton(r1, J1, np.array([2.0, 0.3]))
assert np.allclose(x, [2.5, 0.4], atol=0.05), x
assert all(c1 <= c0 + 1e-12 for c0, c1 in zip(costs, costs[1:])), "GN cost must not increase here"

# --- Test 2: circle fit from a bad start → LM must converge where you can't trust plain GN
th = rng.uniform(0, 2 * np.pi, 60)
pts = np.c_[3 + 2 * np.cos(th), -1 + 2 * np.sin(th)] + rng.normal(0, 0.01, (60, 2))
def r2(p):  # p = (cx, cy, R)
    return np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1]) - p[2]
def J2(p):
    d = np.hypot(pts[:, 0] - p[0], pts[:, 1] - p[1])[:, None]
    return np.c_[-(pts - p[:2]) / d, -np.ones(len(pts))]
x, costs = levenberg_marquardt(r2, J2, np.array([10.0, 10.0, 0.5]))
assert np.allclose(x, [3, -1, 2], atol=0.02), x
assert all(c1 <= c0 + 1e-12 for c0, c1 in zip(costs, costs[1:])), "LM accepted costs must be monotone"

# --- Test 3: the Jacobian check you will use for the rest of the course
def max_jac_err(r, J, x, eps=1e-6):
    Jn = np.column_stack([(r(x + eps * e) - r(x - eps * e)) / (2 * eps) for e in np.eye(len(x))])
    return np.abs(Jn - J(x)).max()
assert max_jac_err(r2, J2, np.array([1.0, 2.0, 3.0])) < 1e-6
print("Module 3 CHECKPOINT PASS")
```

**Then answer without code** (one sentence each — these are what the calibration project will test):
1. Test 2 starts with the circle centre far outside the data. Why might plain GN fail from there, and what in LM prevents it?
2. If `costs` in Test 1 had gone *up* on iteration 1, what are the two things you'd check first?

If it fails: Test 1 → redo NB03; Test 2 → NB04; Test 3 → NB02. Then move on to Module 4 — its NB01 and the calibration project will use this exact solver.
