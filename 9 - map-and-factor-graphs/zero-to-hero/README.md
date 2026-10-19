# MAP and Factor Graphs — Zero to Hero

Four notebooks. Read the paired reference before each one.

| Notebook | Reference | Topic |
|---|---|---|
| `01_map_estimation.ipynb` | Grisetti et al. 2010, Sec. 1–2 | MAP as weighted LS; KF and BA as special cases; information matrix |
| `02_factor_graphs.ipynb` | Dellaert & Kaess 2017, Ch. 1–3 | Factor graph structure; sparsity; Gauss-Newton on the full graph; marginalization |
| `03_reading_slam_papers.ipynb` | GTSAM tutorial | Translating paper notation to code; worked example: re-derive the KF update as a 2-factor graph |
| `04_pose_graph_se3.ipynb` | Grisetti et al. 2010, Sec. III–IV | 3D pose-graph SLAM: BetweenFactor Jacobians on SE(3), Gauss-Newton with gauge prior, loop closure, robust kernel vs. false loop closures |

## Dependency

```
01 (MAP = weighted LS — the one equation to internalize)
 └→ 02 (factor graphs — the data structure that makes MAP tractable at scale)
      ├→ 03 (paper reading — apply 01+02 to real SLAM paper notation)
      └→ 04 (SE(3) pose graph — 01+02 on the manifold; uses modules 3, 5 and the odometry from 4/8)
```

## What Each Notebook Does

**NB 01 — MAP Estimation**

Starts from Bayes' theorem and derives the weighted least squares objective under Gaussian noise. Then shows three things explicitly:
1. The Kalman update step is a 2-variable MAP problem (prior on $x_{k-1}$, measurement of $x_k$) — solved in closed form because it's linear Gaussian
2. Bundle adjustment is MAP over all camera and point variables with reprojection error factors — solved iteratively by Gauss-Newton
3. The information matrix $\Omega = \Sigma^{-1}$ is the natural representation — addition of information matrices = combining independent measurements

**NB 02 — Factor Graphs**

Introduces the bipartite graph: variable nodes on one side, factor nodes on the other. An edge connects a factor to each variable it depends on. The Hessian of the MAP problem ($H = J^\top \Omega J$) has exactly the sparsity pattern of the factor graph — factors with disjoint variable sets produce non-overlapping blocks.

Implements a minimal factor graph solver from scratch:
- `Variable` nodes with current estimate and perturbation
- `Factor` nodes with residual function and Jacobian
- `GaussNewtonSolver` that assembles $H$ and $b$, solves $H\delta = -b$, and updates all variables

Demonstrates marginalization: removing a variable from the graph via the Schur complement (you derived this in module 4's bundle adjustment). Shows that marginalizing a variable creates new edges between its neighbors — this is "fill-in," the reason marginalization is expensive for highly connected graphs.

**NB 03 — Reading SLAM Papers**

Takes three real paper excerpts and translates them line by line:
1. A `BetweenFactor` from a graph SLAM paper → it's a Gaussian prior on the relative pose $T_i^{-1} T_j$
2. An `ImuFactor` definition → it's the preintegrated measurement from module 7, wrapped as a factor with covariance $\Sigma_{ij}$ from NB 03 of module 7
3. A marginalization step from a sliding-window VIO paper → it's the Schur complement from module 4, applied to the oldest keyframe's variables

After this notebook, reading a GTSAM-based paper should feel like reading module 3.

**NB 04 — Pose-Graph SLAM on SE(3)**

The capstone in code. Simulates a robot driving a 3D loop with noisy odometry, then builds the pose graph: BetweenFactor residuals $\log(Z_{ij}^{-1}T_i^{-1}T_j)$, analytic Jacobians (adjoint + $J_r^{-1}$) checked against finite differences, a gauge prior on $T_0$, and Gauss-Newton with right retractions. Shows that odometry alone gives χ² = 0 (drift is unobservable), that one loop closure cuts ATE ~5×, and that a single false loop closure wrecks plain least squares while a Cauchy kernel (module 3 NB05) rejects it.

## Key Exercises

- **NB 01**: Re-derive the Kalman gain $K = P^- H^\top (H P^- H^\top + R)^{-1}$ as the solution to a 2-factor MAP problem. Show it equals the Gauss-Newton step on the same problem. This closes the loop between module 3 and module 6.

- **NB 02**: Build a factor graph for a 1D robot moving through 5 poses with odometry and GPS measurements. Solve with your minimal solver. Verify against the Kalman smoother (run the KF forward and backward). They should give identical results — because they are solving the same MAP problem.

- **NB 03**: Take the LIO-SAM paper (Shan et al. 2020). Identify every factor type used. Write one sentence per factor describing: (a) which variables it connects, (b) what its residual function $h(x)$ is, (c) where in this course you derived that residual's Jacobian.
