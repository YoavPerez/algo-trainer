# MAP and Factor Graphs — Intro

## The Unifying Picture

Everything in this course — the Kalman filter, bundle adjustment, ICP, IMU preintegration — is an instance of the same problem:

> **Given a set of noisy measurements, find the values of the unknown variables that maximize the posterior probability.**

Formally, with variables $\mathbf{x} = \{x_1, \ldots, x_n\}$ and measurements $\mathbf{z} = \{z_1, \ldots, z_m\}$:

$$\mathbf{x}^* = \argmax_{\mathbf{x}} \; p(\mathbf{x} \mid \mathbf{z}) = \argmax_{\mathbf{x}} \; p(\mathbf{z} \mid \mathbf{x}) \cdot p(\mathbf{x})$$

Under Gaussian noise, taking the negative log turns this into **weighted least squares**:

$$\mathbf{x}^* = \argmin_{\mathbf{x}} \sum_i \underbrace{\|h_i(\mathbf{x}) - z_i\|^2_{\Sigma_i}}_{\text{measurement factor}} + \underbrace{\|\mathbf{x} - \mu_0\|^2_{\Sigma_0}}_{\text{prior factor}}$$

where $\|e\|^2_\Sigma = e^\top \Sigma^{-1} e$ is the Mahalanobis norm.

**This is the only equation in this capstone that you must internalize.** Everything else is notation and structure.

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## How the Course Maps to This Framework

| What you built | MAP interpretation |
|---|---|
| KF predict step | Prior factor: $p(x_k \mid x_{k-1})$ — Gaussian motion model |
| KF update step | Measurement factor: $p(z_k \mid x_k)$ — Gaussian observation model |
| Bundle adjustment | All camera and point variables; reprojection error = measurement factor |
| IMU preintegration factor | $p(\Delta R_{ij}, \Delta v_{ij}, \Delta p_{ij} \mid x_i, x_j, b)$ — one factor spanning two keyframes |
| ICP | $p(\text{target scan} \mid T)$ — measurement factor for pose $T$ |
| Least squares with regularization | Prior factor on parameters (Ridge = Gaussian prior on $w$) |

The Kalman filter solves this problem **sequentially** (one variable at a time, discarding old information). Bundle adjustment solves it **in batch** (all variables simultaneously). Factor graph solvers (GTSAM, g2o, iSAM2) solve it **incrementally** — updating the solution as new measurements arrive, without discarding history.

---

## Background Videos + Reading

| Watch / Read | Then open |
|---|---|
| [Cyrill Stachniss — Graph-Based SLAM](https://www.youtube.com/watch?v=uHbRKvD8TWg) (44 min) — the best visual intro to MAP as a graph problem + [Grisetti et al. 2010 (12 pages)](https://www.google.com/search?q=grisetti+tutorial+graph+based+slam+2010+pdf) | `01_map_estimation.ipynb` |
| [Cyrill Stachniss — Factor Graphs in SLAM](https://www.youtube.com/watch?v=upa7ZKmS6MU) (38 min) + [Dellaert & Kaess 2017, Ch. 1–3](https://www.cs.cmu.edu/~kaess/pub/Dellaert17fnt.pdf) | `02_factor_graphs.ipynb` |
| [GTSAM tutorial](https://gtsam.org/tutorials/intro.html) (20 min read) + [Michael Kaess — iSAM2 lecture](https://www.youtube.com/watch?v=UBZg3jnECKA) (40 min) | `03_reading_slam_papers.ipynb` |

**Full lecture series**: [Cyrill Stachniss — SLAM (full playlist)](https://www.youtube.com/playlist?list=PLgnQpQtFTOGRM59sr3nSL8BmeMZR9GCIA) — 20+ lectures covering graph SLAM, factor graphs, iSAM2, and pose graph optimization. The definitive free course on the topic.

---

## Notation Cheat Sheet (for reading papers)

This table translates between the notation in modern SLAM papers and the notation used in this course.

| Paper notation | This course equivalent | Meaning |
|---|---|---|
| $\mathcal{X} = \{x_i\}$ | state vector components | All variables to estimate |
| $\mathcal{F} = \{f_j\}$ | residual terms | All factors (measurement + prior) |
| $\phi_j(x_j)$ | $r_j(x)$ | Factor $j$'s error (residual) |
| $\Omega_j = \Sigma_j^{-1}$ | $\Sigma^{-1}$ in weighted LS | Information matrix of factor $j$ |
| $\mathbf{H} = J^\top \Omega J$ | $J^\top J$ in normal equations | Hessian approximation (Gauss-Newton) |
| $\mathbf{b} = J^\top \Omega r$ | $J^\top r$ in normal equations | Gradient |
| $\delta x^* = -\mathbf{H}^{-1}\mathbf{b}$ | Gauss-Newton step from module 3 | Optimal update |
| $\Lambda = J^\top \Omega J$ | information matrix | Sparse Hessian (= inverse covariance) |
| marginalization | Schur complement | Eliminating old variables from the system |
| `PriorFactor` | $p(x_0) = \mathcal{N}(\mu_0, \Sigma_0)$ | Anchors one variable to a known value |
| `BetweenFactor` | relative pose measurement | $p(x_j \mid x_i) = \mathcal{N}(f(x_i), \Sigma)$ |
| `ImuFactor` | preintegrated measurement (module 7) | Constraint between two keyframe states |
| iSAM2 / incremental smoothing | not in course | Efficient incremental solver using Bayes tree |
