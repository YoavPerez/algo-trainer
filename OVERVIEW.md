# Course Overview

**Goal**: Go from math foundations to reading and implementing modern SLAM papers.

---

## Module Map

| # | Module | Notebooks | Payoff |
|---|--------|-----------|--------|
| 1 | Linear Algebra | 8 | SVD, eigenvalues, PCA — used in every module |
| 2 | Statistics for AI | 8 | Gaussians, MLE, covariance — the language of uncertainty |
| 3 | Least Squares | 7 | Gauss-Newton, LM, RANSAC — the optimizer behind everything |
| 4 | 3D Geometry | 4 | Camera model, epipolar geometry, triangulation |
| 5 | Lie Groups + PnP + Bundle Adjustment | 7 | SO(3)/SE(3), manifold optimization, visual odometry |
| 6 | Kalman Filter | 6 | KF/EKF/UKF, GPS+IMU fusion, particle filter |
| 7 | IMU Preintegration | 6 | Noise model, Allan variance, ΔR/Δv/Δp, bias correction |
| 8 | LiDAR Processing | 6 | NDT/GICP, LOAM odometry, LiDAR-IMU EKF |
| 9 | MAP + Factor Graphs | 3 | Everything above unified as weighted least squares |
| 10 | Deep Learning | 7 | MLP → CNN → Transformer; learned feature matching |
| 11 | Classical ML *(optional)* | 4 | Trees, SVMs, cross-validation; fault detection project |

**Total**: ~72 notebooks across ~11 months at 1–2 notebooks/week.

---

## The One Idea Behind Everything

$$x^* = \argmin_x \sum_i \| h_i(x) - z_i \|^2_{\Sigma_i}$$

Every algorithm in this course — Kalman filter, bundle adjustment, ICP, preintegration — is an instance of this: find the state that best explains the measurements, weighted by uncertainty. Module 9 makes this explicit.

---

## Learning Path

```
1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10
                              ↑
                         (checkpoint files after 3, 5, 7, 8)
```

Modules 1–2 have a **fast-track**: answer 3 diagnostic questions in the intro README — if you can, skip ahead.

---

## Projects

| Module | Project |
|--------|---------|
| 3 | Camera lens calibration from scratch |
| 5 | Point cloud registration (ICP) + monocular visual odometry on KITTI |
| 6 | Pedestrian tracking with EKF + GPS/IMU fusion |
| 7 | IMU preintegration on KITTI raw data |
| 8 | LiDAR odometry on KITTI (LOAM-style) |
| 10 | Learned feature matching (SuperPoint-style) |
