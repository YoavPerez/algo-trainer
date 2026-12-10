# IMU Preintegration

The Kalman filter (module 6) processes IMU measurements one at a time, in sequence. This works for pure filtering but breaks down in optimization-based systems (VIO, graph SLAM, bundle adjustment with IMU) where you need to re-evaluate the same IMU segment many times as the state estimate changes.

**IMU preintegration** solves this: integrate all IMU samples between two keyframes *once*, on the SO(3) manifold, and store the result as a compact "virtual measurement." When the keyframe states change during optimization, you update the preintegrated measurement cheaply via a first-order correction — no re-integration needed.

This is the IMU model used in VINS-Mono, ORB-SLAM3, OKVIS, LIO-SAM, and every modern VIO/SLAM system.

## Structure

```
7 - imu-preintegration/
├── intro/          ← The problem with naive integration; key paper overview
├── zero-to-hero/   ← 6 notebooks: IMU noise → Allan variance → naive failure → SO(3) preintegration → covariance → bias correction
└── project/        ← Preintegrate real KITTI IMU data between GPS fixes
```

## How to Work This Module

*Track C — Inertial Navigation*

1. **`SKIP_TEST.md`** — its decision table says which notebooks you may skip (never the checkpoint).
2. **`intro/`** — the problem with naive integration; the key paper.
3. **`zero-to-hero/`** NB01–06, in order (NB01–02: IMU noise + Allan variance; NB03–06: preintegration).
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
   Stuck ≥ 30 min → open **one** level of `HINTS.md`, then retry.
4. **`CHECKPOINT.md`** — **gate**.
5. **`SELF_TEST.md`** — closed book.
6. **`project/`** — preintegration on KITTI raw IMU/GPS.

## Prerequisites

This module is **Track C — Inertial Navigation**. It requires the core, specifically:

| Prior module | What you need from it |
|---|---|
| Module 5 NB01–05 — Lie groups | exp/log maps on SO(3), right Jacobian, perturbation model |
| Module 6 NB01–03 — Kalman filter | State estimation, EKF prediction/update, Jacobian linearization |

Track B (Multi-Sensor Fusion, Module 6 NB04–06 + project) is recommended first but not required. The IMU noise model and Allan variance are **not** prerequisites — they are NB01–02 of this module (they moved here from Module 6).

## Topics Covered

| Topic | Notebook |
|---|---|
| IMU noise model — two-process noise, bias random walk, Q matrix | 01 |
| Allan variance — where noise parameters come from | 02 |
| Why naive Euler integration on SO(3) fails; the re-integration problem | 03 |
| Preintegrated rotation ΔR, velocity Δv, position Δp on the manifold | 04 |
| Covariance propagation through preintegration | 05 |
| Bias correction: first-order update without re-integration | 06 |

## Dependencies

```bash
pip install numpy matplotlib scipy jupyter
```

## Key Paper

Forster, C., Carlone, L., Dellaert, F., & Scaramuzza, D. (2017). **On-Manifold Preintegration for Real-Time Visual-Inertial Odometry.** IEEE TRO. [arXiv:1512.02363](https://arxiv.org/abs/1512.02363)

Read the abstract and Section II before starting. The paper is the definitive reference; these notebooks are the hands-on implementation path through it.
