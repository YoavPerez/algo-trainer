# IMU Preintegration

The Kalman filter (module 6) processes IMU measurements one at a time, in sequence. This works for pure filtering but breaks down in optimization-based systems (VIO, graph SLAM, bundle adjustment with IMU) where you need to re-evaluate the same IMU segment many times as the state estimate changes.

**IMU preintegration** solves this: integrate all IMU samples between two keyframes *once*, on the SO(3) manifold, and store the result as a compact "virtual measurement." When the keyframe states change during optimization, you update the preintegrated measurement cheaply via a first-order correction — no re-integration needed.

This is the IMU model used in VINS-Mono, ORB-SLAM3, OKVIS, LIO-SAM, and every modern VIO/SLAM system.

## Structure

```
7 - imu-preintegration/
├── intro/          ← The problem with naive integration; key paper overview
├── zero-to-hero/   ← 4 notebooks: naive failure → SO(3) integration → covariance → bias correction
└── project/        ← Preintegrate real KITTI IMU data between GPS fixes
```

## Prerequisites

This module sits at the intersection of three prior modules:

| Prior module | What you need from it |
|---|---|
| Module 5 — Lie groups | exp/log maps on SO(3), right Jacobian, perturbation model |
| Module 6 NB 05 — IMU noise model | Two-process noise, σ_a and σ_b, bias random walk |
| Module 6 NB 06 — Allan variance | Where noise parameters come from |

Do not start this module without completing those three prerequisites.

## Topics Covered

| Topic | Notebook |
|---|---|
| Why naive Euler integration on SO(3) fails; the re-integration problem | 01 |
| Preintegrated rotation ΔR, velocity Δv, position Δp on the manifold | 02 |
| Covariance propagation through preintegration | 03 |
| Bias correction: first-order update without re-integration | 04 |

## Dependencies

```bash
pip install numpy matplotlib scipy jupyter
```

## Key Paper

Forster, C., Carlone, L., Dellaert, F., & Scaramuzza, D. (2017). **On-Manifold Preintegration for Real-Time Visual-Inertial Odometry.** IEEE TRO. [arXiv:1512.02363](https://arxiv.org/abs/1512.02363)

Read the abstract and Section II before starting. The paper is the definitive reference; these notebooks are the hands-on implementation path through it.
