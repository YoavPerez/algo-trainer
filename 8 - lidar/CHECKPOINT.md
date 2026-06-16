# Module 8 Checkpoint — You've Earned a Break

## What you just built

The full LiDAR pipeline from raw sensor to fused navigation:

- **Point cloud representations** — 16-beam simulation, voxel downsampling, k-d tree, scan deskewing
- **Normal estimation** — PCA on local neighborhoods, curvature analysis
- **Features** — linearity, planarity, sphericity from eigenvalues; SPFH descriptors
- **NDT + GICP** — principled scan matching with per-point covariances and Mahalanobis distance
- **LiDAR odometry** — LOAM-style edge/plane classification, point-to-plane ICP
- **LiDAR-IMU EKF** — 15-state error-state filter at 200Hz IMU + 10Hz LiDAR

That's the implementation core of LIO-SAM, LOAM, and LeGO-LOAM.

## Why this matters for what's coming

Module 9 (MAP + Factor Graphs) is the conceptual capstone. Every component you built has a MAP interpretation:

| What you built | MAP interpretation |
|---|---|
| GICP scan matching | Mahalanobis likelihood p(scan_t | T) |
| LiDAR-IMU EKF | Sequential MAP with Gaussian prior |
| IMU preintegration factor | p(ΔR,Δv,Δp | state_i, state_j, bias) |
| Loop closure constraint | BetweenFactor between non-adjacent poses |

Module 9 shows how to solve all of these simultaneously (batch MAP) instead of sequentially (EKF).

## The gap you'll fill in Module 9

Your Module 8 EKF is **loose coupling** — LiDAR and IMU are fused sequentially and old information is discarded. Real systems like LIO-SAM use **tight coupling** — all measurements are factors in a graph, solved jointly. Module 9 shows you why this is better and how it works.

## Before you move on

You've now implemented:
- ✅ Gauss-Newton (Module 3)
- ✅ SO(3)/SE(3) (Module 5)
- ✅ EKF (Module 6)
- ✅ IMU preintegration (Module 7)
- ✅ LiDAR odometry (Module 8)

Module 9 will show you that all of these are the same problem in different clothing. That's the payoff.
