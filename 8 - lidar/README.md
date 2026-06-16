# LiDAR Processing and SLAM

LiDAR produces 3D point clouds at 10–20 Hz. Every algorithm that uses them — from scan matching to full SLAM — is built on the mathematical foundations already covered in this course. This module makes those connections explicit and adds the LiDAR-specific math that doesn't reduce to prior modules.

## Structure

```
8 - lidar/
├── intro/          ← LiDAR sensor physics, data formats, key papers
├── zero-to-hero/   ← 6 notebooks: representations → normals → features → NDT/GICP → odometry → LiDAR-IMU fusion
└── project/        ← LiDAR odometry on KITTI (edge + plane features, LOAM-style)
```

## Prerequisites

All prior modules are prerequisites, but the critical ones are:

| Module | What you need |
|---|---|
| 1 — Linear algebra | PCA for normal estimation; eigenvalue decomposition of covariance matrices |
| 3 — Least squares | NDT and GICP are nonlinear LS problems |
| 5 — Lie groups | Scan matching optimization lives on SE(3) |
| 6 — Kalman filter | LiDAR-IMU fusion; EKF with LiDAR pose measurements |
| 7 — IMU preintegration | LiDAR-IMU odometry (LIO-SAM, FAST-LIO) uses preintegration between scans |

## Topics Covered

| Topic | Notebook |
|---|---|
| Point cloud representations: range images, voxel grids, k-d trees | 01 |
| Normal estimation: PCA on local neighborhoods, covariance geometry | 02 |
| Point cloud features: eigenvalue-based geometry, FPFH descriptors | 03 |
| NDT and GICP: probabilistic scan matching beyond point-to-point ICP | 04 |
| LiDAR odometry: scan-to-scan vs. scan-to-map, LOAM-style features | 05 |
| LiDAR-IMU fusion: tight coupling, preintegration + LiDAR factor | 06 |

## Dependencies

```bash
pip install numpy matplotlib scipy open3d jupyter
```

## Connection to Other Modules

```
Module 1  →  NB 02 (normal estimation = PCA = eigendecomposition of 3×3 covariance)
Module 3  →  NB 04 (NDT and GICP are Gauss-Newton problems with analytic Jacobians)
Module 5  →  NB 04–05 (scan matching optimization on SE(3) with perturbation model)
Module 6  →  NB 06 (LiDAR provides pose measurements into the EKF)
Module 7  →  NB 06 (LiDAR-IMU uses preintegrated IMU between scans as the predict step)
Module 4  →  NB 05 (LiDAR odometry is structurally identical to visual odometry)
```
