# LiDAR — Intro

## What a LiDAR Produces

A rotating LiDAR (Velodyne HDL-64, Ouster OS1, Livox Mid-360) fires laser pulses and measures the time-of-flight to the first return. Each return gives one 3D point `(x, y, z)` in the sensor frame, plus intensity `i`. A full 360° rotation at 10 Hz with 64 beams produces ~130,000 points per second.

The raw output is a **point cloud**: an unordered set of 3D points with no explicit structure. Everything in this module is about extracting structure from that set efficiently and reliably enough for real-time SLAM.

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## How the Math You Already Know Applies

Before this module, you may not have seen where your prior modules connect to LiDAR. Here it is explicitly:

| What you built | Where it reappears in LiDAR |
|---|---|
| PCA (lin. alg. NB 05, 08) | Normal estimation: fit a plane to k nearest neighbors via eigendecomposition of their 3×3 covariance matrix |
| SVD (lin. alg. NB 06) | Same normal estimation; also used in GICP's optimal transform derivation |
| Nonlinear LS + Gauss-Newton (LS NB 03) | NDT and GICP: minimize a nonlinear cost over SE(3) |
| RANSAC (LS NB 06) | Ground segmentation; plane fitting with outlier rejection |
| SE(3) exponential map (lie NB 03) | Scan matching optimization lives on SE(3) — updates via exp(δ) |
| ICP (lie project) | The starting point — NDT and GICP are principled extensions |
| EKF sensor fusion (KF NB 07) | LiDAR provides a pose measurement at 10 Hz; IMU predicts between scans |
| IMU preintegration (module 7) | Between two LiDAR scans, preintegrate IMU at 100–400 Hz as the motion prior |

---

## Background Videos — Mapped to Notebooks

### Domain videos (watch before the paired notebook)

| Watch first | Channel | Then open |
|---|---|---|
| [3D Point Clouds](https://www.youtube.com/watch?v=8o-MtVkfGW8) (30 min) | Cyrill Stachniss | `01_point_cloud_representations.ipynb` |
| [Surface Normals and PCA](https://www.youtube.com/watch?v=bNb2fEVKeEo) (20 min) | Cyrill Stachniss | `02_normal_estimation.ipynb` |
| [Point Cloud Features](https://www.youtube.com/watch?v=BPHvKoOZuFk) (45 min) | Cyrill Stachniss | `03_point_cloud_features.ipynb` |
| [NDT Scan Matching](https://www.youtube.com/watch?v=0YCDn5G0B5I) (35 min) | Cyrill Stachniss | `04_ndt_and_gicp.ipynb` |
| [GICP paper walkthrough](https://www.youtube.com/watch?v=BiQx5ISVdxU) | — | `04_ndt_and_gicp.ipynb` |
| [LOAM Paper Explained](https://www.youtube.com/watch?v=snPzNmcbCCQ) (20 min) | Ji Zhang | `05_lidar_odometry.ipynb` |
| [LIO-SAM Explained](https://www.youtube.com/watch?v=A0H8CoORZJU) (30 min) | Shibo Zhao | `06_lidar_imu_fusion.ipynb` |

### Math prerequisite videos (3Blue1Brown + Khan Academy)

| Video | Channel | Notebooks that need it |
|---|---|---|
| [Linear transformations and matrices](https://www.youtube.com/watch?v=kYB8IZa5AuE) (10 min) | 3Blue1Brown ch3 | NB01, NB06 — rotation matrices, coordinate frame transforms |
| [Matrix multiplication as composition](https://www.youtube.com/watch?v=XkY2DOUCWMU) (10 min) | 3Blue1Brown ch4 | NB01 — composing sensor-frame transforms |
| [Dot products and duality](https://www.youtube.com/watch?v=LyGKycYT2v0) (9 min) | 3Blue1Brown ch9 | NB02, NB03, NB05 — normal orientation, FPFH angular features, point-to-plane residual |
| [Eigenvectors and eigenvalues](https://www.youtube.com/watch?v=PFDu9oVAE-g) (17 min) | 3Blue1Brown ch12 | NB02, NB03, NB04, NB05 — PCA covariance, geometric features, GICP covariances |
| [Singular Value Decomposition](https://www.youtube.com/watch?v=mBcLRGuAFUk) (22 min) | 3Blue1Brown ch15 | NB04 — SVD closed-form for optimal ICP rotation |
| [What is a Jacobian matrix?](https://www.youtube.com/watch?v=wCZ1VEmVjVo) (16 min) | 3Blue1Brown | NB04, NB05, NB06 — Jacobians for NDT/GICP/odometry/EKF |
| [Jacobian prerequisite](https://www.youtube.com/watch?v=bohL918kXQk) | Khan Academy | NB04, NB05, NB06 — reinforcement for Jacobian derivation |
| [Derivatives](https://www.youtube.com/watch?v=9vKqVkMQHKk) (17 min) | 3Blue1Brown ch2 | NB04, NB06 — chain rule through Gaussian exponential, EKF linearization |
| [Chain rule](https://www.youtube.com/watch?v=YG15m2VwSjA) (5 min) | 3Blue1Brown ch4 | NB04, NB06 — ∂cost/∂δξ = ∂cost/∂d · ∂d/∂δξ; F matrix derivation |
| [Taylor series](https://www.youtube.com/watch?v=3d6DsjIBzJ4) (22 min) | 3Blue1Brown ch8 | NB04 — linearization of the Gaussian around the current estimate |

**Essential papers** (read before the paired notebook):
- NDT: Biber & Strasser, 2003 — *The Normal Distributions Transform: A New Approach to Laser Scan Matching*
- GICP: Segal et al., 2009 — *Generalized-ICP*
- LOAM: Zhang & Singh, 2014 — *LOAM: Lidar Odometry and Mapping in Real-time*
- LIO-SAM: Shan et al., 2020 — *LIO-SAM: Tightly-coupled Lidar Inertial Odometry via Smoothing and Mapping*

---

## Core Vocabulary

| Term | Plain English |
|---|---|
| Point cloud | Unordered set of 3D points `{(x,y,z,i)}` with no connectivity information |
| Range image | Cylindrical projection of a rotating LiDAR scan — structured 2D image where each pixel is a depth value |
| Voxel grid | Partition 3D space into cubes (voxels); represent each occupied voxel by one point (centroid) — reduces point count |
| k-d tree | Binary tree over 3D points enabling O(log n) nearest-neighbor search — used everywhere in point cloud processing |
| Normal vector | Unit vector perpendicular to the local surface at a point — estimated from k nearest neighbors |
| FPFH | Fast Point Feature Histogram — 33-dim descriptor encoding the angular statistics of normal relationships in a neighborhood |
| NDT | Normal Distributions Transform — model each voxel as a Gaussian, then maximize likelihood of source points under target Gaussians |
| GICP | Generalized ICP — treat each point as a local Gaussian (from its neighborhood covariance) and minimize Mahalanobis distance |
| Deskewing | Correcting for the distortion caused by sensor motion during a single scan rotation (~100ms) |
| Scan-to-scan | Register consecutive scans — fast but drift accumulates |
| Scan-to-map | Register each new scan to a maintained map — slower but drift-corrected |

---

## Sanity Check

```python
import numpy as np
import open3d as o3d

# Generate a synthetic point cloud (noisy plane)
np.random.seed(42)
n = 1000
xy = np.random.uniform(-2, 2, (n, 2))
z  = 0.05 * np.random.randn(n)   # flat plane with noise
pts = np.column_stack([xy, z])

pcd = o3d.geometry.PointCloud()
pcd.points = o3d.utility.Vector3dVector(pts)

# Estimate normals
pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=20))
normals = np.asarray(pcd.normals)

# All normals should point approximately in the Z direction
mean_normal = np.abs(normals).mean(axis=0)
print(f'Mean |normal|: {mean_normal}')
print(f'Z component dominates: {mean_normal[2] > 0.9}')  # should be True
```

If this runs and the Z component dominates, your environment is ready.
