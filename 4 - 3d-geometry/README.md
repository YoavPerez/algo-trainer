# 3D Geometry for Vision and SLAM

The mathematical backbone of every visual SLAM, SfM, and 3D reconstruction system. This module goes from projective geometry and camera models to feature matching and triangulation — the front half of the pipeline used in COLMAP, ORB-SLAM, and every photogrammetry tool. The back half (PnP, bundle adjustment) continues in Module 5, where the required Lie group machinery is built.

## Structure

```
4 - 3d-geometry/
├── intro/          ← Background videos + projective geometry primer
├── zero-to-hero/   ← 4 notebooks: camera model → epipolar → features → triangulation
└── project/        ← Visual odometry from scratch on KITTI (done in Track A)
```

## Learning Path

1. **`intro/`** — projective geometry vocabulary, video map, and a camera model sanity check
2. **`zero-to-hero/`** notebooks 01–04 in order — each builds directly on the last
3. **`project/`** — full monocular visual odometry pipeline on a real driving sequence

**Core/track split**: NB01–04 are part of the required core. PnP and bundle adjustment live in **Module 5 NB06–07** (they are Lie group optimization problems). The VO project here needs those two notebooks — it is the second project of **Track A — Visual SLAM**, not part of the core.

## Prerequisites

Needs module 1 (homogeneous coordinates, SVD, Jacobian) and module 3 (nonlinear least squares, Gauss-Newton, RANSAC).

## Topics Covered

| Topic | Notebook |
|---|---|
| Pinhole camera model, intrinsics, distortion, projection | 01 |
| Epipolar geometry — essential and fundamental matrix, 8-point algorithm | 02 |
| Feature detection and matching — SIFT/ORB, descriptor matching, RANSAC homography | 03 |
| Triangulation — DLT, stereo disparity, depth uncertainty | 04 |
| Perspective-n-Point (PnP) — pose from 2D-3D correspondences | → Module 5 NB06 |
| Bundle adjustment — reprojection error, sparse Jacobian, Schur complement | → Module 5 NB07 |

## Dependencies

```bash
pip install numpy matplotlib scipy opencv-python open3d jupyter
```

## Connection to Other Modules

| Prior module | How it appears here |
|---|---|
| Linear algebra NB 03 — homogeneous coordinates | The camera matrix `K[R|t]` IS an affine transform in homogeneous coords |
| Linear algebra NB 06 — SVD | 8-point algorithm, DLT triangulation, homography decomposition |
| Least squares NB 01–02 — linear and nonlinear LS | DLT is linear LS; BA is nonlinear LS |
| Least squares NB 06 — RANSAC | Essential matrix and homography estimation with outliers |
| Least squares NB 04 — LM | BA uses LM under the hood |
