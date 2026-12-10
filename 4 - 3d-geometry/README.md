# 3D Geometry for Vision and SLAM

The mathematical backbone of every visual SLAM, SfM, and 3D reconstruction system. This module goes from projective geometry and camera models to feature matching and triangulation — the front half of the pipeline used in COLMAP, ORB-SLAM, and every photogrammetry tool. The back half (PnP, bundle adjustment) continues in Module 5, where the required Lie group machinery is built.

## Structure

```
4 - 3d-geometry/
├── intro/          ← Background videos + projective geometry primer
├── zero-to-hero/   ← 4 notebooks: camera model → epipolar → features → triangulation
└── project/        ← Camera calibration from scratch — the required core project
```

## How to Work This Module

*Core · weeks 7–8*

1. **`SKIP_TEST.md`** — its decision table says which notebooks you may skip (never the project).
2. **`intro/`** — videos paired with each notebook.
3. **`zero-to-hero/`** NB01–04, in order.
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
   Stuck ≥ 30 min → open **one** level of `HINTS.md`, then retry.
4. **`SELF_TEST.md`** — closed book.
5. **`project/`** — **required**: camera calibration from scratch with your Module 3 solver. Can start right after NB01; it is done when every acceptance criterion in its README passes.

## Prerequisites

Needs module 1 (homogeneous coordinates, SVD, Jacobian), module 2 (covariance — for depth uncertainty and calibration error bars) and module 3 (nonlinear least squares, Gauss-Newton, RANSAC).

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
| Least squares NB 07 — RANSAC | Essential matrix and homography estimation with outliers |
| Least squares NB 04 — LM | BA uses LM under the hood |
