# 3D Geometry — Intro

## What This Module Is About

Every camera is a function that maps 3D points to 2D pixels. Every SLAM system inverts that function — recovering 3D structure and camera motion from 2D observations. This module builds the math behind both directions.

You've already seen pieces of this:
- Homogeneous coordinates and transform matrices (linear algebra NB 03)
- Nonlinear least squares and RANSAC (least squares NB 04–06)

This module assembles those pieces into a coherent 3D vision pipeline.

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## Background Videos — Mapped to Notebooks

| Watch first | Then open |
|---|---|
| [First Principles of Computer Vision — Camera Calibration](https://www.youtube.com/watch?v=GUbWsXU1mac) (22 min) + [Cyrill Stachniss — Camera Models](https://www.youtube.com/watch?v=uHApDqH-8UE) (58 min) + [3Blue1Brown — Linear transformations (EoLA ch3)](https://www.youtube.com/watch?v=kYB8IZa5AuE) (10 min) + [3Blue1Brown — Matrix multiplication (EoLA ch4)](https://www.youtube.com/watch?v=XkY2DOUCWMU) (10 min) | `01_projective_geometry_and_camera_model.ipynb` |
| [Cyrill Stachniss — Two-View Geometry](https://www.youtube.com/watch?v=6kpBqfgSPRc) (53 min) + [3Blue1Brown — SVD (EoLA ch15)](https://www.youtube.com/watch?v=mBcLRGuAFUk) (12 min) + [3Blue1Brown — Inverse, rank, null space (EoLA ch7)](https://www.youtube.com/watch?v=uQhTuRlWMxw) (12 min) | `02_two_view_geometry.ipynb` |
| [First Principles of Computer Vision — Feature Detection](https://www.youtube.com/watch?v=VdWkbRg_aCg) (20 min) + [RANSAC](https://www.youtube.com/watch?v=1YNjMxxXO-E) (12 min) | `03_feature_detection_and_matching.ipynb` |
| [Cyrill Stachniss — Stereo and Triangulation](https://www.youtube.com/watch?v=hUVyDabn1Mg) (44 min) + [3Blue1Brown — SVD (EoLA ch15)](https://www.youtube.com/watch?v=mBcLRGuAFUk) (12 min) + [3Blue1Brown — Jacobian](https://www.youtube.com/watch?v=wCZ1VEmVjVo) (17 min) | `04_triangulation_and_depth.ipynb` |
| [First Principles of Computer Vision — Pose Estimation (PnP)](https://www.youtube.com/watch?v=MnTFWl0PFBs) (25 min) | `05_pnp_and_pose_estimation.ipynb` |
| [Cyrill Stachniss — Bundle Adjustment](https://www.youtube.com/watch?v=sobyKHwgB0Y) (44 min) | `06_bundle_adjustment.ipynb` |

**Full course for deep reference**: [Cyrill Stachniss — Photogrammetry I (full playlist)](https://www.youtube.com/playlist?list=PLgnQpQtFTOGRsi5vzy9ViQIZoLWsAdPW3) — university-grade, covers everything in this module and more.

---

## Core Vocabulary

| Term | Plain English |
|---|---|
| Intrinsic matrix `K` | Maps normalized camera coords → pixel coords: focal lengths + principal point |
| Extrinsic `[R\|t]` | Rotation and translation of the camera in world frame |
| Projection matrix `P = K[R\|t]` | The full 3×4 matrix mapping 3D world → 2D pixel |
| Homogeneous coordinates | Add a 1 to a point so projections become matrix multiplies |
| Epipolar plane | The plane containing two camera centers and a 3D point |
| Epipolar line | The line on one image where the corresponding point in the other image must lie |
| Essential matrix `E` | 3×3 matrix encoding rotation + translation between two calibrated cameras |
| Fundamental matrix `F` | Same as `E` but for uncalibrated cameras (`F = K⁻ᵀEK⁻¹`) |
| Triangulation | Given 2D observations from multiple cameras, recover the 3D point |
| Reprojection error | Distance between observed 2D point and projected 3D point — the BA cost |
| Bundle adjustment | Joint nonlinear optimization of all 3D points and all camera poses simultaneously |

---

## The Camera Pipeline (read this once, refer back often)

```
3D world point P_w (4×1 homogeneous)
         ↓  [R | t]  (extrinsics: 3×4)
3D camera point P_c = [R|t] · P_w
         ↓  perspective divide
Normalized image coords (x', y') = (X_c/Z_c, Y_c/Z_c)
         ↓  lens distortion (k1, k2, p1, p2)
Distorted coords (x'', y'')
         ↓  K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
Pixel coords (u, v) = K · [x'', y'', 1]ᵀ
```

Modules 01 and 03 of least squares already covered the distortion step. Here we add the full geometric stack above it.

---

## Sanity Check

```python
import numpy as np

# Define a camera
fx, fy = 800.0, 800.0
cx, cy = 320.0, 240.0
K = np.array([[fx, 0, cx],
              [0, fy, cy],
              [0,  0,  1]])

# Camera pose: 1 meter back from origin, no rotation
R = np.eye(3)
t = np.array([0, 0, -1.0])

# A 3D point at the world origin
P_w = np.array([0.0, 0.0, 0.0, 1.0])  # homogeneous

# Project
P_c = R @ P_w[:3] + t          # camera frame
x_n = P_c[:2] / P_c[2]         # normalize
p   = K @ np.append(x_n, 1.0)  # pixel

print(f'Projected pixel: ({p[0]:.1f}, {p[1]:.1f})')
# Should be (320.0, 240.0) — the principal point
assert abs(p[0] - cx) < 1e-6 and abs(p[1] - cy) < 1e-6, "Projection wrong"
print('Sanity check passed.')
```

If this runs correctly, move to `zero-to-hero/`.
