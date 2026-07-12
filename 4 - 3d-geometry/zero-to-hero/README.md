# 3D Geometry — Zero to Hero

Work through in order. Watch the paired video before each notebook.

| Notebook | Topic | Key tools |
|---|---|---|
| `01_projective_geometry_and_camera_model.ipynb` | Homogeneous coords, pinhole model, intrinsics, distortion, projection | numpy, opencv |
| `02_two_view_geometry.ipynb` | Epipolar geometry, fundamental/essential matrix, 8-point algorithm, stereo rectification | numpy, opencv |
| `03_feature_detection_and_matching.ipynb` | SIFT, ORB, descriptor matching, RANSAC for homography and F-matrix | opencv |
| `04_triangulation_and_depth.ipynb` | DLT triangulation, stereo disparity, depth uncertainty propagation | numpy, opencv |

> **After NB04, continue the core with Module 5 NB01–05 (Lie Groups). PnP and BA (Module 5 NB06–07) and this module's VO project belong to Track A — Visual SLAM.**
> PnP and bundle adjustment require SO(3)/SE(3) — trying to do them before Lie groups makes the optimization step feel like magic.

## Dependency Graph

```
01 (camera model — how 3D projects to 2D)
 └→ 02 (two-view geometry — what two cameras see of the same scene)
      └→ 03 (features — how to find and match the same 3D point across images)
           └→ 04 (triangulation — recover 3D from matched 2D points)
                └→ [Module 5 — Lie Groups]
                     └→ M5/NB06 (PnP — recover pose from 3D-2D correspondences)
                          └→ M5/NB07 (bundle adjustment — refine everything jointly)
                               └→ project/ (visual odometry = 02+03+04+NB06+NB07 in a loop)
```

## Key Exercises (do not skip)

- **Notebook 01**: Implement `project_points` and verify against `cv2.projectPoints` to 1e-6 pixels.
- **Notebook 02**: Implement the normalized 8-point algorithm from scratch. Verify that `x₂ᵀFx₁ = 0` holds for all inlier correspondences.
- **Notebook 03**: Match features between two images, run RANSAC to estimate F, and visualize inliers vs. outliers. Measure how many correspondences survive at different RANSAC thresholds.
- **Notebook 04**: Triangulate a set of point correspondences. Plot reprojection error before and after one Gauss-Newton refinement step.
