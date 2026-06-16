# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repo Is

A self-paced crash course in mathematical foundations for starting researchers in 3D imaging, SLAM, sensor fusion, IMU/GPS navigation, and LiDAR. Coordinate frames, GNSS, and RTK are covered in a separate course.

## Module Order

| # | Module | Project |
|---|--------|---------|
| 1 | Linear Algebra | Motion Capture Pose Estimator |
| 2 | Statistics for AI | Sensor Calibration with Uncertainty Quantification |
| 3 | Least Squares | Camera Lens Calibration from Scratch |
| 4 | 3D Geometry (NB01–04) | — (continue in Module 5) |
| 5 | SO(3)/SE(3) and Lie Groups + PnP + Bundle Adjustment (NB01–07) | Point Cloud Registration with ICP + Visual Odometry on KITTI |
| 6 | Kalman Filter | Pedestrian Tracking with EKF + GPS/IMU Fusion |
| 7 | IMU Preintegration (incl. IMU noise model + Allan variance) | Preintegration on KITTI Raw IMU/GPS Data |
| 8 | LiDAR Processing and SLAM | LiDAR Odometry on KITTI (LOAM-style) |
| 9 | MAP Estimation and Factor Graphs | — (capstone: ties all modules together) |
| 10 | Deep Learning | Learned Feature Matching (SuperPoint-style) |
| 11 | Classical ML *(optional)* | Fault Detection in Sensor Data |

## Running Notebooks

```bash
pip install numpy matplotlib scipy scikit-learn jupyter pillow torch torchvision opencv-python open3d xgboost filterpy spatialmath-python
jupyter notebook
```

To run a single notebook non-interactively:
```bash
jupyter nbconvert --to notebook --execute "path/to/notebook.ipynb"
```

## Notebook Conventions

- Notebooks are numbered and must be worked in order within a module.
- Each notebook ends with exercises — complete them before moving on.
- Projects are phase-based; phases described in `project/README.md`.

## Key Technical Constraints

- **Module 3**: no OpenCV in the solver — implement DLT and Gauss-Newton from scratch. OpenCV for verification only.
- **Module 5**: implement `exp`/`log` maps from scratch; `spatialmath-python` for verification only. NB06–07 (PnP, bundle adjustment) moved here from Module 4 — do all of NB01–05 before NB06.
- **Module 7**: all rotation integration via `exp_so3` — never add rotation vectors directly. NB01–02 (IMU noise + Allan variance) moved here from Module 6 — start Module 7 with these.
- **Module 8**: open3d used for visualization and verification; NDT/GICP Jacobians implemented from scratch.
- **Module 10**: PyTorch only.
- Kalman filter module uses `filterpy` for cross-checking; core implementations are pure NumPy.

## Cross-Module Dependency Graph

```
1 (linear algebra)
 └→ 2 (statistics)
      └→ 3 (least squares)
           ├→ 4 (3D geometry NB01–04: camera model, epipolar, features, triangulation)
           │    └→ 5 (Lie groups NB01–05: SO(3), SE(3), manifold optimization)
           │         ├→ 5/NB06–07 (PnP + bundle adjustment — applied Lie groups)
           │         │    └→ 5 project (visual odometry on KITTI)
           │         ├→ 6 (Kalman filter: EKF uses Jacobians from module 5)
           │         │    └→ 7/NB01–02 (IMU noise model + Allan variance)
           │         │         └→ 7/NB03–06 (IMU preintegration: Lie groups + KF payoff)
           │         │              └→ 8 (LiDAR-IMU: preintegration between scans)
           │         └→ 8 (NDT/GICP: Gauss-Newton on SE(3))
           │              └→ 9 (MAP + factor graphs: capstone unifying all modules)
           └→ 10 (deep learning project builds on module 4/5 VO pipeline)
```

## External Datasets

- **Modules 5 + 8 projects**: KITTI Odometry sequence 00 (~1.5 GB) — http://www.cvlibs.net/datasets/kitti/eval_odometry.php
- **Module 5 ICP project**: Synthetic data provided; Stanford Bunny optional
- **Module 7 project**: KITTI Raw 2011_10_03_drive_0027 (~200 MB oxts-only) — http://www.cvlibs.net/datasets/kitti/raw_data.php
- **Module 10 project**: HPatches (evaluation); MegaDepth (training, optional)
