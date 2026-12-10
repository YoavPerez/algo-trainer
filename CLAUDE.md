# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Repo Is

A self-paced crash course in mathematical foundations for starting researchers in 3D imaging, SLAM, sensor fusion, IMU/GPS navigation, and LiDAR. Coordinate frames, GNSS, and RTK are covered in a separate course.

**Timeline**: ~6–7 months at ~10–14 h/week — a required core (~2 months) followed by 2–3 learner-chosen advanced tracks (4–5 months). See `README.md` for the week-by-week schedule and track menu.

## Curriculum Structure

**Core (required, weeks 1–9, done in order):**

| # | Module | Scope in core | Project |
|---|--------|---------------|---------|
| 1 | Linear Algebra | all 8 NBs (skip test available) | Motion Capture Pose Estimator *(optional)* |
| 2 | Statistics for AI | all 8 NBs (skip test available) | Sensor Calibration with Uncertainty Quantification *(optional)* |
| 3 | Least Squares | all 7 NBs | — (`CHECKPOINT.md`: own GN + LM, required) |
| 4 | 3D Geometry | all 4 NBs | Camera Lens Calibration from Scratch **(required)** — needs NB01 + Module 3 |
| 5 | SO(3)/SE(3) and Lie Groups | NB01–05 only | — |
| 6 | Kalman Filter | NB01–03 only (Bayes filter, KF, EKF) | — |

**Advanced tracks (learner picks 2–3, after core):**

| Track | Module content | Project | Prereq beyond core |
|-------|---------------|---------|--------------------|
| A — Visual SLAM | 5/NB06–07 (PnP + Bundle Adjustment) | ICP on SE(3) (`5/project`) + Monocular VO on KITTI (`5/project-vo`) | — |
| B — Multi-Sensor Fusion | 6/NB04–06 (UKF, fusion, particle filter) | Pedestrian Tracking with EKF + GPS/IMU Fusion | — |
| C — Inertial Navigation | 7 (IMU noise model + Allan variance + preintegration) | Preintegration on KITTI Raw IMU/GPS Data | B recommended |
| D — LiDAR SLAM | 8 | LiDAR Odometry on KITTI (LOAM-style) | C for NB06 and project Phase 5 |
| E — Deep Learning | 10 | Learned Feature Matching (SuperPoint-style) | A recommended (Phase 3 has a core-only substitute) |
| F — Classical ML *(optional)* | 11 | Fault Detection in Sensor Data | — |
| Capstone | 9 (MAP + Factor Graphs) — done last, ties all modules together | — | any tracks |

**Final assessment**: `FINAL_ASSESSMENT.md` at the repo root — Part A core exam (runnable pass/fail gates), Part B per-track project acceptance criteria, Part C capstone paper defense. Taken after Module 9.

## Running Notebooks

```bash
python -m pip install -r requirements.txt   # use a venv: the Jupyter kernel must be the same Python
python -m jupyter notebook
```

To run a single notebook non-interactively:
```bash
python -m nbconvert --to notebook --execute "path/to/notebook.ipynb"
```

## Notebook Conventions

- Notebooks are numbered and must be worked in order within a module.
- Each notebook ends with exercises — complete them before moving on.
- Projects are phase-based; phases described in `project/README.md`.
- Every module has a `SKIP_TEST.md` — taken *before* the notebooks: big-picture questions mapped to notebooks + a from-memory coding check with runnable asserts; its decision table says what may be skipped (gates and required projects never are).
- Every module has a `SELF_TEST.md` (closed-book, big-picture Q&A, solutions in collapsed `<details>` blocks) — taken after the module's notebooks, before its project. Modules 5 and 6 split it into a core part and a track part.
- Every notebook has a "🤔 Stop and Think" cell (predict-before-you-run questions, tagged `think-first`) before its checkpoints, and an "🔬 Open investigation" exercise with no recipe.
- Every project README states its contract: fixed input (data generator + seed or dataset/frames), required output, and measurable acceptance criteria.
- Modules 3–8 have a `HINTS.md` with progressive (3-level) hints per notebook and project phase.
- Modules 3, 5, 7, 8 have a `CHECKPOINT.md` with pass/fail code gates.

## Key Technical Constraints

- **Module 3 / calibration project (`4/project`)**: no OpenCV in the solver — implement DLT and Gauss-Newton from scratch. OpenCV for verification only.
- **Module 5**: implement `exp`/`log` maps from scratch; `spatialmath-python` for verification only. NB06–07 (PnP, bundle adjustment) moved here from Module 4 — do all of NB01–05 before NB06. The Track A VO project lives in `5/project-vo` (it needs NB06–07).
- **Module 7**: all rotation integration via `exp_so3` — never add rotation vectors directly. (Sole exception: the *deliberately wrong* naive-Euler baseline in `7/project` Phase 2, which adds rotation directly precisely to demonstrate the drift/orthogonality failure.) NB01–02 (IMU noise + Allan variance) moved here from Module 6 — start Module 7 with these.
- **Module 8**: open3d used for visualization and verification; NDT/GICP Jacobians implemented from scratch.
- **Module 10**: PyTorch from NB04 on (NB01–03 are deliberately NumPy from scratch).
- Kalman filter module uses `filterpy` for cross-checking; core implementations are pure NumPy.

## Cross-Module Dependency Graph

```
1 (linear algebra)
 └→ 2 (statistics)
      └→ 3 (least squares: own GN/LM, IRLS, RANSAC)
           └→ 4 (3D geometry NB01–04: camera model, epipolar, features, triangulation)
                ├→ 4/project (camera calibration — core; needs 3 + 4/NB01)
                └→ 5 (Lie groups NB01–05: SO(3), SE(3), manifold optimization)
                     ├→ 5/project (ICP on SE(3) — Track A)
                     ├→ 5/NB06–07 (PnP + bundle adjustment — Track A)
                     │    └→ 5/project-vo (monocular VO on KITTI — Track A)
                     │         └→ 10/project Phase 3 (optional: else a core-only two-view substitute)
                     ├→ 6 (Kalman filter NB01–03: EKF uses Jacobians from module 5)  ← end of core
                     │    ├→ 6/NB04–06 + 6/project (Track B)
                     │    └→ 7 (IMU noise, Allan variance, preintegration — Track C)
                     │         └→ 8/NB06 + 8/project Phase 5 (LiDAR-IMU deskewing)
                     ├→ 8/NB01–05 (point clouds, NDT/GICP, LOAM — Track D; Gauss-Newton on SE(3))
                     ├→ 10 (deep learning — Track E; uses 2's MLE view and 4's features)
                     └→ 11 (classical ML — Track F; uses 2)
      all of the above ─→ 9 (MAP + factor graphs: capstone, always last)
```

## External Datasets

- **Track A VO (`5/project-vo`) + Module 8 projects**: KITTI Odometry sequence 00 — http://www.cvlibs.net/datasets/kitti/eval_odometry.php. Archives cover all sequences: grayscale ≈ 22 GB, Velodyne ≈ 80 GB, calib + poses a few MB. The VO solution needs only calib + poses (in git-ignored `solution/kitti_data/` or `$KITTI_ROOT`).
- **Never commit dataset files** (KITTI is CC BY-NC-SA 3.0, no redistribution). Notebooks download small public datasets at runtime into git-ignored folders.
- **Module 5 ICP project**: Synthetic data provided; Stanford Bunny optional
- **Module 7 project**: KITTI Raw 2011_10_03_drive_0027 (several-GB all-sensor archive; only `oxts/` is used) — http://www.cvlibs.net/datasets/kitti/raw_data.php
- **Module 10 project**: HPatches (evaluation); MegaDepth (training, optional)
