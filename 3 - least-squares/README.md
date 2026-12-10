# Least Squares — From Theory to Production

The most widely used optimization technique in science and engineering. This module goes from the closed-form linear solution all the way to nonlinear solvers used in robotics, computer vision, and scientific computing — both the out-of-the-box tools and the ones that require you to derive derivatives yourself.

## Structure

```
3 - least-squares/
├── intro/          ← Videos + vocabulary + when to use which solver
├── zero-to-hero/   ← 7 notebooks: linear → nonlinear → Gauss-Newton → LM → robust → applications → RANSAC
└── CHECKPOINT.md   ← from-scratch Gauss-Newton + LM gate (must pass)
```

The module's payoff project — **camera calibration from scratch** — is in `4 - 3d-geometry/project/`: it needs the camera model from Module 4 NB01, so it is done there, with the solver you build here.

## How to Work This Module

*Core · weeks 5–6*

1. **`SKIP_TEST.md`** — its decision table says which notebooks you may skip (never the checkpoint).
2. **`intro/`** — videos + the solver decision tree.
3. **`zero-to-hero/`** NB01–07, in order.
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
   Stuck ≥ 30 min → open **one** level of `HINTS.md`, then retry.
4. **`CHECKPOINT.md`** — **gate**: your own Gauss-Newton and Levenberg-Marquardt, from memory, must pass. Do not start Module 4 without it.
5. **`SELF_TEST.md`** — closed book.
6. No project here: this module's payoff, **camera calibration from scratch**, is the required project of Module 4 (it also needs Module 4's camera model).

## Topics Covered

| Topic | Notebook |
|---|---|
| Weighted LS, constrained LS, rank-deficient systems, ridge/lasso | 01 |
| Nonlinear LS formulation, Taylor linearization, residual Jacobian | 02 |
| Gauss-Newton algorithm — implement from scratch with manual Jacobian | 03 |
| Levenberg-Marquardt — damping, trust region, scipy `least_squares` as a cross-check | 04 |
| Robust least squares — Huber, IRLS, handling outliers | 05 |
| Real applications: simplified calibration, 2D pose estimation, weighted sensor fusion | 06 |
| RANSAC — iteration count, adaptive RANSAC, homography DLT, plane fitting | 07 |

## Dependencies

```bash
pip install numpy matplotlib scipy scikit-learn sympy jupyter
```
