# Least Squares — From Theory to Production

The most widely used optimization technique in science and engineering. This module goes from the closed-form linear solution all the way to nonlinear solvers used in robotics, computer vision, and scientific computing — both the out-of-the-box tools and the ones that require you to derive derivatives yourself.

## Structure

```
least-squares/
├── intro/          ← Videos + vocabulary + when to use which solver
├── zero-to-hero/   ← 7 notebooks: linear → nonlinear → Gauss-Newton → LM → robust → applications → RANSAC
└── project/        ← Camera calibration from scratch (4 phases)
```

## Learning Path

1. **`intro/`** — watch the paired videos, read the solver decision tree
2. **`zero-to-hero/`** notebooks 01–07 in order — each notebook builds on the previous
3. **`project/`** — apply everything to a realistic nonlinear estimation problem

## Topics Covered

| Topic | Notebook |
|---|---|
| Weighted LS, constrained LS, rank-deficient systems | 01 |
| Nonlinear LS formulation, Taylor linearization, residual Jacobian | 02 |
| Gauss-Newton algorithm — implement from scratch with manual Jacobian | 03 |
| Levenberg-Marquardt — damping, trust region, manual vs auto Jacobian | 04 |
| scipy out-of-the-box: `curve_fit`, `least_squares`, `minimize` | 05 |
| Robust least squares — Huber, IRLS, handling outliers | 06 |
| Real applications: pose estimation, bundle adjustment, sensor fusion | 07 |

## Dependencies

```bash
pip install numpy matplotlib scipy scikit-learn sympy jupyter
```
