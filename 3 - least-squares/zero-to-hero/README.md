# Least Squares — Zero to Hero

Work through these notebooks in order. Each builds on the previous. Watch the paired video in the intro before each notebook.

| Notebook | Topic | Key tools |
|---|---|---|
| `01_linear_ls_deep_dive.ipynb` | Weighted LS, constrained LS, pseudoinverse, LASSO | `np.linalg.lstsq`, sklearn |
| `02_nonlinear_ls_theory.ipynb` | Nonlinear formulation, Taylor linearization, Jacobian | sympy, finite differences |
| `03_gauss_newton.ipynb` | Implement Gauss-Newton from scratch with manual Jacobian | numpy only |
| `04_levenberg_marquardt.ipynb` | LM algorithm, damping, trust region; verify against `scipy.optimize.least_squares` | numpy, scipy |
| `05_robust_least_squares.ipynb` | Huber loss, IRLS, scipy robust losses | scipy, sklearn |
| `06_real_applications.ipynb` | Camera calibration, pose estimation, sensor fusion | scipy.optimize |
| `07_ransac.ipynb` | RANSAC in depth: theory, adaptive, homography, 3D planes | numpy, sklearn |

> **scipy is introduced at the end of NB04** — after you've implemented LM yourself, NB04 ends with a side-by-side comparison against `scipy.optimize.least_squares` so you know exactly what the black box is doing.

## Dependency Graph

```
01 (linear LS deep dive)
 └→ 02 (nonlinear formulation + Jacobian)
      └→ 03 (Gauss-Newton from scratch)
           └→ 04 (Levenberg-Marquardt + scipy verification)
                └→ 05 (robust LS — what happens with outliers)
                     ├→ 06 (real applications — all of the above combined)
                     └→ 07 (RANSAC in depth — homography, 3D, theory)
```
