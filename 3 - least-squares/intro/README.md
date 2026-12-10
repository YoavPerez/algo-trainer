# Least Squares — Intro

## What is Least Squares?

Least squares is the answer to: *"I have more equations than unknowns — what's the best solution?"*

Given measurements that are noisy or over-determined, least squares finds the parameters that minimize the sum of squared residuals (errors). It appears in:
- Fitting a line/curve to data
- Calibrating sensors and cameras
- SLAM and pose estimation in robotics
- Scientific parameter estimation
- The normal equations behind linear regression in ML

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## Background Videos — Mapped to Notebooks

Watch each video **before** opening the corresponding notebook.

| Watch first | Then open |
|---|---|
| [StatQuest — Linear Regression](https://www.youtube.com/watch?v=nk2CQITm_eo) (27 min) — visual walkthrough of the linear least squares problem | `01_linear_ls_deep_dive.ipynb` |
| [3Blue1Brown — Matrix multiplication](https://www.youtube.com/watch?v=XkY2DOUCWMU) (10 min) — geometry of XᵀWX and XᵀWy | `01_linear_ls_deep_dive.ipynb` |
| [3Blue1Brown — Inverse matrices, rank, null space](https://www.youtube.com/watch?v=uQhTuRlWMxw) (12 min) — rank-deficient systems and the pseudoinverse | `01_linear_ls_deep_dive.ipynb` |
| [3Blue1Brown — Singular Value Decomposition](https://www.youtube.com/watch?v=mBcLRGuAFUk) (13 min) — what `np.linalg.lstsq` actually computes | `01_linear_ls_deep_dive.ipynb`, `06_real_applications.ipynb`, `07_ransac.ipynb` |
| [3Blue1Brown — Dot products and duality](https://www.youtube.com/watch?v=LyGKycYT2v0) (9 min) — geometric intuition behind projection | `01_linear_ls_deep_dive.ipynb` |
| [3Blue1Brown — Essence of Calculus ch2: Derivatives](https://www.youtube.com/watch?v=9vKqVkMQHKk) (17 min) — residuals as functions of parameters | `02_nonlinear_ls_theory.ipynb` |
| [3Blue1Brown — Essence of Calculus ch4: Chain rule](https://www.youtube.com/watch?v=YG15m2VwSjA) (8 min) — how Jacobian entries are derived | `02_nonlinear_ls_theory.ipynb` |
| [3Blue1Brown — Essence of Calculus ch8: Taylor series](https://www.youtube.com/watch?v=3d6DsjIBzJ4) (22 min) — how nonlinear functions get linearized locally | `02_nonlinear_ls_theory.ipynb` |
| [3Blue1Brown — Jacobian](https://www.youtube.com/watch?v=wCZ1VEmVjVo) (16 min) — the Jacobian matrix: visual intuition | `02_nonlinear_ls_theory.ipynb`, `03_gauss_newton.ipynb` |
| [Cyrill Stachniss — Least Squares in Robotics (part 1)](https://www.youtube.com/watch?v=r2cyMQ7xNIo) (53 min) — the best lecture on Gauss-Newton and the Jacobian in context | `03_gauss_newton.ipynb` |
| [Cyrill Stachniss — Least Squares in Robotics (part 2)](https://www.youtube.com/watch?v=r2cyMQ7xNIo) (continues) + Levenberg-Marquardt explained (14 min) | `04_levenberg_marquardt.ipynb` |
| [3Blue1Brown — Gradient descent](https://www.youtube.com/watch?v=IHZwWFHWa-w) (21 min) — LM interpolates between GN and gradient descent | `04_levenberg_marquardt.ipynb` |
| [StatQuest — Outliers and Robust Regression](https://www.youtube.com/watch?v=Ln-4A1LFOEQ) (10 min) — why squared loss breaks down with outliers | `05_robust_least_squares.ipynb` |
| [scipy.optimize tutorial — curve_fit and least_squares](https://www.youtube.com/watch?v=VlkVMOVQH58) (18 min) + [First Principles of Computer Vision — Camera Calibration](https://www.youtube.com/watch?v=GUbWsXU1mac) (22 min) | `06_real_applications.ipynb` |
| [First Principles of Computer Vision — RANSAC](https://www.youtube.com/watch?v=1YNjMxxXO-E) (12 min) — robust fitting via random consensus | `07_ransac.ipynb` |

**For the full mathematical foundation**: [Cyrill Stachniss — State Estimation playlist](https://www.youtube.com/playlist?list=PLgnQpQtFTOGQrZ4O5QzbIHgl3b1JHimN_) — university-level, covers everything from linear LS to factor graphs.

---

## Solver Decision Tree

Before writing any code, ask these questions to pick the right tool:

```
Is your model linear in the parameters (y = Xw)?
├── YES → Linear LS
│   ├── Small dataset, well-conditioned → Normal equations (np.linalg.solve)
│   ├── Ill-conditioned or rank-deficient → np.linalg.lstsq (SVD-based)
│   ├── Need L2 regularization → Ridge (sklearn or manual)
│   └── Need sparsity → Lasso (sklearn)
│
└── NO → Nonlinear LS (minimize sum of squared residuals)
    ├── Can you compute the Jacobian analytically?
    │   ├── YES → scipy.optimize.least_squares with jac= argument  (fastest)
    │   │         or implement Gauss-Newton / LM yourself
    │   └── NO  → scipy.optimize.least_squares (numerical Jacobian, default)
    │             or scipy.optimize.curve_fit (convenience wrapper)
    │
    └── Do you have outliers?
        ├── YES → scipy.optimize.least_squares with loss='huber' or 'soft_l1'
        │         or implement IRLS manually
        └── NO  → standard nonlinear LS above
```

---

## Core Vocabulary

| Term | What it means |
|---|---|
| Residual `r` | Measured value minus predicted value: `r = y - f(x, θ)` |
| Cost function | `C(θ) = Σ rᵢ²` — what we minimize |
| Normal equations | `XᵀXw = Xᵀy` — closed-form solution for linear LS |
| Jacobian `J` | Matrix of partial derivatives `∂rᵢ/∂θⱼ` — how residuals change with parameters |
| Gauss-Newton step | `Δθ = -(JᵀJ)⁻¹ Jᵀr` — Newton's method approximation for LS |
| Levenberg-Marquardt | Gauss-Newton + damping: `(JᵀJ + λI)Δθ = -Jᵀr` — more stable |
| Robust loss | Replaces `r²` with something less sensitive to large residuals (Huber, etc.) |
| Convergence | When the parameter update `||Δθ||` or cost change `|ΔC|` is below a threshold |

---

## Getting Started: Sanity Check

```python
import numpy as np
import scipy.optimize as opt
import matplotlib.pyplot as plt

# Fit a line to noisy data — the simplest least squares problem
np.random.seed(42)
x = np.linspace(0, 10, 50)
y = 2.5 * x - 1.0 + np.random.randn(50) * 1.5  # true: a=2.5, b=-1.0

# Out-of-the-box: np.polyfit
coeffs = np.polyfit(x, y, deg=1)
print(f'Fitted: a={coeffs[0]:.3f}, b={coeffs[1]:.3f}  (true: a=2.5, b=-1.0)')

plt.scatter(x, y, s=20, alpha=0.6, label='data')
plt.plot(x, np.polyval(coeffs, x), 'r-', lw=2, label='least squares fit')
plt.legend(); plt.title('Linear least squares — you are ready to continue')
plt.show()
```

If this runs without errors, move to `zero-to-hero/`.
