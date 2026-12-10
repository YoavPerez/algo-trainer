# IMU Preintegration — Intro

## The Two Problems This Module Solves

### Problem 1: Naive Integration Accumulates Rotation Error

In a Kalman filter, you propagate attitude by integrating gyroscope readings:

```python
# What most people write first (WRONG for large angles)
phi = phi + omega_imu * dt          # treat rotation as a vector and add
```

This is wrong because rotation vectors don't add linearly — you showed this in module 5. The correct update is:

```python
# Correct: update on SO(3) via exponential map
R = R @ exp_so3(omega_imu * dt)     # compose on the manifold
```

For small angles and short time steps the difference is negligible. Over hundreds of steps at high rate (100–400 Hz), the error accumulates. This notebook quantifies the difference and makes the correct integration default behavior.

### Problem 2: Re-Integration is Expensive in Optimization

Imagine a visual-inertial odometry system with keyframes at 10 Hz and an IMU at 200 Hz. Between every pair of keyframes there are 20 IMU samples. A graph optimizer like GTSAM or g2o iterates over the graph hundreds of times — each iteration needs to evaluate the IMU "factor" between each keyframe pair.

**Naive approach**: at each optimizer iteration, re-integrate all 20 IMU samples from scratch. Cost: `O(iterations × keyframe_pairs × IMU_samples)`. For a 60-second sequence: `200 × 600 × 20 = 2.4 million` integrations.

**Preintegration**: integrate the 20 IMU samples *once* before optimization. Store `(ΔR, Δv, Δp, Σ)`. At each optimizer iteration, evaluate the factor in O(1) using the stored result + a first-order bias correction. Cost: `O(keyframe_pairs × IMU_samples)` for setup, then `O(iterations × keyframe_pairs)` per iteration.

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## Background Videos + Reading

| Watch / Read | Then open |
|---|---|
| [Cyrill Stachniss — IMU Motion Model](https://www.youtube.com/watch?v=VoYh1TFMmAI) (35 min) — IMU error model, bias, white noise, random walk · [Khan Academy — Normal Distribution](https://www.youtube.com/watch?v=hgtMWR3TFnY) · [Khan Academy — Covariance](https://www.youtube.com/watch?v=qtaqvPAeEJY) | `01_imu_noise_model.ipynb` |
| [Cyrill Stachniss — IMU Motion Model](https://www.youtube.com/watch?v=VoYh1TFMmAI) (same video, second watch with focus on noise identification) + [IEEE — Allan Variance tutorial](https://ieeexplore.ieee.org/document/660628) (skim) | `02_allan_variance.ipynb` |
| [Cyrill Stachniss — IMU Motion Model](https://www.youtube.com/watch?v=VoYh1TFMmAI) (review integration section) · [3Blue1Brown — Taylor series](https://www.youtube.com/watch?v=3d6DsjIBzJ4) · [3Blue1Brown — Chain rule](https://www.youtube.com/watch?v=YG15m2VwSjA) | `03_naive_integration_failure.ipynb` |
| [Christian Forster — IMU Preintegration on Manifolds (talk)](https://www.youtube.com/watch?v=CsChSo1UXss) (25 min) + [Forster et al. 2017 Section III](https://arxiv.org/abs/1512.02363) · [3Blue1Brown — Jacobian](https://www.youtube.com/watch?v=wCZ1VEmVjVo) | `04_preintegration_on_so3.ipynb` |
| [Cyrill Stachniss — Covariance in State Estimation](https://www.youtube.com/watch?v=De3Ue4-8nL8) (42 min) + [Forster et al. 2017 Section IV](https://arxiv.org/abs/1512.02363) · [3Blue1Brown — Jacobian](https://www.youtube.com/watch?v=wCZ1VEmVjVo) · [Khan Academy — Covariance](https://www.youtube.com/watch?v=qtaqvPAeEJY) · [3Blue1Brown — Matrix multiplication](https://www.youtube.com/watch?v=XkY2DOUCWMU) | `05_covariance_propagation.ipynb` |
| [Forster et al. 2017 — Section V (bias correction)](https://arxiv.org/abs/1512.02363) · [3Blue1Brown — Jacobian](https://www.youtube.com/watch?v=wCZ1VEmVjVo) · [3Blue1Brown — Taylor series](https://www.youtube.com/watch?v=3d6DsjIBzJ4) | `06_bias_correction.ipynb` |

**Essential paper**: [Forster et al. 2017 — IMU Preintegration on Manifolds for Efficient Visual-Inertial Maximum-a-Posteriori Estimation](https://arxiv.org/abs/1512.02363) — read one section before each notebook, not all at once.

**Also recommended**: [TUM Visual-Inertial Odometry lecture](https://www.youtube.com/watch?v=RoboGGzk4MI) (50 min) — sees preintegration in the full VIO context before you implement it piece by piece.

---

## Core Vocabulary

| Term | Plain English |
|---|---|
| Keyframe | A selected image frame at which the full state (pose, velocity, bias) is estimated |
| IMU factor | A constraint between two keyframe states derived from preintegrated IMU measurements |
| $\Delta R_{ij}$ | Preintegrated rotation from keyframe $i$ to $j$: $\prod_k \exp([\tilde{\omega}_k - b_g]_\times dt)$ |
| $\Delta v_{ij}$ | Preintegrated velocity change in body frame |
| $\Delta p_{ij}$ | Preintegrated position change in body frame |
| $\Sigma_{ij}$ | $9 \times 9$ covariance of the preintegrated measurement |
| Bias correction | First-order update of $(\Delta R, \Delta v, \Delta p)$ when bias estimate changes, without re-integrating |
| Right Jacobian $J_r$ | $\partial \exp(\phi + \delta) / \partial \delta \|_{\delta=0}$ — used in covariance propagation (module 5 NB 04) |

---

## Sanity Check: Rotation Integration Error

Run this before starting the notebooks to see what you're fixing:

```python
import numpy as np

def exp_so3(phi):
    theta = np.linalg.norm(phi)
    if theta < 1e-10:
        return np.eye(3)
    k = phi / theta
    K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3) + np.sin(theta)*K + (1-np.cos(theta))*(K@K)

np.random.seed(0)
dt = 0.005   # 200 Hz
N  = 2000    # 10 seconds of IMU

# True rotation: constant angular velocity
omega_true = np.array([0.1, 0.05, 0.2])   # rad/s

# Method A: Euler integration on rotation vector (naive)
phi_euler = np.zeros(3)
for _ in range(N):
    phi_euler += omega_true * dt

# Method B: compose on SO(3) at each step (correct)
R_so3 = np.eye(3)
for _ in range(N):
    R_so3 = R_so3 @ exp_so3(omega_true * dt)

# True rotation (exact for constant omega)
phi_true  = omega_true * (N * dt)
R_true    = exp_so3(phi_true)
R_euler   = exp_so3(phi_euler)

err_euler = np.linalg.norm(np.eye(3) - R_true.T @ R_euler, 'fro')
err_so3   = np.linalg.norm(np.eye(3) - R_true.T @ R_so3,   'fro')

print(f'Rotation error — Euler:  {err_euler:.6f}')
print(f'Rotation error — SO(3):  {err_so3:.10f}')
print(f'SO(3) is {err_euler/err_so3:.0f}x more accurate')
```

If the SO(3) error is near machine epsilon and the Euler error is measurable, you're ready to start.
