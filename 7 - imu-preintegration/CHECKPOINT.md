# Module 7 Checkpoint — You've Earned a Break

## What you just built

The hardest module in the course:

- **IMU noise model** — two-process noise (white noise + bias random walk), why naive KF drifts
- **Allan variance** — how to measure your IMU's actual σ_a and σ_b from static data
- **Naive integration failure** — quantified the error from adding rotation vectors directly
- **Preintegration on SO(3)** — ΔR_ij, Δv_ij, Δp_ij that are independent of the starting pose
- **Covariance propagation** — the 9×9 Σ matrix through IMU integration
- **Bias correction** — first-order Jacobians so you don't re-integrate when bias changes

You now understand Forster et al. 2017 (the preintegration paper) from start to finish.

## Why this matters for what's coming

| Module | What you built here that it uses |
|--------|----------------------------------|
| 8 — LiDAR NB06 | LiDAR-IMU EKF uses the 15-state error-state from Module 7 NB01 |
| 9 — MAP + Factor Graphs | ImuFactor residual (r_ΔR, r_Δv, r_Δp) = what you derived in NB04 |
| 8 project | LOAM-style odometry uses IMU preintegration between scans |

## The big picture

Between two keyframes (10 Hz), your IMU fires 20 times (200 Hz). Before preintegration, every optimizer iteration re-integrated those 20 samples — O(iterations × keyframes × IMU_samples). After preintegration, evaluation is O(1). For 60 seconds of data with 200 iterations, that's **2.4 million → 600 evaluations**. This is why real systems use preintegration.

## Before you move on — quick sanity check

```python
import numpy as np

def hat(phi):
    return np.array([[0,-phi[2],phi[1]],[phi[2],0,-phi[0]],[-phi[1],phi[0],0]])

def exp_so3(phi):
    t = np.linalg.norm(phi)
    if t < 1e-10: return np.eye(3)
    k = phi/t; K = hat(k)
    return np.eye(3) + np.sin(t)*K + (1-np.cos(t))*(K@K)

# Simulate 1s of circular motion at 200Hz, no noise, no bias
dt = 0.005; N = 200
omega = np.array([0., 0., 0.5])   # 0.5 rad/s yaw
accel = np.array([0.5, 0., 0.])   # 0.5 m/s² forward (body frame)
g = np.array([0., 0., -9.81])

dR = np.eye(3); dv = np.zeros(3); dp = np.zeros(3)
for _ in range(N):
    dv += dR @ accel * dt
    dp += dv * dt
    dR = dR @ exp_so3(omega * dt)

# Ground truth: R_0=I, v_0=0, p_0=0 → what should R_1, v_1, p_1 be?
R1_true = exp_so3(omega * N * dt)
print(f'ΔR error: {np.linalg.norm(dR - R1_true):.2e}  (should be < 1e-12)')
```

If the error is near machine epsilon, your preintegration is correct. Head to Module 8.
