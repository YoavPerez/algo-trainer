# Kalman Filter — Intro

## What is the Kalman Filter?

The Kalman filter answers: *"Given noisy sensor readings and a model of how the world moves, what is the best estimate of the current state?"*

It is **optimal** in the sense that it minimizes mean squared error given Gaussian noise — and it does so **recursively** (updates in real time with each new measurement, no batch reprocessing).

Applications: GPS navigation, autonomous vehicles, robot localization, tracking missiles/aircraft, smoothing financial time series, IMU-based pose estimation.

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## Connection to Prior Modules

This module synthesizes everything from the program:

| Prior module | How it appears in the Kalman filter |
|---|---|
| Linear algebra — matrix operations | State transition `F`, observation matrix `H` |
| Linear algebra — covariance matrices | Uncertainty represented as `P = E[eeᵀ]` |
| Statistics — Gaussian distributions | Kalman assumes Gaussian noise; belief is Gaussian |
| Statistics — MLE | Kalman update = MLE of state given measurement |
| Least squares — weighted LS | The update step IS a weighted least squares solve |
| Least squares — nonlinear (EKF) | Jacobian linearization from NB 02–04 of LS module |

---

## Background Videos — Mapped to Notebooks

| Watch first | Then open |
|---|---|
| [Michel van Biezen — Kalman Filter Introduction](https://www.youtube.com/watch?v=CaCcOwJPytQ) (8 min) · [StatQuest — Kalman Filter](https://www.youtube.com/watch?v=mwn8xhgNpFY) (9 min) · [3B1B — Bayes Theorem](https://www.youtube.com/watch?v=HZGCoVF3YvM) · [Khan — Normal Distribution](https://www.youtube.com/watch?v=hgtMWR3TFnY) · [Khan — Covariance](https://www.youtube.com/watch?v=qtaqvPAeEJY) | `01_state_estimation_and_bayesian_filtering.ipynb` |
| [Michel van Biezen — Kalman Filter Part 2](https://www.youtube.com/watch?v=NrzmH_yerBU) (7 min) · [Part 3](https://www.youtube.com/watch?v=v1V42z5gCco) (7 min) · [StatQuest — Kalman Filter](https://www.youtube.com/watch?v=mwn8xhgNpFY) · [3B1B — Matrix Multiplication](https://www.youtube.com/watch?v=XkY2DOUCWMU) · [Khan — Covariance](https://www.youtube.com/watch?v=qtaqvPAeEJY) | `02_linear_kalman_filter.ipynb` |
| [Cyrill Stachniss — EKF](https://www.youtube.com/watch?v=XeWG5D71gC0) (42 min) · [3B1B — Jacobian](https://www.youtube.com/watch?v=wCZ1VEmVjVo) · [Khan — Jacobian](https://www.youtube.com/watch?v=bohL918kXQk) · [3B1B — Derivatives](https://www.youtube.com/watch?v=9vKqVkMQHKk) · [3B1B — Chain Rule](https://www.youtube.com/watch?v=YG15m2VwSjA) | `03_extended_kalman_filter.ipynb` |
| [Cyrill Stachniss — UKF](https://www.youtube.com/watch?v=8F1MkUauTL4) (38 min) · [3B1B — Eigenvectors/Eigenvalues](https://www.youtube.com/watch?v=PFDu9oVAE-g) · [Khan — Covariance](https://www.youtube.com/watch?v=qtaqvPAeEJY) · [3B1B — Central Limit Theorem](https://www.youtube.com/watch?v=zeJD6dqJ5lo) | `04_unscented_kalman_filter.ipynb` |
| [Sensor Fusion — GPS and IMU Integration](https://www.youtube.com/watch?v=6M6wSLD-8M8) (15 min) · [Khan — Covariance](https://www.youtube.com/watch?v=qtaqvPAeEJY) · [StatQuest — Kalman Filter](https://www.youtube.com/watch?v=mwn8xhgNpFY) · [3B1B — Matrix Multiplication](https://www.youtube.com/watch?v=XkY2DOUCWMU) | `05_sensor_fusion.ipynb` |
| [Cyrill Stachniss — Particle Filters](https://www.youtube.com/watch?v=MsYlueVDLI0) (42 min) · [3B1B — Bayes Theorem](https://www.youtube.com/watch?v=HZGCoVF3YvM) · [3B1B — Central Limit Theorem](https://www.youtube.com/watch?v=zeJD6dqJ5lo) · [Khan — Normal Distribution](https://www.youtube.com/watch?v=hgtMWR3TFnY) | `06_particle_filter.ipynb` |

**For the full mathematical derivation**: [Roger Labbe — Kalman and Bayesian Filters in Python (free book)](https://github.com/rlabbe/Kalman-and-Bayesian-Filters-in-Python) — the definitive interactive textbook, freely available. Highly recommended alongside these notebooks.

---

## Core Vocabulary

| Term | Plain English |
|---|---|
| State `x` | The quantities we want to estimate (position, velocity, temperature…) |
| State transition `F` | How the state evolves over one time step: `x_{k+1} = F·x_k + noise` |
| Observation matrix `H` | How the state maps to measurements: `z = H·x + noise` |
| Process noise `Q` | Uncertainty in the motion model (how much does the state change unexpectedly?) |
| Measurement noise `R` | Uncertainty in the sensor readings |
| State covariance `P` | Our uncertainty about the current state estimate |
| Kalman gain `K` | How much to trust the measurement vs the prior prediction |
| Predict step | Use the model to propagate state and uncertainty forward in time |
| Update step | Correct the prediction using a new measurement |
| Innovation | `z - H·x̂` — the difference between measurement and prediction |

---

## The Two-Step Loop

Every Kalman filter repeats this cycle forever:

```
PREDICT (time update):
    x̂⁻ = F · x̂                    ← propagate state
    P⁻  = F · P · Fᵀ + Q           ← propagate uncertainty

UPDATE (measurement update):
    K = P⁻ · Hᵀ · (H·P⁻·Hᵀ + R)⁻¹  ← compute Kalman gain
    x̂ = x̂⁻ + K · (z - H·x̂⁻)       ← correct with measurement
    P  = (I - K·H) · P⁻              ← reduce uncertainty
```

When `R → 0` (perfect sensor): `K → H⁻¹`, trust measurement completely.
When `R → ∞` (terrible sensor): `K → 0`, ignore measurement, trust prediction.

---

## Getting Started: Sanity Check

```python
import numpy as np

# 1D Kalman filter: estimate constant signal from noisy measurements
# True value = 25.0
# Process noise Q = 0 (constant signal)
# Measurement noise R = 4.0 (noisy sensor)

np.random.seed(42)
n = 50
true_val = 25.0
measurements = true_val + np.random.randn(n) * 2.0  # noisy sensor

# Initialize
x_est = 0.0     # initial estimate (wrong)
P     = 1000.0  # initial uncertainty (very high)
Q     = 0.0     # process noise (constant signal)
R     = 4.0     # measurement noise variance

estimates = []
for z in measurements:
    # Predict (no motion model → stays the same)
    x_pred = x_est
    P_pred = P + Q
    
    # Update
    K     = P_pred / (P_pred + R)           # Kalman gain
    x_est = x_pred + K * (z - x_pred)       # correct
    P     = (1 - K) * P_pred               # reduce uncertainty
    estimates.append(x_est)

import matplotlib.pyplot as plt
plt.plot(measurements, 'gray', alpha=0.5, label='Noisy measurements')
plt.plot(estimates, 'b-', lw=2, label='Kalman estimate')
plt.axhline(true_val, color='green', linestyle='--', lw=2, label='True value')
plt.legend(); plt.title('1D Kalman filter — sanity check'); plt.grid(True); plt.show()
print(f'Final estimate: {estimates[-1]:.3f} (true: {true_val})')
```

If this runs, move to `zero-to-hero/`.
