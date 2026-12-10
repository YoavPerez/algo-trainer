# Kalman Filter Project: Pedestrian Tracking with GPS + IMU (Track B)

## Goal

Track a pedestrian in 2D by fusing a 1 Hz GPS with a 10 Hz body-frame IMU (forward acceleration + yaw-rate gyro). You go from dead reckoning → GPS-only linear KF → GPS+IMU EKF, then stress-test the filter (tuning, consistency, GPS outage).

**When**: Track B, after Module 6 NB04–06. Needs only the core (Module 5 for the idea of a heading state, Module 6 NB02–03 for KF/EKF).

### Contract

| | |
|---|---|
| **Input** | `generate_pedestrian_trajectory(seed=0)` below — fixed, so everyone's numbers are comparable. The returned `truth` is for **scoring only**; your filters may read `imu`, `gps`, `gps_idx`, `t` and `params`. |
| **Output** | one notebook with: `dead_reckon(data)`, `linear_kf(data)`, `ekf(data, q_scale=1, r_scale=1, outage=None)` — each returns the estimated trajectory `[N, 4]` (and covariances for the filters) — plus the plots and the results table below. |
| **Done when** | every row of the Acceptance table is met with a measured number. |

The state design is **fixed** (below) so that the project tests estimation, not guesswork. What you must derive yourself: every Jacobian, `Q`, and `R` — from `params`, not by copying numbers.

---

## Data

```python
import numpy as np

def generate_pedestrian_trajectory(T=60.0, dt=0.1, gps_period=1.0, sigma_gps=2.0,
                                   sigma_acc=0.2, sigma_gyro=0.02, bias_acc=0.02, bias_gyro=0.003, seed=0):
    """Unicycle-model pedestrian: walk, smooth left turn, stop, sharp right turn, jog.
    Returns a dict with
      t          [N]      time stamps (s)
      truth      [N, 4]   true state [x, y, theta, v]   (m, m, rad, m/s)
      imu        [N, 2]   body-frame [a_forward (m/s^2), yaw_rate (rad/s)] at every step: noisy AND
                          slightly biased (biases are not given to you — estimating them is Track C)
      gps_idx    [M]      step indices where a GPS fix exists (1 Hz)
      gps        [M, 2]   noisy GPS positions (m)
      params     dict     dt and the noise sigmas used (you may read these to build Q and R)"""
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, T, dt); N = t.size
    # speed profile (m/s): walk 0-20 s, slow to a stop at 25 s, stand still to 30 s, jog from 32 s
    v = np.interp(t, [0, 2, 20, 25, 30, 32, 60], [0.0, 1.4, 1.4, 0.0, 0.0, 2.5, 2.5])
    # yaw-rate profile (rad/s): smooth left turn 8-16 s, sharp right turn 33-36 s, gentle weave after
    w = np.zeros(N)
    w += np.where((t > 8) & (t < 16), 0.2 * np.sin(np.pi * (t - 8) / 8), 0.0)
    w += np.where((t > 33) & (t < 36), -0.5, 0.0)
    w += np.where(t > 40, 0.15 * np.sin(2 * np.pi * (t - 40) / 10), 0.0)
    a = np.gradient(v, dt)
    x = np.zeros((N, 4)); x[0] = [0.0, 0.0, 0.3, v[0]]
    for k in range(1, N):
        th = x[k-1, 2] + w[k-1] * dt
        x[k] = [x[k-1, 0] + v[k-1] * np.cos(x[k-1, 2]) * dt,
                x[k-1, 1] + v[k-1] * np.sin(x[k-1, 2]) * dt, th, v[k]]
    imu = np.column_stack([a + bias_acc + rng.normal(0, sigma_acc, N),
                           w + bias_gyro + rng.normal(0, sigma_gyro, N)])   # small constant biases, unknown to you
    gps_idx = np.arange(0, N, int(round(gps_period / dt)))
    gps = x[gps_idx, :2] + rng.normal(0, sigma_gps, (gps_idx.size, 2))
    return dict(t=t, truth=x, imu=imu, gps_idx=gps_idx, gps=gps,
                params=dict(dt=dt, sigma_gps=sigma_gps, sigma_acc=sigma_acc, sigma_gyro=sigma_gyro))  # biases deliberately omitted

data = generate_pedestrian_trajectory(seed=0)
print(len(data['t']), 'steps,', len(data['gps']), 'GPS fixes')
```

The IMU carries small constant biases that are **not** in `params`. You are not asked to estimate them (that is Track C) — but you are asked to notice what they do.

---

## Phases

### Phase 1 — Dead reckoning (10%)

Integrate the IMU alone from the true initial state `[0, 0, 0.3, 0]` with the unicycle model
`x += v cosθ dt, y += v sinθ dt, θ += ω dt, v += a dt`.

**Deliverables**: trajectory plot (truth, dead reckoning, GPS scatter); final position error. *Before running, predict*: will the error grow linearly or faster? Then explain what you see using the biases.

### Phase 2 — GPS-only linear KF (20%)

State `[x, y, vx, vy]`, constant-velocity model, white-acceleration process noise, GPS update only (the IMU is in the body frame, so it cannot enter this linear model directly — explain why in one sentence).

**Deliverables**: `F, H, Q, R` derived in markdown (state the continuous-time white-acceleration assumption behind your `Q`); trajectory plot; position RMSE.

### Phase 3 — GPS + IMU EKF (30%)

State `[x, y, θ, v]`. **Predict** with the IMU as a control input `u = [a, ω]` through the unicycle model; **update** with GPS position.

1. Derive `F = ∂f/∂x` and `G = ∂f/∂u` analytically; build `Q = G · diag(σ_a², σ_ω²) · Gᵀ` from `params`.
2. Verify `F` and `G` against central finite differences (max abs error < 1e-6).
3. Initialize from the first GPS fix with `θ` unknown: `P₀ = diag(4, 4, π², 0.25)`. Show how fast the heading converges and explain *what makes θ observable* when GPS only measures position.
4. Consistency: compute the NIS `yᵀS⁻¹y` at every GPS update and the fraction below the χ²₂ 95% bound (5.99).

**Deliverables**: written Jacobians; Jacobian check; trajectory plot (truth / linear KF / EKF); heading error vs time; NIS plot with the 5.99 line.

### Phase 4 — Q/R sensitivity (15%)

Sweep `q_scale, r_scale ∈ {0.1, 0.3, 1, 3, 10}` multiplying your EKF's `Q` and `R`.

**Deliverables**: 5×5 RMSE heatmap. Answer: (a) Is the RMSE-optimal `q_scale` equal to 1? Explain the answer using the unmodeled IMU bias. (b) What does the filter do as `R → 0` and as `Q → 0`, and why is each dangerous? (c) Does the NIS fraction agree with the RMSE about which setting is "right"?

### Phase 5 — GPS outage and integrity (25%)

Drop all GPS fixes for `30 s ≤ t < 45 s` (this window contains the sharp right turn and the start of the jog — on purpose).

1. Plot the estimate with a ±2σ position band; shade the outage.
2. Integrity monitor: flag every step where `σ_pos = √(P[0,0] + P[1,1]) > 3 m`.
3. Table: position error and `σ_pos` at outage start (30 s), outage end (45 s), and 10 s after (55 s).

**Before running, predict** the shape of `σ_pos(t)` during the outage (linear? quadratic? why?) and check.

---

## Acceptance (seed = 0)

Reference values from a straightforward implementation are given in brackets so you know what "working" looks like.

| # | Criterion | Bar |
|---|---|---|
| 1 | Dead reckoning final error reported and explained | — [≈ 30 m] |
| 2 | Linear KF RMSE **below raw GPS RMSE** (a filter must beat the sensor it filters) | yes [2.4 m vs 2.9 m] |
| 3 | EKF Jacobians match finite differences | max error < 1e-6 |
| 4 | EKF RMSE ≤ 0.9 × linear-KF RMSE **and** ≤ 0.7 × raw-GPS RMSE | yes [1.7 m] |
| 5 | NIS below 5.99 at ≥ 90% of GPS updates | yes [≈ 97%] |
| 6 | Outage: `σ_pos` at 45 s ≥ 2× its value at 30 s; true error at 45 s inside 3σ; `σ_pos` back below 1.5 m by 55 s | yes [1.2 → 3.9 → 1.2 m] |
| 7 | Phase 4 heatmap + written answers (a)–(c) | — |

`FINAL_ASSESSMENT.md` Part B, Track B reuses rows 4 and 5.

---

## Submission checklist

- [ ] One notebook, phases in order, all plots with units and legends
- [ ] Every derivation (F, G, H, Q, R) written in markdown, not just code
- [ ] Results table at the end: method × {RMSE, final error, NIS fraction}
- [ ] Bonus (+15): add the gyro bias to the state (`[x, y, θ, v, b_ω]`) and show criterion 4 improves; or run on real phone data (phyphox / Sensor Logger), handling gravity and axis alignment
