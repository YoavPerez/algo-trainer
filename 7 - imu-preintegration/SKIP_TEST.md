# Module 7 Skip Test — Inertial Navigation & IMU Preintegration (Track C)

**Purpose**: decide whether you can skip this track's notebooks. Take it **before** NB01: closed-book, ~45 min. Assumes the core (Modules 1–6); Track B recommended.

**Skipping does not skip the gate or the project**: `CHECKPOINT.md` and the KITTI preintegration project are still required for Track C.

---

## Part 1 — Concepts

**Q1** *(NB01)* What does an accelerometer actually measure, in which frame, and why does a 1° error in your estimated tilt turn into a large position error within seconds?

<details><summary>Must contain</summary>Specific force = acceleration minus gravity, in the body frame (plus bias and noise). To get motion you rotate into the world frame and add gravity back; a tilt error leaks a component of the 9.81 m/s² gravity vector into horizontal acceleration (~0.17 m/s² per degree), which integrates twice into position.</details>

**Q2** *(NB01)* A constant accelerometer bias gives position error growing like t². A constant gyro bias does something worse. What, and why?

<details><summary>Must contain</summary>Gyro bias → heading/tilt error growing linearly in t → leaks gravity into acceleration growing linearly → position error ~ t³. That is why gyro bias estimation matters so much.</details>

**Q3** *(NB02)* What does an Allan deviation plot show that a single "noise standard deviation" cannot? What do you read off it?

<details><summary>Must contain</summary>How noise behaves at different averaging times — it separates white noise (decreases with averaging, slope −½) from bias random walk / drift (increases with averaging, slope +½) and bias instability (the flat bottom). You read the white-noise density and bias random-walk coefficients for the filter's Q.</details>

**Q4** *(NB03)* Name two distinct ways that "just add up ω·dt and a·dt" goes wrong on a real IMU.

<details><summary>Must contain</summary>(1) Rotation integrated additively (adding rotation vectors / R + ΔR) leaves SO(3) and is wrong for non-commuting rotations — must compose with exp. (2) Acceleration must be rotated into the world frame with the *current* orientation and gravity compensated — using the wrong frame or forgetting gravity is catastrophic. (Also: bias ignored → drift.)</details>

**Q5** *(NB04)* The core idea of preintegration: what is integrated, in which frame, and why does that make it reusable when an optimizer changes the state estimate at the start of the interval?

<details><summary>Must contain</summary>The relative motion (ΔR, Δv, Δp) between two keyframes is integrated in the body frame of the first keyframe, with gravity and initial velocity factored out. It doesn't depend on the absolute starting state, so when the optimizer moves R_i, v_i, p_i you don't re-integrate hundreds of IMU samples.</details>

**Q6** *(NB05–06)* Preintegration also carries a covariance and bias Jacobians. What problem does each of those solve?

<details><summary>Must contain</summary>Covariance: how much to trust this IMU factor relative to other factors (its weight in the LS problem), propagated from IMU noise. Bias Jacobians: when the bias estimate changes slightly, correct ΔR, Δv, Δp to first order instead of re-integrating.</details>

---

## Part 2 — Prove it in code (from memory, ≤ 30 min)

Implement `preintegrate(gyro, acc, dt)` — returns `(dR, dv, dp)` in the frame of the first sample, gravity **not** included, rotation integrated with your `exp_so3` from Module 5.

```python
import numpy as np
N, dt = 200, 0.01
# 1) pure rotation at constant rate: dR must equal exp(ω T), and nothing else moves
w = np.array([0.3, -0.2, 0.5])
dR, dv, dp = preintegrate(np.tile(w, (N, 1)), np.zeros((N, 3)), dt)
assert np.allclose(dR, exp_so3(w * N * dt), atol=1e-10) and np.allclose(dv, 0) and np.allclose(dp, 0)

# 2) pure constant acceleration, no rotation: Δv = aT, Δp = ½aT²  (up to the discretization you chose)
a = np.array([1.0, 0.0, -0.5])
dR, dv, dp = preintegrate(np.zeros((N, 3)), np.tile(a, (N, 1)), dt)
T = N * dt
assert np.allclose(dv, a * T, atol=1e-9) and np.allclose(dp, 0.5 * a * T**2, atol=1e-2)

# 3) rotating while accelerating along body x: Δv is NOT a·T — it must curve
dR, dv, dp = preintegrate(np.tile([0, 0, 1.0], (N, 1)), np.tile([1.0, 0, 0], (N, 1)), dt)
assert np.allclose(dv, [np.sin(T), 1 - np.cos(T), 0], atol=2e-2)
print("Module 7 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q6 **and** Part 2 pass | Skip the notebooks; pass `CHECKPOINT.md`; go to the project. |
| Missed 1–2 | Do only the notebooks named next to them. |
| Otherwise | Start at NB01. |
