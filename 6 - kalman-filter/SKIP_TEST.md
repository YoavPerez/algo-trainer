# Module 6 Skip Test — Kalman Filter

Two parts: **Core** (NB01–03) and **Track B** (NB04–06). Take the matching part **before** those notebooks: closed-book. Assumes Modules 1–5.

**Skipping does not skip the project**: the Track B project is still required for Track B.

---

## Part 1 — Core concepts (NB01–03)

**Q1** *(NB01)* The Bayes filter alternates two steps. Name them, say what each does to the belief, and explain *why* one always grows uncertainty and the other shrinks it.

<details><summary>Must contain</summary>Predict (motion model) and update (measurement). Predict pushes the belief through uncertain dynamics → adds process noise → spreads. Update multiplies by the measurement likelihood → combines information → narrows (never widens, in the Gaussian case).</details>

**Q2** *(NB01–02)* Why does the Kalman filter use Gaussians, and in what precise sense is it "optimal"? What breaks that optimality in practice?

<details><summary>Must contain</summary>Gaussians stay Gaussian under linear maps and Bayesian products, so the belief is captured exactly by mean and covariance — the recursion is closed-form. Optimal (minimum mean-squared error, exact posterior) for linear dynamics + linear measurements + Gaussian noise with correct Q, R. Broken by nonlinearity, non-Gaussian noise/outliers, wrong Q/R, unmodeled biases.</details>

**Q3** *(NB02)* The Kalman gain is often described as a "trust ratio". Between what? What happens to the estimate if `Q` is set far too small, or `R` far too small?

<details><summary>Must contain</summary>Between the prediction's uncertainty and the measurement's uncertainty. Q too small → filter overtrusts its model, lags real maneuvers, may diverge (smug). R too small → follows every noisy measurement, little smoothing.</details>

**Q4** *(NB02)* What is the innovation, what should it look like if the filter is healthy, and how would you use it to catch a bad measurement?

<details><summary>Must contain</summary>Innovation = measurement − predicted measurement, with predicted covariance S. Healthy: zero-mean, white, consistent with S (NIS ~ χ²). Gate: reject a measurement whose `yᵀS⁻¹y` exceeds a χ² threshold.</details>

**Q5** *(NB03)* What exactly is linearized in the EKF, around which point, and give two situations where that approximation fails?

<details><summary>Must contain</summary>The motion and measurement models, via Jacobians at the current estimate (predicted state for H). Fails when the model is strongly nonlinear over the uncertainty region (e.g., large heading uncertainty, range-bearing at close range) or when the estimate is far from the truth (bad linearization point) → overconfident, can diverge.</details>

**Q6** *(NB01, NB03)* Show the connection to Module 3: the KF update is the solution of what least-squares problem?

<details><summary>Must contain</summary>One weighted LS problem with two "measurements": the prior (predicted state, weight P⁻¹) and the sensor (weight R⁻¹). Its closed-form solution is the KF update; for the EKF it is a single Gauss-Newton step.</details>

## Part 2 — Core code (from memory, ≤ 30 min)

Implement `kf_step(x, P, F, Q, H, R, z)` (one predict + one update) and `ekf_range_update(x, P, z, R, landmark)` (update a 2D position state `[x, y]` with a range measurement to a known landmark; derive the Jacobian yourself).

```python
import numpy as np
# KF: closed-form 1D case
x1, P1 = kf_step(np.array([0.]), np.eye(1), np.eye(1), np.eye(1), np.eye(1), 2 * np.eye(1), np.array([2.]))
assert np.allclose(x1, [1.]) and np.allclose(P1, [[1.]])   # predicted P = 2; gain = 2/(2+2)

# EKF range update: measuring the distance to a landmark straight east only fixes x
x, P = np.array([0., 0.]), np.eye(2)
x2, P2 = ekf_range_update(x, P, z=np.array([10.5]), R=np.array([[0.01]]), landmark=np.array([10., 0.]))
assert x2[0] < -0.3 and abs(x2[1]) < 1e-12, "range to an eastern landmark should move x (west), not y"
assert P2[0, 0] < 0.02 and abs(P2[1, 1] - 1) < 1e-12, "only the x-uncertainty should shrink"
print("Module 6 skip test (core): code PASS")
```

---

## Part 3 — Track B concepts (NB04–06)

**Q7** *(NB04)* The UKF avoids Jacobians. How does it propagate a Gaussian through a nonlinear function instead, and what problem does it still share with the EKF?

<details><summary>Must contain</summary>It pushes a small, deterministic set of sigma points (mean ± scaled covariance square-root columns) through the nonlinear function and re-fits a mean and covariance. Still represents the belief as a single Gaussian — fails for multimodal beliefs or heavy-tailed noise.</details>

**Q8** *(NB05)* A fast sensor (IMU) and a slow, absolute sensor (GPS): which drives prediction, which drives update, and why is that division natural?

<details><summary>Must contain</summary>The high-rate, relative sensor (IMU) drives the prediction (motion model with IMU as input); the low-rate absolute sensor (GPS) corrects via updates and bounds the drift. Relative sensors are smooth but drift; absolute sensors are noisy but don't drift — complementary errors.</details>

**Q9** *(NB06)* When is a particle filter worth its cost, and what problem does resampling solve (and create)?

<details><summary>Must contain</summary>When the belief is multimodal or strongly non-Gaussian (global localization, ambiguous symmetric environments), in low dimensions. Resampling fights weight degeneracy (few particles carrying all the weight) but causes sample impoverishment (loss of diversity) — mitigate with low-variance resampling, resampling only when N_eff is low, roughening.</details>

---

## Decision

| Result | What to do |
|---|---|
| Core Q1–Q6 **and** Part 2 pass | Skip NB01–03 — the core is done; pick your tracks. |
| Core: missed 1–2 | Do only the notebooks named next to them. |
| Track B Q7–Q9 pass | Skip NB04–06; go straight to the Track B project. |
| Otherwise | Do the notebooks. |
