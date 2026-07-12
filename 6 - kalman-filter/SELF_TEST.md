# Module 6 Self-Test — Kalman Filter

Two parts: **Part 1 after NB01–03** (core — the end of Phase 1). **Part 2 after NB04–06** (Track B). Closed-book. Passing bar: 5/6 and 2/3.

---

## Part 1 — Core (NB01–03)

**Q1.** In the predict/update cycle, which step increases the covariance and which decreases it? Why, in information terms?

<details><summary>Solution</summary>

Predict increases it (`P⁻ = FPFᵀ + Q`): propagating through uncertain dynamics adds process noise — you *lose* information. Update decreases it: a measurement *adds* information. A filter whose covariance only shrinks (no Q) becomes overconfident and eventually ignores measurements — a classic tuning failure.
</details>

**Q2.** 1D filter: prior `x = 0` with variance `P = 4`; measurement `z = 2` with `R = 1` (H = 1). Compute gain, posterior mean, and posterior variance by hand.

<details><summary>Solution</summary>

`K = P/(P + R) = 4/5 = 0.8`. `x⁺ = 0 + 0.8·(2 − 0) = 1.6`. `P⁺ = (1 − K)P = 0.8`. Note `P⁺ < min(P, R)`: fusing always helps. And this is exactly Module 2's inverse-variance fusion — the KF update *is* weighted least squares with the prior as one "measurement".
</details>

**Q3.** What do the limits `R → 0` and `R → ∞` do to the Kalman gain and the update? What about `Q` too large / too small?

<details><summary>Solution</summary>

`R → 0`: `K → 1` (in 1D) — trust the measurement completely. `R → ∞`: `K → 0` — ignore it. `Q` too large: filter forgets its model, output tracks raw measurement noise. `Q` too small: filter overtrusts the model, lags or diverges from reality and rejects good measurements. Tuning = telling the filter the truth about both noises.
</details>

**Q4.** Exactly where do the two Jacobians enter the EKF, and what do `F` and `H` become?

<details><summary>Solution</summary>

Mean propagation uses the **nonlinear** functions: `x⁻ = f(x)`, innovation `y = z − h(x⁻)`. Covariances use linearizations at the current estimate: `F = ∂f/∂x|x̂`, `H = ∂h/∂x|x̂⁻` in `P⁻ = FPFᵀ + Q` and `K = P⁻Hᵀ(HP⁻Hᵀ + R)⁻¹`. Bug pattern: using `Fx` for the mean, or evaluating Jacobians at the wrong point.
</details>

**Q5.** Your state includes an orientation. Why is keeping a covariance over the 9 entries of `R` (or 4 of a quaternion) wrong, and what is the correct structure?

<details><summary>Solution</summary>

Those parameterizations are constrained (orthogonality / unit norm) — the noise has fewer DoF than the parameters, so the covariance is singular and updates push the state off the manifold. Correct: **error-state** formulation — covariance over the 3-vector `δφ` in the tangent space, mean updated as `R ← R·exp(δφ)` (Module 5). This is how every VIO/SLAM filter works, and the 15-state error-state EKF of Modules 7–8.
</details>

**Q6.** What is the innovation covariance `S = HP⁻Hᵀ + R` used for besides computing the gain? Give the standard outlier test.

<details><summary>Solution</summary>

It predicts how big innovations *should* be. Gating: reject a measurement if the Mahalanobis distance `yᵀS⁻¹y` exceeds a χ² threshold (e.g., 9.21 for 2 DoF at 99%). Also the consistency diagnostic: ~95% of innovations should lie within ±2√S — if not, your Q/R are lies (this check is criterion B-2 in the final assessment).
</details>

## Part 2 — Track B (NB04–06)

**Q7.** The UKF propagates 2n+1 sigma points instead of linearizing. When does this beat the EKF, and what does it *not* fix?

<details><summary>Solution</summary>

Sigma points capture the mean and covariance of the *nonlinearly transformed* distribution to 2nd order (vs EKF's 1st), with no analytic Jacobians — wins when dynamics/measurements are strongly curved over the covariance's extent (range-bearing at close range, large heading uncertainty). It does not fix: non-Gaussian/multimodal posteriors, wrong noise models, or unobservability.
</details>

**Q8.** GPS gives position at 1 Hz; IMU gives acceleration at 100 Hz. Sketch the standard fusion architecture in a KF (what predicts, what updates, and what must be in the state).

<details><summary>Solution</summary>

IMU drives **predict** at 100 Hz (acceleration as control input, integrated to velocity and position); GPS drives **update** at 1 Hz. Between fixes the covariance grows; each fix snaps it down. The state must include IMU **biases** (they're slowly varying, not white) — omit them and the residual bias integrates into unbounded drift the filter can't explain. (Module 7 NB01 formalizes this.)
</details>

**Q9.** Why does a particle filter need resampling, and what problem does resampling itself introduce? Name the standard mitigations.

<details><summary>Solution</summary>

Without it, weight degeneracy: after a few updates one particle carries ~all the weight and the rest are wasted computation. Resampling kills low-weight particles and duplicates high-weight ones — but introduces **sample impoverishment** (diversity loss). Mitigations: resample only when effective sample size `N_eff = 1/Σwᵢ²` drops below ~N/2, low-variance/systematic resampling, roughening/jitter. Compute weights in log-space to avoid underflow.
</details>
