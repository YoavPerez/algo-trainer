# Module 6 Hints

Stuck ≥ 30 minutes? Open **one** hint level, retry.

---

## NB02 — KF: covariance goes negative / asymmetric / explodes

<details><summary>Hint 1</summary>Print `P − Pᵀ` and the eigenvalues of P each step. Asymmetry appears many steps before the visible blow-up.</details>
<details><summary>Hint 2</summary>Symmetrize after every update: `P = (P + Pᵀ)/2`. Better: use the Joseph form `P = (I−KH)P⁻(I−KH)ᵀ + KRKᵀ` — algebraically identical, numerically stable, keeps P positive semi-definite.</details>
<details><summary>Hint 3</summary>If P still explodes, audit dimensions with assertions on every matrix (`F: n×n, H: m×n, K: n×m`...). NumPy broadcasting will happily "succeed" at a wrong-shaped product and corrupt the filter silently.</details>

## NB02 — Filter runs but estimates are worse than raw measurements

<details><summary>Hint 1</summary>The filter is only as honest as Q and R. Did you set Q = 0 or near it? Then the filter stops listening to measurements after a while (K → 0).</details>
<details><summary>Hint 2</summary>Sanity-tune: R from the sensor datasheet or measured variance of a static log; Q so that predicted motion uncertainty over one step matches how much the true system actually deviates from the model. Then check: ~95% of innovations inside ±2√S.</details>
<details><summary>Hint 3</summary>Cross-check your implementation against `filterpy.kalman.KalmanFilter` on identical inputs — if the numbers differ, it's your code; if they agree and both are bad, it's your model/tuning. That's the division of labor the repo intends for filterpy.</details>

## NB03 — EKF diverges where the linear KF worked

<details><summary>Hint 1</summary>Nine times out of ten: a wrong analytic Jacobian. Finite-difference `f` and `h` at the current state and compare (reuse your Module 5 checker).</details>
<details><summary>Hint 2</summary>Mean and covariance use different objects: mean via the **nonlinear** `f(x)`, `h(x)`; covariance via Jacobians evaluated **at the current estimate** (F at x̂ after update, H at x̂⁻ after predict). Evaluating H at the wrong point is a subtle classic.</details>
<details><summary>Hint 3</summary>If the state has an angle: wrap innovations to [−π, π] (an innovation of 359° is really −1°), and for full rotations use the error-state formulation from NB03/Module 5 — covariance on δφ, mean via `R·exp(δφ)`.</details>

## NB04 — UKF: sigma-point weights look wrong / covariance not PSD

<details><summary>Hint 1</summary>W₀ can legitimately be negative (with the usual α ≈ 1e-3 it is) — that's not the bug. Check instead that all 2n+1 weights sum to 1 for both mean and covariance sets.</details>
<details><summary>Hint 2</summary>The matrix square root must be of **(n+λ)P**, not P — `scipy.linalg.cholesky((n + lam) * P, lower=True)`, using columns of the result. And if Cholesky fails, P already lost PSD upstream (see NB02 hint about Joseph form).</details>

## NB05 — Fusion: adding the second sensor makes things worse

<details><summary>Hint 1</summary>Different rates? Don't force a common rate — run predict at the fast sensor's rate and call update per sensor **whenever its measurement arrives**, each with its own H and R.</details>
<details><summary>Hint 2</summary>Check units and frames: GPS in meters (local ENU — convert from lat/lon first!), IMU in m/s². A frame mismatch shows up exactly as "fusion made it worse".</details>
<details><summary>Hint 3</summary>If the IMU sensor is biased and your state has no bias term, fusion *will* degrade over time — that's physics, not a bug. Add bias states (this is the bridge to Module 7 NB01).</details>

## NB06 — Particle filter collapses or underflows

<details><summary>Hint 1</summary>Compute weights in log-space: accumulate `logw += logpdf(...)`, then normalize with the max-subtraction trick `w = exp(logw − max(logw))` before dividing by the sum.</details>
<details><summary>Hint 2</summary>Resample only when `N_eff = 1/Σw² < N/2`, and use systematic (low-variance) resampling — multinomial resampling at every step is what's killing your diversity.</details>

## Project — Pedestrian tracking + GPS/IMU fusion

**Phase 2: linear KF lags behind the true trajectory, or is worse than raw GPS**
<details><summary>Hint 1</summary>Lag = overtrusting the model. Your Q is too small for how fast a pedestrian actually maneuvers (look at the stop at 25 s and the jog start at 32 s).</details>
<details><summary>Hint 2</summary>Use a physically motivated Q: white-noise-acceleration model with σ_a ≈ 0.3–1 m/s² for a pedestrian, Q built from `[[Δt⁴/4, Δt³/2], [Δt³/2, Δt²]]·σ_a²` per axis.</details>

**Phase 3: heading never converges / EKF diverges in the first seconds**
<details><summary>Hint 1</summary>With θ unknown (P₀ = π²) the first updates are highly nonlinear. Print θ and P[2,2] for the first 10 GPS fixes. While the pedestrian is accelerating from v = 0, is θ observable at all?</details>
<details><summary>Hint 2</summary>Check the sign/placement of the −v·sinθ·dt and v·cosθ·dt entries in F, and that G maps a → v and ω → θ (not the other way round). Finite-difference both before debugging anything else.</details>
<details><summary>Hint 3</summary>Wrap θ to (−π, π] after every predict and update — but only the state, never the covariance.</details>

**Phase 5: GPS outage destroys the estimate**
<details><summary>Hint 1</summary>That's the point of the exercise — watch what P does during the outage. It should grow smoothly, and the first GPS fix afterward should snap the estimate back *without* a discontinuous jump in your plot of ±2σ bounds.</details>
<details><summary>Hint 2</summary>If re-acquisition jumps violently: your P grew too little during the outage (Q again) so the filter overtrusted dead reckoning; or you're not gating — the first fix after an outage can be an outlier (χ² gate on `yᵀS⁻¹y`, NB-level, and criterion B-2 in the final assessment).</details>
