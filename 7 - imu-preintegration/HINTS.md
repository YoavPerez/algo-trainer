# Module 7 Hints

Stuck ≥ 30 minutes? Open **one** hint level, retry. Keep the Forster et al. paper open next to NB04–06 — the notebooks follow its notation.

---

## NB01 — Simulated IMU noise doesn't behave like the datasheet

<details><summary>Hint 1</summary>Units first. Datasheets give noise *density* (e.g., rad/s/√Hz). Per-sample standard deviation at rate 1/Δt is `σ = density / √Δt` — dividing, not multiplying, is correct and surprises everyone.</details>
<details><summary>Hint 2</summary>The bias random walk goes the other way: per-step increment `σ_b·√Δt`. Getting these two √Δt's backwards makes your Allan plot slopes come out mirrored in NB02 — a useful symptom to remember.</details>
<details><summary>Hint 3</summary>Simulate and verify in closed loop: generate 1 h of static data, check the sample variance matches σ², and that `var(bias(t))` grows linearly in t. Don't proceed to NB02 with an unverified simulator — you'd be measuring your own bug.</details>

## NB02 — Allan deviation plot has no clean slopes

<details><summary>Hint 1</summary>Length: you need hours of (simulated) static data for the +1/2 region to appear. Minutes of data only shows the white-noise slope.</details>
<details><summary>Hint 2</summary>Use logarithmically spaced cluster times τ, and stop at τ ≤ T/10 (beyond that, too few clusters — the curve turns to noise and people misread it as structure).</details>
<details><summary>Hint 3</summary>Read coefficients by *fitting* the −1/2 and +1/2 lines in log-log space and evaluating at τ = 1 s and τ = 3 s respectively — don't eyeball single points. Then close the loop: the values you injected in NB01 must come back out (this is criterion C-1 of the final assessment).</details>

## NB03 — Naive vs manifold comparison shows no difference

<details><summary>Hint 1</summary>If both integrators agree, your test motion is too tame. Use fast tumbling (multiple axes, large rates), not a slow single-axis rotation — coaxial rotation vectors *do* add.</details>
<details><summary>Hint 2</summary>Measure the right error: orthogonality drift `‖RᵀR − I‖` and det(R) for the matrix-addition version; geodesic angle `‖log_so3(R_estᵀ R_gt)‖` against ground truth for both. Euclidean matrix norms understate the damage.</details>

## NB04 — ΔR/Δv/Δp don't match ground truth on synthetic data

<details><summary>Hint 1</summary>Test hierarchy: perfect measurements, no noise, no bias, no gravity first. ΔR alone, then Δv, then Δp. Each layer must be exact (~1e-12) before adding the next.</details>
<details><summary>Hint 2</summary>Order matters inside each step: Δv uses the *current* ΔR before you right-multiply the new rotation increment; Δp uses the current Δv. Forster eq. (35–37) fixes the order — follow it literally.</details>
<details><summary>Hint 3</summary>Gravity must NOT be in Δv/Δp (they accumulate bias-corrected *measured* acceleration only — and the accelerometer measures specific force). If your synthetic ground-truth generator and your residual don't handle gravity identically, you'll chase a phantom bug for hours. The residual is where g lives: `r_v = R_iᵀ(v_j − v_i − gΔt) − Δv_ij`.</details>

## NB05 — Preintegration covariance is inconsistent (Monte Carlo disagrees)

<details><summary>Hint 1</summary>Validate by simulation: run the same preintegration 1000× with fresh noise, compare the sample covariance of the error against your propagated Σ. They should match within ~10–20%. This test decides *whether* it's broken before you ask *where*.</details>
<details><summary>Hint 2</summary>Define the rotation error consistently: if Σ is over the right-perturbation `δφ` with `ΔR_true = ΔR_est·exp(δφ)`, your Monte-Carlo error extraction must be `log(ΔR_estᵀ ΔR_true)` — mixing left/right conventions makes the rotation block look ~2× wrong.</details>
<details><summary>Hint 3</summary>Check the A matrix's rotation block uses `exp(ωΔt)ᵀ` (transpose!) and the noise enters through `Jr(ωΔt)·Δt` — the two most-miscopied terms from the paper.</details>

## NB06 — First-order bias correction doesn't match re-integration

<details><summary>Hint 1</summary>The bias Jacobians are *accumulated during* the forward pass, one increment at a time — they cannot be computed afterwards from the final ΔR alone. If your API computes them post-hoc, restructure.</details>
<details><summary>Hint 2</summary>Test with a tiny perturbation first: δb = 1e-5 should match re-integration to ~1e-9 (truly first-order). If tiny works but 0.01 rad/s is off by more than ~1e-3, that's expected linearization error, not a bug — check the *ratio* scales quadratically with δb.</details>

## Project — Preintegration on KITTI raw

**Phase: preintegrated trajectory drifts absurdly fast between GPS fixes**
<details><summary>Hint 1</summary>Frames again: KITTI oxts gives data in a body frame with a specific axis convention, and you need initial orientation (roll/pitch/yaw are provided — use them). Integrating in the wrong frame makes gravity leak sideways: ~5 m of error per second².</details>
<details><summary>Hint 2</summary>Initial velocity matters: between fixes, position error grows as `δv·t`. Take v₀ from the oxts ground truth (or difference consecutive GPS fixes) rather than assuming zero.</details>
<details><summary>Hint 3</summary>Over 1 s segments (10 GPS-Hz), expect meters-level agreement, not centimeters — KITTI's IMU is consumer-grade at 100 Hz. Compare against the *naive* integrator on the same segments: preintegration should win clearly; neither will be perfect. The project asks for the comparison, not perfection.</details>
