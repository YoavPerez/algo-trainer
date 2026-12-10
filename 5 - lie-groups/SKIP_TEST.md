# Module 5 Skip Test — Lie Groups

Two parts: **Core** (NB01–05) and **Track A** (NB06–07). Take the matching part **before** those notebooks: closed-book. Assumes Modules 1–4.

**Skipping does not skip the gate**: `CHECKPOINT.md` is still required before Module 6, and the Track A projects are still required for Track A.

---

## Part 1 — Core concepts (NB01–05)

**Q1** *(NB01)* Euler angles, quaternions, rotation matrices: for each, name one thing it is good at and one way it bites you.

<details><summary>Must contain</summary>Euler: intuitive / minimal, but gimbal lock (singularities) and order conventions. Quaternion: compact, no singularities, cheap to compose and normalize, but double cover (q and −q) and less intuitive. Matrix: direct to apply and compose, but 9 numbers with 6 constraints that drift numerically (re-orthonormalize). None of them is a vector space you can add in.</details>

**Q2** *(NB02)* What is the tangent space `so(3)` at a rotation and what does the exponential map do, conceptually? Why is `R ← R · exp(δ^)` the right way to apply a small correction?

<details><summary>Must contain</summary>`so(3)` = the 3-D vector space of infinitesimal rotations (axis × angle, as skew-symmetric matrices). `exp` turns a tangent vector into an actual rotation by "flowing" along it. `R·exp(δ)` always stays a rotation and makes δ a small, unconstrained 3-vector — so optimizers and filters can work with ordinary vectors locally.</details>

**Q3** *(NB02)* Why do `exp` and `log` need special handling near angle 0 and near angle π? (Conceptually — no formulas needed.)

<details><summary>Must contain</summary>Near 0: closed-form expressions divide by θ (0/0) — use Taylor expansions. Near π: the rotation axis is ambiguous up to sign and `log` formulas based on `sin θ` lose precision — extract the axis another way (e.g., from `R + I`).</details>

**Q4** *(NB03)* In SE(3) the exponential of a twist `(ρ, φ)` doesn't put `ρ` straight into the translation. Why not, physically?

<details><summary>Must contain</summary>A twist describes motion at constant linear and angular velocity simultaneously (a screw motion): while translating you are also rotating, so the path curves. The `V(φ)` matrix integrates the translation along that curving path.</details>

**Q5** *(NB04)* Left vs right perturbation (`exp(δ)·R` vs `R·exp(δ)`): what physical difference is there in where δ is expressed? Why does it matter which one your Jacobians assume?

<details><summary>Must contain</summary>Left: δ in the world/global frame; right: δ in the body/local frame. Jacobians, covariances and updates must all use the same convention — mixing them gives a wrong (frame-rotated) correction, a classic silent bug. The adjoint converts between them.</details>

**Q6** *(NB05)* What changes in Gauss-Newton when the unknown is a rotation or pose instead of a vector? What stays exactly the same?

<details><summary>Must contain</summary>Same: linearize residuals, solve `JᵀJ δ = −Jᵀr`. Different: δ is a tangent-space perturbation, Jacobians are taken w.r.t. δ, and the update is applied by `exp` (retraction) instead of `+`. "Optimize the error, not the state."</details>

## Part 2 — Core code (from memory, ≤ 30 min)

Implement `hat`, `exp_so3`, `log_so3` (with small-angle branches), and `align_rotation(P, Q, iters)` — Gauss-Newton over `R ∈ SO(3)` minimizing `Σ‖R pᵢ − qᵢ‖²`, with **right-perturbation** updates `R ← R·exp(δ)`. No SVD shortcut.

```python
import numpy as np
rng = np.random.default_rng(0)
for _ in range(50):
    axis = rng.normal(size=3); phi = axis / np.linalg.norm(axis) * rng.uniform(1e-9, 3.0)   # angle < π
    R = exp_so3(phi)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
    assert np.linalg.norm(log_so3(R) - phi) < 1e-9

R_true = exp_so3(np.array([0.4, -0.9, 1.3]))
P = rng.normal(size=(30, 3)); Q = P @ R_true.T + rng.normal(0, 1e-3, (30, 3))
R_est = align_rotation(P, Q, iters=15)          # start from identity inside your function
assert np.linalg.norm(log_so3(R_est.T @ R_true)) < 5e-3
print("Module 5 skip test (core): code PASS")
```

---

## Part 3 — Track A concepts (NB06–07)

**Q7** *(NB06)* PnP: what is known, what is estimated, and why is it the workhorse of tracking after initialization (versus re-estimating an essential matrix every frame)?

<details><summary>Must contain</summary>Known: 3D points (map) + their 2D observations + intrinsics; estimated: the camera pose (6 DoF). It uses the existing map, so the pose comes out in the map's (consistent, metric-if-map-is) scale — no new scale ambiguity per frame, needs few points, and is robust with RANSAC.</details>

**Q8** *(NB07)* Bundle adjustment: what is jointly optimized, why is the problem sparse, and what does that sparsity let you do?

<details><summary>Must contain</summary>All camera poses and all 3D points, minimizing total reprojection error. Each observation involves one camera and one point, so the Jacobian/normal matrix is block-sparse. The Schur complement eliminates points to get a small camera-only system → large problems become tractable.</details>

---

## Decision

| Result | What to do |
|---|---|
| Core Q1–Q6 **and** Part 2 pass | Skip NB01–05; pass `CHECKPOINT.md`; go to Module 6. |
| Core: missed 1–2 | Do only the notebooks named next to them, then `CHECKPOINT.md`. |
| Track A Q7–Q8 pass | Skip NB06–07; go straight to the Track A projects (`project/`, `project-vo/`). |
| Otherwise | Do the notebooks. |
