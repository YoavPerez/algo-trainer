# Module 5 Self-Test — Lie Groups

Two parts: **Part 1 after NB01–05** (core — take before Module 6). **Part 2 after NB06–07** (Track A). Closed-book. Passing bar: 6/7 and 2/2.

---

## Part 1 — Core (NB01–05)

**Q1.** What is gimbal lock, at which configuration does it occur for ZYX Euler angles, and what is lost there?

<details><summary>Solution</summary>

At pitch = ±90°, the first and third rotation axes align — two of the three angles produce the same motion. One rotational DoF is lost, and near it the angle representation (and any Jacobian in it) blows up. This is a flaw of the *chart*, not of rotations — the motivation for working on the manifold directly.
</details>

**Q2.** Why is `exp_so3(φ)` guaranteed to be a valid rotation for **any** 3-vector φ, while `I + hat(φ)` is not? What does that buy an optimizer or a filter?

<details><summary>Solution</summary>

`exp` of a skew-symmetric matrix is always orthogonal with det +1 — it follows the curved manifold exactly; `I + hat(φ)` is only its first-order (tangent) approximation and drifts off the manifold (not orthogonal) for anything but tiny φ. So the optimizer/filter can treat φ as an ordinary unconstrained vector, take any step, and still land on a valid rotation — no constraints, no re-orthonormalization.
</details>

**Q3.** Which two special cases must `exp_so3` and `log_so3` handle to be numerically safe, and how?

<details><summary>Solution</summary>

θ → 0: `sin θ/θ` and `(1 − cos θ)/θ²` are 0/0 — use Taylor limits (`1` and `1/2`) below a threshold (~1e-7). θ → π: `log` denominator `2 sin θ → 0` and the trace formula loses the axis sign — recover the axis from the symmetric part `(R + Rᵀ)/2` or the largest diagonal element. Also clip `(trace−1)/2` into `[−1, 1]` before `arccos`.
</details>

**Q4.** Why is `R_new = R_old + δ` wrong? Write the correct right-perturbation update and state what space `δ` lives in.

<details><summary>Solution</summary>

The sum of two rotation matrices is not a rotation (orthogonality is not closed under addition) — after one step you're off the manifold. Correct: `R_new = R_old · exp_so3(δ)` with `δ ∈ ℝ³ ≅ 𝔰𝔬(3)`, the tangent space at `R_old` (right perturbation = δ expressed in the body frame; left = world frame — pick one and stay consistent).
</details>

**Q5.** What problem does the right Jacobian `Jr(φ)` solve? Give its defining first-order relation and one place it appears later in the course.

<details><summary>Solution</summary>

It relates additive changes in the tangent vector to multiplicative changes on the group: `exp(φ + δ) ≈ exp(φ) · exp(Jr(φ) δ)`. Without it, you cannot push covariances or gradients through `exp`. Appears in: EKF on manifolds (Module 6), preintegration covariance propagation and bias Jacobians (Module 7), NDT/GICP Jacobians (Module 8).
</details>

**Q6.** In SE(3), `exp` of a twist `ξ = (ρ, φ)` gives `T = [[R, Vρ], [0, 1]]`. Why does the translation get multiplied by a matrix `V` instead of being copied straight in?

<details><summary>Solution</summary>

The exponential is the flow of a *constant twist* — a screw motion. While rotating, the translation direction rotates too, so the net displacement is the integral `V = ∫₀¹ exp(t·hat(φ)) dt`, not just `ρ`. For `φ = 0`, `V = I` and translation passes through unchanged. Forgetting `V` is the classic SE(3) implementation bug — your checkpoint round-trip test catches it.
</details>

**Q7.** Write the Gauss-Newton loop for minimizing `Σᵢ ‖R pᵢ − qᵢ‖²` over `R ∈ SO(3)` — state variable, residual Jacobian w.r.t. the perturbation, and update. (Structure, not full derivation.)

<details><summary>Solution</summary>

Parameterize locally: `R(δ) = R̂ · exp(δ)`. Residual `rᵢ = R̂ exp(δ) pᵢ − qᵢ`; at `δ = 0`, `∂rᵢ/∂δ = −R̂ · hat(pᵢ)`. Solve `(ΣJᵢᵀJᵢ) δ = −ΣJᵢᵀrᵢ`, update `R̂ ← R̂ exp(δ)`, repeat. State stays on the manifold; δ is always small and lives in ℝ³. This exact pattern scales to ICP, PnP, BA, NDT — only the residual changes.
</details>

## Part 2 — Track A (NB06–07)

**Q8.** PnP: what are the inputs and the output? Write the residual being minimized and its dimensions for n points.

<details><summary>Solution</summary>

Inputs: n 3D world points `Xᵢ`, their 2D pixel observations `uᵢ`, intrinsics `K`. Output: camera pose `T ∈ SE(3)`. Residual: `rᵢ = π(K, T, Xᵢ) − uᵢ ∈ ℝ²` (reprojection error), stacked `2n`-vector, minimized by GN/LM over the 6-DoF tangent space. Minimal case: 3 points (P3P, up to 4 solutions — disambiguate with a 4th point or RANSAC consensus).
</details>

**Q9.** Bundle adjustment jointly optimizes m poses and n landmarks. Why is the normal matrix sparse, and what does the Schur complement exploit?

<details><summary>Solution</summary>

Each reprojection residual touches exactly **one pose and one landmark**, so `JᵀJ` is block-sparse: pose-pose and landmark-landmark blocks are (block-)diagonal except through shared observations. The landmark-landmark block is block-diagonal (3×3 per point) → invert it cheaply and eliminate all landmarks (Schur complement), leaving a small m×m pose system. This is why BA with 10k points is tractable — and the same trick is marginalization in Module 9.
</details>
