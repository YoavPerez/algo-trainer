# Module 2 Self-Test — Statistics for AI

Take this **after finishing the notebooks, before the project**. Closed-book. Passing bar: 7/8.

---

**Q1.** A fair six-sided die: compute `E[X]` and `Var[X]`.

<details><summary>Solution</summary>

`E[X] = 3.5`. `E[X²] = (1+4+9+16+25+36)/6 = 91/6`. `Var = 91/6 − 3.5² = 91/6 − 49/4 = 35/12 ≈ 2.92`.
</details>

**Q2.** Heights are `N(μ = 175, σ = 7)` cm. Roughly what fraction lies in [161, 189]? What theorem justifies Gaussians appearing everywhere in sensor noise?

<details><summary>Solution</summary>

[161, 189] = μ ± 2σ → ≈ 95.4%. The Central Limit Theorem: the sum of many small independent disturbances tends to a Gaussian regardless of each one's distribution — which is what sensor noise usually is.
</details>

**Q3.** `f(x, y) = x²y + e^{xy}`. Compute `∇f`. Then, for `g(t) = f(t, t²)`, compute `dg/dt` using the chain rule (no substitution first).

<details><summary>Solution</summary>

`∇f = (2xy + y·e^{xy}, x² + x·e^{xy})`. Chain rule: `dg/dt = ∂f/∂x · 1 + ∂f/∂y · 2t = (2t·t² + t²e^{t³}) + (t² + t·e^{t³})·2t = 2t³ + t²e^{t³} + 2t³ + 2t²e^{t³} = 4t³ + 3t²e^{t³}`. This inner/outer structure is exactly backpropagation (Module 10).
</details>

**Q4.** Given i.i.d. samples `x₁…xₙ ~ N(μ, σ²)` with σ known, show in 3 lines that the MLE of μ is the sample mean.

<details><summary>Solution</summary>

Log-likelihood: `ℓ(μ) = −Σᵢ (xᵢ − μ)² / 2σ² + const`. Maximizing ℓ = minimizing `Σᵢ (xᵢ − μ)²` — least squares! Set derivative to zero: `Σᵢ (xᵢ − μ) = 0` → `μ̂ = (1/n) Σ xᵢ`. Takeaway: **MLE under Gaussian noise ⇔ least squares** — the bridge to Module 3.
</details>

**Q5.** Define bias and variance of an estimator. Give one example each of a high-bias/low-variance and a low-bias/high-variance model, and say which error term more training data fixes.

<details><summary>Solution</summary>

Bias = `E[θ̂] − θ` (systematic error); variance = `E[(θ̂ − E[θ̂])²]` (sensitivity to the sample). High-bias/low-variance: fitting a line to a curve. Low-bias/high-variance: a deep tree / high-degree polynomial. More data reduces **variance**, not bias — a wrong model class stays wrong.
</details>

**Q6.** A 2D covariance matrix is `Σ = [[4, 1.9], [1.9, 1]]`. What does the off-diagonal term mean? What are the axes and axis lengths of the 1σ uncertainty ellipse (describe, don't compute exactly)?

<details><summary>Solution</summary>

Off-diagonal 1.9 > 0: the two variables are positively correlated — knowing one shifts your belief about the other. The ellipse axes are the **eigenvectors** of Σ; the axis half-lengths are `√λᵢ`. (Numerically λ ≈ 4.93 and 0.07 — long thin ellipse tilted toward the first axis.) This picture — mean + covariance ellipse — is the entire state of a Kalman filter (Module 6).
</details>

**Q7.** Why is ridge regression (L2 penalty) equivalent to MAP estimation with a Gaussian prior on the weights? One-line derivation.

<details><summary>Solution</summary>

MAP maximizes `log p(z|w) + log p(w)`. Gaussian likelihood gives the squared-error term; a prior `w ~ N(0, τ²I)` gives `log p(w) = −‖w‖²/2τ² + const` — the L2 penalty with `λ = σ²/τ²`. **Regularizers are priors in disguise.** (Same logic: the prior factor in Module 9's factor graphs.)
</details>

**Q8.** Sensor A measures a length as 10.2 with σ = 0.1; sensor B measures 10.8 with σ = 0.3. Fuse them optimally. Which sensor dominates and why?

<details><summary>Solution</summary>

Inverse-variance weighting: `x̂ = (10.2/0.01 + 10.8/0.09) / (1/0.01 + 1/0.09) = (1020 + 120) / (100 + 11.1) ≈ 10.26`, with fused variance `1/(100 + 11.1) ≈ 0.009` (σ ≈ 0.095 — better than either). Sensor A dominates 9:1 because weights are `1/σ²`. This tiny formula **is** the Kalman update (Module 6) and the `Σ⁻¹` weighting in the course's One Equation.
</details>
