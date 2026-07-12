# Module 3 Self-Test — Least Squares

Take this **after finishing the notebooks, before the camera-calibration project**. Closed-book. Passing bar: 7/8.

---

**Q1.** Fit `y = c` (a constant) to data `y = [1, 2, 6]` by least squares using the normal equations `AᵀA x = Aᵀb`. What is `A` here?

<details><summary>Solution</summary>

`A = [1, 1, 1]ᵀ` (3×1). `AᵀA = 3`, `Aᵀb = 9` → `c = 3` — the mean. Least squares with a constant model *is* averaging; every fancier solver in this course is a generalization of this.
</details>

**Q2.** When is `AᵀA` invertible? What goes wrong in practice even when it is, and what should you use instead of forming `AᵀA` explicitly?

<details><summary>Solution</summary>

Invertible ⇔ `A` has full column rank (columns independent). In practice `cond(AᵀA) = cond(A)²` — squaring the condition number destroys precision for ill-conditioned problems. Use QR or SVD (`np.linalg.lstsq`), which work on `A` directly.
</details>

**Q3.** For the model `y = a·e^{bt}` with residual `rᵢ = a·e^{btᵢ} − yᵢ`, write the i-th row of the Jacobian `J = ∂r/∂(a, b)`.

<details><summary>Solution</summary>

`Jᵢ = [e^{btᵢ}, a·tᵢ·e^{btᵢ}]`. Sanity habit: check each entry's units, and verify numerically with finite differences before trusting any hand-derived Jacobian.
</details>

**Q4.** Write the Gauss-Newton step. Where exactly does it come from (one sentence), and name the two assumptions that make it valid.

<details><summary>Solution</summary>

Solve `(JᵀJ) δ = −Jᵀr`, update `x ← x + δ`. It comes from linearizing the residual `r(x + δ) ≈ r + Jδ` and solving the resulting *linear* least-squares problem exactly. Assumptions: the linearization is good near the current estimate (small steps / mild nonlinearity), and `JᵀJ` approximates the Hessian well (small residuals). Violate them → divergence.
</details>

**Q5.** Levenberg-Marquardt replaces `JᵀJ` with `JᵀJ + λI`. Explain the two limiting behaviors and the standard λ update policy.

<details><summary>Solution</summary>

λ → 0: pure Gauss-Newton (fast near the solution). λ large: `δ ≈ −(1/λ)Jᵀr` — a short gradient-descent step (safe far away). Policy: if the step decreases the cost, accept it and shrink λ (e.g., ÷10); if not, reject and grow λ (×10). LM is GN with a trust region dial.
</details>

**Q6.** Your data has 10% gross outliers. Why does plain least squares fail badly, and how does the Huber loss fix it? What is the IRLS trick for implementing it with your existing GN solver?

<details><summary>Solution</summary>

Squared loss grows quadratically, so one outlier at distance 100 contributes 10,000× more than an inlier at distance 1 — outliers hijack the fit. Huber is quadratic near zero, **linear** past threshold δ, capping each point's influence. IRLS: at each iteration compute per-residual weights `wᵢ = min(1, δ/|rᵢ|)` and solve the *weighted* least-squares problem — reusing GN unchanged with `J ← WJ, r ← Wr`.
</details>

**Q7.** RANSAC with 50% inliers, a model needing 8 points, target confidence 99%. How many iterations? (Formula, then the number.)

<details><summary>Solution</summary>

`N = log(1 − p) / log(1 − wⁿ)` with `p = 0.99, w = 0.5, n = 8`. `w⁸ = 1/256 ≈ 0.0039` → `N ≈ log(0.01)/log(0.9961) ≈ 1177`. Lesson: iterations explode with model size `n` — use the smallest (minimal) model, and refine with all inliers afterward.
</details>

**Q8.** Your Gauss-Newton loop's cost goes 100 → 40 → 15 → 900. List three plausible causes and one diagnostic for each.

<details><summary>Solution</summary>

1. **Step too large / linearization broke** — check by halving the step (line search) or switching to LM. 2. **Jacobian bug** — compare against finite differences at the last good iterate. 3. **`JᵀJ` near-singular** — check singular values; damp (LM) or remove unobservable parameters. (A fourth classic: sign error, `+Jᵀr` instead of `−Jᵀr` — cost rises immediately.)
</details>
