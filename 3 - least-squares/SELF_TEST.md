# Module 3 Self-Test — Least Squares

Take this **after finishing the notebooks, before `CHECKPOINT.md`**. Closed-book. Passing bar: 7/8.

---

**Q1.** Least squares has a geometric picture: `Ax` can only reach the column space of `A`. Describe the LS solution in that picture, and explain what "the residual is orthogonal to the columns of `A`" means in plain words.

<details><summary>Solution</summary>

`Ax*` is the orthogonal projection of `b` onto the column space — the closest reachable point. Orthogonal residual (`Aᵀr = 0`, the normal equations) means no remaining part of the error could be explained by any combination of the model's columns: the model has extracted everything it can. If residuals still show structure (a trend, a pattern), the *model* is missing something.
</details>

**Q2.** When is `AᵀA` invertible? What goes wrong in practice even when it is, and what should you use instead of forming `AᵀA` explicitly?

<details><summary>Solution</summary>

Invertible ⇔ `A` has full column rank (columns independent). In practice `cond(AᵀA) = cond(A)²` — squaring the condition number destroys precision for ill-conditioned problems. Use QR or SVD (`np.linalg.lstsq`), which work on `A` directly.
</details>

**Q3.** You've hand-derived a Jacobian for a new model and Gauss-Newton "sort of" converges but slowly and erratically. What is the first thing you check, how, and why is this check worth doing *every* time?

<details><summary>Solution</summary>

Check the Jacobian against central finite differences, column by column, at a few random points. A wrong Jacobian still gives a descent-ish direction sometimes, so the solver limps instead of failing loudly — the bug hides. It's cheap, catches sign/transpose/units errors, and every later module (calibration, SO(3), EKF, preintegration) relies on hand-derived Jacobians.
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

**Q7.** RANSAC's required iteration count depends on the inlier ratio and on the minimal sample size. Explain *qualitatively* how each one affects it, and why this pushes real systems toward minimal solvers (e.g., 5-point instead of 8-point for the essential matrix).

<details><summary>Solution</summary>

Probability that a random sample is all inliers = wˢ (inlier ratio w, sample size s). Lower w or larger s makes that probability collapse exponentially, so iterations `N = log(1−p)/log(1−wˢ)` explode (e.g., w = 0.5: s = 5 → ~145 iterations, s = 8 → ~1177 for 99%). Smaller minimal samples = far fewer iterations for the same confidence, which is why minimal solvers matter.
</details>

**Q8.** Your Gauss-Newton loop's cost goes 100 → 40 → 15 → 900. List three plausible causes and one diagnostic for each.

<details><summary>Solution</summary>

1. **Step too large / linearization broke** — check by halving the step (line search) or switching to LM. 2. **Jacobian bug** — compare against finite differences at the last good iterate. 3. **`JᵀJ` near-singular** — check singular values; damp (LM) or remove unobservable parameters. (A fourth classic: sign error, `+Jᵀr` instead of `−Jᵀr` — cost rises immediately.)
</details>
