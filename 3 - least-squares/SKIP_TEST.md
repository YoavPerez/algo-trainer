# Module 3 Skip Test — Least Squares

**Purpose**: decide whether you already own this module. Take it **before** the notebooks: closed-book, ~45 min. Assumes Modules 1–2.

**Skipping does not skip the gate**: `CHECKPOINT.md` (your own GN + LM) is still required before Module 4 — this module's solver is used in every module after it.

---

## Part 1 — Concepts

**Q1** *(NB01)* Linear least squares has a geometric picture: `Ax` ranges over the column space of `A`. What is the LS solution in that picture, and what does "the residual is orthogonal to the columns" mean? Why do we weight by the inverse noise covariance?

<details><summary>Must contain</summary>`Ax*` is the orthogonal projection of `b` onto the column space; the residual is perpendicular to every column — nothing left that the model could explain (that is the normal equations `Aᵀr = 0`). Weighting by Σ⁻¹ = MLE under Gaussian noise (Module 2): precise measurements count more.</details>

**Q2** *(NB01)* A colleague solves every LS problem by forming `AᵀA` and inverting it. When is that fine and when is it dangerous? What do you use instead?

<details><summary>Must contain</summary>Fine when `A` is well-conditioned. Dangerous when it is ill-conditioned: `cond(AᵀA) = cond(A)²`, so you lose twice as many digits. Use QR or SVD (`lstsq`); and never invert explicitly — solve.</details>

**Q3** *(NB02–03)* Gauss-Newton in one sentence. What does it assume about the Hessian of the cost, and when is that assumption good?

<details><summary>Must contain</summary>Linearize the residuals around the current estimate, solve the resulting linear LS problem for a step, repeat. It approximates the Hessian by `JᵀJ`, dropping the second-derivative-times-residual terms — good when residuals are small at the solution and the model is mildly nonlinear.</details>

**Q4** *(NB04)* Levenberg-Marquardt adds λ to the normal equations. What does λ trade between, and why is LM sometimes described as "a trust region in disguise"?

<details><summary>Must contain</summary>Small λ → Gauss-Newton (fast near the solution); large λ → short gradient-descent steps (safe far away). Increasing λ shrinks the step, i.e., limits how far you trust the linear model; λ is adapted by whether the step actually reduced the cost.</details>

**Q5** *(NB05)* Why does a single gross outlier wreck a least-squares fit? Using the Module 2 view of losses as noise models, explain what a robust loss changes.

<details><summary>Must contain</summary>Squared loss grows quadratically, so one huge residual dominates the sum; in noise-model terms, a Gaussian says such an error is essentially impossible, so the fit bends to explain it. Robust losses (Huber, Cauchy) correspond to heavy-tailed noise: large residuals get bounded influence (down-weighted in IRLS).</details>

**Q6** *(NB05, NB07)* RANSAC vs robust losses: when would you choose each, and why do real pipelines often use both?

<details><summary>Must contain</summary>RANSAC handles many outliers and needs no initial guess (hypothesize from minimal sets, count inliers), but gives a rough model. Robust losses need a decent initial estimate but refine precisely using all data. Pipeline: RANSAC for initialization and inlier selection → robust nonlinear refinement on the inliers.</details>

**Q7** *(NB02, NB06)* Nonlinear least squares can converge to a wrong answer. Why, and where do good initial guesses come from in practice?

<details><summary>Must contain</summary>The cost is non-convex: local minima, and linearization is only valid near the current point. Initial guesses come from closed-form/linear approximations (DLT, linearized models), previous estimates (tracking), other sensors, or coarse search — then nonlinear LS refines.</details>

---

## Part 2 — Prove it in code (from memory, ≤ 30 min)

Implement `irls_line(x, y, delta, iters=20)`: fit `y = m x + c` with a Huber loss via iteratively reweighted least squares — your own weights and weighted solve, no `scipy.optimize`.

```python
import numpy as np
rng = np.random.default_rng(0)
x = np.linspace(0, 10, 100)
y = 2.0 * x + 1.0 + rng.normal(0, 0.1, 100)
bad = rng.choice(100, 20, replace=False)
y[bad] += rng.uniform(10, 30, 20)                      # 20% one-sided gross outliers

m_ls, c_ls = np.polyfit(x, y, 1)
m, c = irls_line(x, y, delta=0.3)
assert abs(m - 2.0) < 0.05 and abs(c - 1.0) < 0.3, (m, c)
assert abs(m - 2.0) < abs(m_ls - 2.0) / 5, "IRLS should be far better than plain LS here"
print("Module 3 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q7 all pass **and** Part 2 passes | Skip the notebooks; pass `CHECKPOINT.md`, then go to Module 4. |
| Missed 1–2 questions | Do only the notebooks named next to them, then `CHECKPOINT.md`. |
| Missed 3+ or Part 2 fails | Start at NB01. |
