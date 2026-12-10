# Module 2 Skip Test — Statistics for AI

**Purpose**: decide whether you already own this module. Take it **before** opening the notebooks: closed-book, ~40 min. Assumes Module 1.

**How to grade**: an answer passes if it contains the idea in the hidden "must contain" line. Then run Part 2.

---

## Part 1 — Concepts

**Q1** *(NB01, NB05)* Averaging N independent readings shrinks the error by √N. Why √N and not N? Name one real sensor situation where averaging 100 readings does **not** buy you a 10× improvement.

<details><summary>Must contain</summary>Variances of independent errors add: Var(mean) = σ²/N, so std goes as 1/√N. Breaks when errors are correlated or systematic: a constant bias, slowly drifting temperature error, multipath that persists — averaging can't remove what's common to all samples.</details>

**Q2** *(NB02)* Why do Gaussians appear everywhere in sensor noise? Give two situations where assuming Gaussian noise will mislead you badly.

<details><summary>Must contain</summary>CLT: the sum of many small independent effects tends to Gaussian. Misleading with outliers / heavy tails (wrong feature matches, GPS multipath — a Gaussian treats them as impossible, so they dominate a least-squares fit) and with multimodal beliefs (e.g., "the robot is in corridor A or B").</details>

**Q3** *(NB03)* What does the gradient of a cost tell you, and what doesn't it tell you? Why does plain gradient descent crawl on a long, narrow valley?

<details><summary>Must contain</summary>Direction of steepest local increase and its rate — but nothing about curvature or how far to go. In a narrow valley the gradient points mostly across the valley, so steps zig-zag between the walls instead of moving along the floor; the step size is limited by the steepest direction. (Curvature-aware methods fix this — Module 3.)</details>

**Q4** *(NB04, NB07)* "Every loss function is a hidden noise model." Explain using squared error and absolute error. What does that tell you about choosing a loss?

<details><summary>Must contain</summary>Minimizing squared error = MLE under Gaussian noise (−log of a Gaussian is quadratic); absolute error = MLE under Laplace noise (heavier tails, more tolerant of outliers). Choosing a loss is choosing what you believe the noise looks like.</details>

**Q5** *(NB04, NB07–08)* MLE vs MAP: what does the prior add, when does it matter most, and what happens to it as you collect more data?

<details><summary>Must contain</summary>MAP = likelihood × prior: it encodes what you believed before the data (e.g., weights are small → L2 regularization). Matters most with little or uninformative data / ill-posed problems. As data grows, the likelihood dominates and MAP → MLE.</details>

**Q6** *(NB05)* Bias vs variance of an estimator: define both in one line each. Which one does more data fix? Give a sensor example of each.

<details><summary>Must contain</summary>Bias = systematic offset of the average estimate from the truth; variance = spread of the estimate across repeated experiments. More data reduces variance, not bias. Bias: miscalibrated scale factor. Variance: estimating from too few noisy readings.</details>

**Q7** *(NB06)* A 2D covariance matrix: what do its eigenvectors and eigenvalues mean physically? If `y = A x`, how does the covariance of `x` become the covariance of `y` — and what replaces `A` when the map is nonlinear?

<details><summary>Must contain</summary>Eigenvectors = axes of the uncertainty ellipse; √eigenvalues = std along each axis. `Σ_y = A Σ_x Aᵀ`. For nonlinear `y = f(x)`, use the Jacobian `J` of `f` at the estimate (first-order propagation) — accurate only if `f` is nearly linear over the uncertainty.</details>

**Q8** *(NB06)* Two sensors measure the same quantity with variances σ₁² and σ₂². Why is the optimally fused variance smaller than **both**? What goes wrong if sensor 2 claims σ₂ = 0.1 but is really 1.0?

<details><summary>Must contain</summary>Inverse-variance weighting: information (1/σ²) adds, so 1/σ² = 1/σ₁² + 1/σ₂² > each term. An overconfident sensor gets far too much weight: the fused estimate follows its errors, and the reported fused variance is far too small (inconsistent — you believe a wrong answer).</details>

---

## Part 2 — Prove it in code (from memory, ≤ 30 min)

Implement `fuse(z, var)` (inverse-variance fusion of independent scalar measurements → `(mean, var)`) and `propagate(f, x, Sigma, eps=1e-6)` (first-order covariance propagation through a nonlinear `f` with a finite-difference Jacobian → `(f(x), Sigma_y)`).

```python
import numpy as np
m, v = fuse(np.array([10.2, 10.8]), np.array([0.1**2, 0.3**2]))
assert abs(m - 10.26) < 1e-9 and v < 0.1**2

# polar → Cartesian: uncertainty in range/bearing becomes an ellipse
f = lambda p: np.array([p[0] * np.cos(p[1]), p[0] * np.sin(p[1])])
y, Sy = propagate(f, np.array([10.0, np.pi / 2]), np.diag([0.1**2, 0.01**2]))
assert np.allclose(y, [0, 10], atol=1e-9)
assert np.allclose(Sy, np.diag([(10 * 0.01)**2, 0.1**2]), atol=1e-8)   # x-std = r·σθ, y-std = σr

# Monte-Carlo sanity check of your propagation at a less symmetric point
rng = np.random.default_rng(0)
x0, S0 = np.array([5.0, 0.7]), np.diag([0.2**2, 0.05**2])
samples = np.array([f(s) for s in rng.multivariate_normal(x0, S0, 20000)])
assert np.allclose(propagate(f, x0, S0)[1], np.cov(samples.T), rtol=0.1, atol=1e-3)
print("Module 2 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q8 all pass **and** Part 2 passes | Skip the notebooks. Take `SELF_TEST.md` as a confirmation, then go to Module 3. |
| Missed 1–2 questions | Do only the notebooks named next to the questions you missed. |
| Missed 3+ or Part 2 fails | Start at NB01. |
