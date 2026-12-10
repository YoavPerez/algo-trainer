# Module 9 Skip Test — MAP & Factor Graphs (Capstone)

**Purpose**: decide whether you can skip the capstone notebooks. Take it **before** NB01: closed-book, ~40 min. Assumes the core plus your tracks.

**Skipping does not skip the final assessment**: Part C (paper defense) of `FINAL_ASSESSMENT.md` is still required — and NB03's paper-reading method is what it grades, so skim NB03 regardless.

---

## Part 1 — Concepts

**Q1** *(NB01)* Why is every factor in a SLAM back end a squared, covariance-weighted residual? Start from "maximize the posterior" and get to weighted least squares in three steps.

<details><summary>Must contain</summary>Posterior ∝ prior × Π likelihoods (independent measurements). Take −log: products become sums. With Gaussian noise each −log term is ½‖h(x) − z‖²_Σ (Mahalanobis). So MAP = minimize a sum of covariance-weighted squared residuals (Module 3's problem).</details>

**Q2** *(NB02)* What are the two kinds of nodes in a factor graph, and why does the *graph's sparsity* decide whether SLAM runs in real time?

<details><summary>Must contain</summary>Variable nodes (poses, landmarks, biases…) and factor nodes (measurements/priors linking the variables they involve). Each factor touches few variables, so the Jacobian and information matrix are sparse; sparse solvers (Cholesky/QR with good ordering) exploit that — dense would be O(n³).</details>

**Q3** *(NB01–02)* In what sense is the Kalman filter a special case of this framework, and what does it give up compared with a smoother/full batch?

<details><summary>Must contain</summary>KF = MAP on a chain graph that keeps only the latest state, marginalizing each past state as it goes (linear-Gaussian → exact). It gives up re-linearizing past states and using future information about the past: once marginalized, errors in old linearization points are baked in.</details>

**Q4** *(NB02)* Marginalizing a variable vs simply deleting it and its factors: what is the difference, and what is the cost of marginalizing?

<details><summary>Must contain</summary>Deleting throws away the information its factors carried; marginalizing keeps it as a new (dense) prior on the neighbouring variables (Schur complement). Cost: fill-in — the neighbours become fully connected, destroying sparsity; and the prior is frozen at the current linearization.</details>

**Q5** *(NB04)* A robot drives a loop with odometry only, then recognizes its start position. Why does one loop-closure factor fix drift along the entire trajectory? And why is one *false* loop closure so dangerous?

<details><summary>Must contain</summary>The loop closure contradicts the accumulated odometry; least squares distributes the error over all the odometry factors in the loop (weighted by their covariances), correcting every pose. A false closure is a huge-residual factor that least squares also obeys → it warps the whole map. Fix: robust kernels / switchable constraints / consistency checks.</details>

**Q6** *(NB03)* You open a new SLAM paper. What are the four things you extract first to map it onto what you already know?

<details><summary>Must contain</summary>(1) the state vector and its manifolds, (2) every factor/residual `h(x) − z`, (3) each factor's noise model / where its Σ comes from, (4) the solver and what is marginalized or windowed (plus the front end that creates the measurements).</details>

---

## Part 2 — Prove it in code (from memory, ≤ 30 min)

A 1D robot: 5 positions `x0…x4`. Implement `solve_pose_graph(factors, n)` where each factor is `(i, j, z, sigma)` meaning `xj − xi ≈ z` (use `i = None` for an absolute prior `xj ≈ z`). Build the weighted normal equations and solve.

```python
import numpy as np
factors = [(None, 0, 0.0, 0.01)]                       # prior: start at 0
factors += [(k, k + 1, 1.1, 0.1) for k in range(4)]    # odometry overestimates each 1-m step by 10 cm
factors += [(0, 4, 4.0, 0.05)]                          # loop-closure-like measurement: x4 − x0 = 4
x = solve_pose_graph(factors, n=5)
assert abs(x[0]) < 1e-3
steps = np.diff(x)
assert np.allclose(steps, steps[0]), "the correction must be spread evenly over identical odometry factors"
assert 4.0 < x[4] < 4.4 and abs(x[4] - 4.0) < abs(x[4] - 4.4), "should sit closer to the tighter loop factor"
print("Module 9 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q6 **and** Part 2 pass | Skip NB01–02; do NB03 (paper reading) and NB04 (SE(3) pose graph — it is the capstone's code), then the final assessment. |
| Otherwise | Do all four notebooks. |
