# Module 1 Skip Test — Linear Algebra

**Purpose**: decide whether you already own this module. Take it **before** opening the notebooks: closed-book, ~40 min. It tests whether you *understand* the ideas, not whether you remember formulas.

**How to grade**: an answer passes if it contains the idea in the hidden "must contain" line — wording doesn't matter. Then run Part 2.

---

## Part 1 — Concepts

**Q1** *(NB01–02)* A 2×2 matrix has determinant 0. Describe what it does to the plane, and what that means for solving `Ax = b` (how many solutions, for which `b`).

<details><summary>Must contain</summary>It squashes the plane onto a line (or a point) — area goes to zero, information is destroyed. `Ax = b` has no solution unless `b` lies on that line, and then infinitely many (anything in the null space can be added). No inverse exists.</details>

**Q2** *(NB02–03)* Why can't a 2D translation be written as a 2×2 matrix, and what trick fixes it? A robot first rotates 90° then drives 1 m forward; another drives 1 m then rotates. Do they end in the same place? What does this say about matrix products?

<details><summary>Must contain</summary>A linear map always sends 0 to 0; translation moves the origin, so it isn't linear. Homogeneous coordinates (append a 1, use a 3×3 matrix) make it linear. The two robots end in different places — transform composition is order-dependent because matrix multiplication is not commutative.</details>

**Q3** *(NB04)* `f` maps the two joint angles of a robot arm to the 2D hand position. What does one *column* of the Jacobian `J` mean physically? What happens to `J` when the arm is fully stretched out, and why does that break inverse kinematics?

<details><summary>Must contain</summary>Column j = how the hand moves for a tiny change of joint j (a velocity direction). Fully stretched, both columns point the same way (perpendicular to the arm), so `J` loses rank — the hand can't move radially. Inverting `J` then divides by ~0 → huge, useless joint steps; damping / pseudoinverse is needed.</details>

**Q4** *(NB05)* What makes an eigenvector special? Why are the eigenvectors of a symmetric matrix like `AᵀA` (or a covariance matrix) always orthogonal, and why do we care?

<details><summary>Must contain</summary>The matrix only stretches it (no change of direction); eigenvalue = stretch factor. Symmetric matrices have real eigenvalues and orthogonal eigenvectors — so they define a natural, perpendicular set of axes (the principal axes) in which the matrix is just a scaling. That is why PCA and uncertainty ellipses work.</details>

**Q5** *(NB06)* Describe the SVD as three geometric steps. In an overdetermined `Ax ≈ b`, what does a tiny singular value tell you, and what does it do to the solution?

<details><summary>Must contain</summary>Rotate (Vᵀ) → stretch along axes (Σ) → rotate (U). A tiny σ means some combination of unknowns barely affects the output: it is nearly unobservable. The solution divides by σ, so noise in that direction gets amplified enormously → truncate or damp.</details>

**Q6** *(NB07–08)* You get 500 noisy 3D points. Using one decomposition, how do you find (a) the best-fit plane's normal and (b) whether the points are really a plane, a line (a pole), or a blob?

<details><summary>Must contain</summary>Subtract the centroid, take SVD (or eigen-decompose the covariance). Normal = singular vector with the smallest singular value. Shape from the three singular values: two large + one tiny → plane; one large + two tiny → line; three similar → blob.</details>

---

## Part 2 — Prove it in code (from memory, fresh file, ≤ 30 min)

Implement `pca_directions(X)` (returns the unit principal directions as rows, largest variance first, and the variances) and `truncated_pinv_solve(A, b, rel_tol)` (least-squares solution that **ignores** singular values below `rel_tol · σ_max`). NumPy's `svd`/`eigh` allowed; `pinv`/`lstsq` not.

```python
import numpy as np
rng = np.random.default_rng(0)

# PCA: points stretched along a known direction
d = np.array([3.0, 1.0, 2.0]); d /= np.linalg.norm(d)
X = rng.normal(size=(1000, 1)) * 5 * d + rng.normal(size=(1000, 3)) * 0.1 + [1, 2, 3]
dirs, var = pca_directions(X)
assert abs(abs(dirs[0] @ d) - 1) < 1e-3, "first direction should be d (up to sign)"
assert np.allclose(dirs @ dirs.T, np.eye(3), atol=1e-10), "directions must be orthonormal"
assert var[0] > 100 * var[2]

# Truncated solve: two nearly identical columns
A = rng.normal(size=(50, 2)); A = np.c_[A, A[:, 0] + 1e-9 * rng.normal(size=50)]
x_true = np.array([1.0, 2.0, 0.0]); b = A @ x_true + 1e-6 * rng.normal(size=50)
x = truncated_pinv_solve(A, b, rel_tol=1e-6)
assert np.linalg.norm(x) < 10, "an untruncated solve explodes here — yours must not"
assert np.linalg.norm(A @ x - b) < 1e-4, "but it must still fit the data"
print("Module 1 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q6 all pass **and** Part 2 passes | Skip the notebooks. Take `SELF_TEST.md` as a 20-min confirmation, then go to Module 2. |
| Missed 1–2 questions | Do only the notebooks named next to the questions you missed, then `SELF_TEST.md`. |
| Missed 3+ or Part 2 fails | Start at NB01. Expect NB01–03 to go fast. |
