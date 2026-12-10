# Module 1 Self-Test — Linear Algebra

Take this **after finishing the notebooks, before the project**. Closed-book, pen and paper. Passing bar: **7/8** without peeking. Each answer is hidden — attempt first.

These questions test whether you can *reason* with linear algebra — explain, predict, diagnose — not whether you can grind through arithmetic. If you find yourself computing a lot, you're probably missing the shortcut idea.

---

**Q1.** Two unit vectors have dot product 0.98, another pair −0.02. What does each say geometrically? Name two places in robotics/vision where "dot product = similarity" is exactly what's being used.

<details><summary>Answer</summary>

0.98 → almost the same direction (≈ 11°); −0.02 → essentially perpendicular. Uses: comparing descriptors / feature vectors (cosine similarity), projecting a vector onto an axis or a surface normal (how far a point is from a plane, `n·p − d`), checking whether a point is in front of a camera (sign of a dot product with the viewing direction).
</details>

**Q2.** A matrix acts on the unit square. What do its columns tell you, and what does its determinant tell you? You are told a 3×3 matrix "should be a rotation" — which two quick checks verify it?

<details><summary>Answer</summary>

Columns = where the basis vectors land (the transformed square's edges). det = signed area/volume scale (0 → collapse, negative → mirror). Rotation checks: `RᵀR = I` (lengths and angles preserved) and `det R = +1` (no reflection).
</details>

**Q3.** Why do robotics and graphics use 4×4 homogeneous matrices for poses instead of a 3×3 rotation plus a separate translation vector? A chain `T_world←base · T_base←arm · T_arm←hand` — what does reading it right-to-left mean?

<details><summary>Answer</summary>

Homogeneous matrices make translation linear, so a pose is one matrix and composing poses is matrix multiplication (inverse = matrix inverse). Right-to-left: take a point expressed in the hand frame, express it in the arm frame, then the base frame, then the world. Subscript cancellation (`←` chains) is how you avoid frame bugs.
</details>

**Q4.** The Jacobian is called "the best local linear approximation". Best near *what*, and what goes wrong if you use it far away? Name one algorithm in this module that depends on that approximation being good.

<details><summary>Answer</summary>

Near the point where it was evaluated: `f(x + δ) ≈ f(x) + Jδ` for small δ. Far away the function curves and the linear prediction is wrong — steps overshoot or go the wrong way. Jacobian-based IK (NB04) depends on it: that is why it iterates with small steps and needs damping near singularities.
</details>

**Q5.** Why are eigenvectors of a covariance (or any symmetric) matrix the "natural axes" of the data? What would PCA report for points spread evenly on a flat disc lying in the x-y plane?

<details><summary>Answer</summary>

Symmetric matrices have orthogonal eigenvectors and real eigenvalues; in that basis the matrix is diagonal — the data's spread decouples into independent directions, with variance = eigenvalue. Disc in x-y: two equal large eigenvalues (any orthonormal pair in the plane is a valid choice — the directions are not unique) and one ≈ 0 along z, which is the disc's normal.
</details>

**Q6.** The SVD exists for *every* matrix, eigendecomposition doesn't. Why is the SVD the tool of choice for solving `Ax ≈ b` when `A` might be badly conditioned? What does the condition number measure?

<details><summary>Answer</summary>

It exposes how strongly each input direction is amplified (σᵢ) with orthonormal bases on both sides, so you can see and remove (truncate/damp) directions that barely affect the output instead of dividing by near-zero. Condition number `σ_max/σ_min` = how much relative error in `b` can be amplified in `x`; large → small noise, big solution changes.
</details>

**Q7.** A matrix `A` is 5×3. Without computing anything: what can you say about solutions of `Ax = b` if (a) rank 3, (b) rank 2? Which case is the everyday situation in estimation, and what do we do about it?

<details><summary>Answer</summary>

(a) Generally no exact solution (5 equations, 3 unknowns) but a unique least-squares solution. (b) Not unique either: a null-space direction can be added freely — some combination of unknowns is unobservable from these measurements. (a) is everyday estimation (more measurements than unknowns → least squares, Module 3). For (b) add measurements, a prior, or regularization.
</details>

**Q8.** PCA keeps the top-k directions. Give one situation where that destroys exactly the information you care about, and say what you would look at to notice.

<details><summary>Answer</summary>

When the signal of interest has *small* variance compared to nuisance variation — e.g., a subtle fault signature, a plane's normal (it *is* the smallest-variance direction!), or class differences that lie along a low-variance direction. Notice by looking at the discarded components / reconstruction error for the cases you care about, not only at "explained variance".
</details>
