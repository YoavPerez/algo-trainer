# Module 3 Hints

Stuck ≥ 30 minutes? Open **one** hint level, go back and try again. Don't binge-read.

---

## NB01 — Linear LS: solution looks right but is unstable

<details><summary>Hint 1</summary>Print `np.linalg.cond(A)` and `np.linalg.cond(A.T @ A)`. Notice the relationship.</details>
<details><summary>Hint 2</summary>`cond(AᵀA) = cond(A)²`. With cond(A) ~ 1e6 you've spent all of float64's headroom.</details>
<details><summary>Hint 3</summary>Never form `AᵀA` for ill-conditioned problems — use `np.linalg.lstsq(A, b)` (SVD-based) or QR. Keep the normal equations for understanding, not production.</details>

## NB02–03 — Gauss-Newton diverges or stalls

<details><summary>Hint 1</summary>Before anything else: is your Jacobian right? Compare against finite differences: `(r(x + εeⱼ) − r(x))/ε` column by column at your starting point.</details>
<details><summary>Hint 2</summary>Check the sign convention. If `r = model − data`, the step is `δ = solve(JᵀJ, −Jᵀr)`. A `+Jᵀr` walks uphill — cost rises on iteration 1.</details>
<details><summary>Hint 3</summary>If the Jacobian is verified and cost still climbs after a few good iterations: your step is too big for the linearization. Add a line search (halve δ until the cost drops) — or skip ahead to NB04, that's what LM is for.</details>

## NB04 — LM: λ oscillates or never converges

<details><summary>Hint 1</summary>Log λ, the cost, and accept/reject per iteration. A healthy run: λ shrinks steadily near the end.</details>
<details><summary>Hint 2</summary>The update must be conditional: **accept** the step and λ ← λ/10 only if the new cost is lower; otherwise **discard the step** (keep old x!) and λ ← λ·10. Keeping the rejected x is the classic bug.</details>
<details><summary>Hint 3</summary>Use `JᵀJ + λ·diag(JᵀJ)` (Marquardt scaling) rather than `λI` if your parameters have wildly different magnitudes — e.g. focal length ~500 vs distortion ~1e-7 in the project.</details>

## NB05 — Robust LS: Huber implementation

<details><summary>Hint 1</summary>You don't need a new solver. You need per-residual *weights* inside the old one (IRLS).</details>
<details><summary>Hint 2</summary>Weights: `wᵢ = 1` if `|rᵢ| ≤ δ` else `δ/|rᵢ|`. Then solve the weighted problem: rows of J and r scaled by `√wᵢ`. Recompute weights each iteration.</details>
<details><summary>Hint 3</summary>Pick δ from the data, not by magic: δ ≈ 1.345·σ where σ ≈ 1.4826·MAD(r) (median absolute deviation). A fixed δ that's too large gives you plain least squares back.</details>

## NB07 — RANSAC finds bad models

<details><summary>Hint 1</summary>Two knobs only: the inlier threshold and the iteration count. Which is wrong? Plot the inlier count of the best model over iterations.</details>
<details><summary>Hint 2</summary>Threshold should come from the measurement noise (e.g., 2–3σ of expected residual), not from tuning until it works. Iterations from the formula in NB07 — recompute it adaptively as your best inlier ratio improves.</details>
<details><summary>Hint 3</summary>After RANSAC, always refit on **all inliers** with least squares (optionally + Huber). The minimal-sample model is only a hypothesis generator.</details>

## Project — Camera calibration

**Phase: DLT gives garbage homographies**
<details><summary>Hint 1</summary>Are you normalizing? Same medicine as the 8-point algorithm: center + scale both point sets, denormalize after.</details>
<details><summary>Hint 2</summary>The homogeneous solution is the right-singular vector of the *smallest* singular value — `Vt[-1]`, not `Vt[0]`. Off-by-one here produces perfectly plausible-looking nonsense.</details>

**Phase: Gauss-Newton refinement doesn't improve reprojection error**
<details><summary>Hint 1</summary>Check parameter scaling (LM with `diag(JᵀJ)`, see NB04 hint 3) — focal, principal point, and distortion coefficients live on wildly different scales.</details>
<details><summary>Hint 2</summary>Verify the projection function alone against `cv2.projectPoints` on random inputs *before* optimizing through it. Verification is allowed — the solver is what must be yours.</details>
<details><summary>Hint 3</summary>Common distortion bug: applying `(1 + k₁r² + k₂r⁴)` in pixel coordinates. It applies to **normalized** coordinates, before K.</details>
