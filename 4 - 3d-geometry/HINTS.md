# Module 4 Hints

Stuck ≥ 30 minutes? Open **one** hint level, retry. The VO project hints assume you've done Module 5 NB06–07 (Track A).

---

## NB01 — Projection doesn't match cv2.projectPoints

<details><summary>Hint 1</summary>Order of operations: world → camera (extrinsics), divide by z, distort, then K. Distortion in the wrong slot is the usual culprit.</details>
<details><summary>Hint 2</summary>Check your extrinsics convention: `[R|t]` maps **world → camera** (`X_cam = R·X_world + t`). If your R, t describe the camera's pose *in the world*, you need the inverse: `R' = Rᵀ, t' = −Rᵀt`. Half of all projection bugs are this.</details>
<details><summary>Hint 3</summary>Points behind the camera (z ≤ 0) must be culled, not projected — they land at plausible pixel coordinates with flipped signs and poison everything downstream.</details>

## NB02 — Essential/fundamental matrix has large epipolar error

<details><summary>Hint 1</summary>Test on synthetic data first: generate a known R, t, project points, verify `x̂₂ᵀEx̂₁ ≈ 0` before touching real images.</details>
<details><summary>Hint 2</summary>Three must-dos: Hartley normalization, rank-2 enforcement (zero the smallest singular value), consistent use of *homogeneous* coordinates ([u, v, 1]).</details>
<details><summary>Hint 3</summary>When decomposing E into R, t you get 4 combinations. The right one is selected by **cheirality**: triangulate a few points and pick the combination putting them in front of *both* cameras. And remember ‖t‖ is arbitrary — fix it to 1.</details>

## NB03 — Matches look terrible

<details><summary>Hint 1</summary>Visualize before debugging math: `cv2.drawMatches` on the top 50. Are they wrong everywhere, or only on repetitive texture?</details>
<details><summary>Hint 2</summary>Apply Lowe's ratio test (~0.75) before anything else; for ORB use Hamming distance (`cv2.NORM_HAMMING`), not L2. Then let RANSAC on F remove the survivors' outliers — no distance threshold does that job.</details>

## NB04 — Triangulated points are behind the camera / at absurd depths

<details><summary>Hint 1</summary>Homogeneous output: divide by the 4th coordinate before interpreting X, and check its sign.</details>
<details><summary>Hint 2</summary>Near-parallel rays (small baseline) legitimately triangulate badly — filter by the ray angle (e.g., skip pairs with < 1° parallax) rather than trusting every match.</details>

## Project — Camera calibration (core, `4/project`)

**Phase: DLT gives garbage homographies**
<details><summary>Hint 1</summary>Are you normalizing? Same medicine as the 8-point algorithm: center + scale both point sets, denormalize after.</details>
<details><summary>Hint 2</summary>The homogeneous solution is the right-singular vector of the *smallest* singular value — `Vt[-1]`, not `Vt[0]`. Off-by-one here produces perfectly plausible-looking nonsense.</details>

**Phase: Gauss-Newton refinement doesn't improve reprojection error**
<details><summary>Hint 1</summary>Check parameter scaling (LM with `diag(JᵀJ)` — Module 3 HINTS, NB04 hint 3) — focal, principal point, and distortion coefficients live on wildly different scales.</details>
<details><summary>Hint 2</summary>Verify the projection function alone against `cv2.projectPoints` on random inputs *before* optimizing through it. Verification is allowed — the solver is what must be yours.</details>
<details><summary>Hint 3</summary>Common distortion bug: applying `(1 + k₁r² + k₂r⁴)` in pixel coordinates. It applies to **normalized** coordinates, before K.</details>
