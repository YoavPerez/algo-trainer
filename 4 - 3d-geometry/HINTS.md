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

## Project — Monocular VO on KITTI (Track A)

**Phase: trajectory is scaled wrong / shrinks over time**
<details><summary>Hint 1</summary>Monocular scale is unobservable per-pair — each E-decomposition returns ‖t‖ = 1. Are you accidentally treating every frame-pair's unit translation as metric?</details>
<details><summary>Hint 2</summary>Propagate scale through the map: triangulate landmarks from frames k−1, k; estimate frame k+1 by **PnP against those landmarks** (Module 5 NB06) instead of a fresh E-decomposition. Scale then flows through the chain.</details>
<details><summary>Hint 3</summary>Scale *drift* is inherent to monocular VO — don't chase zero drift. The final-assessment bar (A-2) is drift < 5% or scale-aligned ATE < 25 m; loop closure and multi-sensor fusion (later tracks) are the real fixes.</details>

**Phase: trajectory veers off after a specific frame**
<details><summary>Hint 1</summary>Almost always one bad relative pose from degenerate geometry. Log inlier counts per frame; the failure frame will stand out.</details>
<details><summary>Hint 2</summary>Guard the pipeline: if RANSAC inliers < ~30 or the estimated rotation between consecutive frames is implausible (> a few degrees at KITTI frame rate on straights), reuse the previous motion (constant-velocity fallback) instead of trusting the estimate.</details>
<details><summary>Hint 3</summary>Pure rotation and stationary frames break E-based estimation (no parallax → E is degenerate). Detect near-zero median flow and skip pose estimation for those frames.</details>

**Phase: it works but is unusably slow**
<details><summary>Hint 1</summary>Profile before optimizing — it's almost always feature detection or brute-force matching, not the math.</details>
<details><summary>Hint 2</summary>Cap features per frame (~1000–2000 with a grid to spread them), use FLANN or `cv2.BFMatcher` with crossCheck off + ratio test, and don't re-detect on both frames (track or cache the previous frame's features).</details>
