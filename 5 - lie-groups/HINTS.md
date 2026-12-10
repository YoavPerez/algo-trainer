# Module 5 Hints

Stuck ≥ 30 minutes? Open **one** hint level, retry. This is the load-bearing module — resist the urge to copy a formula you don't own yet.

---

## NB02 — exp_so3 / log_so3 fail the round-trip test

<details><summary>Hint 1</summary>Test in stages: does `exp_so3` return a valid rotation (`RᵀR = I`, det = 1) for random φ? If yes, the bug is in `log`; if no, in `exp` (usually the `hat` operator).</details>
<details><summary>Hint 2</summary>The #1 bug is a sign error in `hat`. Verify with the definition, not by eye: `hat(a) @ b` must equal `np.cross(a, b)` for random a, b.</details>
<details><summary>Hint 3</summary>Second most common: missing small-angle branches. θ < ~1e-7 → return `I + hat(φ)` for exp, `[R₃₂−R₂₃, R₁₃−R₃₁, R₂₁−R₁₂]/2` for log. Also `np.clip((trace−1)/2, −1, 1)` before arccos — floating point pushes it to 1.0000000001 and arccos returns NaN.</details>

## NB02 — Round-trip fails only near θ = π

<details><summary>Hint 1</summary>At θ = π, `sin θ = 0` — the standard log formula divides by it. This regime needs its own branch.</details>
<details><summary>Hint 2</summary>Near π, get the axis from the symmetric part: `R + I ≈ 2kkᵀ` (θ = π exactly), so the largest-diagonal column of `R + I` is proportional to k. Fix the sign using an off-diagonal element.</details>
<details><summary>Hint 3</summary>Also accept that `log(exp(φ)) = φ` only holds for ‖φ‖ ≤ π — beyond that, log returns the *equivalent* rotation vector (2π − θ about −k). Your test should compare rotations (`exp(log(R)) = R`), not raw vectors, for large angles.</details>

## NB03 — SE(3) exp: rotation is fine, translation is off

<details><summary>Hint 1</summary>Are you copying ρ straight into the translation slot? Rodrigues' cousin: translation = `V(φ)·ρ`.</details>
<details><summary>Hint 2</summary>`V = I + ((1−cos θ)/θ²)·hat(φ) + ((θ−sin θ)/θ³)·hat(φ)²`, with Taylor limits (1/2 and 1/6 coefficients) for small θ. For log_se3, invert: `ρ = V⁻¹·t`.</details>
<details><summary>Hint 3</summary>Cross-check both against `spatialmath-python` on 100 random twists — that's what it's in the dependency list for. Your implementation must agree to ~1e-10.</details>

## NB04 — Derivatives: everything is off by a transpose or a sign

<details><summary>Hint 1</summary>Fix your convention **in writing** before deriving: right perturbation `R·exp(δ)` or left `exp(δ)·R`? Every Jacobian in the module depends on the choice. Mixing them is undebuggable.</details>
<details><summary>Hint 2</summary>The workhorse identity for right perturbation: `∂(R exp(δ) p)/∂δ |_{δ=0} = −R·hat(p)`. Derive it once from `exp(δ) ≈ I + hat(δ)` and `hat(δ)p = −hat(p)δ` — that flip is where stray minus signs are born.</details>
<details><summary>Hint 3</summary>Numerically verify **every** analytic Jacobian: perturb δⱼ by ±1e-6 on the manifold, difference the outputs. One helper function, used forever (Modules 6, 7, 8 all reuse it).</details>

## NB05 — Gauss-Newton on SO(3)/SE(3) doesn't converge

<details><summary>Hint 1</summary>Are you updating with `+`? The whole point: `R ← R·exp(δ)`, never `R + δ-anything`.</details>
<details><summary>Hint 2</summary>The Jacobian must be w.r.t. the *perturbation* δ (6 columns for SE(3)), evaluated at δ = 0, recomputed **after each update**. A Jacobian in Euler angles or matrix entries is the wrong object entirely.</details>
<details><summary>Hint 3</summary>Still stuck: shrink the problem. Two poses, five points, no noise. If that converges in 3 iterations and the full problem doesn't, the issue is conditioning/outliers (→ Module 3 tools), not your manifold machinery.</details>

## NB06 — PnP (Track A): reprojection residual won't go below ~1 px

<details><summary>Hint 1</summary>Which frame is the residual in? Compare in *pixels* (after K), and make sure the projection here matches the one you validated in Module 4 NB01 exactly.</details>
<details><summary>Hint 2</summary>The chain rule has three links: `∂u/∂X_cam` (projection, includes the 1/z), `∂X_cam/∂δ` (`[I, −hat(X_cam)]` for right perturbation on SE(3)), composed as a 2×6 Jacobian per point. Check each link with finite differences separately.</details>
<details><summary>Hint 3</summary>Initialize sanely: DLT or the previous frame's pose. GN from identity with the camera looking away converges to a mirror-image local minimum — a symptom that looks exactly like "Jacobian bug" but isn't.</details>

## NB07 — BA (Track A): solve is slow or singular

<details><summary>Hint 1</summary>Singular is expected! BA has gauge freedom: the whole scene can shift/rotate/scale. Fix the first pose (and one distance for monocular) or add a prior factor.</details>
<details><summary>Hint 2</summary>Slow: you're probably building and inverting the full dense `JᵀJ`. Exploit the structure — the landmark-landmark block is block-diagonal 3×3s. Implement the Schur complement: invert those blocks, reduce to the pose system.</details>
<details><summary>Hint 3</summary>Build J with `scipy.sparse` (lil/coo → csr) and use `scipy.sparse.linalg.spsolve`. For the course's scale (~50 poses, ~5k points), Schur + sparse solves in well under a second — if not, count your nonzeros.</details>

## Project — ICP on SE(3)

**Phase: converges to a wrong alignment**
<details><summary>Hint 1</summary>ICP is local — from a bad start it happily finds a wrong local minimum. Start with the synthetic pair (known small transform) to separate "solver broken" from "basin of attraction missed".</details>
<details><summary>Hint 2</summary>Reject bad correspondences per iteration: cap the nearest-neighbor distance (e.g., 3× median), or use trimmed ICP (keep best 80%). Raw NN correspondences on partial overlap poison the solve.</details>
<details><summary>Hint 3</summary>Track the correspondence set between iterations. If it oscillates between two sets, damp the update (half-steps) or switch to point-to-plane — flat regions cause point-to-point to slide.</details>

**Phase: works on synthetic, fails on real clouds**
<details><summary>Hint 1</summary>Real clouds have density variation and outliers. Voxel-downsample both clouds first (open3d allowed for preprocessing/visualization — the solver stays yours).</details>
<details><summary>Hint 2</summary>Visualize every 5 iterations (open3d). "Fails" usually means "converging correctly toward the wrong surface" — visible instantly, invisible in the cost curve.</details>

## Project — Monocular VO on KITTI (Track A, `5/project-vo`)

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
