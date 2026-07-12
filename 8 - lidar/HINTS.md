# Module 8 Hints

Stuck ≥ 30 minutes? Open **one** hint level, retry. Use open3d to *look* at intermediate results constantly — in point-cloud work, one render replaces an hour of print-debugging.

---

## NB02 — Normals are noisy or point every which way

<details><summary>Hint 1</summary>Two knobs: neighborhood size (k or radius) and orientation. Which is broken? Render normals as line segments — random *directions* = size problem; consistent axes but random *signs* = orientation problem.</details>
<details><summary>Hint 2</summary>Sign fix: flip every normal to satisfy `n·(sensor_origin − p) > 0`. Size: radius search adapts to LiDAR's distance-dependent density better than fixed k.</details>
<details><summary>Hint 3</summary>Validate against `open3d.geometry.estimate_normals` on the same cloud with the same radius — agreement (up to sign) to a few degrees means your PCA is right and remaining noise is inherent to the data.</details>

## NB03 — Edge/plane feature extraction picks bad points

<details><summary>Hint 1</summary>Compare your picks visually with intuition: edges should trace poles, building corners, trunk silhouettes; planes should carpet roads and walls. If edges appear mid-road, your curvature neighborhood is too small (noise) or unsorted.</details>
<details><summary>Hint 2</summary>LOAM details that matter: compute curvature *per scan ring* (sort by ring/azimuth first — KITTI velodyne points can be ring-ordered by vertical angle); enforce spatial spread (divide each ring into sectors, cap features per sector); exclude neighbors of already-selected points.</details>
<details><summary>Hint 3</summary>Also exclude unreliable geometry: points on surfaces nearly parallel to the beam and points at range discontinuities (occlusion edges) — both look "high curvature" but are artifacts of viewpoint, not structure.</details>

## NB04 — NDT: optimizer diverges or does nothing

<details><summary>Hint 1</summary>Inspect the voxel Gaussians before optimizing: skip voxels with < ~6 points, and check Σ eigenvalues — planar voxels have λ₃ ≈ 0 and their Σ⁻¹ explodes.</details>
<details><summary>Hint 2</summary>Regularize: clamp λ₃ to ≥ 0.01·λ₁ (rebuild Σ from clamped eigenvalues). This single line is the difference between NDT diverging and working.</details>
<details><summary>Hint 3</summary>"Does nothing" = zero gradient = source points landing in empty voxels. Start closer (initial guess from odometry/previous scan), use a coarse-to-fine voxel pyramid (2 m → 1 m → 0.5 m), or search neighbor voxels too.</details>

## NB04 — GICP: worse than plain ICP (it shouldn't be)

<details><summary>Hint 1</summary>Per-point covariances: are you regularizing them? The standard trick: replace each point's neighborhood Σ eigenvalues with (1, 1, ε≈0.001) keeping eigenvectors — "disc" covariances. Raw sample covariances are too noisy to invert.</details>
<details><summary>Hint 2</summary>The combined covariance is `Σ_q + R Σ_p Rᵀ` — the source covariance must be **rotated by the current R** and the whole thing re-derived (or at least re-evaluated) as R updates. Freezing it at R = I quietly degrades GICP to a bad point-to-point.</details>

## NB05 — LiDAR odometry drifts far more than expected

<details><summary>Hint 1</summary>Deskew first. On KITTI at driving speed, ignoring in-scan motion costs you ~1 m of point displacement per scan — no amount of matching tuning recovers that.</details>
<details><summary>Hint 2</summary>Match scan-to-**map** (a local sliding-window map of recent keyframes), not scan-to-previous-scan. Scan-to-scan compounds every error; a local map averages them. This is the actual reason LOAM has two stages.</details>
<details><summary>Hint 3</summary>Check your drift *metric* before panicking: compute relative translation error over 100 m segments (the KITTI convention), not endpoint error. Then find where drift concentrates — usually turns (rotation error projects into position) or feature-poor stretches (see degeneracy, NB06/self-test Q8).</details>

## NB06 — LiDAR-IMU EKF: fused output is worse than LiDAR-only

<details><summary>Hint 1</summary>Almost always extrinsics or time offset: the IMU→LiDAR transform must be applied, and KITTI's sensors are not co-located. Double-check both the rotation *and* the lever arm.</details>
<details><summary>Hint 2</summary>Timestamps: interpolate IMU preintegration exactly to scan (de-skewed) timestamps. A constant 10 ms offset at 0.5 rad/s of turn is a 0.3° orientation error injected *every scan* — looks exactly like "fusion made it worse" (same disease as Module 6 NB05).</details>
<details><summary>Hint 3</summary>Isolate: feed the EKF *ground-truth* poses as the "LiDAR" measurement. If fusion still degrades, the filter/preintegration side is broken (Modules 6–7 tools); if it's fine, your scan-matching covariance is overconfident — inflate R for the LiDAR pose factor to something honest.</details>

## Project — LOAM-style odometry on KITTI

**Phase: pipeline works per-pair but drift blows the 3% bar**
<details><summary>Hint 1</summary>Budget the error: log per-frame rotation error vs ground truth separately from translation. Sub-0.1°/frame rotation errors already produce >3% translation drift over a KITTI sequence — rotation accuracy is where the war is won.</details>
<details><summary>Hint 2</summary>The two highest-leverage fixes, in order: (1) deskewing with a per-scan motion model, (2) keyframe local map with voxel-grid downsampling for the mapping stage. Only then tune feature counts and thresholds.</details>

**Phase: runtime is minutes per scan**
<details><summary>Hint 1</summary>Downsample before matching (0.2–0.4 m voxels for the map), build one kd-tree per *map update* — not per GN iteration — and vectorize residual/Jacobian assembly (no Python loop over points).</details>
