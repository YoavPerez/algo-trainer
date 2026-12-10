# Module 8 Skip Test — LiDAR SLAM (Track D)

**Purpose**: decide whether you can skip this track's notebooks. Take it **before** NB01: closed-book, ~45 min. Assumes the core; Q6 assumes Track C (skip Q6 if you didn't take it, and do NB06 only if you later need it).

**Skipping does not skip the gate or the project**: `CHECKPOINT.md` and the LOAM project are still required for Track D.

---

## Part 1 — Concepts

**Q1** *(NB01)* Raw point list, voxel grid, kd-tree, range image: what is each good for, and which would you use for (a) nearest-neighbour search, (b) downsampling, (c) finding neighbours along a scan line?

<details><summary>Must contain</summary>(a) kd-tree (log-time NN queries). (b) voxel grid (one point/centroid per cell → uniform density). (c) range image (the sensor's native rings × azimuth layout: neighbours are adjacent pixels). Raw list = storage only.</details>

**Q2** *(NB02)* How do you estimate a surface normal at a point, what do the three eigenvalues tell you, and how does the neighbourhood size trade off?

<details><summary>Must contain</summary>PCA of the k nearest neighbours: normal = eigenvector of the smallest eigenvalue of their covariance. Eigenvalues: one tiny → planar; two tiny → linear/edge; all similar → scattered. Small neighbourhood → noisy normals; large → smooths over corners and edges.</details>

**Q3** *(NB03)* Why do LOAM-style pipelines extract a few edge and plane points instead of matching every point?

<details><summary>Must contain</summary>Speed (orders of magnitude fewer correspondences) and better-conditioned constraints: edges constrain motion perpendicular to the line, planes constrain motion along the normal — sharper than ambiguous point-to-point matches on surfaces. Also rejects unreliable points (vegetation, occlusion boundaries).</details>

**Q4** *(NB04)* Point-to-point ICP, point-to-plane ICP, NDT, GICP: express the difference between them as "different noise models for a correspondence".

<details><summary>Must contain</summary>Point-to-point: isotropic Gaussian around the target point. Point-to-plane: error only along the normal (free to slide in the plane) — very flat covariance. NDT: each voxel is a Gaussian, no explicit pairing. GICP: covariance on both points (plane-like), combined as `Σ_q + RΣ_pRᵀ` — the others are special cases.</details>

**Q5** *(NB05)* Scan-to-scan vs scan-to-map registration: why does every serious system use a map, and why does odometry still drift? Name one geometry where it fails outright.

<details><summary>Must contain</summary>Scan-to-map registers against a denser, accumulated, less noisy model — reduces drift and noise. Drift remains because each step's small error is composed into the next with no absolute reference (until loop closure). Failure: degenerate geometry — long tunnel/corridor (motion along the axis unobservable), open field, or a single plane.</details>

**Q6** *(NB06, needs Track C)* A spinning LiDAR takes 100 ms per sweep. What does vehicle motion do to the point cloud, and how does an IMU fix it?

<details><summary>Must contain</summary>Points are captured at different times from different poses, so the scan is warped ("rolling shutter" / motion distortion). Deskew: use the IMU (preintegrated) motion within the sweep to transform each point to a common timestamp.</details>

---

## Part 2 — Prove it in code (from memory, ≤ 30 min)

Implement `estimate_normals(points, k)` (unit normals by PCA on the k nearest neighbours; brute-force NN is fine) and `point_to_plane_step(src, dst, dst_normals)` — one Gauss-Newton step that returns a 4×4 `T` minimizing `Σ (nᵢ · (T pᵢ − qᵢ))²` with known correspondences (use your `exp_se3` or a small-angle linearization).

```python
import numpy as np
rng = np.random.default_rng(0)
# three perpendicular walls (floor z=0, wall y=0, wall x=0) → all 6 DoF constrained
m = 400
g = rng.uniform(-2, 2, (3 * m, 2))
walls = np.r_[np.c_[g[:m], np.zeros(m)], np.c_[g[m:2*m, :1], np.zeros(m), g[m:2*m, 1:]],
              np.c_[np.zeros(m), g[2*m:]]]
true_n = np.repeat(np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]]), m, axis=0)
N = estimate_normals(walls, k=10)
on_axis = (true_n == 1)                                           # each point's own wall coordinate
far_from_seams = np.all(np.where(on_axis, True, np.abs(walls) > 0.5), axis=1)
assert np.all(np.abs(np.sum(N * true_n, 1))[far_from_seams] > 0.99), "normals wrong away from the wall seams"

a = 0.02; Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
src = (walls - [0.03, -0.02, 0.01]) @ Rz           # a slightly moved copy
T = np.eye(4)
for _ in range(3):
    T = point_to_plane_step((src @ T[:3, :3].T) + T[:3, 3], walls, true_n) @ T
moved = src @ T[:3, :3].T + T[:3, 3]
assert np.abs(moved - walls).max() < 1e-6, "three GN steps should align exactly"
print("Module 8 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q5 (and Q6 if you took Track C) **and** Part 2 pass | Skip the notebooks; pass `CHECKPOINT.md`; go to the project. |
| Missed 1–2 | Do only the notebooks named next to them. |
| Otherwise | Start at NB01. |
