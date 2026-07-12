# Module 8 Self-Test — LiDAR (Track D)

Take **after NB01–06, before the LOAM project**. Closed-book. Passing bar: 7/8.

---

**Q1.** Estimate the normal of a point from its k nearest neighbors using only linear algebra. Which vector is it, and what ambiguity remains?

<details><summary>Solution</summary>

Covariance of the neighborhood (mean-subtracted), eigendecompose: the normal is the eigenvector of the **smallest** eigenvalue (direction of least spread) — Module 1's PCA. Ambiguity: sign (±n both valid) — orient toward the sensor origin. Failure modes: k too small (noisy), k too large (smooths over edges), neighborhood spanning two surfaces.
</details>

**Q2.** LOAM classifies points as edge or planar using neighborhood eigenvalues (or a curvature proxy). State the criterion for each class in terms of λ₁ ≥ λ₂ ≥ λ₃.

<details><summary>Solution</summary>

Plane: λ₃ ≪ λ₂ ≈ λ₁ (spread in two directions, none in the third — normal = v₃). Edge/line: λ₁ ≫ λ₂ ≈ λ₃ (spread in one direction — direction = v₁). Neither (blob/corner-ish, unreliable): λ₁ ≈ λ₂ ≈ λ₃. LOAM's scan-line curvature score is a cheap proxy for the same distinction.
</details>

**Q3.** Point-to-point vs point-to-plane ICP: write both residuals and explain why point-to-plane usually converges faster on structured scenes.

<details><summary>Solution</summary>

Point-to-point: `r = T p − q` (3D). Point-to-plane: `r = nᵀ(T p − q)` (1D). Real correspondences are wrong point-to-point (you never sample the *same* physical point twice); what's true is that p lies on q's **surface**. Point-to-plane only penalizes off-surface error, letting points slide along the plane — larger, better-directed steps on man-made scenes.
</details>

**Q4.** NDT: what replaces point-to-point correspondences, and what is the cost function? One practical failure and its standard fix.

<details><summary>Solution</summary>

Voxelize the target; per voxel store a Gaussian (μ, Σ) of its points. Cost: negative log-likelihood of each transformed source point under its voxel's Gaussian — `Σᵢ (Tpᵢ − μ)ᵀ Σ⁻¹ (Tpᵢ − μ)` — smooth, no explicit matching, optimized by GN on SE(3). Failure: near-singular Σ in planar voxels (λ₃ ≈ 0) → inverse explodes; fix: clamp eigenvalues (e.g., λ_min ≥ 0.01·λ_max) or add εI. Also: too-few-point voxels are skipped.
</details>

**Q5.** What makes GICP "generalized" — what does its cost `dᵀ(Σ_q + RΣ_pRᵀ)⁻¹d` say, and how does it subsume point-to-point and point-to-plane?

<details><summary>Solution</summary>

Each point carries its own local covariance (from its neighborhood, disc-shaped for surface points). The cost is the Mahalanobis distance of the residual under **both** points' uncertainty — plane-to-plane matching. Limits: Σ = I recovers point-to-point; Σ flat (ε in the normal direction) recovers point-to-plane. It's the One Equation with per-correspondence Σ.
</details>

**Q6.** A spinning LiDAR sweeps for 100 ms per scan while the vehicle moves. What artifact does this create, how is it corrected, and which module provides the tool?

<details><summary>Solution</summary>

Motion distortion (skewing): points at the end of the sweep are expressed in a sensor frame that has moved — straight walls curve. Fix: **deskewing** — per-point timestamps + a motion estimate; transform every point into a common frame (scan start/end) by interpolating the pose along the sweep. The motion between scans comes from IMU preintegration (Module 7, Track C) or constant-velocity assumption.
</details>

**Q7.** Nearest-neighbor search dominates scan-matching runtime. What structure is used, what are build/query complexities, and one trick real pipelines use to cut the cost?

<details><summary>Solution</summary>

kd-tree: build O(n log n), query O(log n) average (degrades in high dimensions — fine for 3D). Tricks: downsample with a voxel grid before matching, reuse the tree across GN iterations (rebuild only per target scan or per keyframe/local map), cap correspondence distance to skip far pairs early.
</details>

**Q8.** Your LiDAR odometry runs through a long straight featureless tunnel. Which DoF becomes unobservable, what does `JᵀJ` look like, and name two mitigations.

<details><summary>Solution</summary>

Translation **along the tunnel axis** — every plane constrains only its normal direction, and all normals are perpendicular to the axis. `JᵀJ` becomes (near-)singular with the small eigenvalue's eigenvector pointing down-tunnel — the solver drifts freely along it (Module 1 Q6, Module 3 Q8: same disease). Mitigations: fuse IMU/wheel odometry for that axis (Module 7 / NB06's error-state EKF), detect degeneracy via the eigenvalues and freeze the weak direction, or damp it (LM).
</details>
