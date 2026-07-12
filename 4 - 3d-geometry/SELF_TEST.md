# Module 4 Self-Test — 3D Geometry

Take this **after NB01–04**, before continuing the core with Module 5. (The VO project comes later, in Track A.) Closed-book. Passing bar: 7/8.

---

**Q1.** `K = [[500, 0, 320], [0, 500, 240], [0, 0, 1]]`. Project the camera-frame point `P = (0.2, −0.1, 2.0)`. What does each K entry mean?

<details><summary>Solution</summary>

Normalize: `(x, y) = (0.2/2, −0.1/2) = (0.1, −0.05)`. Pixels: `u = 500·0.1 + 320 = 370`, `v = 500·(−0.05) + 240 = 215`. Entries: `f = 500` px (focal length in pixel units), `(320, 240)` = principal point (where the optical axis hits the sensor).
</details>

**Q2.** Why is the camera matrix `P = K[R|t]` a 3×4 matrix and not 3×3? What information is irrecoverably lost when projecting?

<details><summary>Solution</summary>

It maps homogeneous 3D (4-vectors) to homogeneous 2D (3-vectors). `[R|t]` moves world points into the camera frame (extrinsics — an SE(3) element, as Module 5 makes precise); `K` maps camera rays to pixels. Lost: **depth** — every point on the ray through the pixel projects identically. That loss is why triangulation, stereo, and monocular scale ambiguity exist.
</details>

**Q3.** State the epipolar constraint for a point pair `(x₁, x₂)` in two views. Geometrically, what does it buy you when searching for a correspondence?

<details><summary>Solution</summary>

`x₂ᵀ F x₁ = 0` (or `x̂₂ᵀ E x̂₁ = 0` in normalized coordinates). Given `x₁`, its match in image 2 must lie on the **epipolar line** `ℓ₂ = F x₁` — the 2D search collapses to 1D. This is the geometric backbone of stereo matching and two-view VO.
</details>

**Q4.** Given `R` and `t` between two calibrated views, write `E`. Why does `E` have only 5 degrees of freedom while `F` has 7?

<details><summary>Solution</summary>

`E = [t]× R` (`[t]×` = skew-symmetric cross-product matrix, the `hat` operator of Module 5). DoF: rotation 3 + translation direction 2 (scale is unobservable) = **5**. `F = K₂⁻ᵀ E K₁⁻¹` adds unknown intrinsics: a general rank-2 3×3 matrix up to scale = 9 − 1 (scale) − 1 (det = 0) = **7**.
</details>

**Q5.** Why does the 8-point algorithm fail without coordinate normalization, and what is the standard normalization?

<details><summary>Solution</summary>

Pixel coordinates (~10²) make the DLT matrix entries span ~1 to ~10⁴ — horribly conditioned, so the SVD solution is noise-dominated. Normalize each image: translate to centroid, scale so mean distance from origin is √2 (Hartley). Solve, then denormalize `F = T₂ᵀ F̂ T₁`. Also enforce rank 2 by zeroing the smallest singular value.
</details>

**Q6.** In feature matching, what is Lowe's ratio test and why does it reject matches better than a plain distance threshold?

<details><summary>Solution</summary>

Accept a match only if `d(best) / d(second-best) < ~0.75`. A plain threshold can't be tuned globally — descriptor distances vary by texture. The ratio measures **distinctiveness**: in repetitive texture, best and second-best are similar and the match is ambiguous regardless of absolute distance. Survivors still include outliers → RANSAC on E/F afterwards.
</details>

**Q7.** Sketch DLT triangulation: given `x₁ = P₁X` and `x₂ = P₂X`, how do you turn two projections into a linear system for `X`?

<details><summary>Solution</summary>

Each projection gives `xᵢ × (PᵢX) = 0` (cross product kills the unknown homogeneous scale) → 2 independent linear equations per view. Stack into `A X = 0` (4×4), solve as the smallest-singular-vector of `A` (SVD). Refine by minimizing reprojection error with one Gauss-Newton step (Module 3).
</details>

**Q8.** Two cameras 10 cm apart triangulate a point 1 m away, then a point 50 m away. Qualitatively compare the depth uncertainty and explain the geometric cause.

<details><summary>Solution</summary>

Depth error grows roughly with **depth² / baseline**: at 1 m it's millimeters; at 50 m the rays are nearly parallel and a sub-pixel matching error swings the intersection by meters. Consequences: stereo has a useful range limit, and small-baseline (consecutive-frame) triangulation in VO is noisy — why VO prefers keyframes with parallax.
</details>
