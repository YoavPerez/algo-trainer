# Module 4 Skip Test — 3D Geometry

**Purpose**: decide whether you already own this module. Take it **before** the notebooks: closed-book, ~40 min. Assumes Modules 1–3.

**Skipping does not skip the project**: the camera-calibration project in `project/` is the required core project — do it either way.

---

## Part 1 — Concepts

**Q1** *(NB01)* What does a camera throw away when it forms an image, and what can be recovered from a single image of an unknown scene? What do you need to get the rest back?

<details><summary>Must contain</summary>Depth: every point along a ray through the optical centre lands on the same pixel. From one image you get only ray directions (bearings). Depth needs a second viewpoint (stereo / motion), a known object size or a scene prior, or another sensor.</details>

**Q2** *(NB01)* Which camera parameters change when you (a) walk around with the camera, (b) zoom the lens? Why is lens distortion applied in normalized image coordinates and not in pixels?

<details><summary>Must contain</summary>(a) extrinsics `R, t`; (b) intrinsics (focal length, possibly principal point). Distortion is a property of the lens/optics, defined relative to the optical axis in metric-free normalized coordinates; applying it in pixels would mix it with the pixel scale and principal point.</details>

**Q3** *(NB02)* State the epipolar constraint in words. Why does it turn feature matching from a 2D search into a 1D search?

<details><summary>Must contain</summary>A point in image 1 defines a ray; its projection into image 2 is a line (the epipolar line) — the match must lie on it (`x₂ᵀ F x₁ = 0`). So you only search along that line instead of the whole image.</details>

**Q4** *(NB02)* From two images alone with a calibrated camera, you can recover the rotation between them but the translation only "up to scale". Why exactly is the scale lost, and how do real systems get it back?

<details><summary>Must contain</summary>Scaling the whole scene and the translation by the same factor produces identical images — the essential matrix `[t]×R` is defined only up to scale. Scale comes from a known baseline (stereo), an IMU, wheel odometry, GPS, or a known object size; a monocular system can only keep it consistent, not observe it.</details>

**Q5** *(NB03)* What makes a good feature point? Why do we need both a descriptor ratio test **and** RANSAC — doesn't one make the other redundant?

<details><summary>Must contain</summary>Repeatable (found again under viewpoint/lighting change), well-localized (corner-like), distinctive (descriptor unlike others). The ratio test removes ambiguous matches locally (best vs second best), but some wrong matches are still confident; RANSAC removes matches inconsistent with a single global geometric model. They catch different errors.</details>

**Q6** *(NB04)* Two views triangulate a point. How does depth uncertainty depend on baseline and on distance, and why is small parallax dangerous?

<details><summary>Must contain</summary>Depth error grows roughly with depth² / baseline: rays from the two cameras become nearly parallel, so a tiny angular (pixel) error moves the intersection a lot along the ray. With small parallax the triangulated depth is essentially unconstrained — that is why VO waits for enough baseline before triangulating.</details>

---

## Part 2 — Prove it in code (from memory, ≤ 30 min)

Implement `essential(R, t)` and `triangulate_dlt(P1, P2, x1, x2)` (linear triangulation of one point from two 3×4 projection matrices and its two pixel observations, via SVD).

```python
import numpy as np
rng = np.random.default_rng(0)
K = np.array([[500., 0, 320], [0, 500., 240], [0, 0, 1]])
a = 0.1
R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
t = np.array([-1.0, 0.0, 0.1])
P1 = K @ np.c_[np.eye(3), np.zeros(3)]; P2 = K @ np.c_[R, t]
X = np.c_[rng.uniform(-2, 2, (20, 2)), rng.uniform(4, 10, 20)]
proj = lambda P, X: (lambda h: h[:2] / h[2])(P @ np.r_[X, 1])

E = essential(R, t)
Kinv = np.linalg.inv(K)
for Xi in X:
    x1, x2 = proj(P1, Xi), proj(P2, Xi)
    n1, n2 = Kinv @ np.r_[x1, 1], Kinv @ np.r_[x2, 1]
    assert abs(n2 @ E @ n1) < 1e-10, "epipolar constraint violated"
    assert np.allclose(triangulate_dlt(P1, P2, x1, x2), Xi, atol=1e-8)
print("Module 4 skip test: code PASS")
```

---

## Decision

| Result | What to do |
|---|---|
| Q1–Q6 all pass **and** Part 2 passes | Skip the notebooks; do the calibration project (`project/`), then Module 5. |
| Missed 1–2 questions | Do only the notebooks named next to them, then the project. |
| Missed 3+ or Part 2 fails | Start at NB01. |
