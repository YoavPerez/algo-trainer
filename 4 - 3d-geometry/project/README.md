# Project: Camera Lens Calibration from Scratch

**Calibrate a real (or simulated) camera's intrinsic parameters and lens distortion model from a checkerboard calibration target — without using OpenCV.**

This is the exact workflow used in robotics, computer vision, and photogrammetry. You'll implement the full pipeline: feature detection → initial parameter estimation → nonlinear refinement → uncertainty quantification.

> **When**: the required core project — do it **after Module 4 NB01** (camera model) and before
> Module 5. It is the payoff of Module 3 (your own Gauss-Newton/LM, IRLS, RANSAC) applied to the
> camera model of Module 4 NB01. NB02–04 of Module 4 are not needed for it, so you may do the
> project right after NB01 or at the end of the module.
>
> **Rotations**: each board pose needs a 3-parameter rotation. Use the Rodrigues rotation vector
> exactly as given in the starter code — treat it as a black box for now. Module 5 explains why it
> works (it is `exp_so3`) and why adding increments to it is only safe for small updates.

### Contract (what goes in, what must come out)

| | |
|---|---|
| **Input** | `simulate_calibration_dataset(n_images=10, noise_std=0.3, outlier_frac=0.05, seed=0)` — your Phase 1 function, with ground truth `fx=fy=800, cx=320, cy=240, k1=-0.25, k2=0.08` on a 640×480 image (fixed, so results are comparable). |
| **Output** | `calibrate(observations) -> dict(K, dist, rvecs, tvecs, cov, rms, inlier_mask)` — one function, no OpenCV inside. |
| **Done when** | every box in the Evaluation Checklist below is ticked with a measured number. |

---

## What You're Building

A calibration system that takes as input:
- A set of images of a known checkerboard pattern (or a simulated equivalent)
- The known physical dimensions of the checkerboard squares

And produces as output:
- Camera intrinsics: `fx, fy, cx, cy`
- Distortion coefficients: `k1, k2` (radial). *(Tangential `p1, p2` are an optional extension — the model, parameter vector, and starter code below use radial-only.)*
- Per-image extrinsics: rotation and translation of the board relative to the camera
- Uncertainty estimates: confidence intervals on all parameters
- Reprojection error: how well the calibrated model explains the observations

---

## Background — The Camera Model

A 3D point `P_w = (X, Y, Z)` in world coordinates is projected to 2D image pixel `(u, v)` by:

**Step 1**: Transform to camera frame: `P_c = R · P_w + t`

**Step 2**: Perspective projection: `(x', y') = (X_c/Z_c, Y_c/Z_c)`

**Step 3**: Apply radial distortion:
```
r² = x'² + y'²
x'' = x'(1 + k1·r² + k2·r⁴)
y'' = y'(1 + k1·r² + k2·r⁴)
```

**Step 4**: Apply intrinsic matrix:
```
u = fx · x'' + cx
v = fy · y'' + cy
```

Parameters: `[fx, fy, cx, cy, k1, k2]` (6 intrinsics) + `[rx, ry, rz, tx, ty, tz]` per image (6 extrinsics × n_images).

---

## Project Phases

### Phase 1: Simulate Calibration Data
**Goal**: Build a realistic synthetic dataset so you can verify your solution against ground truth.

Key tasks:
- Implement the full projection pipeline (steps 1–4 above) as a Python function
- Generate a 7×6 checkerboard with 25mm squares
- Simulate 10 images with the board at different positions/orientations
- Add realistic 2D detection noise (0.3 pixel std)
- Add 5% outlier corners (mismatched detections)

Deliverables:
- Function `project_points(P_world, R, t, intrinsics, distortion)` → pixel coordinates
- Function `simulate_calibration_dataset(n_images=10, noise_std=0.3)` → list of `(corners_2d, board_3d)`
- Visualization: plot all simulated views showing the board pose in 3D

---

### Phase 2: Linear Initial Estimate (DLT)
**Goal**: Get a good initial guess for the intrinsics using the Direct Linear Transform before nonlinear refinement.

Key tasks:
- For each image, compute the homography `H` from board plane to image (4+ point DLT — Module 3 NB07). Since Phase 1 injected ~5% outlier corners, wrap the DLT in RANSAC (Module 3 NB07) here, or the linear estimate and Zhang's step will be corrupted before you ever reach the Phase-4 robust refinement.
- Extract intrinsic parameters from the homographies using **Zhang's method** (linear system built from the constraints `hᵢᵀ B hⱼ`). Note: Zhang's method is **not covered in the notebooks** — derive it here from the two constraints per homography (orthonormality of the rotation columns); it's the one genuinely new technique in this project.
- This gives `[fx, fy, cx, cy]` — no distortion yet

Key questions:
- What is the condition number of the DLT system? How many images are needed for a well-conditioned system?
- How far is the linear estimate from the true intrinsics? (Expect `fx, fy` within ~5–10%, but the **principal point `cx, cy` can be off by 10–40%** — Zhang's linear method ignores lens distortion, so it biases the principal point. This is normal and is exactly what Phase 3 fixes.)

Deliverables:
- Function `compute_homography(pts_src, pts_dst)` → 3×3 H (DLT)
- Function `zhang_intrinsics(homographies)` → `[fx, fy, cx, cy]`
- Table: linear estimate vs true values vs final nonlinear estimate

---

### Phase 3: Nonlinear Refinement with Analytical Jacobian
**Goal**: Refine all parameters simultaneously using nonlinear LS with a manually-derived Jacobian.

Key tasks:
- Stack all observations into one residual vector: `r = [u_obs - u_pred; v_obs - v_pred]` for all points in all images
- Parameter vector: `θ = [fx, fy, cx, cy, k1, k2, r1_1, t1_1, ..., r10_6, t10_6]`
- Derive the full Jacobian `∂r/∂θ` analytically (chain rule through the projection pipeline)
- Verify Jacobian with finite differences before running the solver
- Solve with **your own Gauss-Newton / Levenberg-Marquardt loop** from Module 3 NB03–04 (this is the
  point of the module — and `FINAL_ASSESSMENT` Gate 2 requires GN written from scratch, *no*
  `scipy.optimize`). Add LM damping for robustness. Use `scipy.optimize.least_squares` only as
  an optional end-of-phase cross-check that your solver reached the same minimum.

Key questions:
- How many parameters total? How many residuals?
- Which parameters are most uncertain (largest diagonal of the covariance matrix)?
- Does the initialization strategy (Phase 2) matter? Try random initialization too.

Deliverables:
- Function `full_residuals(theta, observations)` → residual vector
- Function `full_jacobian(theta, observations)` → Jacobian matrix
- Converged parameter vector with covariance matrix
- Reprojection error histogram: before and after nonlinear refinement

---

### Phase 4: Robustification and Outlier Detection
**Goal**: Handle mismatched corners (outliers in the 2D observations).

Key tasks:
- After Phase 3 convergence, compute per-point reprojection errors
- Classify as outlier if error > 2 pixels (or 2σ from the distribution)
- Re-run the solver excluding outliers
- Alternatively: switch your solver to IRLS with Huber weights (Module 3 NB05) and compare. (`scipy.optimize.least_squares(loss='huber')` is allowed only as a cross-check.)

Key questions:
- Which outlier strategy works better for calibration: hard rejection vs Huber loss?
- How does the reprojection error distribution change after outlier removal?
- Can you identify *which* images have the most outliers? What does that tell you?

Deliverables:
- Outlier detection function: `classify_outliers(residuals, threshold)` → mask
- Comparison table: reprojection error with and without outlier handling
- Per-image reprojection error bar chart

---

## Starter Code

```python
import numpy as np
import scipy.optimize
import matplotlib.pyplot as plt

def rotation_matrix(rvec):
    """Rodrigues formula: rotation vector (3,) → rotation matrix (3,3)"""
    angle = np.linalg.norm(rvec)
    if angle < 1e-10:
        return np.eye(3)
    axis = rvec / angle
    K = np.array([[0, -axis[2], axis[1]],
                  [axis[2], 0, -axis[0]],
                  [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle)*K + (1 - np.cos(angle))*(K @ K)

def project_points(P_world, rvec, tvec, fx, fy, cx, cy, k1=0.0, k2=0.0):
    """
    Project 3D world points to 2D image pixels.
    
    Args:
        P_world: (n, 3) 3D points in world frame
        rvec: (3,) rotation vector (Rodrigues)
        tvec: (3,) translation vector
        fx, fy: focal lengths
        cx, cy: principal point
        k1, k2: radial distortion coefficients
    
    Returns:
        pixels: (n, 2) projected pixel coordinates
    """
    R = rotation_matrix(rvec)
    # Transform to camera frame
    P_cam = (R @ P_world.T).T + tvec  # (n, 3)
    # Perspective divide
    x = P_cam[:, 0] / P_cam[:, 2]
    y = P_cam[:, 1] / P_cam[:, 2]
    # Radial distortion
    r2 = x**2 + y**2
    distortion = 1 + k1*r2 + k2*r2**2
    x_d = x * distortion
    y_d = y * distortion
    # Apply intrinsics
    u = fx * x_d + cx
    v = fy * y_d + cy
    return np.column_stack([u, v])

def generate_checkerboard(rows=6, cols=7, square_size=25.0):
    """Generate 3D corner positions of a checkerboard (in mm, lying in Z=0 plane)."""
    pts = []
    for r in range(rows):
        for c in range(cols):
            pts.append([c * square_size, r * square_size, 0.0])
    return np.array(pts)  # (rows*cols, 3)

# Your task: implement simulate_calibration_dataset, compute_homography,
# zhang_intrinsics, full_residuals, full_jacobian
```

---

## Evaluation Checklist

- [ ] Phase 1: `project_points` matches OpenCV `cv2.projectPoints` to within 1e-6 pixels (no OpenCV in your solver, but use it for verification)
- [ ] Phase 2: Linear estimate of `fx, fy` within ~10% of truth. (Do **not** expect `cx, cy` within 5% — the linear estimate ignores distortion, so the principal point is routinely 10–40% off; that's what Phase 3 corrects. On distortion-free synthetic data all four should come within ~1%.)
- [ ] Phase 3: Final reprojection error < 0.5 pixels RMS on noiseless data; < 1.0 pixel RMS on noisy data
- [ ] Phase 3: Jacobian verification: `max|J_analytical - J_numerical| < 1e-4`
- [ ] Phase 4: Outlier detection flags ≥ 80% of injected outliers with ≤ 10% false alarm rate
- [ ] Bonus: Implement the Rodrigues Jacobian `∂R/∂rvec` analytically (hard but rewarding)

---

## Connection to the Notebooks

| Phase | Concepts from notebooks |
|---|---|
| Phase 1 | Camera model, distortion, projection (Module 4 NB01); residual setup (Module 3 NB02) |
| Phase 2 | Linear LS / SVD null-space (Module 3 NB01, Module 1 NB06); homography DLT + RANSAC (Module 3 NB07); **Zhang's method — not in the notebooks, derived here** |
| Phase 3 | Analytical Jacobian (Module 3 NB02), Gauss-Newton (NB03), LM (NB04); parameter covariance `σ²(JᵀJ)⁻¹` (Module 2 NB06) |
| Phase 4 | Robust LS / IRLS / Huber (Module 3 NB05); outlier detection / RANSAC (Module 3 NB07) |
