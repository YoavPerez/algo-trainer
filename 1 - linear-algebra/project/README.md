# Project: Motion Capture Pose Estimator

**Build a system that reads a noisy sequence of 2D skeleton keypoints and recovers the joint angles of a planar (2D) articulated body.**

This project ties together every major topic from this module:
- Transform matrices → coordinate systems between joints
- Jacobian → solving inverse kinematics to find joint angles from positions
- SVD → denoising keypoint positions
- Eigenvalues/PCA → reducing the high-dimensional pose space

---

## What You're Building

| | |
|---|---|
| **Input** | `synthesize_pose_sequence(n_frames=200, noise_std=0.02, seed=42)` from the starter code: 200 frames × 16 joints × (x, y), noisy. The generator also returns the clean keypoints and true angles — use those **only for scoring**, never inside your pipeline. |
| **Output** | (1) denoised keypoint sequence, (2) 15 relative joint angles per frame, (3) a `PoseSpaceModel`, (4) one summary figure. |
| **Done when** | every Evaluation Criterion below is met with a measured number. |

Why planar: recovering *3D* angles from one 2D view is ill-posed (depth ambiguity) — see the Phase 3 note. The 3D lift is the bonus.

---

## Project Phases

### Phase 1: Data & Coordinate System Setup
**Goal**: Load 2D keypoints and establish a local coordinate frame for each body segment.

Key questions to answer:
- How do you represent a bone as a transform matrix?
- How do you define a "local" coordinate frame for the hip, shoulder, etc.?
- How do you handle the root (hip) global position separately from joint angles?

Hints:
- Each bone = a 2D rigid transform: rotation by its joint angle, then translation by its length
- Use 2D homogeneous coordinates (3×3 matrices) for composability
- The global pose = product of all parent-to-child transforms from root

Deliverable: A function `build_skeleton_transforms(angles)` that returns a dict of 3×3 matrices (joint frame → world), one per joint, and reproduces the starter's `forward_kinematics` positions to 1e-12. (Writing FK yourself as a product of matrices is the point; the starter version uses angle sums, which only works in 2D — think about why.)

---

### Phase 2: Denoising with SVD
**Goal**: Raw 2D keypoints from vision models are noisy. Apply SVD-based filtering across a sequence of frames.

Key questions to answer:
- If you stack N frames of keypoints into a matrix, what does SVD tell you?
- How many singular values do you keep to remove noise without losing real motion?
- How do you choose the rank? (look at the singular value spectrum)

Hints:
- Matrix shape: (N_frames, N_keypoints * 2) — subtract the per-column mean first
- The dominant singular vectors capture the main motion patterns
- The noise tends to live in high-index singular values (small values)

Deliverable: A function `denoise_keypoints(sequence, k)` that returns the smoothed keypoint sequence.

---

### Phase 3: Joint-Angle Estimation via Jacobian IK

> **Why 2D, not 3D.** Recovering *3D* joint angles from a *single* 2D view is ill-posed —
> depth is ambiguous (the classic front/back flip), so many 3D poses reproject to the same
> 2D keypoints, and `synthesize_pose_sequence` gives you only 2D positions with no 3D
> ground truth to check against. So we solve the well-posed problem: fit the angles of a
> **planar (2D) articulated skeleton** so its forward kinematics reproduce the observed 2D
> keypoints. This is exactly the Jacobian IK from notebook 04, extended to a chain — and it
> *is* checkable (the reprojection residual must go to zero). Lifting to true 3D angles needs
> either multiple views or a known depth prior; treat that as the bonus below.

**Goal**: Given 2D keypoints, recover the 2D joint angles that best reproduce them.

Key questions to answer:
- Write the forward kinematics `f(θ) → 2D joint positions` for a chain of bones (each bone
  is a rotation by `θ_i` about its parent, then a translation of the bone length).
- What is the Jacobian `∂f/∂θ` of the joint positions w.r.t. the angles?
- How do you iteratively solve `θ ← θ + J⁺ (p_observed − f(θ))` using the Jacobian pseudoinverse?

Hints:
- Use the arm IK approach from notebook 04, extended to multiple chained joints
- Handle near-singular configurations by adding a small damping term — `δθ = Jᵀ(JJᵀ + λ²I)⁻¹ e` (DLS: damped least squares). NB04 only shows the plain pseudoinverse `J⁺`; DLS is a one-line extension of it (add `λ²I` before inverting), not covered in the notebook.
- Validate by checking the **reprojection residual** `‖f(θ*) − keypoints_2d‖` per joint

Deliverable: A function `estimate_angles(keypoints_2d, skeleton_model)` that returns 2D joint angles in degrees, plus the final reprojection residual per joint.

---

### Phase 4: Pose Space Analysis with PCA
**Goal**: Analyze the distribution of poses in your dataset and find the most common motion patterns.

Key questions to answer:
- If you have 1000 frames, what are the dominant "pose modes"?
- Can you represent any pose as a weighted sum of a few basis poses?
- How does this enable pose compression, anomaly detection, or style transfer?

Hints:
- Stack all angle vectors into a matrix (N_frames × N_joints)
- Apply PCA (eigendecomposition of covariance matrix)
- Project new poses onto the top-k PC axes to get a compact representation
- Poses far from the mean in PCA space are anomalous (useful for injury detection)

Deliverable: A class `PoseSpaceModel` with `fit(poses)`, `encode(pose)`, `decode(code)` methods.

---

### Phase 5: Visualization & Demo
**Goal**: Put it all together in an interactive visualization.

Build a simple animation that:
1. Shows raw 2D keypoints (noisy)
2. Shows SVD-denoised keypoints
3. Shows the stick figure re-drawn from your *estimated angles* via forward kinematics
4. Shows the PCA representation (2D scatter of all poses, with current pose highlighted)

Tools: matplotlib animation or a simple OpenCV overlay.

---

## Starter Code

```python
import numpy as np
import matplotlib.pyplot as plt

# (parent, child, bone_length [m], rest angle relative to parent bone [deg], swing amplitude [deg], phase [rad])
SKELETON = [
    ('hip',        'spine',      0.30,  90,  4, 0.0),
    ('spine',      'neck',       0.30,   0,  3, 0.5),
    ('neck',       'head',       0.15,   0,  6, 1.0),
    ('neck',       'l_shoulder', 0.20,  90,  0, 0.0),
    ('neck',       'r_shoulder', 0.20, -90,  0, 0.0),
    ('l_shoulder', 'l_elbow',    0.25,  90, 25, 0.0),
    ('l_elbow',    'l_wrist',    0.22,   0, 15, 0.8),
    ('r_shoulder', 'r_elbow',    0.25, -90, 25, np.pi),
    ('r_elbow',    'r_wrist',    0.22,   0, 15, np.pi + 0.8),
    ('hip',        'l_hip',      0.10, 180,  0, 0.0),
    ('hip',        'r_hip',      0.10,   0,  0, 0.0),
    ('l_hip',      'l_knee',     0.40,  90, 20, np.pi),
    ('l_knee',     'l_ankle',    0.38,   0, 15, np.pi - 1.0),
    ('r_hip',      'r_knee',     0.40, -90, 20, 0.0),
    ('r_knee',     'r_ankle',    0.38,   0, 15, -1.0),
]
JOINTS = ['hip'] + [b[1] for b in SKELETON]

def forward_kinematics(angles, root=(0.0, 0.9)):
    """angles: (n_bones,) relative joint angles [rad], one per SKELETON entry.
    Returns (n_joints, 2) positions in JOINTS order. A bone's absolute direction is its
    parent bone's absolute direction + its own relative angle (root bones are relative to +x)."""
    pos = {'hip': np.asarray(root, float)}
    absdir = {'hip': 0.0}
    for (parent, child, L, *_), th in zip(SKELETON, angles):
        a = absdir[parent] + th
        absdir[child] = a
        pos[child] = pos[parent] + L * np.array([np.cos(a), np.sin(a)])
    return np.array([pos[j] for j in JOINTS])

def synthesize_pose_sequence(n_frames=200, noise_std=0.02, seed=42):
    """Walking-like motion generated by forward kinematics, so bone lengths are exact.
    Returns dict: angles_true (n, n_bones) [rad], clean (n, n_joints, 2), noisy (n, n_joints, 2)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, n_frames)          # two gait cycles
    rest = np.radians([b[3] for b in SKELETON])
    amp = np.radians([b[4] for b in SKELETON])
    ph = np.array([b[5] for b in SKELETON])
    angles = rest + amp * np.sin(t[:, None] + ph)
    clean = np.stack([forward_kinematics(a) for a in angles])
    noisy = clean + rng.normal(0, noise_std, clean.shape)
    return dict(angles_true=angles, clean=clean, noisy=noisy, joints=JOINTS)
```

---

## Evaluation Criteria

Reference numbers below were measured on the default `seed=42` sequence.

- [ ] Phase 1: your matrix-product FK matches the starter `forward_kinematics` to 1e-12 on 10 random angle vectors
- [ ] Phase 2: denoised keypoint RMSE (vs clean) ≤ 0.5 × the noisy RMSE (reference: 0.020 → 0.008 at k = 3–4). Report the singular value spectrum and **justify k from it** — not from the clean data
- [ ] Phase 3: on the *clean* keypoints, IK residual < 1e-6 and max angle error < 0.01°; on the noisy sequence, joint-angle RMSE after denoising ≤ ½ of the RMSE without denoising (reference: 8.2° → 2.5°)
- [ ] Phase 3: damping used; show one frame where undamped `J⁺` misbehaves (or argue why none does on this data)
- [ ] Phase 4: report how many components explain 90% / 99% of the *angle* variance, and explain from the generator why that number is so small (hint: what drives every joint?)
- [ ] Phase 5: one figure with four panels — noisy vs denoised keypoints, FK-from-estimated-angles stick figure, singular value spectrum, PCA scatter with current frame highlighted
- [ ] Bonus: Apply to real MediaPipe output from your webcam
- [ ] Bonus (hard): lift to true 3D angles using *two* synthetic views (stereo), or a known-depth prior — and show the single-view ambiguity explicitly
