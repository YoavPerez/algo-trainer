# Project: Motion Capture Pose Estimator

**Build a system that reads 2D skeleton keypoints from a video frame and estimates the 3D joint angles of a human body.**

This project ties together every major topic from this module:
- Transform matrices → coordinate systems between joints
- Jacobian → solving inverse kinematics to find joint angles from positions
- SVD → denoising keypoint positions
- Eigenvalues/PCA → reducing the high-dimensional pose space

---

## What You're Building

Input: 2D skeleton keypoints (x,y) from a pose estimation model (e.g., MediaPipe or OpenPose output).  
Output: Estimated 3D joint angles for each limb + a visualization of the reconstructed skeleton.

This is a simplified version of the core problem in motion capture, AR avatar control, and physical therapy analysis.

---

## Project Phases

### Phase 1: Data & Coordinate System Setup
**Goal**: Load 2D keypoints and establish a local coordinate frame for each body segment.

Key questions to answer:
- How do you represent a bone as a transform matrix?
- How do you define a "local" coordinate frame for the hip, shoulder, etc.?
- How do you handle the root (hip) global position separately from joint angles?

Hints:
- Each bone = a rigid transform: rotation + translation
- Use homogeneous coordinates (4×4 matrices) for composability
- The global pose = product of all parent-to-child transforms from root

Deliverable: A function `build_skeleton_transforms(keypoints_2d)` that returns a dict of 4×4 matrices, one per joint.

---

### Phase 2: Denoising with SVD
**Goal**: Raw 2D keypoints from vision models are noisy. Apply SVD-based filtering across a sequence of frames.

Key questions to answer:
- If you stack N frames of keypoints into a matrix, what does SVD tell you?
- How many singular values do you keep to remove noise without losing real motion?
- How do you choose the rank? (look at the singular value spectrum)

Hints:
- Matrix shape: (N_frames, N_keypoints * 2)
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
3. Shows the estimated 3D skeleton (stick figure with joint angles labeled)
4. Shows the PCA representation (2D scatter of all poses, with current pose highlighted)

Tools: matplotlib animation or a simple OpenCV overlay.

---

## Starter Code

```python
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Skeleton definition: list of (parent_joint, child_joint, bone_length)
SKELETON = [
    ('hip',    'spine',   0.3),
    ('spine',  'neck',    0.3),
    ('neck',   'head',    0.15),
    ('neck',   'l_shoulder', 0.2),
    ('neck',   'r_shoulder', 0.2),
    ('l_shoulder', 'l_elbow', 0.25),
    ('l_elbow',    'l_wrist', 0.22),
    ('r_shoulder', 'r_elbow', 0.25),
    ('r_elbow',    'r_wrist', 0.22),
    ('hip',    'l_hip',   0.1),
    ('hip',    'r_hip',   0.1),
    ('l_hip',  'l_knee',  0.4),
    ('l_knee', 'l_ankle', 0.38),
    ('r_hip',  'r_knee',  0.4),
    ('r_knee', 'r_ankle', 0.38),
]

def synthesize_pose_sequence(n_frames=100):
    """Generate synthetic 2D keypoints with noise, for testing."""
    np.random.seed(42)
    joints = [b[1] for b in SKELETON] + ['hip']
    t = np.linspace(0, 2*np.pi, n_frames)
    # Walking-like motion: hips sway, arms swing
    poses = {}
    poses['hip']        = np.column_stack([np.zeros(n_frames), 0.9*np.ones(n_frames)])
    poses['spine']      = poses['hip']  + np.column_stack([0.05*np.sin(t), 0.3*np.ones(n_frames)])
    poses['neck']       = poses['spine']+ np.column_stack([0,              0.3]) + np.random.randn(n_frames,2)*0.01
    poses['head']       = poses['neck'] + np.column_stack([0,              0.15])
    poses['l_shoulder'] = poses['neck'] + np.column_stack([-0.2, 0])
    poses['r_shoulder'] = poses['neck'] + np.column_stack([ 0.2, 0])
    poses['l_elbow']    = poses['l_shoulder'] + np.column_stack([-0.1, -0.2 - 0.05*np.sin(t)])
    poses['r_elbow']    = poses['r_shoulder'] + np.column_stack([ 0.1, -0.2 + 0.05*np.sin(t)])
    poses['l_wrist']    = poses['l_elbow'] + np.column_stack([0, -0.22])
    poses['r_wrist']    = poses['r_elbow'] + np.column_stack([0, -0.22])
    poses['l_hip']      = poses['hip'] + np.column_stack([-0.1, 0])
    poses['r_hip']      = poses['hip'] + np.column_stack([ 0.1, 0])
    poses['l_knee']     = poses['l_hip'] + np.column_stack([0.05*np.sin(t),   -0.4])
    poses['r_knee']     = poses['r_hip'] + np.column_stack([-0.05*np.sin(t),  -0.4])
    poses['l_ankle']    = poses['l_knee'] + np.column_stack([0, -0.38])
    poses['r_ankle']    = poses['r_knee'] + np.column_stack([0, -0.38])
    # Add noise
    for k in poses:
        poses[k] += np.random.randn(*poses[k].shape) * 0.02
    return poses
```

---

## Evaluation Criteria

- [ ] Phase 1: Transform matrices compose correctly (verify by checking root→wrist chain)
- [ ] Phase 2: SVD denoising reduces noise without losing motion (plot singular value spectrum)
- [ ] Phase 3: 2D IK converges for the arm chain to reprojection residual < 1e-3 (of the coordinate scale); handles near-singularities gracefully via damping
- [ ] Phase 4: PCA retains 90% of variance in ≤ 5 components
- [ ] Phase 5: Animation runs without crashing and clearly shows each phase's output
- [ ] Bonus: Apply to real MediaPipe output from your webcam
- [ ] Bonus (hard): lift to true 3D angles using *two* synthetic views (stereo), or a known-depth prior — and show the single-view ambiguity explicitly
