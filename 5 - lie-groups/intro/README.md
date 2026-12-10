# SO(3)/SE(3) — Intro

## The Problem With Euler Angles

Run this first:

```python
import numpy as np

def euler_to_R(roll, pitch, yaw):
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(roll), -np.sin(roll)],
                   [0, np.sin(roll),  np.cos(roll)]])
    Ry = np.array([[ np.cos(pitch), 0, np.sin(pitch)],
                   [0, 1, 0],
                   [-np.sin(pitch), 0, np.cos(pitch)]])
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0],
                   [np.sin(yaw),  np.cos(yaw), 0],
                   [0, 0, 1]])
    return Rz @ Ry @ Rx

# What happens at pitch = ±90°?
R = euler_to_R(roll=0.3, pitch=np.pi/2, yaw=0.7)
print('Determinant:', np.linalg.det(R))       # should be 1.0
print('R @ Rᵀ:', np.round(R @ R.T, 6))       # should be I

# Try to recover Euler angles back
# ... many implementations fail here (gimbal lock)
pitch = np.arcsin(-R[2, 0])
if abs(np.cos(pitch)) > 1e-6:
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw  = np.arctan2(R[1, 0], R[0, 0])
else:
    roll = 0.0  # ← indeterminate! roll and yaw are coupled — this is gimbal lock
    yaw  = np.arctan2(-R[0, 1], R[1, 1])

print(f'Recovered: roll={roll:.3f} (true: 0.300), yaw={yaw:.3f} (true: 0.700)')
# At pitch=90°, roll and yaw cannot be recovered independently
```

This is **gimbal lock** — one degree of freedom is lost because two rotation axes align. It's not just a numerical issue: at `pitch = ±90°`, the Euler angle parameterization is genuinely singular.

---

## Skip Test: Already Know This?

Take **`../SKIP_TEST.md`** before the notebooks (closed-book): big-picture questions mapped to notebooks, plus a from-memory coding check. Its decision table says what you may skip. Gates (`CHECKPOINT.md`) and required projects still apply.

---

## Why `R_new = R_old + gradient_step` Is Wrong

Rotation matrices must satisfy two constraints: `RᵀR = I` and `det(R) = 1`. If you update a rotation matrix by adding anything to it, those constraints are violated:

```python
R = np.eye(3)                          # valid rotation
R_broken = R + 0.1 * np.random.randn(3, 3)  # NOT a valid rotation
print(np.linalg.det(R_broken))         # not 1.0
print(R_broken.T @ R_broken)           # not I
```

The space of valid rotation matrices is not a linear subspace — it's a curved surface in ℝ⁹. To move along it, you need the exponential map.

---

## Background Videos — Mapped to Notebooks

| Watch first | Then open |
|---|---|
| [3Blue1Brown — Quaternions and 3D rotation](https://www.youtube.com/watch?v=zjMuIxRvygQ) (30 min) — the visual intuition | `01_rotation_representations.ipynb` |
| [3Blue1Brown — Linear transformations and matrices (ch3)](https://www.youtube.com/watch?v=kYB8IZa5AuE) (10 min) — rotation matrices as linear maps | `01_rotation_representations.ipynb` |
| [3Blue1Brown — Three-dimensional linear transformations (ch5)](https://www.youtube.com/watch?v=rHLEWRxRGiM) (5 min) — 3D matrix geometry | `01_rotation_representations.ipynb`, `02_so3_lie_group.ipynb`, `03_se3_lie_group.ipynb` |
| [Joan Sola — A micro Lie theory (lecture)](https://www.youtube.com/watch?v=nHOcoIyJj2o) (50 min) — the key theoretical reference | `02_so3_lie_group.ipynb`, `04_derivatives_on_manifolds.ipynb` |
| [3Blue1Brown — Taylor series (ch8)](https://www.youtube.com/watch?v=3d6DsjIBzJ4) (22 min) — the matrix exponential is a Taylor series | `02_so3_lie_group.ipynb` |
| [Cyrill Stachniss — Lie Groups in SLAM](https://www.youtube.com/watch?v=QR1p0Rabuww) (42 min) | `03_se3_lie_group.ipynb`, `05_optimization_on_manifolds.ipynb` |
| [3Blue1Brown — Matrix multiplication as composition (ch4)](https://www.youtube.com/watch?v=XkY2DOUCWMU) (10 min) — SE(3) group operation | `03_se3_lie_group.ipynb` |
| [3Blue1Brown — Derivatives (Essence of Calculus ch2)](https://www.youtube.com/watch?v=9vKqVkMQHKk) (17 min) — foundation for perturbation models | `04_derivatives_on_manifolds.ipynb`, `05_optimization_on_manifolds.ipynb` |
| [3Blue1Brown — The chain rule (Essence of Calculus ch4)](https://www.youtube.com/watch?v=YG15m2VwSjA) (8 min) — chain rule on manifolds | `04_derivatives_on_manifolds.ipynb` |
| [3Blue1Brown — Jacobian matrix and determinant](https://www.youtube.com/watch?v=wCZ1VEmVjVo) (15 min) — the right Jacobian of SO(3) | `04_derivatives_on_manifolds.ipynb`, `06_pnp_and_pose_estimation.ipynb`, `07_bundle_adjustment.ipynb` |
| [Khan Academy — Jacobian](https://www.youtube.com/watch?v=bohL918kXQk) (10 min) — complementary Jacobian intuition | `04_derivatives_on_manifolds.ipynb` |
| [3Blue1Brown — Gradient descent, how neural networks learn](https://www.youtube.com/watch?v=IHZwWFHWa-w) (21 min) — foundation for Gauss-Newton and LM | `05_optimization_on_manifolds.ipynb`, `07_bundle_adjustment.ipynb` |
| [First Principles of Computer Vision — Pose Estimation (PnP)](https://www.youtube.com/watch?v=MnTFWl0PFBs) (25 min) — the PnP problem | `06_pnp_and_pose_estimation.ipynb` |
| [3Blue1Brown — Singular value decomposition (ch15)](https://www.youtube.com/watch?v=mBcLRGuAFUk) (22 min) — SVD used in DLT and SO(3) projection | `06_pnp_and_pose_estimation.ipynb`, `07_bundle_adjustment.ipynb` |
| [Cyrill Stachniss — Bundle Adjustment](https://www.youtube.com/watch?v=sobyKHwgB0Y) (44 min) — joint camera and point optimization | `07_bundle_adjustment.ipynb` |

**Essential reading**: [Joan Sola — A micro Lie theory for state estimation in robotics](https://arxiv.org/abs/1812.01537) — the definitive practical reference. Dense but precise. Read sections 1–4 alongside notebooks 01–03.

---

## Core Vocabulary

| Term | Plain English |
|---|---|
| Lie group | A group that is also a smooth manifold (SO(3) and SE(3) are Lie groups) |
| Lie algebra `𝔰𝔬(3)` | The tangent space at the identity — a 3D vector space of skew-symmetric matrices |
| Exponential map `exp: 𝔰𝔬(3) → SO(3)` | Maps a tangent vector (rotation vector `φ`) to a rotation matrix (Rodrigues formula) |
| Logarithm `log: SO(3) → 𝔰𝔬(3)` | Inverse of exp — maps a rotation matrix back to the tangent vector |
| Skew-symmetric matrix `[φ]×` | The 3×3 matrix form of a 3D vector used in the Lie algebra: `[φ]× v = φ × v` |
| Adjoint `Ad_X` | How the Lie algebra transforms under group conjugation |
| Perturbation model | Parameterize an update as `R_new = R_old · exp(δφ)` where `δφ` is a small tangent vector |
| Right Jacobian `J_r` | `∂ exp(φ + δ) / ∂ δ` — maps from tangent space increments to SO(3) increments |

---

## The Key Insight (read carefully)

Every rotation `R ∈ SO(3)` can be written as `R = exp([φ]×)` where `φ ∈ ℝ³` is a rotation vector (axis × angle). This is the **Rodrigues formula**:

```
exp([φ]×) = I + sin(θ)/θ · [φ]× + (1 - cos(θ))/θ² · [φ]×²
```

where `θ = ||φ||` is the rotation angle and `φ/θ` is the rotation axis.

The inverse — `log(R)` — recovers `φ` from `R`. Together, `exp` and `log` let you:
1. **Update** a rotation: `R_new = R_old · exp([δφ]×)` (stays on SO(3))
2. **Interpolate** between rotations: `R(t) = R_0 · exp(t · log(R_0ᵀR_1))` (geodesic)
3. **Differentiate** functions of rotations: `∂f(R·exp([δ]×))/∂δ |_{δ=0}` (left/right Jacobian)

This is the foundation of every SLAM backend.
