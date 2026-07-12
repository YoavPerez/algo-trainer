# SO(3), SE(3), and Lie Groups

Rotations don't live in a vector space — they live on a curved manifold. This module makes that precise and shows you how to do calculus (derivatives, optimization, uncertainty) on that manifold. Every modern SLAM system, from ORB-SLAM to GTSAM to Ceres, is built on these ideas.

## Structure

```
5 - lie-groups/
├── intro/          ← Why Euler angles break, vocabulary, the key insight
├── zero-to-hero/   ← 7 notebooks: rotation reps → SO(3) → SE(3) → derivatives → optimization → PnP → BA
└── project/        ← Point cloud registration with ICP on SE(3)
```

(Track A's second project — monocular visual odometry on KITTI — lives in `4 - 3d-geometry/project/` and is done after NB06–07 here.)

## Learning Path

1. **`intro/`** — the motivation (gimbal lock demo + why `+` is wrong for rotations)
2. **`zero-to-hero/`** notebooks 01–05 in order
3. **`project/`** — ICP from scratch, optimized properly on SE(3)

**Core/track split**: NB01–05 are part of the required core — pass `CHECKPOINT.md` before moving on. NB06–07 (PnP, bundle adjustment) and the projects form **Track A — Visual SLAM**; return here if you pick that track.

## Prerequisites

Needs module 1 (rotation matrices, eigenvalues), module 3 (Gauss-Newton), and module 4 (camera poses, rigid body transforms). Module 4's camera extrinsics `[R|t]` are elements of SE(3) — this module explains what that means and how to optimize them properly.

## Topics Covered

| Topic | Notebook |
|---|---|
| Euler angles, rotation matrices, quaternions — representations and their tradeoffs | 01 |
| SO(3) as a Lie group — skew-symmetric generators, exponential map, logarithm | 02 |
| SE(3) as a Lie group — twists, screws, adjoint | 03 |
| Derivatives on manifolds — perturbation model, right/left Jacobians | 04 |
| Optimization on manifolds — Gauss-Newton on SE(3), retraction, connection to BA | 05 |
| PnP and pose estimation — camera pose from 2D–3D correspondences *(Track A)* | 06 |
| Bundle adjustment — joint optimization of poses and structure *(Track A)* | 07 |

## Dependencies

```bash
pip install numpy matplotlib scipy spatialmath-python jupyter
```

(`spatialmath-python` is used for verification only — you implement everything from scratch first.)

## Why This Matters for SLAM

Every time a SLAM system "updates a pose estimate," it is doing optimization on SE(3). If you treat the `[rx, ry, rz, tx, ty, tz]` vector as a plain vector and add gradient steps to it, you break the rotation constraint after the first step. The correct approach — used in g2o, GTSAM, Ceres, and every serious SLAM backend — is:

```
x_new = x_old ⊕ exp(δ)   (update via exponential map)
```

where `δ` is a small tangent vector and `exp` maps it back onto the manifold. Notebook 05 implements this for both SO(3) and SE(3).
