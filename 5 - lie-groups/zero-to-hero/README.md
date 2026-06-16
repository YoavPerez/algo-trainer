# SO(3)/SE(3) — Zero to Hero

Work through in order. Read the Joan Sola micro Lie theory paper sections alongside the notebooks.

| Notebook | Topic | Key tools |
|---|---|---|
| `01_rotation_representations.ipynb` | Euler angles (gimbal lock demo), rotation matrices, unit quaternions — conversions and pitfalls | numpy |
| `02_so3_lie_group.ipynb` | Skew-symmetric matrices, Rodrigues formula, exp/log maps, geodesic interpolation | numpy |
| `03_se3_lie_group.ipynb` | Rigid body transforms, SE(3), twists, exponential map, adjoint | numpy |
| `04_derivatives_on_manifolds.ipynb` | Perturbation model, right/left Jacobians of SO(3) and SE(3), chain rule on manifolds | numpy |
| `05_optimization_on_manifolds.ipynb` | Gauss-Newton on SE(3), retraction, convergence vs. naive Euler update | numpy, scipy |
| `06_pnp_and_pose_estimation.ipynb` | PnP problem, DLT init, Gauss-Newton on SO(3)×ℝ³, RANSAC — first real application of Lie group optimization | numpy, opencv |
| `07_bundle_adjustment.ipynb` | Reprojection error, full Jacobian structure, Schur complement trick, Levenberg-Marquardt | numpy, scipy |

> **NB06 and NB07 are applied Lie groups** — they use everything from NB01–05 on real computer vision problems. They were originally at the end of Module 4, but belong here because PnP and BA *are* Lie group optimization problems.

## Dependency Graph

```
01 (rotation representations — know what the options are)
 └→ 02 (SO(3) — the right way to work with rotations)
      └→ 03 (SE(3) — extend to full rigid body transforms)
           └→ 04 (derivatives — how to differentiate through rotations)
                └→ 05 (optimization — Gauss-Newton that respects the manifold)
                     └→ 06 (PnP — SO(3) optimization applied to camera localization)
                          └→ 07 (bundle adjustment — SE(3) optimization over many cameras)
                               └→ project/ (ICP = SE(3) optimization on point clouds)
```

## Key Exercises (do not skip)

- **NB01**: Demonstrate gimbal lock numerically — show that near `pitch = ±90°`, a small perturbation in yaw and a small perturbation in roll produce the same rotation matrix change.
- **NB02**: Implement `exp` (Rodrigues) and `log` from scratch. Verify `log(exp(φ)) = φ` for 1000 random rotation vectors to machine precision.
- **NB03**: Implement the SE(3) exponential map. Verify the screw motion: a pure rotation + translation along the axis produces a helix.
- **NB04**: Derive the right Jacobian of SO(3) analytically. Verify against numerical finite differences for 100 random `φ` vectors.
- **NB05**: Show that naive gradient descent on the 9 matrix entries leaves SO(3) (det drifts from 1), while manifold GN stays on SO(3) exactly.
- **NB06**: Recover camera pose from 3D-2D correspondences with 30% outliers using RANSAC + GN. Measure angular error in rotation and translation in meters.
- **NB07**: Implement mini bundle adjustment (2 cameras, 20 points). Verify Schur complement matches full solve to 1e-10.

## Connection to Module 6 (Kalman Filter)

When the state includes a rotation, the Kalman filter covariance must live in the tangent space (Lie algebra), not ℝ⁹. Module 6 NB03 (EKF) uses this — you'll recognize the perturbation model from NB04 here.
