# Module 5 Checkpoint — You've Earned a Break

## What you just built

Seven notebooks of pure geometry and optimization:

- **Rotation representations** — Euler angles, matrices, quaternions, and why they each fail in some way
- **SO(3)** — the Lie group of rotations: exp/log maps, Rodrigues formula, geodesics
- **SE(3)** — rigid body transforms: twists, screw motions, adjoint
- **Derivatives on manifolds** — the right Jacobian of SO(3), chain rule through rotations
- **Manifold optimization** — Gauss-Newton that stays on SO(3), not a random 3×3 matrix
- **PnP** — your first real application: camera localization as SO(3) optimization
- **Bundle adjustment** — joint refinement of camera poses + 3D points; Schur complement

That's the complete mathematical toolkit for 3D geometry.

## Why this matters for what's coming

| Module | What you built here that it uses |
|--------|----------------------------------|
| 6 — Kalman Filter | EKF on Lie groups: covariance in tangent space, not ℝ⁹ |
| 7 — IMU Preintegration | ΔR_ij lives in SO(3); bias Jacobians use the right Jacobian Jr |
| 8 — LiDAR | NDT/GICP = Gauss-Newton on SE(3); ICP Jacobian = ∂(Rp)/∂δξ |
| 9 — MAP + Factor Graphs | BetweenFactor residual = log(T_ij⁻¹ · Ti⁻¹ · Tj): your log_se3 |
| 5 project | ICP = SE(3) optimization — built entirely from what you have |

## Before you move on — quick sanity check

```python
import numpy as np

def hat(phi):
    return np.array([[0,-phi[2],phi[1]],[phi[2],0,-phi[0]],[-phi[1],phi[0],0]])

def exp_so3(phi):
    t = np.linalg.norm(phi)
    if t < 1e-10: return np.eye(3)
    k = phi/t; K = hat(k)
    return np.eye(3) + np.sin(t)*K + (1-np.cos(t))*(K@K)

def log_so3(R):
    cos_t = np.clip((np.trace(R)-1)/2, -1, 1)
    t = np.arccos(cos_t)
    if abs(t) < 1e-10: return np.zeros(3)
    if abs(t - np.pi) < 1e-6:
        B = (R + np.eye(3))/2; i = np.argmax(np.diag(B))
        return t * B[:, i]/np.sqrt(B[i, i])
    return t/(2*np.sin(t)) * np.array([R[2,1]-R[1,2], R[0,2]-R[2,0], R[1,0]-R[0,1]])

# This should print near-zero for any phi
for _ in range(5):
    phi = np.random.randn(3) * 0.5
    err = np.linalg.norm(log_so3(exp_so3(phi)) - phi)
    print(f'||log(exp(φ)) - φ|| = {err:.2e}')

# Edge case: θ = π. The formula above divides by sin(θ) = 0 here, so your
# log_so3 needs a separate branch (hint: (R + I)/2 = k kᵀ when θ = π).
phi_pi = np.array([1., 2., 2.]) / 3 * np.pi
err_pi = np.linalg.norm(exp_so3(log_so3(exp_so3(phi_pi))) - exp_so3(phi_pi))
print(f'θ = π case: ||exp(log(R)) - R|| = {err_pi:.2e}')
```

If all errors are below `1e-13` (the θ = π case below `1e-10`), your SO(3) implementation is correct and you're ready for Module 6.
