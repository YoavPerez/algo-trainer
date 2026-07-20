# Project: Point Cloud Registration with ICP on SE(3)

**Implement Iterative Closest Point (ICP) from scratch — correctly, on the SE(3) manifold — and apply it to align real 3D point clouds.**

ICP is the workhorse of LiDAR SLAM, 3D reconstruction, and robot localization. Every implementation you will ever use (Open3D, PCL, libpointmatcher) is a variant of what you build here.

---

## What You're Building

Input: Two 3D point clouds `P` (source) and `Q` (target) with partial overlap.  
Output: The rigid transform `T* ∈ SE(3)` that best aligns `P` to `Q` — minimizing `Σᵢ ||Tpᵢ - qᵢ||²` over point correspondences.

---

## Dataset

**Option A — Synthetic** (start here):
```python
import numpy as np

def generate_point_clouds(n=500, noise=0.01, seed=42):
    np.random.seed(seed)
    # Source: random 3D points on a surface
    P = np.random.randn(n, 3)
    P[:, 2] = 0.1 * P[:, 0]**2 + 0.05 * P[:, 1]**2  # curved surface
    
    # Ground truth transform
    phi_true = np.array([0.1, 0.2, 0.15])   # rotation vector
    t_true   = np.array([0.3, -0.1, 0.05])  # translation
    
    # Apply transform + noise
    R_true = exp_so3(phi_true)
    Q = (R_true @ P.T).T + t_true + np.random.randn(n, 3) * noise
    
    return P, Q, R_true, t_true

def exp_so3(phi):
    """Rodrigues formula: rotation vector → rotation matrix."""
    theta = np.linalg.norm(phi)
    if theta < 1e-10:
        return np.eye(3)
    k = phi / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(theta)*K + (1 - np.cos(theta))*(K @ K)

P, Q, R_true, t_true = generate_point_clouds()
```

**Option B — Real data**: Download [Stanford Bunny](http://graphics.stanford.edu/data/3Dscanrep/) or use any two overlapping scans from the [ETH Point Cloud Registration Benchmark](https://projects.asl.ethz.ch/datasets/doku.php?id=laserregistration:laserregistration).

**Option C — KITTI LiDAR** (if you have the dataset from module 4): Use consecutive LiDAR scans from the Velodyne sequence. Ground truth relative transforms are available from the GPS/IMU.

---

## Project Phases

### Phase 1: Point-to-Point ICP (Closed-Form SVD Solution)
**Goal**: Implement the classical ICP loop with the SVD-based closed-form solution for the optimal transform at each step.

The key insight: given a fixed set of point correspondences `{(pᵢ, qᵢ)}`, the optimal rigid transform has a closed form via SVD:

```python
def solve_icp_step_svd(P_matched, Q_matched):
    """
    Given matched point pairs, find R, t minimizing Σ||R·pᵢ + t - qᵢ||².
    Closed-form via SVD (Horn 1987).
    """
    p_centroid = P_matched.mean(axis=0)
    q_centroid = Q_matched.mean(axis=0)
    
    P_c = P_matched - p_centroid
    Q_c = Q_matched - q_centroid
    
    H = P_c.T @ Q_c          # 3×3 cross-covariance matrix
    U, S, Vt = np.linalg.svd(H)
    
    # Handle reflection case (det check)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1, 1, d])
    R = Vt.T @ D @ U.T
    t = q_centroid - R @ p_centroid
    return R, t
```

ICP loop:
```python
def icp(P, Q, max_iters=50, tol=1e-6):
    T_current = np.eye(4)
    P_transformed = P.copy()
    
    for iteration in range(max_iters):
        # 1. Find nearest neighbors
        # 2. Solve for optimal transform (SVD step above)
        # 3. Apply transform to P_transformed
        # 4. Check convergence (change in transform < tol)
        pass
    
    return T_current

# Your task: implement steps 1-4
```

Deliverables:
- Working ICP with convergence plot (cost vs. iteration)
- Rotation error `||log(R_est · R_true⁻¹)||` and translation error `||t_est - t_true||` vs. iterations

---

### Phase 2: SE(3) Gauss-Newton ICP (Point-to-Plane)
**Goal**: Replace the SVD step with Gauss-Newton optimization on SE(3) using the perturbation model from notebook 05. Use point-to-plane distance (faster convergence than point-to-point).

> **Two heads-ups before you start.** (1) NB05 works out point-to-**point** GN ICP (`gn_se3_icp`, residual `T·pᵢ − qᵢ`); the scalar point-to-**plane** residual `nᵢ·(T·pᵢ − qᵢ)` here is new — you're extending the same machinery. (2) **Convention:** this section uses a **left** perturbation `T ← exp([δ]×)·T` with ordering `[rotation, translation]`, so the update is a *left*-multiply `R = exp_so3(δφ)·R`. NB05 instead uses a *right*-multiply update `T = T @ exp_se3(δξ)` with ordering `[translation, rotation]` — the opposite convention. Either is fine, but the Jacobian and the update must match; mixing them (e.g. this left Jacobian with a right-multiply `R = R @ exp_so3(δφ)`) diverges.

Point-to-plane residual for correspondence `(pᵢ, qᵢ, nᵢ)` (nᵢ is the surface normal at qᵢ):
```
rᵢ(T) = nᵢ · (T·pᵢ - qᵢ)    (scalar residual)
```

Jacobian of `rᵢ` w.r.t. a **left** SE(3) perturbation `T ← exp([δ]×)·T`, `δ = [δφ, δt] ∈ ℝ⁶`:
```
∂rᵢ/∂δ = nᵢ · [-(T·pᵢ)×,  I]    (1×6 row)
```

where `T·pᵢ = R·pᵢ + t` is the **transformed** point (not `R·pᵢ`) and `[v]×` is the skew-symmetric matrix of `v`. Note `nᵢ·[-(T·pᵢ)×] = (T·pᵢ) × nᵢ` as a row vector — this is the standard point-to-plane Jacobian, identical to the one derived in Module 8's LiDAR project.

```python
def icp_point_to_plane_gn(P, Q, normals_Q, max_iters=20):
    """ICP with point-to-plane distance and Gauss-Newton on SE(3)."""
    R, t = np.eye(3), np.zeros(3)
    
    for _ in range(max_iters):
        P_t = (R @ P.T).T + t
        
        # Find correspondences
        # ... nearest neighbor search ...
        
        # Build Jacobian and residual
        J = np.zeros((len(correspondences), 6))
        r = np.zeros(len(correspondences))
        
        for i, (pi_t, qi, ni) in enumerate(correspondences):
            J[i, :3] = np.cross(pi_t, ni)   # ∂r/∂δφ = -nᵢ·[T·pᵢ]×  = (T·pᵢ) × nᵢ
            J[i, 3:] = ni                    # ∂r/∂δt
            r[i]     = ni @ (pi_t - qi)
        
        # Gauss-Newton step: solve (JᵀJ + λI)δ = -Jᵀr  (small λ damps rank-deficient
        # configurations — e.g. a flat patch where all normals are near-parallel — which
        # would otherwise make JᵀJ singular and np.linalg.solve raise LinAlgError)
        delta = np.linalg.solve(J.T @ J + 1e-9 * np.eye(6), -J.T @ r)
        
        # Update on SE(3), LEFT perturbation: R_new = exp([δφ]×) · R, t_new = t + δt
        # (The Jacobian above is derived for the left perturbation, so the update must
        #  left-multiply. Pairing it with a right-multiply R @ exp(...) diverges.)
        R = exp_so3(delta[:3]) @ R
        t = t + delta[3:]
    
    return R, t
```

Key questions:
- How many iterations does point-to-plane ICP need vs. point-to-point? Why?
- What happens if you update `R` naively as `R += delta_R` instead of using `exp`? (Show this breaks orthogonality after 5+ iterations.)

Deliverables:
- Convergence comparison: SVD ICP vs. Gauss-Newton ICP (cost vs. iteration, same initialization)
- Orthogonality violation plot: `||RᵀR - I||` over iterations for naive update vs. manifold update

---

### Phase 3: Robustness — Handling Partial Overlap and Outliers
**Goal**: Real point clouds don't perfectly overlap. Add outlier rejection and handle partial overlap.

Strategies to implement:
1. **Distance threshold**: reject correspondences where `||pᵢ - qᵢ|| > d_max`
2. **Normal consistency**: reject correspondences where `nᵢ · nⱼ < cos(30°)`
3. **Huber loss**: replace `rᵢ²` with Huber loss in the Gauss-Newton step

```python
def huber_weights(r, delta=0.1):
    """Compute IRLS weights for Huber loss."""
    return np.where(np.abs(r) <= delta, 1.0, delta / np.abs(r))
```

Test on a point cloud with:
- 30% random points added as clutter (no true correspondence)
- Only 60% overlap between P and Q

Deliverables:
- Alignment result on partially overlapping point clouds (visualize with Open3D or matplotlib 3D)
- Table: rotation/translation error with each robustness strategy enabled/disabled

---

### Phase 4: Multi-Scale ICP and Initialization Sensitivity
**Goal**: ICP converges only if initialized close enough to the true transform. Understand the basin of convergence and implement coarse-to-fine.

Tasks:
- Sweep initial rotation error from 0° to 180° in 10° steps. At what angle does ICP diverge?
- Implement coarse-to-fine: downsample point cloud by 8×, run ICP, use result to initialize fine ICP
- Compare: flat initialization vs. coarse-to-fine vs. FPFHfeature-based initialization (use Open3D's `compute_fpfh_feature`)

Deliverables:
- Basin of convergence plot: final rotation error vs. initial rotation error
- Runtime and accuracy table: flat vs. coarse-to-fine vs. FPFH init

---

## Evaluation Checklist

- [ ] Phase 1: SVD ICP converges on synthetic data to `||R_err|| < 0.01 rad` and `||t_err|| < 0.01 m`
- [ ] Phase 2: Gauss-Newton ICP converges in ≤ half the iterations of SVD ICP; orthogonality violation plot shows manifold update stays at machine epsilon
- [ ] Phase 3: ICP still converges to correct alignment with 30% outliers and 60% overlap
- [ ] Phase 4: Basin of convergence measured; coarse-to-fine extends it by ≥ 30°
- [ ] Bonus: Run your ICP on two consecutive KITTI LiDAR scans; compare recovered transform to GPS ground truth

---

## Connection to Module 6

ICP produces a point estimate of `T ∈ SE(3)`. Module 6 (Kalman filter) propagates a **Gaussian distribution** over `T`. After this project, the EKF update step in module 6 — which corrects a pose estimate using a measurement — will feel familiar: it is a single weighted Gauss-Newton step where the "correspondences" are replaced by sensor observations, and the Jacobian structure is the same type you derived in Phase 2.
