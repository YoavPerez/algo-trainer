# LiDAR — Zero to Hero

Work through in order. Read the paired paper section before each notebook.

| Notebook | Topic | Key tools |
|---|---|---|
| `01_point_cloud_representations.ipynb` | Raw scan structure, range images, voxel grids, k-d trees, deskewing | numpy, open3d |
| `02_normal_estimation.ipynb` | PCA on local neighborhoods, covariance matrix geometry, curvature, orientation consistency | numpy, open3d |
| `03_point_cloud_features.ipynb` | Eigenvalue-based geometric features, FPFH descriptors, feature-based matching | numpy, open3d |
| `04_ndt_and_gicp.ipynb` | NDT: voxel Gaussians + Newton optimization; GICP: local covariances + Gauss-Newton on SE(3) | numpy, scipy |
| `05_lidar_odometry.ipynb` | Edge/plane feature extraction (LOAM-style), scan-to-scan vs. scan-to-map, drift quantification | numpy, open3d |
| `06_lidar_imu_fusion.ipynb` | EKF with LiDAR pose updates; preintegrated IMU as predict step; scan deskewing with IMU | numpy |

## Dependency Graph

```
01 (representations — the data structure you work with)
 └→ 02 (normals — the geometric primitive everything else uses)
      └→ 03 (features — what makes points distinguishable)
           ├→ 04 (NDT/GICP — principled scan matching using normals and local geometry)
           │    └→ 05 (odometry — build a trajectory from sequential scan matching)
           │         └→ 06 (LiDAR-IMU — fuse IMU to correct odometry between scans)
           └→ project/ (LOAM-style odometry = 03 + 04 + 05 + 06 in a loop)
```

## Mathematical Depth by Notebook

**NB 01** — Data structures. The k-d tree construction and search is the one algorithm here that isn't covered elsewhere in the course. Understand the median-split partitioning, the O(log n) expected search, and when to use approximate nearest neighbors instead.

**NB 02** — Normal estimation is exactly PCA on a 3×3 matrix. The eigenvector corresponding to the smallest eigenvalue is the normal; the ratio of eigenvalues tells you local surface geometry. You derive this from first principles (minimize sum of squared point-to-plane distances).

**NB 03** — Eigenvalue-based features (linearity `(λ₁-λ₂)/λ₁`, planarity `(λ₂-λ₃)/λ₁`, sphericity `λ₃/λ₁`) connect directly to the covariance geometry from statistics module NB 06. FPFH is a histogram over these — more of an engineering construction than deep math, but important for feature matching.

**NB 04** — This is the mathematical core of the module. NDT: each voxel models its points as a Gaussian `N(μ, Σ)`. The registration cost is `-Σ exp(-½(Tpᵢ-μ)ᵀΣ⁻¹(Tpᵢ-μ))` — maximizing likelihood under the Gaussian model. The Jacobian requires the chain rule through the Gaussian exponential and the SE(3) exponential map. GICP: gives each point its own local covariance from PCA, then minimizes the Mahalanobis distance — it is Gauss-Newton on SE(3) with a proper noise model.

**NB 05** — LOAM-style feature extraction: classify each point as edge (high curvature) or plane (low curvature) using the local range image structure. Build two separate residual functions — point-to-edge and point-to-plane — each with its own Jacobian. Alternate between scan-to-scan (fast, for initialization) and scan-to-map (accurate, for drift correction).

**NB 06** — The predict step uses preintegrated IMU between scans (module 7). The update step uses the LiDAR-estimated pose as a measurement. The observation model is `z = T_lidar ∈ SE(3)`, represented in the tangent space as a 6-vector. The Jacobian is identity (in the perturbation model). This unifies everything from modules 5–8.

## Key Exercises (do not skip)

- **NB 02**: Implement normal estimation from scratch (no open3d) using `np.linalg.eigh` on the 3×3 covariance matrix of k nearest neighbors. Verify against open3d's output.

- **NB 04**: Derive the Jacobian of the NDT cost `∂cost/∂δ` by hand (chain rule through the Gaussian and the SE(3) perturbation model). Verify with finite differences. This is the hardest exercise in the module — it requires modules 3, 5, and this module together.

- **NB 05**: On a synthetic scene, measure how drift grows with (a) scan-to-scan only and (b) scan-to-map. Show that scan-to-map drift is `O(1)` while scan-to-scan drift is `O(n)` where n is the number of scans.

- **NB 06**: Show that scan deskewing (correcting for motion during a single 100ms rotation using IMU) reduces the ICP residual on fast-moving platforms. Simulate a car turning at 30°/s and measure the deskewing improvement.

## Connection to the Project (KITTI Sequence 00)

The project uses the same KITTI sequence as module 4 (visual odometry). Having both lets you directly compare visual odometry and LiDAR odometry on identical ground truth — a comparison that would otherwise require reading separate papers.
