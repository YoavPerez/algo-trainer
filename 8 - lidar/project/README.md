# Project: LiDAR Odometry on KITTI (LOAM-style)

**Build a LiDAR odometry pipeline that estimates camera/LiDAR trajectory from sequential 3D scans — using edge and plane features, scan-to-map refinement, and IMU-assisted deskewing.**

This is the same KITTI sequence 00 used in module 4. Completing both lets you compare visual odometry and LiDAR odometry on identical ground truth — and understand why modern systems fuse the two.

---

## Dataset

**KITTI Odometry sequence 00** with Velodyne HDL-64E LiDAR.

```
00/
├── velodyne/       ← binary point clouds, one file per frame (.bin)
├── image_0/        ← left grayscale (used in module 4; ignore here)
├── calib.txt       ← LiDAR-to-camera extrinsic + camera intrinsics
└── times.txt       ← timestamp per frame
```

**Loader:**
```python
import numpy as np
from pathlib import Path

def load_velodyne_scan(path):
    """Load a binary Velodyne scan. Returns (N, 4) array: [x, y, z, intensity]."""
    return np.fromfile(path, dtype=np.float32).reshape(-1, 4)

def load_kitti_lidar_sequence(base_path, seq='00'):
    scan_paths = sorted(Path(base_path, seq, 'velodyne').glob('*.bin'))
    timestamps = np.array([float(l) for l in
                           Path(base_path, seq, 'times.txt').read_text().splitlines()])
    return scan_paths, timestamps

scan_paths, timestamps = load_kitti_lidar_sequence('/path/to/kitti/sequences')
scan0 = load_velodyne_scan(scan_paths[0])
print(f'Scan 0: {scan0.shape[0]} points, range: [{scan0[:, :3].min():.1f}, {scan0[:, :3].max():.1f}] m')
```

---

## Project Phases

### Phase 1: Point Cloud Preprocessing and Visualization
**Goal**: Understand the raw scan structure before doing any matching.

Tasks:
- Load 5 consecutive scans. Visualize in open3d (color by height, by intensity, by ring ID).
- Compute the range image representation: convert each point to `(azimuth, elevation)` and project onto a `64 × 1800` grid.
- Voxel downsample each scan at 0.2m resolution. How many points remain vs. original?
- Compute scan density: for each point, find the 20 nearest neighbors and record the mean distance. Plot the density heatmap.

Deliverables:
- 3D visualization of one scan colored by ring/height/intensity
- Range image of one scan (64×1800 grayscale)
- Point count before and after voxelization at 0.1m, 0.2m, 0.5m

---

### Phase 2: Feature Extraction (Edge and Plane Points)
**Goal**: Implement LOAM-style curvature-based feature classification.

The LOAM curvature for point $i$ in a scan line:

$$c_i = \frac{1}{|S| \cdot \|p_i\|} \left\| \sum_{j \in S, j \neq i} (p_j - p_i) \right\|$$

where $S$ is a local neighborhood of points on the same scan ring.

```python
def compute_curvature(scan_ring, window=5):
    """
    Compute LOAM-style smoothness for each point in a scan ring.
    scan_ring: (N, 3) array of points on one lidar ring
    Returns: (N,) curvature values
    """
    N = len(scan_ring)
    curvature = np.zeros(N)
    for i in range(window, N - window):
        neighbors = scan_ring[i-window:i+window+1]   # 2*window+1 points
        diff = neighbors.sum(axis=0) - (2*window+1) * scan_ring[i]
        curvature[i] = np.linalg.norm(diff) / (np.linalg.norm(scan_ring[i]) + 1e-6)
    return curvature

def extract_features(scan_xyz, n_rings=64, n_edge=20, n_plane=20):
    """
    Classify each point as edge (high curvature) or plane (low curvature).
    Returns edge_points (M, 3), plane_points (K, 3).
    """
    edge_pts, plane_pts = [], []
    # Divide scan into rings by elevation angle
    # For each ring: compute curvature, sort, take top n_edge and bottom n_plane
    # ... your implementation
    return np.array(edge_pts), np.array(plane_pts)
```

Key questions:
- What fraction of points are classified as edges vs. planes in a typical urban scan?
- Where do edges appear geometrically? (Visualize them — they should trace object boundaries and poles.)
- Where do planes appear? (Ground, walls, facades.)

Deliverables:
- Visualization: one scan with edge points in red, plane points in blue, unclassified in gray
- Feature count histogram across 100 frames

---

### Phase 3: Point-to-Edge and Point-to-Plane Registration
**Goal**: Implement the two LOAM residuals and their Jacobians.

**Point-to-edge residual**: given a source edge point $p$ and a target edge line defined by two points $q_1, q_2$:

$$r_{edge}(T) = \frac{\|(Tp - q_1) \times (Tp - q_2)\|}{\|q_2 - q_1\|}$$

**Point-to-plane residual**: given a source plane point $p$ and a target plane defined by normal $n$ and point $q$:

$$r_{plane}(T) = n^\top (Tp - q)$$

Both residuals depend on $T \in SE(3)$. Taking the derivative via the SE(3) perturbation model:

$$\frac{\partial r_{plane}}{\partial \delta} = n^\top \frac{\partial (T \exp([\delta]_\times) p)}{\partial \delta}\bigg|_{\delta=0} = n^\top [-(Tp)_\times, I_{3\times3}]$$

```python
def point_to_plane_jacobian(T_Rp, n):
    """
    Jacobian of point-to-plane residual w.r.t. SE(3) perturbation [δφ, δt].
    T_Rp: (3,) transformed point R·p + t
    n:    (3,) plane normal
    Returns: (1, 6) Jacobian row
    """
    skew_Rp = np.array([[0, -T_Rp[2], T_Rp[1]],
                         [T_Rp[2], 0, -T_Rp[0]],
                         [-T_Rp[1], T_Rp[0], 0]])
    J_rot   = -n @ skew_Rp    # (1, 3) — derivative w.r.t. rotation perturbation
    J_trans = n                # (1, 3) — derivative w.r.t. translation
    return np.concatenate([J_rot, J_trans])[None, :]  # (1, 6)
```

Verify both Jacobians against finite differences before using them in the optimizer.

Deliverables:
- Jacobian verification: `max|J_analytical - J_numerical| < 1e-5` on 100 random poses
- Cost function value before and after one Gauss-Newton step on a synthetic scene

---

### Phase 4: Full Odometry Pipeline
**Goal**: Chain scan-to-scan matching into a trajectory. Then add scan-to-map refinement.

```python
def lidar_odometry(scan_paths, n_frames=200):
    T_global = np.eye(4)
    trajectory = [T_global.copy()]
    map_edge_pts  = []
    map_plane_pts = []

    prev_scan = load_and_preprocess(scan_paths[0])
    prev_edge, prev_plane = extract_features(prev_scan)

    for k in range(1, n_frames):
        curr_scan = load_and_preprocess(scan_paths[k])
        curr_edge, curr_plane = extract_features(curr_scan)

        # Step 1: Scan-to-scan (coarse, fast)
        T_rel_coarse = register_scan_to_scan(
            curr_edge, curr_plane, prev_edge, prev_plane
        )

        # Step 2: Scan-to-map (fine, drift-corrected) using accumulated map
        if len(map_edge_pts) > 100:
            T_rel_fine = register_scan_to_map(
                curr_edge, curr_plane,
                np.vstack(map_edge_pts[-50:]),   # recent map edge points
                np.vstack(map_plane_pts[-50:]),
                init=T_rel_coarse
            )
        else:
            T_rel_fine = T_rel_coarse

        T_global = T_global @ T_rel_fine
        trajectory.append(T_global.copy())

        # Update map (add current scan in world frame)
        map_edge_pts.append(transform_points(curr_edge, T_global))
        map_plane_pts.append(transform_points(curr_plane, T_global))

        prev_edge, prev_plane = curr_edge, curr_plane

    return np.array(trajectory)
```

Deliverables:
- Trajectory plot: LiDAR odometry vs. ground truth (top-down view)
- Translation RMSE and rotation RMSE over sequence 00
- Comparison table with module 4 visual odometry results on the same sequence

---

### Phase 5: IMU-Assisted Scan Deskewing
**Goal**: Correct for distortion caused by sensor motion during a 100ms scan rotation.

During one LiDAR rotation, the sensor moves. A point measured at azimuth 0° and a point measured at azimuth 180° were acquired 50ms apart. If the vehicle is moving at 15 m/s, this introduces a 0.75m relative error between those two points — visible as a shear distortion in the raw cloud.

**Deskewing**: given IMU angular velocity $\omega(t)$ and linear acceleration $a(t)$, propagate the sensor pose from the scan start time to each point's acquisition time, then transform each point to the scan start frame.

```python
def deskew_scan(scan_xyz, timestamps_per_point, imu_gyro, imu_acc, imu_timestamps, T_lidar_imu):
    """
    Correct scan distortion using IMU.
    scan_xyz:            (N, 3) raw scan in sensor frame
    timestamps_per_point: (N,)  acquisition time of each point within the scan
    Returns: (N, 3) deskewed scan, all points referred to scan start time.
    """
    R_accum = np.eye(3)
    t_accum = np.zeros(3)
    deskewed = scan_xyz.copy()

    # For each point: interpolate IMU to find pose at that timestamp
    # Transform point from its acquisition frame back to scan start frame
    # ... your implementation using exp_so3 from module 5
    return deskewed
```

Deliverables:
- Side-by-side visualization of raw vs. deskewed scan on a fast-turn segment
- Quantitative: ICP residual (raw) vs. ICP residual (deskewed) on 20 frames with high angular velocity

---

## Evaluation Checklist

- [ ] Phase 1: All three visualizations; point count table for three voxel sizes
- [ ] Phase 2: Edge/plane classification working; feature visualization shows geometrically sensible results
- [ ] Phase 3: Both Jacobians verified against finite differences to 1e-5; single-step cost reduction demonstrated
- [ ] Phase 4: Odometry trajectory visually follows the ground truth for ≥ 500m; RMSE table includes comparison with module 4 VO
- [ ] Phase 5: Deskewing reduces ICP residual on high-speed segments; quantified on ≥ 20 frames
- [ ] Bonus: Implement GICP (from NB 04) as a drop-in replacement for the point-to-plane step in Phase 4. Does it improve RMSE?
- [ ] Bonus: Fuse LiDAR odometry with preintegrated IMU (using module 7) as the predict step. Measure improvement during fast turns.

---

## Connection to Module 9 (Deep Learning)

The edge and plane feature extraction in Phase 2 is hand-crafted (curvature threshold). This is exactly what deep learning replaces in modern systems — PointNet, PointNet++, and learned LiDAR descriptors learn which geometric patterns are discriminative for matching, rather than relying on manually defined curvature. The module 9 project (learned feature matching) is the visual analog; the same principle applies directly to point clouds.
