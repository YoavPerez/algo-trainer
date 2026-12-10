# Project: LiDAR Odometry on KITTI (LOAM-style)

**Build a LiDAR odometry pipeline that estimates camera/LiDAR trajectory from sequential 3D scans — using edge and plane features, scan-to-map refinement, and IMU-assisted deskewing.**

This is the same KITTI sequence 00 used in the Track A VO project (`5/project-vo`). If you did both, you can compare visual odometry and LiDAR odometry on identical ground truth — and understand why modern systems fuse the two.

---

## Dataset

**KITTI Odometry sequence 00** with Velodyne HDL-64E LiDAR — from the [odometry download page](http://www.cvlibs.net/datasets/kitti/eval_odometry.php), archive `data_odometry_velodyne.zip`. It is **≈ 80 GB for all 22 sequences** (no per-sequence download): plan the download, unzip, keep only `sequences/00/velodyne/` (≈ 4.5 k scans), and get `calib` + `poses` from their small archives. Never commit the data (KITTI license: no redistribution).

```
00/
├── velodyne/       ← binary point clouds, one file per frame (.bin)
├── image_0/        ← left grayscale (used by the Track A VO project; ignore here)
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

> **Important — ring index and per-point time are NOT in the file.** The Odometry
> `velodyne/*.bin` is only `[x, y, z, intensity]`: there is no per-point ring ID (needed
> in Phases 1–2) and no per-point timestamp (needed for deskewing in Phase 5). You must
> **reconstruct** both from geometry. (Alternatively, use the KITTI **raw** dataset, whose
> `velodyne_points/timestamps_{start,end}.txt` give the sweep start/end times per scan.)
>
> ```python
> def recover_ring_and_time(scan_xyz, n_beams=64, sweep_time=0.1):
>     x, y, z = scan_xyz[:, 0], scan_xyz[:, 1], scan_xyz[:, 2]
>     # Ring: bin the elevation angle into n_beams beams (HDL-64E spans +2° .. -24.8°).
>     # NOTE: this uniform binning is approximate — the HDL-64E has two vertical blocks with
>     # different angular spacing (~1/3° upper, ~1/2° lower), so beams near the block boundary
>     # can be mis-binned. For sharper rings, snap elevation to the sensor's known beam-angle table.
>     elev = np.rad2deg(np.arctan2(z, np.sqrt(x**2 + y**2)))
>     ring = np.clip(((elev - (-24.8)) / (2.0 - (-24.8)) * (n_beams - 1)).round(), 0, n_beams - 1).astype(int)
>     # Per-point time: the Velodyne sweeps clockwise; azimuth maps linearly to [0, sweep_time]
>     az = np.arctan2(y, x)                     # (-pi, pi]
>     frac = (np.pi - az) / (2 * np.pi)         # 0 at sweep start .. 1 at sweep end
>     t_point = frac * sweep_time
>     return ring, t_point
> ```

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

> Note: NB03/NB05 classify edge vs plane by **eigenvalue** features of the local neighborhood (`linearity = (λ₀−λ₁)/λ₀`, `planarity = (λ₁−λ₂)/λ₀`). The **LOAM ring-curvature** metric below is only an NB05 *exercise* — implement it here and compare it against the eigenvalue method you saw in the notebooks.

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

> Coverage note: **point-to-plane** GN on SE(3) is worked in NB05 (`gn_se3_icp` / point-to-plane); the **point-to-edge (point-to-line)** residual and its Jacobian are only an NB05 *exercise*. Derive the edge Jacobian here and verify it with finite differences (below). See the convention note under the point-to-plane Jacobian regarding left- vs right-perturbation.

**Point-to-edge residual**: given a source edge point $p$ and a target edge line defined by two points $q_1, q_2$:

$$r_{edge}(T) = \frac{\|(Tp - q_1) \times (Tp - q_2)\|}{\|q_2 - q_1\|}$$

**Point-to-plane residual**: given a source plane point $p$ and a target plane defined by normal $n$ and point $q$:

$$r_{plane}(T) = n^\top (Tp - q)$$

Both residuals depend on $T \in SE(3)$. Taking the derivative via a **left** SE(3) perturbation $T \leftarrow \exp([\delta]_\times)\,T$:

$$\frac{\partial r_{plane}}{\partial \delta} = n^\top \frac{\partial (\exp([\delta]_\times)\,T p)}{\partial \delta}\bigg|_{\delta=0} = n^\top [-(Tp)_\times,\; I_{3\times3}]$$

```python
def point_to_plane_jacobian(T_Rp, n):
    """
    Jacobian of point-to-plane residual w.r.t. a LEFT SE(3) perturbation, order [δφ, δt].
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

> **Convention warning — this project vs. the notebooks.** The Jacobian above is the **left-perturbation** form, ordered `[rotation, translation]`. You **must** pair it with a left-multiply update `T ← exp([δ]×)·T` (equivalently `R ← exp_so3(δφ)·R`), exactly as the Module 5 ICP project does. **Module 8 NB05 uses the opposite convention**: a right-multiply update `T = T @ exp_se3(δξ)` with the twist ordered `[translation, rotation]`, which flips the sign of the rotation block to `−(Tp×n) → np.cross(-ps, n)`. Both are correct *when the Jacobian and the update match*; pairing a left Jacobian with a right update (or vice-versa) diverges. Pick one convention and use it consistently. Always verify against finite differences before trusting it in the optimizer.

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
- *(Optional, if you did Track A)* comparison table with your VO results on the same sequence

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
- [ ] Phase 4: Relative translation drift < 3% over the first 1000 frames (FINAL_ASSESSMENT D-2); trajectory plot vs GT. *(If you did Track A, add your VO result to the RMSE table — optional.)*
- [ ] Phase 5 *(needs Track C — skip if you did not take it)*: Deskewing reduces scan-matching residual on high-speed segments; quantified on ≥ 20 frames
- [ ] Bonus: Implement GICP (from NB 04) as a drop-in replacement for the point-to-plane step in Phase 4. Does it improve RMSE?
- [ ] Bonus: Fuse LiDAR odometry with preintegrated IMU (using module 7) as the predict step. Measure improvement during fast turns.

---

## Connection to Module 10 (Deep Learning)

The edge and plane feature extraction in Phase 2 is hand-crafted (curvature threshold). This is exactly what deep learning replaces in modern systems — PointNet, PointNet++, and learned LiDAR descriptors learn which geometric patterns are discriminative for matching, rather than relying on manually defined curvature. The module 10 project (learned feature matching) is the visual analog; the same principle applies directly to point clouds.
