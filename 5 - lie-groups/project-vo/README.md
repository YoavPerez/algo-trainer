# Project: Monocular Visual Odometry on KITTI

**Build a monocular visual odometry pipeline that tracks camera motion through a real driving sequence — using only a single camera, no GPS, no IMU.**

This is the core of every vision-based SLAM frontend: detect features, match them across frames, triangulate the scene, estimate pose, repeat.

> **Prerequisite — Track A project.** The pipeline uses epipolar geometry, features and
> triangulation (**Module 4 NB02–04**), plus **PnP** (Phase 3) and **bundle adjustment**
> (Phase 4) from **Module 5 NB06–07**. Do the whole core and Module 5 NB06–07 first. It lives in
> the Module 5 directory because NB06–07 are the last things it needs.
>
> **Scope:** the graded evaluation (`FINAL_ASSESSMENT` A-2) uses **frames 0–1000** of
> sequence 00. Running the full ~4500-frame sequence is optional (and slower, especially
> with per-window BA).

---

## What You're Building

Input: A sequence of grayscale images from the KITTI Odometry dataset (sequence 00 — ~4500 frames).  
Output: An estimated camera trajectory in 3D, compared against GPS ground truth.

```
Frame t-1 → Frame t
   │              │
detect features   detect features
   └──── match ───┘
            │
       essential matrix (RANSAC)
            │
       recover R, t  (up to scale)
            │
       triangulate landmarks
            │
       PnP on next frame (metrically scaled)
            │
       update trajectory
```

---

## Dataset

**KITTI Odometry Benchmark** — [download page](http://www.cvlibs.net/datasets/kitti/eval_odometry.php). You need sequence 00 only, but KITTI offers no per-sequence download:

| Archive | Size | Needed for |
|---|---|---|
| `data_odometry_gray.zip` | ≈ 22 GB (all 22 sequences; keep `sequences/00/` after unzipping, ≈ 1.5 GB) | the images (`image_0/`) |
| `data_odometry_calib.zip` | ≈ 1 MB | `calib.txt` (K) |
| `data_odometry_poses.zip` | ≈ 4 MB | ground-truth poses for evaluation |

No disk space for the image archive? Download only calib + poses and run Phases 1–5 on imagery rendered synthetically along the real trajectory (the reference solution's `render.py` does exactly this; ask your lead for it). KITTI's license (CC BY-NC-SA 3.0) does not allow redistributing the data — never commit it to the repo.

Sequence 00 structure:
```
00/
├── image_0/        ← left grayscale camera (use this)
├── image_1/        ← right grayscale camera (optional: for scale recovery)
├── calib.txt       ← K matrix for each camera
└── times.txt       ← timestamp per frame
```

Ground truth poses are in `data_odometry_poses/dataset/poses/00.txt` — each line is a `3×4` `[R|t]` matrix flattened to 12 numbers.

**Loading helper:**
```python
import numpy as np
import cv2
from pathlib import Path

def load_kitti_sequence(base_path, seq='00'):
    seq_path = Path(base_path) / seq
    img_paths = sorted((seq_path / 'image_0').glob('*.png'))
    
    # Parse calibration
    calib = {}
    for line in (seq_path / 'calib.txt').read_text().splitlines():
        key, *vals = line.split()
        calib[key.rstrip(':')] = np.array(vals, dtype=float)
    K = calib['P0'].reshape(3, 4)[:3, :3]
    
    return img_paths, K

def load_ground_truth(poses_path, seq='00'):
    lines = Path(poses_path, f'{seq}.txt').read_text().splitlines()
    poses = []
    for line in lines:
        T = np.array(line.split(), dtype=float).reshape(3, 4)
        poses.append(np.vstack([T, [0, 0, 0, 1]]))
    return poses

img_paths, K = load_kitti_sequence('/path/to/kitti/sequences', seq='00')
gt_poses = load_ground_truth('/path/to/kitti/poses', seq='00')
print(f'Loaded {len(img_paths)} frames, K=\n{K}')
```

---

## Project Phases

### Phase 1: Feature Tracking Pipeline
**Goal**: Reliably track features across consecutive frames.

> Note: NB03 teaches **SIFT** + Lowe's ratio test; **ORB** appears only as an NB03 exercise and **KLT optical flow is not covered in Module 4** at all. Both are used below as drop-in OpenCV calls — treat them as new API to pick up here, not something you saw derived. (SIFT is a perfectly good third option to compare against.)

Two strategies — implement and compare both:

**Option A — Detect-then-match** (ORB + brute-force matching):
```python
orb = cv2.ORB_create(nfeatures=2000)
kp1, des1 = orb.detectAndCompute(img1, None)
kp2, des2 = orb.detectAndCompute(img2, None)
matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = matcher.match(des1, des2)
matches = sorted(matches, key=lambda m: m.distance)
```

**Option B — KLT optical flow** (track existing corners):
```python
corners = cv2.goodFeaturesToTrack(img1, maxCorners=2000, qualityLevel=0.01, minDistance=7)
pts2, status, _ = cv2.calcOpticalFlowPyrLK(img1, img2, corners, None)
pts1 = corners[status.ravel() == 1]
pts2 = pts2[status.ravel() == 1]
```

Key questions:
- Which strategy gives more inliers after RANSAC?
- How many features can KLT track before needing re-detection?
- What minimum number of correspondences do you need for a reliable essential matrix?

Deliverables:
- Side-by-side visualization: matched features overlaid on both frames, inliers in green, outliers in red
- Track length histogram: how many frames does a typical feature survive?

---

### Phase 2: Essential Matrix and Relative Pose
**Goal**: Recover the relative rotation and translation between consecutive frames.

```python
# Recover essential matrix with RANSAC
E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)

# Recover R, t (translation is unit vector — scale unknown for monocular)
_, R, t, mask_pose = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
```

Key questions:
- `recoverPose` returns 4 candidate `(R, t)` pairs — how does OpenCV pick the right one? (Implement the cheirality check yourself in a test.)
- Translation is only recovered **up to scale** in monocular VO. Write down in 2 sentences why, and what you would need to fix it.
- What is the minimum number of inliers you need before trusting the recovered pose?

Deliverables:
- Rotation error (degrees) and translation direction error (degrees) per frame, plotted over the sequence
- A function `recover_relative_pose(img1, img2, K)` → `(R, t, n_inliers)`

---

### Phase 3: Scale Recovery and Trajectory Integration
**Goal**: Chain relative poses into a global trajectory. Handle the monocular scale problem.

**Scale recovery strategy** — use triangulated point depths:
1. Triangulate landmarks from frame `t-1` and `t`
2. At frame `t+1`, triangulate the same landmarks using `t` and `t+1`
3. The ratio of median depths gives the relative scale between the two motion steps
4. Alternatively: if you have stereo images, use the right camera at each step to get metric scale

> **Reality check on monocular scale.** The median-depth-ratio trick recovers only *relative*
> scale between steps and drifts badly over a long run — do not expect metrically accurate
> absolute positions from it. The two reliable options for the graded metric (`FINAL_ASSESSMENT`
> A-2) are: (a) use the **stereo** right camera for metric scale, or (b) keep monocular but
> report ATE **after Sim(3)/scale alignment** to ground truth, which absorbs the unknown global
> scale. The "scale stable" checklist item below applies to the *relative* scale per step.

**Trajectory integration:**
```python
T_global = np.eye(4)   # world frame = first camera frame
trajectory = [T_global[:3, 3].copy()]

for R_rel, t_rel, scale in relative_poses_with_scale:
    T_rel = np.eye(4)
    T_rel[:3, :3] = R_rel
    T_rel[:3,  3] = t_rel.ravel() * scale
    T_global = T_global @ T_rel
    trajectory.append(T_global[:3, 3].copy())
```

Key questions:
- Does scale drift over the sequence? (Plot estimated scale per frame — it should be ~constant if working correctly.)
- Over frames 0–1000, what is your final position error vs. GPS (report ATE RMSE after Sim(3)/scale alignment, or relative translation drift %)?

Deliverables:
- Top-down trajectory plot: estimated vs. ground truth (overlay them)
- Translation RMSE and rotation RMSE computed against GT poses

---

### Phase 4: Local Bundle Adjustment
**Goal**: Reduce drift by jointly optimizing a sliding window of recent frames and their shared landmarks.

Instead of chaining independent pairwise estimates, optimize a window of the last `W=5` frames jointly:

```python
import scipy.optimize

def build_ba_problem(window_frames, window_poses, landmarks_3d, observations_2d, K):
    """
    observations_2d: dict mapping (frame_idx, landmark_idx) → (u, v)
    Returns (residual_fn, x0, sparsity_structure)
    """
    # Pack parameters: [pose_0 (6), pose_1 (6), ..., pt_0 (3), pt_1 (3), ...]
    # Residual: for each observation, project landmark into frame, compare to observed pixel
    # Use Rodrigues vectors for rotations (6 DOF per pose)
    pass  # your implementation

result = scipy.optimize.least_squares(residual_fn, x0, jac_sparsity=sparsity,
                                       method='trf', loss='huber', verbose=1)
```

Key questions:
- How much does local BA reduce drift vs. chained pairwise estimation? (Measure RMSE with/without BA at 100-frame intervals.)
- What window size `W` gives the best accuracy-to-runtime tradeoff?
- Which landmarks should you include in the BA window? (Only those visible in ≥ 2 window frames.)

Deliverables:
- Trajectory plot overlaying: chained poses (Phase 3), windowed BA poses, ground truth
- RMSE table: pairwise vs. windowed BA for W ∈ {3, 5, 10}

---

### Phase 5: Failure Analysis
**Goal**: Understand where and why your VO fails.

Required analyses:
1. **Drift accumulation**: Plot cumulative translation error as a function of distance traveled. At what distance does error exceed 1%? 5%?
2. **Degenerate motions**: Find 5 frames where your VO fails badly. What is happening in the scene? (Pure rotation? Textureless road? Motion blur?)
3. **Feature starvation**: Plot the number of tracked features per frame. Where does it drop below 50? What happens to pose estimate quality there?
4. **Comparison baseline**: Run OpenCV's built-in `cv2.solvePnPRansac` and compare its pose estimates to yours on the same correspondences.

Deliverables:
- Drift vs. distance plot
- 5 annotated failure frames with diagnosis
- Feature count time series with pose error overlay

---

## Evaluation Checklist

- [ ] Phase 1: Feature tracker reliably produces ≥ 100 inlier correspondences on typical frames
- [ ] Phase 2: Rotation error < 1° per frame on average; cheirality check implemented and tested
- [ ] Phase 3: Frames 0–1000, after Sim(3) alignment to GT: ATE RMSE < 25 m **or** relative translation drift < 5%; scale is stable (std/mean of per-frame scale < 0.1)
- [ ] Phase 4: Windowed BA reduces reprojection RMSE by ≥ 30% vs. the PnP-only initialization on a 10-frame window (FINAL_ASSESSMENT A-3), and does not worsen ATE on frames 0–1000
- [ ] Phase 5: Failure analysis identifies ≥ 3 distinct failure modes with evidence
- [ ] Bonus: Extend to stereo VO (use both cameras) and compare metric accuracy

---

## Connection to Module 6 (Kalman Filter)

This project estimates poses one at a time, greedily. Module 6 introduces the Kalman filter, which maintains a **probability distribution** over the pose instead of a point estimate. A natural next step after finishing this project: wrap your VO pipeline in an EKF that fuses the visual pose estimates with IMU measurements. That is the architecture of MSCKF, VINS-Mono, and most production VIO systems.
