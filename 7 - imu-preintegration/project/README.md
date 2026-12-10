# Project: IMU Preintegration on KITTI Raw Data

**Preintegrate real IMU measurements between GPS fixes on the KITTI raw dataset. Compare preintegration to naive Euler integration and to the Kalman filter solution from module 6.**

This project closes the loop between module 6 (Kalman filtering) and module 7 (preintegration): you will implement both approaches on the same data and measure the difference.

---

## Dataset

**KITTI Raw Data** — [download sequence 2011_10_03_drive_0027](http://www.cvlibs.net/datasets/kitti/raw_data.php) (the drive's "synced+rectified data" archive contains every sensor and is several GB; after unzipping you can delete everything except `oxts/`). Never commit the data (KITTI license: no redistribution).

You only need the **oxts** (IMU + GPS) stream. Download the "synced+rectified data" and ignore cameras and lidar.

```
2011_10_03_drive_0027_sync/
└── oxts/
    ├── data/
    │   ├── 0000000000.txt   ← one file per timestep, 30 fields
    │   ├── 0000000001.txt
    │   └── ...
    └── timestamps.txt
```

Each oxts file contains (among others):
- Fields 0–2: latitude, longitude, altitude (GPS)
- Fields 3–5: roll, pitch, yaw (from reference)
- Fields 6–8: vn, ve, vf (velocity north, east, forward)
- Fields 11–13: ax, ay, az (accelerometer, m/s²)
- Fields 17–19: wx, wy, wz (gyroscope, rad/s)

**Loader:**
```python
import numpy as np
from pathlib import Path

def load_kitti_oxts(oxts_path):
    files = sorted(Path(oxts_path).glob('data/*.txt'))
    timestamps = np.array([float(l.strip()) for l in
                           Path(oxts_path, 'timestamps.txt').read_text().splitlines()])
    data = np.array([[float(v) for v in f.read_text().split()] for f in files])
    dt   = np.diff(timestamps)
    return data, timestamps, dt

data, timestamps, dt = load_kitti_oxts('path/to/oxts')

# Extract relevant signals
accel = data[:, 11:14]    # [ax, ay, az] in body frame (m/s²)
gyro  = data[:, 17:20]    # [wx, wy, wz] in body frame (rad/s)
gps_ll = data[:, 0:3]     # [lat, lon, alt]
vel    = data[:, 6:9]      # [vn, ve, vf] (m/s)
```

**GPS to local Cartesian:**
```python
def gps_to_enu(lat, lon, alt, lat0, lon0, alt0):
    """Convert GPS to local ENU frame (East-North-Up) in meters."""
    R_earth = 6378137.0
    dlat = np.deg2rad(lat - lat0)
    dlon = np.deg2rad(lon - lon0)
    e = R_earth * dlon * np.cos(np.deg2rad(lat0))
    n = R_earth * dlat
    u = alt - alt0
    return np.array([e, n, u])

# Convert all GPS fixes to ENU
lat0, lon0, alt0 = gps_ll[0]
positions_gt = np.array([gps_to_enu(*gps_ll[k], lat0, lon0, alt0) for k in range(len(gps_ll))])
```

---

## Project Phases

### Phase 1: Allan Variance — Synthetic First, Then KITTI
**Goal**: Prove your Allan-variance pipeline recovers known noise parameters, then see what it can (and cannot) say about the KITTI IMU.

**1a — Synthetic (graded).** Generate a 2-hour, 100 Hz single-axis gyro log with known white noise `σ_g = 0.005 rad/s/√Hz` and bias random walk `σ_bg = 5e-5 rad/s²/√Hz` (use your Module 7 NB01 simulator). Run your overlapping Allan deviation and read both coefficients off the plot (slope −½ at τ = 1 s; slope +½ at τ = 3 s).

**1b — KITTI (analysis).** KITTI `oxts` is a 10 Hz output of an already-fused GNSS/INS unit, and drive_0027 has no long stationary segment, so it is **not** a raw IMU log. Find the longest near-stationary window you can (speed < 0.1 m/s), run Allan variance on it anyway, and explain in ≤ 5 sentences why the curve cannot reach the bias-random-walk region and what that means for the `Q` you use in Phases 3–4 (hint: use datasheet-style values, justified).

Deliverables:
- 1a: Allan deviation plot with the two fitted slope lines; table of injected vs recovered `σ_g`, `σ_bg`
- 1b: Allan deviation plot for the KITTI window you chose + the short written explanation
- The noise parameters you will use downstream, with one line of justification each

---

### Phase 2: Naive Euler Integration (Dead Reckoning Baseline)
**Goal**: Integrate the IMU naively and quantify how fast it drifts.

```python
def euler_dead_reckoning(accel, gyro, dt_arr, bias_a=np.zeros(3),
                         R0=np.eye(3), v0=np.zeros(3), p0=np.zeros(3)):
    """
    NAIVE Euler integration: the rotation is updated additively (R + R·hat(w)·dt),
    which leaves the SO(3) manifold and lets ||RᵀR - I|| grow. This is the WRONG
    baseline you compare against on-manifold integration in assessment C-2 — the whole
    point is to watch it drift faster and lose orthogonality. (`hat` is the skew/⌃
    operator from Module 5 NB02; this matches the naive update in NB03.)
    Returns positions (N, 3).
    """
    R, v, p = R0.copy(), v0.copy(), p0.copy()
    positions = [p.copy()]
    g = np.array([0, 0, -9.81])

    for k, dt in enumerate(dt_arr):
        # Naive rotation update (WRONG on purpose: this breaks orthogonality over time).
        R = R + R @ hat(gyro[k]) * dt          # body-frame placement, as in NB03
        # The correct on-manifold version — for your side-by-side comparison — is:
        #     R = R @ exp_so3(gyro[k] * dt)

        a_world = R @ (accel[k] - bias_a) + g
        v = v + a_world * dt
        p = p + v * dt
        positions.append(p.copy())

    return np.array(positions)
```

Deliverables:
- Top-down trajectory plot: GPS ground truth vs. Euler dead reckoning
- Position RMSE at t = 10s, 30s, 60s, 120s
- Orthogonality error `||RᵀR - I||` over time for the rotation matrix

---

### Phase 3: Preintegrated IMU Measurements
**Goal**: Implement the full Forster et al. preintegration between GPS fix intervals.

GPS in KITTI updates at ~10 Hz; IMU at ~100 Hz. Define keyframes at GPS timestamps. Between each pair of keyframes, preintegrate the ~10 IMU samples:

```python
class PreintegratedIMU:
    def __init__(self, bias_a, bias_g, sigma_a, sigma_g, sigma_ba, sigma_bg):
        self.bias_a  = bias_a.copy()
        self.bias_g  = bias_g.copy()
        self.Delta_R = np.eye(3)
        self.Delta_v = np.zeros(3)
        self.Delta_p = np.zeros(3)
        self.Sigma   = np.zeros((9, 9))   # covariance of (Delta_R, Delta_v, Delta_p)
        self.dt_sum  = 0.0

        # Noise covariance for propagation
        self.Q_imu = np.diag([sigma_a**2]*3 + [sigma_g**2]*3 +
                             [sigma_ba**2]*3 + [sigma_bg**2]*3)

        # Jacobians for bias correction
        self.dDR_dbg = np.zeros((3, 3))
        self.dDv_dba = np.zeros((3, 3))
        self.dDv_dbg = np.zeros((3, 3))
        self.dDp_dba = np.zeros((3, 3))
        self.dDp_dbg = np.zeros((3, 3))

    def integrate(self, accel_meas, gyro_meas, dt):
        """Add one IMU sample to the preintegrated measurement."""
        a = accel_meas - self.bias_a
        w = gyro_meas  - self.bias_g

        # Update preintegrated position and velocity BEFORE updating rotation
        self.Delta_p += self.Delta_v * dt + 0.5 * (self.Delta_R @ a) * dt**2
        self.Delta_v += self.Delta_R @ a * dt

        # Update rotation on SO(3)
        dR = exp_so3(w * dt)
        Jr = right_jacobian_so3(w * dt)    # right Jacobian (module 5, NB 04)
        self.Delta_R = self.Delta_R @ dR

        # Propagate covariance: Σ ← A Σ Aᵀ + B Q_imu Bᵀ, with the transition matrix A and
        # noise-input matrix B linearized as in NB05 (Forster et al. 2017, §IV / eq. 12).
        # The rotation block of A uses the right Jacobian Jr computed above (NB05's demo
        # approximates it as ≈I for small dt — use the full Jr here and check against the
        # Monte-Carlo covariance in the Phase-3 checklist).
        self.dt_sum += dt

    def bias_corrected(self, delta_ba, delta_bg):
        """First-order bias correction without re-integration."""
        DR_corrected = self.Delta_R @ exp_so3(self.dDR_dbg @ delta_bg)
        Dv_corrected = self.Delta_v + self.dDv_dba @ delta_ba + self.dDv_dbg @ delta_bg
        Dp_corrected = self.Delta_p + self.dDp_dba @ delta_ba + self.dDp_dbg @ delta_bg
        return DR_corrected, Dv_corrected, Dp_corrected
```

Deliverables:
- Trajectory using only preintegration (no GPS updates) — how does it compare to Euler dead reckoning?
- Position RMSE at t = 10s, 30s, 60s, 120s — comparison table with Phase 2
- Covariance ellipses: plot 2σ uncertainty ellipse in XY at each keyframe

---

### Phase 4: Preintegration + GPS Fusion
**Goal**: Use preintegrated IMU as the predict step of a KF, with GPS as the update step. Compare to the module 6 KF on the same data.

The key difference from module 6's KF:
- Module 6: IMU enters as a control input `B·u` — effective only for one timestep
- This module: preintegrated IMU enters as a **measurement** `(ΔR, Δv, Δp, Σ)` — spans the full inter-keyframe interval

Prediction step using preintegration:
```python
def predict_with_preintegration(state, preint, g=np.array([0,0,-9.81])):
    """
    state = (R_i, v_i, p_i)
    preint = PreintegratedIMU object
    Returns predicted (R_j, v_j, p_j)
    """
    R_i, v_i, p_i = state
    dt = preint.dt_sum
    R_j = R_i @ preint.Delta_R
    v_j = v_i + g * dt + R_i @ preint.Delta_v
    p_j = p_i + v_i * dt + 0.5 * g * dt**2 + R_i @ preint.Delta_p
    return R_j, v_j, p_j
```

Deliverables:
- Trajectory plot: GPS gt, module 6 KF, preintegration+GPS fusion
- RMSE comparison table for all three methods
- Covariance: compare the uncertainty bounds of module 6 KF vs. preintegration KF

---

## Evaluation Checklist

- [ ] Phase 1a: on the synthetic log, recovered `σ_g` and `σ_bg` within a factor of 2 of the injected values (FINAL_ASSESSMENT C-1)
- [ ] Phase 1b: KITTI Allan plot + written explanation of its limits; downstream noise parameters justified
- [ ] Phase 2: Dead reckoning trajectory shows visible quadratic drift; orthogonality error quantified
- [ ] Phase 3: Preintegration verified against direct state comparison (residual < 1e-6 on synthetic data before applying to KITTI)
- [ ] Phase 3: Covariance correctly propagated — sample covariance from 1000 noise realizations matches analytical Σ
- [ ] Phase 4: Preintegration+GPS fusion outperforms naive module 6 KF on position RMSE; uncertainty comparison plotted
- [ ] Bonus: Implement the full bias correction Jacobians (dDR/dbg, dDv/dba, dDv/dbg, dDp/dba, dDp/dbg) and verify via finite differences
- [ ] Bonus: Use the preintegrated factors as input to a simple pose graph (2 keyframes, minimize residual) — this is the first step toward VIO
