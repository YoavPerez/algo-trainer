# Kalman Filter Project: Pedestrian Tracking from Noisy Position Data

## Goal

Build a complete tracking pipeline for a pedestrian (or vehicle) moving through a 2D environment. Fuse simulated **GPS** and **IMU** data using an EKF. Evaluate estimation quality and visualize uncertainty.

**No starter code** — you design the state vector, motion model, observation model, and noise parameters yourself.

---

## Data

**Option A — Simulated (recommended for first attempt)**: Generate your own trajectory using the code below.

```python
import numpy as np

def generate_pedestrian_trajectory(T=120, dt=0.1, seed=0):
    """
    Simulate a pedestrian making turns and stops.
    Returns: true_states [T, 4] = [x, y, vx, vy],
             gps_measurements [T//10, 2],
             imu_measurements [T, 2]
    """
    np.random.seed(seed)
    # Velocity plan: walk, turn, stop, sprint
    vx = np.concatenate([
        np.ones(30)*1.2,            # walk east
        np.linspace(1.2, -0.5, 20), # turn
        np.ones(20)*(-0.5),          # walk west
        np.zeros(15),                # pause
        np.ones(35)*1.5              # sprint
    ])
    vy = np.concatenate([
        np.zeros(30),
        np.linspace(0, 1.0, 20),
        np.ones(20)*1.0,
        np.zeros(15),
        np.ones(35)*(-0.8)
    ])
    vx = vx[:T]; vy = vy[:T]
    x  = np.cumsum(vx)*dt; y = np.cumsum(vy)*dt
    ax = np.gradient(vx, dt); ay = np.gradient(vy, dt)
    true_states = np.column_stack([x, y, vx, vy])
    
    imu  = np.column_stack([ax, ay]) + np.random.randn(T, 2)*0.3
    gps_times = np.arange(0, T, 10)
    gps  = true_states[gps_times, :2] + np.random.randn(len(gps_times), 2)*2.5
    return true_states, gps, imu, gps_times, dt

true_states, gps, imu, gps_times, dt = generate_pedestrian_trajectory()
print(f'{len(true_states)} steps, {len(gps)} GPS fixes, {len(imu)} IMU samples')
```

**Option B — Real data**: Download the [Oxford RobotCar dataset](https://robotcar-dataset.robots.ox.ac.uk/) (registration required) or the [KITTI raw data](http://www.cvlibs.net/datasets/kitti/raw_data.php) (no registration). Both include GPS + IMU ground truth. Use only the GPS and IMU streams; ignore the cameras and lidar.

**Option C — Record your own**: Walk with your smartphone and log GPS + accelerometer using any sensor logging app (e.g., phyphox on Android/iOS, or Sensor Logger). Export as CSV. Note that phone IMU axes need to be aligned with the navigation frame (you will need to handle the gravity component).

---

## Phases

### Phase 1 — Dead Reckoning Baseline (15%)

Integrate only the IMU to estimate position. Compute RMSE against ground truth.

**Deliverables**:
- Plot: true trajectory, IMU-integrated trajectory, GPS fixes (scatter)
- Metric: final position drift in meters

---

### Phase 2 — Linear Kalman Filter (20%)

Design a **linear KF** with state `[x, y, vx, vy]`:
- Observation model: GPS measures `[x, y]` directly
- Motion model: constant velocity
- Use IMU as **control input** `u = [ax, ay]`

**You must derive `F`, `B`, `H`, `Q`, `R` from scratch.** Justify your noise values (don't just copy numbers from the notebooks).

**Deliverables**:
- Matrices `F`, `B`, `H` with your derivation written as markdown
- Plot: true vs KF-estimated trajectory
- Metric: position RMSE over the whole trajectory

---

### Phase 3 — Extended Kalman Filter with Heading (30%)

Extend the state to `[x, y, θ, v]` (position + heading + speed). Use the CTRV motion model from NB 03:

$$x' = x + v\cos\theta \cdot dt, \quad y' = y + v\sin\theta \cdot dt, \quad \theta' = \theta + \omega \cdot dt$$

**Challenges to address**:
1. Derive the Jacobian `F = ∂f/∂x` analytically (do not use finite differences for the final version)
2. Verify your Jacobian against numerical finite differences
3. Handle bearing angle wraparound in the innovation step

**Deliverables**:
- Written Jacobian derivation
- Jacobian verification plot (analytical vs numerical per element)
- Comparison plot: linear KF vs EKF trajectory + RMSE

---

### Phase 4 — Q/R Sensitivity Analysis (15%)

Systematically sweep Q and R over a range and measure the effect on RMSE.

Questions to answer:
- What Q value minimizes RMSE for the sudden stop in the trajectory?
- What happens if you set `R → 0` (trust GPS perfectly)?
- What happens if you set `Q → 0` (trust the motion model perfectly)?

**Deliverable**: 2D heatmap of RMSE as a function of `Q_scale × R_scale`

---

### Phase 5 — GPS Dropout Robustness (20%)

Simulate a 15-second GPS outage from t=40s to t=55s.

1. Run the EKF with the dropout — observe uncertainty growth
2. Implement a **integrity monitor**: flag when predicted position uncertainty `σ_pos = √(P[0,0]+P[1,1])` exceeds a threshold
3. When GPS returns, observe reconvergence

**Deliverable**:
- Plot: estimated trajectory, ±2σ band (should visibly widen during outage)
- Time series of σ_pos with outage period shaded
- Table: position error at dropout start, dropout end, and recovery

---

## Submission Checklist

- [ ] All 5 phases completed in a single notebook
- [ ] Jacobian derivation written as markdown (not just code)
- [ ] Noise parameters justified (not arbitrary)
- [ ] All plots labeled with units
- [ ] RMSE computed for each method — comparison table at the end
- [ ] (Bonus) Test your EKF on Option B or C (real data) and discuss differences from simulation

---

## Evaluation Rubric

| Phase | Points | What we look for |
|---|---|---|
| 1 Dead reckoning | 15 | Clean code, correct integration, drift quantified |
| 2 Linear KF | 20 | Correct matrix derivations, tuned Q/R, RMSE < 2m |
| 3 EKF | 30 | Correct Jacobian, verified, RMSE < 1.5m |
| 4 Sensitivity | 15 | Heatmap, correct interpretation |
| 5 Dropout | 20 | Uncertainty growth visible, monitor implemented |
| **Bonus** | +15 | Real data tested, failure modes discussed |
