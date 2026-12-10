# Final Assessment — Did the Course Work?

Taken **after the Capstone (Module 9)**, in the last week of the schedule. Budget ~3 days.

Three parts:

| Part | Who | Format | Pass bar |
|------|-----|--------|----------|
| A — Core exam | everyone | closed-book theory + from-memory coding gates | all 3 gates pass, ≥5/6 theory |
| B — Track evaluation | one section per completed track | quantitative criteria on the track project + defense questions | all criteria met, per track |
| C — Capstone defense | everyone | paper-mapping write-up | ≥8/10 rubric items |

**Rules**: Part A theory is answered without notes or notebooks. Part A coding gates are written from memory in a fresh file — no copying from your notebooks (re-deriving is the point). Part B reuses your project code and reports measured numbers. If a gate fails, the remediation column tells you which module to revisit; retake after a week.

**Before taking this**: you should already have passed each module's `SELF_TEST.md` during training. If any of those are still failing, fix that first — this exam assumes them.

---

## Part A — Core Exam (everyone)

### A1. Theory — write your answers before reading the grading criteria

Answer in a few sentences each, with equations where natural.

1. **(Linear algebra)** In Gauss-Newton, the step solves `JᵀJ δ = −Jᵀr`. What does a near-zero singular value of `J` mean geometrically, and what happens to the step? Name one SLAM situation where this occurs.
2. **(Statistics)** Derive why minimizing `Σᵢ ‖hᵢ(x) − zᵢ‖²_Σᵢ` (covariance-weighted least squares) is maximum-likelihood estimation under Gaussian noise. Where does the `Σ⁻¹` come from?
3. **(Least squares)** Gauss-Newton vs Levenberg-Marquardt: what exactly does the damping term change, and in which two regimes does LM behave like which simpler method?
4. **(3D geometry)** Essential vs fundamental matrix: what does each relate, how many degrees of freedom does each have, and why does the 8-point algorithm need coordinate normalization?
5. **(Lie groups)** Why is `R_new = R_old + δ` wrong for rotations? Write the correct update, and explain the role of the right Jacobian `Jr` when propagating uncertainty through it.
6. **(Kalman filter)** Show that the KF update step is a single weighted least-squares step: what are the two "measurements", and what plays the role of the weights? What does the innovation covariance `S` tell you before you apply the update?

**Grading criteria** (a passing answer must contain):

1. Direction of (near-)unobservability; step blows up along `V`'s null direction / needs damping or truncation. Example: monocular scale, rotation about a feature-poor axis, tunnel degeneracy.
2. `−log` of Gaussian likelihood = quadratic form with `Σ⁻¹`; independence → sum. Weighting = trusting precise sensors more.
3. Damping interpolates GN ↔ gradient descent; small λ ≈ GN near solution, large λ ≈ small gradient steps far away / poor linearization.
4. E = calibrated (5 DoF), F = uncalibrated (7 DoF); normalization conditions the DLT system (singular values of comparable magnitude).
5. Sum leaves the manifold (result not a rotation); `R_new = R_old · exp(δ)`; `Jr` maps additive tangent perturbations to group perturbations — appears in EKF/preintegration covariance propagation.
6. Prior (predicted state, weight `P⁻¹`) + measurement (weight `R⁻¹`); Kalman gain = the weighted-LS solution; large `S` → expect large innovations, gate outliers on it.

### A2. Coding gates — from memory, fresh file

**Gate 1 — SO(3) exp/log (Module 5).** Implement `exp_so3` and `log_so3` from memory, including the small-angle branch. Check:

```python
import numpy as np
for _ in range(20):
    phi = np.random.randn(3) * np.random.uniform(1e-8, 3.0)
    assert np.linalg.norm(log_so3(exp_so3(phi)) - phi) < 1e-9
    R = exp_so3(phi)
    assert np.linalg.norm(R @ R.T - np.eye(3)) < 1e-12 and abs(np.linalg.det(R) - 1) < 1e-12
print("Gate 1 PASS")
```

**Gate 2 — Gauss-Newton (Module 3).** Fit `y = a·exp(b·t)` to noisy data with your own GN loop — residual, analytic Jacobian, normal equations. No `scipy.optimize`.

```python
import numpy as np
rng = np.random.default_rng(0)
t = np.linspace(0, 2, 50)
y = 2.0 * np.exp(-1.3 * t) + rng.normal(0, 0.01, 50)

theta = gauss_newton(t, y, theta0=np.array([1.0, -0.5]))   # your implementation
assert np.allclose(theta, [2.0, -1.3], atol=0.05), theta
print("Gate 2 PASS")
```

Your loop must converge in ≤ 10 iterations from `[1.0, −0.5]` and the cost must decrease monotonically (print it per iteration).

**Gate 3 — Kalman filter step (Module 6).** Implement one predict + one update in pure NumPy and cross-check against `filterpy` on the same numbers:

```python
import numpy as np
from filterpy.kalman import KalmanFilter

F = np.array([[1., 1.], [0., 1.]]); H = np.array([[1., 0.]])
Q = np.eye(2) * 0.01; R = np.array([[0.25]])
x0 = np.array([0., 1.]); P0 = np.eye(2)

x_mine, P_mine = kf_step(x0, P0, F, Q, H, R, z=np.array([1.2]))   # your implementation

kf = KalmanFilter(dim_x=2, dim_z=1)
kf.x, kf.P, kf.F, kf.Q, kf.H, kf.R = x0.copy(), P0.copy(), F, Q, H, R
kf.predict(); kf.update(np.array([1.2]))

assert np.allclose(x_mine, kf.x.ravel(), atol=1e-10)
assert np.allclose(P_mine, kf.P, atol=1e-10)
print("Gate 3 PASS")
```

**Remediation**: Gate 1 → redo Module 5 NB02; Gate 2 → Module 3 NB02–03; Gate 3 → Module 6 NB02.

---

## Part B — Track Evaluations (one section per completed track)

Report measured numbers; attach the plots. "GT" = ground truth.

### Track A — Visual SLAM

| # | Criterion | Bar |
|---|-----------|-----|
| A-1 | ICP on the synthetic pair from `5/project` (20° rotation, σ=0.01 noise) | rotation error < 0.5°, translation error < 0.02 |
| A-2 | Monocular VO (`5/project-vo`) on KITTI seq 00, frames 0–1000, vs GT | after Sim(3)/scale alignment: ATE RMSE < 25 m, **or** relative translation drift < 5% |
| A-3 | Bundle adjustment on a 10-frame window of your VO output | reprojection RMSE reduced by ≥ 30% from the PnP-only initialization |

Defense questions: Why is 3 the minimal number of points for PnP, and how are the up-to-4 P3P solutions disambiguated? Why is the BA Jacobian sparse, and what does the Schur complement eliminate?

### Track B — Multi-Sensor Fusion

| # | Criterion | Bar |
|---|-----------|-----|
| B-1 | `6/project` EKF (GPS+IMU) vs raw GPS and vs the GPS-only linear KF, seed 0 | RMSE ≤ 0.7 × raw-GPS RMSE **and** ≤ 0.9 × linear-KF RMSE |
| B-2 | Filter consistency | NIS `yᵀS⁻¹y` below the χ²₂ 95% bound (5.99) at ≥ 90% of GPS updates (plot it) |
| B-3 | UKF vs EKF on a strongly nonlinear toy (e.g., range-bearing tracking) | UKF matches or beats EKF RMSE; explain when the gap grows |

Defense questions: What breaks the EKF when the linearization point is bad, and how does the UKF sidestep it? When is a particle filter worth its cost (give a multimodal example)?

### Track C — Inertial Navigation

| # | Criterion | Bar |
|---|-----------|-----|
| C-1 | Allan variance on a synthetic IMU log with known injected noise | recovered σ_white and σ_bias within a factor of 2 of injected values |
| C-2 | Naive Euler vs on-manifold integration on KITTI raw, 10 s segments | manifold version strictly better; plot orientation error growth for both |
| C-3 | Bias correction | after perturbing the gyro bias by 0.01 rad/s, the first-order-corrected ΔR agrees with full re-integration to < 1e-3 (Frobenius) |

Defense questions: Why is the preintegrated ΔR_ij independent of the absolute initial state — and why does that matter for factor-graph optimization? What does each block of the 15-state error covariance represent?

### Track D — LiDAR SLAM

| # | Criterion | Bar |
|---|-----------|-----|
| D-1 | Your NDT or GICP on a synthetic pair, 15° initial rotation error | converges to rotation error < 0.5°, translation < 0.05 m |
| D-2 | LOAM-style odometry on KITTI seq 00, frames 0–1000 | relative translation drift < 3% (LOAM paper: ~0.8% — beat 3%, then push) |
| D-3 | Feature classification | edge/plane split visualized on one scan; eigenvalue criterion explained |

Defense questions: Why edge + plane features rather than raw points? In which geometry does LiDAR odometry become degenerate, and how would IMU preintegration (Track C) rescue it?

### Track E — Deep Learning for Perception

| # | Criterion | Bar |
|---|-----------|-----|
| E-1 | Your learned detector/descriptor on HPatches | homography estimation accuracy ≥ your ORB baseline (same eval script) |
| E-2 | Swap learned features into the Track A VO pipeline (or, without Track A, the two-view substitute in `10/project` Phase 3) | trajectory RMSE (or median rotation error) ≤ the ORB baseline on the same frames |
| E-3 | Reproducibility | two runs with the same seed produce the same loss curve; ablation table for one design choice |

Defense questions: Why does descriptor training need hard negatives? What does the detector's loss say about repeatability vs distinctiveness?

### Track F — Classical ML

| # | Criterion | Bar |
|---|-----------|-----|
| F-1 | Fault detection on the held-out test split | F1 ≥ 0.85 |
| F-2 | Model selection | cross-validation table justifying the chosen model + hyperparameters |
| F-3 | Leakage audit | written argument that no test information influenced training or feature scaling |

Defense questions: Why can a model with worse CV accuracy be the right choice? Where would a fault detector sit in a SLAM pipeline (tie to residual gating from Part A, Q6)?

---

## Part C — Capstone Defense (everyone)

Pick the paper closest to your tracks:

- Tracks A/E → **ORB-SLAM3** (Campos et al., 2021)
- Tracks B/C → **VINS-Mono** (Qin et al., 2018)
- Track D → **LIO-SAM** (Shan et al., 2020)

Write a **2-page mapping document**: every major equation or system block in the paper, mapped to the course module/notebook where you built that idea. Then score it against the rubric — a mentor if you have one, honestly yourself if not.

**Rubric (pass = ≥ 8 of 10):**

1. [ ] Identifies the state vector and which manifold each component lives on
2. [ ] Identifies every factor/residual type and writes its `h(x) − z` form
3. [ ] Points to where the paper does on-manifold updates (⊞ / exp) and why
4. [ ] Explains the paper's noise model and where its Σ values come from
5. [ ] Maps the paper's frontend (features / scan matching) to Module 4, 5, or 8 equivalents
6. [ ] Maps the paper's backend to MAP over a factor graph (Module 9), naming the solver
7. [ ] Explains what is marginalized (or windowed) and the cost of doing so
8. [ ] Identifies one degeneracy/failure mode and the paper's mitigation
9. [ ] States what the paper does that this course did *not* teach (the frontier)
10. [ ] Proposes one concrete experiment or extension you could implement in ≤ 2 weeks

---

## Scorecard

| Item | Result | Date |
|------|--------|------|
| A1 theory (…/6) | | |
| A2 Gate 1 — exp/log | | |
| A2 Gate 2 — Gauss-Newton | | |
| A2 Gate 3 — KF step | | |
| Track ⟨…⟩ criteria | | |
| Track ⟨…⟩ criteria | | |
| Capstone rubric (…/10) | | |

**Overall pass** = Part A (3/3 gates, ≥5/6 theory) + all criteria of every track you claim + Part C ≥ 8/10.

Passing means the course goal is met: you can read a modern SLAM paper, recognize every mathematical object in it, and implement its components from scratch.
