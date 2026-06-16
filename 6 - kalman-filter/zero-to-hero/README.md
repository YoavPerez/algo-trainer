# Kalman Filter — Zero to Hero

Work through in order. Watch the paired video before each notebook.

| Notebook | Topic | Tools |
|---|---|---|
| `01_state_estimation_and_bayesian_filtering.ipynb` | Bayesian filtering, recursive estimation, Gaussian beliefs | numpy |
| `02_linear_kalman_filter.ipynb` | KF from scratch: predict + update, multi-dimensional state | numpy |
| `03_extended_kalman_filter.ipynb` | EKF: Jacobian linearization, nonlinear motion and observation models | numpy |
| `04_unscented_kalman_filter.ipynb` | UKF: sigma points, no Jacobian needed | numpy |
| `05_sensor_fusion.ipynb` | GPS + IMU fusion with augmented bias state, asynchronous sensors | numpy, filterpy |
| `06_particle_filter.ipynb` | Particle filter: non-Gaussian beliefs, sequential Monte Carlo | numpy |

> **SLAM intro** moved to Module 9 (MAP and Factor Graphs) where it belongs conceptually — the full SLAM formulation as MAP estimation, not a KF tack-on.

> **Note**: The IMU noise model (two-process noise, bias random walk, Q matrix derivation) and Allan variance notebooks moved to **Module 7** as NB01 and NB02, where they serve as a prerequisite for preintegration. Do Module 6 first, then start Module 7 with those two notebooks before moving on.

## Dependency Graph

```
01 (Bayesian filtering foundations)
 └→ 02 (Linear KF)
      ├→ 03 (EKF — nonlinear models)
      │    └→ 05 (sensor fusion — GPS+IMU)
      └→ 04 (UKF — alternative to EKF)
           └→ 06 (particle filter — non-Gaussian beliefs)
```

## Key Exercises (do not skip)

- **NB 03, Ex 2**: Implement the EKF for a nonlinear pendulum. Show that the linearization fails at large angles (compare to UKF in NB 04).
- **NB 05**: Re-implement GPS+IMU fusion. Compare trajectory RMSE when using the correct bias-augmented state (from Module 7 NB01) vs. the naive model.
- **NB 06**: Run the particle filter on a robot with a bimodal prior (two equally likely starting positions). Show the particle cloud correctly collapses to one hypothesis after 3 observations.
