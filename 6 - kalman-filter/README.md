# Kalman Filter — From Least Squares to Real-Time Estimation

The Kalman filter is recursive Bayesian estimation — the optimal way to fuse uncertain measurements with a dynamic model. It underpins GPS, autopilots, robotics localization, and financial forecasting.

This module builds on everything you've learned: linear algebra (state space matrices), statistics (Gaussian distributions, uncertainty), and least squares (the Kalman update IS a weighted LS step).

## Structure

```
6 - kalman-filter/
├── intro/          ← Videos + vocabulary + the connection to prior modules
├── zero-to-hero/   ← 6 notebooks: state estimation → linear KF → EKF → UKF → sensor fusion → particle filter
└── project/        ← Track a moving object from GPS + IMU data (real or simulated)
```

## Learning Path

1. **`intro/`** — videos + vocabulary + how the Kalman filter relates to least squares
2. **`zero-to-hero/`** notebooks 01–06 in order
3. **`project/`** — full tracking system on real or simulated sensor data

**Core/track split**: NB01–03 (Bayes filter, linear KF, EKF) are part of the required core — do them at the end of Phase 1. NB04–06 (UKF, sensor fusion, particle filter) and the project form **Track B — Multi-Sensor Fusion**; return here if you pick that track.

## Topics Covered

| Topic | Notebook |
|---|---|
| State estimation, Bayesian filtering, Gaussian beliefs | 01 |
| Linear Kalman filter — predict + update from scratch | 02 |
| Extended Kalman Filter (EKF) — nonlinear systems, Jacobian linearization | 03 |
| Unscented Kalman Filter (UKF) — sigma points, no Jacobian needed | 04 |
| Multi-sensor fusion — GPS + IMU + barometer | 05 |
| Particle filter — non-Gaussian estimation, Monte Carlo localization | 06 |

## Dependencies

```bash
pip install numpy matplotlib scipy filterpy jupyter
```
