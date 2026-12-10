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

## How to Work This Module

*Core NB01–03 · week 9 — Track B NB04–06 + project*

1. **`SKIP_TEST.md`** — its decision table says which notebooks you may skip.
2. **`intro/`** — videos + how the Kalman filter is a weighted least-squares step.
3. **Core — `zero-to-hero/` NB01–03**, in order.
   For each notebook: run it top to bottom; at **🤔 Stop and Think** write your predictions down *before* running the next cells; implement the **Your Turn** functions until the test cell prints *passed*; then do the exercises, including the **🔬 Open investigation**.
   Stuck ≥ 30 min → open **one** level of `HINTS.md`, then retry.
4. **`SELF_TEST.md` Part 1** (core). This ends Phase 1 — pick your tracks (root `README.md`).
5. **Track B only** (Multi-Sensor Fusion): **NB04–06** (UKF, sensor fusion, particle filter) → `SELF_TEST.md` Part 2 → **`project/`** (pedestrian EKF + GPS/IMU fusion).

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
