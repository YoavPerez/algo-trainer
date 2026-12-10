# Project: Sensor Calibration with Full Uncertainty Quantification

**Build a calibration system for a noisy sensor that estimates physical quantities, quantifies measurement uncertainty, and detects when the sensor is behaving anomalously.**

This is a real problem in robotics, IoT, scientific instruments, and ML data pipelines. It exercises every concept from this module in a coherent end-to-end workflow.

---

## What You're Building

A temperature sensor reports readings `r` that are related to the true temperature `T` by:
`r = a·T + b + ε`, where `ε ~ N(0, σ²)`

You have a calibration dataset (known temperatures vs sensor readings) and a stream of new readings. Your system must:
1. Estimate `a`, `b`, and `σ²` from calibration data (with confidence intervals)
2. Invert the model to estimate `T` from any new reading `r` (with uncertainty)
3. Detect anomalous readings (sensor drift, spikes, or failures)
4. Update estimates as new calibration data arrives (online learning)

| | |
|---|---|
| **Input** | `generate_sensor_data(seed=42)` (calibration set, 50 points) and `generate_sensor_stream(seed=99)` (200 readings with 5 spikes and a drift from index 150) from the starter code. The true `a, b, σ` and anomaly labels are for **scoring only**. |
| **Output** | `calibrate`, `predict_temperature`, `detect_anomaly`, `OnlineCalibrator` (signatures in the phases below) + the diagnostic plots. |
| **Done when** | every Evaluation Checklist item is met with a measured number. |

*Module 3 hasn't happened yet*: in Phase 2 you fit a straight line, which only needs the MLE-for-Gaussians result from NB04 (set the two derivatives of the squared error to zero → a 2×2 linear system) and the parameter covariance from NB06 §4.

---

## Project Phases

### Phase 1: Exploratory Data Analysis and Model Selection
**Goal**: Understand the raw data before fitting anything.

Key questions to answer:
- Plot readings vs true temperature. Is the relationship linear? Are there outliers?
- What is the noise level (variance of residuals around a rough fit)?
- Are there systematic patterns in residuals (e.g., nonlinearity at extremes)?
- Is there evidence of heteroscedasticity (variance changing with temperature)?

Deliverables:
- Scatter plot with visual linear fit
- Histogram of residuals from the visual fit
- Quantitative summary: range of T, range of r, estimated noise σ

---

### Phase 2: Least Squares Calibration with Confidence Intervals
**Goal**: Fit the calibration model and quantify uncertainty in all estimated parameters.

Key questions to answer:
- What are the MLE estimates of `a`, `b`, `σ²`?
- What are the 95% confidence intervals for `a` and `b`? (Standard error = std/√n is in NB05 §5; the full parameter covariance for a fit is in NB06 §4 — you need the **covariance**, not just the diagonal, for the next phase)
- How well does the model fit? Report R², residual std, and a QQ-plot
- Are the residuals Gaussian? (This validates the MLE approach)

Deliverables:
- Function `calibrate(T_true, r_measured)` → returns `(a, b, sigma, CI_a, CI_b)`
- Diagnostic plot: residuals vs fitted, QQ-plot, histogram

---

### Phase 3: Inverse Prediction with Error Propagation
**Goal**: Given a new reading `r_new`, estimate `T_new` with uncertainty.

Key questions to answer:
- The inverse prediction is `T_hat = (r - b) / a`. But `a` and `b` are uncertain — how does that uncertainty propagate to `T_hat`?
- Use the **error propagation formula** (notebook 05): `σ_T² ≈ (∂T/∂a)²σ_a² + (∂T/∂b)²σ_b² + (∂T/∂r)²σ_r²`
- **But `â` and `b̂` from a line fit are strongly correlated** (typically `ρ ≈ −0.8`), so the diagonal-only formula above is incomplete. Add the cross term `2·(∂T/∂a)(∂T/∂b)·cov(a,b)`, or better, use the matrix form `σ_T² = Jθ Σθ Jθᵀ + (∂T/∂r)²σ_r²` where `Σθ` is the 2×2 parameter covariance from Phase 2 and `Jθ = [∂T/∂a, ∂T/∂b]`. Note the `Jθ Σθ Jθᵀ` term only captures the (correlated) uncertainty in `a, b`; you must still add the `(∂T/∂r)²σ_r²` term for the noise in the new reading `r` itself. Verify against a Monte-Carlo draw (from `Σθ` **and** the reading noise) — the diagonal-only version will be visibly off away from the data centroid.
- When is the uncertainty in T large vs small? (Hint: think about what makes `(r-b)/a` more or less sensitive to errors)

Deliverables:
- Function `predict_temperature(r_new, calibration_params)` → returns `(T_hat, sigma_T, CI_95)`
- Plot: T_hat ± CI over a range of input readings

---

### Phase 4: Anomaly Detection
**Goal**: Flag sensor readings that are statistically inconsistent with the calibration model.

Key questions to answer:
- Under the calibration model, what is the expected distribution of residuals `r - (a·T + b)` for a good reading?
- Define an anomaly as a reading whose standardized residual `|z| = |r - ŷ| / σ` exceeds a threshold. What threshold gives 1% false alarm rate?
- Design a **drift detector**: given a rolling window of readings with known T, test whether `a` or `b` have shifted (use confidence interval overlap)

Deliverables:
- Function `detect_anomaly(r, T, calibration_params, threshold)` → returns bool + z-score
- Simulation: inject 5 anomalous readings into a stream of 200 normal readings. Plot the z-scores and the detections.

---

### Phase 5: Online Calibration Update
**Goal**: Update calibration parameters as new data arrives, without refitting from scratch.

Key questions to answer:
- If you have prior estimates of `a`, `b` with known uncertainties, and you observe one new `(T, r)` pair, how do you update?
- This is Bayesian linear regression: the posterior after n observations = prior × n new likelihoods. NB08 teaches the **batch** posterior (recomputes over all data); the **recursive/online** form (posterior becomes the next prior, updated without refitting) is not in the notebooks — derive it here. It's the same Gaussian conjugate update the Kalman filter uses in Module 6.
- How quickly do the confidence intervals shrink as you add more data? (The `1/√n` rate from the CLT)

Deliverables:
- Class `OnlineCalibrator` with `update(T_true, r_measured)` and `predict(r_new)` methods
- Plot: parameter estimates and CI widths as a function of number of observations

---

## Starter Code

```python
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass

@dataclass
class CalibrationParams:
    a: float          # gain
    b: float          # offset
    sigma: float      # noise std
    se_a: float       # std error of a
    se_b: float       # std error of b
    n: int            # number of calibration points

def generate_sensor_data(n=50, a_true=1.05, b_true=-2.3, sigma_true=0.4, seed=42):
    """
    Simulate calibration data: measure a sensor at known temperatures.
    Returns (T_true, r_measured).
    """
    np.random.seed(seed)
    T_true = np.sort(np.random.uniform(-10, 60, n))  # temperature in Celsius
    r_measured = a_true * T_true + b_true + np.random.normal(0, sigma_true, n)
    return T_true, r_measured

def generate_sensor_stream(n=200, calibration_params=None, n_anomalies=5,
                            drift_start=150, drift_rate=0.002, seed=99):
    """
    Simulate a real-time sensor stream with injected anomalies and slow drift.
    Returns (T_true_stream, r_stream, anomaly_labels).
    """
    np.random.seed(seed)
    if calibration_params is None:
        a, b, sigma = 1.05, -2.3, 0.4
    else:
        a, b, sigma = calibration_params.a, calibration_params.b, calibration_params.sigma

    T_stream = np.random.uniform(0, 40, n)
    r_stream  = a * T_stream + b + np.random.normal(0, sigma, n)

    # Add slow drift after index drift_start
    drift = np.zeros(n)
    drift[drift_start:] = drift_rate * np.arange(n - drift_start)
    r_stream += drift

    # Inject spike anomalies
    anomaly_labels = np.zeros(n, dtype=bool)
    anomaly_indices = np.random.choice(n, n_anomalies, replace=False)
    r_stream[anomaly_indices] += np.random.choice([-8, 8], n_anomalies)
    anomaly_labels[anomaly_indices] = True

    return T_stream, r_stream, anomaly_labels
```

---

## Evaluation Checklist

- [ ] Phase 1: EDA plots look sensible, residuals are roughly symmetric
- [ ] Phase 2: CIs correctly contain the true `a=1.05, b=-2.3` ≥90% of the time across repeated experiments
- [ ] Phase 3: Uncertainty in T is correctly larger for sensors with noisier `a` estimates
- [ ] Phase 4: Anomaly detector flags all 5 injected spikes with ≤3 false alarms in 200 readings
- [ ] Phase 5: CI width decreases as `~1/√n` — plot log-log to verify the slope
- [ ] Bonus: Detect the drift onset in phase 5 using a CUSUM or sliding window test

---

## Connection to AI/ML

This project is a microcosm of the ML workflow:
- **Phase 1** = EDA before training
- **Phase 2** = model fitting + statistical validation
- **Phase 3** = inference with uncertainty (calibrated predictions)
- **Phase 4** = distribution shift / out-of-distribution detection
- **Phase 5** = continual learning / online adaptation
