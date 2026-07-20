"""The sensor being calibrated, and the data generators used throughout.

`generate_sensor_data` and `generate_sensor_stream` are the project README's
starter functions, kept behaviour-identical (same seeds, same numbers) so the
graded results below are reproducible against the brief.

Two extra generators exist because a solution that only ever sees well-behaved
data cannot demonstrate that its diagnostics work. `generate_heteroscedastic_data`
and `generate_contaminated_data` violate exactly one MLE assumption each, which
gives Phase 1 something real to find.

The measurement model everywhere:

    r = a*T + b + eps,      eps ~ N(0, sigma^2)

`a` is the gain (reading units per degree C), `b` the offset, `sigma` the noise
std. `T` is the true temperature, `r` what the sensor reports.
"""

from dataclasses import dataclass, field

import numpy as np

# Ground truth for the simulated sensor. The whole project is an exercise in
# recovering these three numbers from data, so nothing outside the generators
# is allowed to look at them.
A_TRUE = 1.05
B_TRUE = -2.3
SIGMA_TRUE = 0.4


@dataclass
class CalibrationParams:
    """A fitted calibration, with everything needed to propagate its uncertainty.

    The project README specifies the fields `a, b, sigma, se_a, se_b, n`. Those are
    all here and mean what they say. The rest exist because the later phases cannot
    be done correctly without them:

    cov : (2, 2)
        Full parameter covariance of `[a, b]`. The *diagonal* is `se_a^2, se_b^2`,
        but `a` and `b` from a line fit are strongly anti-correlated (rho ~ -0.73
        here), and Phase 3 is wrong by a large factor if you drop the off-diagonal.
        This is the single most important field in the class.
    dof : int
        Residual degrees of freedom, `n - 2`. Intervals use Student-t with this
        dof, not the normal quantile — with n=50 the difference is ~2%, but the
        machinery should be right regardless of n.
    t_mean, sxx : float
        `mean(T)` and `sum((T - mean(T))^2)` over the calibration set. These pin
        down *where* the fit is well determined: uncertainty in an inverse
        prediction grows with distance from `t_mean`, scaled by `sxx`.
    sigma_mle : float
        The MLE noise estimate `sqrt(RSS/n)`. `sigma` itself is the unbiased
        `sqrt(RSS/(n-2))`. See `phase2_calibrate` for why the reported one is the
        unbiased version even though the README asks for the MLE.
    """

    a: float
    b: float
    sigma: float
    se_a: float
    se_b: float
    n: int
    cov: np.ndarray = field(default_factory=lambda: np.zeros((2, 2)))
    dof: int = 0
    t_mean: float = 0.0
    sxx: float = 0.0
    sigma_mle: float = 0.0
    ci_a: tuple = (np.nan, np.nan)
    ci_b: tuple = (np.nan, np.nan)
    r2: float = np.nan

    @property
    def theta(self):
        """Parameters as a vector, matching the column order of the design matrix."""
        return np.array([self.a, self.b])

    @property
    def rho(self):
        """Correlation between the `a` and `b` estimates."""
        denom = np.sqrt(self.cov[0, 0] * self.cov[1, 1])
        return float(self.cov[0, 1] / denom) if denom > 0 else 0.0

    def predict_reading(self, T):
        """Forward model: what the sensor should read at temperature `T`."""
        return self.a * np.asarray(T, dtype=float) + self.b

    def as_tuple(self):
        """The exact 5-tuple the README's `calibrate` deliverable asks for."""
        return self.a, self.b, self.sigma, self.ci_a, self.ci_b

    def __str__(self):
        return (f'a = {self.a:.5f} +- {self.se_a:.5f}   '
                f'b = {self.b:+.5f} +- {self.se_b:.5f}   '
                f'sigma = {self.sigma:.5f}   n = {self.n}   rho(a,b) = {self.rho:+.3f}')


# --------------------------------------------------------------- README generators

def generate_sensor_data(n=50, a_true=A_TRUE, b_true=B_TRUE, sigma_true=SIGMA_TRUE,
                         seed=42):
    """Calibration data: measure the sensor at `n` known temperatures.

    Unchanged from the project README (including `np.random.seed`, so the numbers
    match the brief exactly). Temperatures are spread over -10..60 C, which is what
    makes `a` well determined: `se_a = sigma / sqrt(sxx)`, and `sxx` grows with the
    square of the temperature span you calibrate over.
    """
    np.random.seed(seed)
    T_true = np.sort(np.random.uniform(-10, 60, n))     # temperature in Celsius
    r_measured = a_true * T_true + b_true + np.random.normal(0, sigma_true, n)
    return T_true, r_measured


def generate_sensor_stream(n=200, calibration_params=None, n_anomalies=5,
                           drift_start=150, drift_rate=0.002, seed=99):
    """A live sensor stream with injected spikes and a slow additive drift.

    Unchanged from the project README. Note what the defaults actually produce: the
    drift reaches `0.002 * 49 = 0.098` reading units by the last sample, which is
    `0.245 * sigma` — far below the noise. Phase 4 reports it as undetectable rather
    than pretending otherwise; `generate_drift_stream` provides a drift that a
    detector can honestly be expected to catch.
    """
    np.random.seed(seed)
    if calibration_params is None:
        a, b, sigma = A_TRUE, B_TRUE, SIGMA_TRUE
    else:
        a, b, sigma = (calibration_params.a, calibration_params.b,
                       calibration_params.sigma)

    T_stream = np.random.uniform(0, 40, n)
    r_stream = a * T_stream + b + np.random.normal(0, sigma, n)

    # Slow additive drift after index `drift_start` - the offset `b` walking away.
    drift = np.zeros(n)
    drift[drift_start:] = drift_rate * np.arange(n - drift_start)
    r_stream += drift

    # Spike anomalies: a hard +-8 unit jolt, i.e. +-20 sigma. Trivially detectable
    # one at a time; the difficulty is doing it 200 times without crying wolf.
    anomaly_labels = np.zeros(n, dtype=bool)
    anomaly_indices = np.random.choice(n, n_anomalies, replace=False)
    r_stream[anomaly_indices] += np.random.choice([-8, 8], n_anomalies)
    anomaly_labels[anomaly_indices] = True

    return T_stream, r_stream, anomaly_labels


# ----------------------------------------------------------- diagnostic generators

def generate_heteroscedastic_data(n=50, a_true=A_TRUE, b_true=B_TRUE,
                                  sigma_base=0.15, sigma_slope=0.012, seed=7):
    """Calibration data whose noise grows with temperature.

    `sigma(T) = sigma_base + sigma_slope * (T - T_min)`. This breaks the constant-
    variance assumption behind ordinary least squares. OLS stays *unbiased* here,
    but its standard errors are wrong, so the confidence intervals silently stop
    covering at 95%. Phase 1 exists to catch this before Phase 2 trusts it.
    """
    rng = np.random.default_rng(seed)
    T_true = np.sort(rng.uniform(-10, 60, n))
    sigma_of_T = sigma_base + sigma_slope * (T_true - T_true.min())
    r_measured = a_true * T_true + b_true + rng.normal(0, sigma_of_T)
    return T_true, r_measured, sigma_of_T


def generate_contaminated_data(n=50, a_true=A_TRUE, b_true=B_TRUE,
                               sigma_true=SIGMA_TRUE, n_outliers=3, outlier_size=6.0,
                               seed=11):
    """Calibration data with a few gross outliers (a sensor glitching during setup).

    Gaussian MLE is least squares, and least squares weights a residual by its
    *square* - so one 15-sigma point can drag the fit further than the other 49
    points pull back. Returns the outlier mask so Phase 1's detector can be scored.
    """
    rng = np.random.default_rng(seed)
    T_true = np.sort(rng.uniform(-10, 60, n))
    r_measured = a_true * T_true + b_true + rng.normal(0, sigma_true, n)

    idx = rng.choice(n, n_outliers, replace=False)
    r_measured[idx] += rng.choice([-1.0, 1.0], n_outliers) * outlier_size
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    return T_true, r_measured, mask


def generate_drift_stream(n=600, drift_start=300, drift_rate=0.01, n_anomalies=5,
                          a_true=A_TRUE, b_true=B_TRUE, sigma_true=SIGMA_TRUE, seed=7):
    """A longer stream whose drift is actually large enough to detect.

    Same shape as `generate_sensor_stream`, but the drift reaches `0.01 * 299 = 2.99`
    units = `7.5 * sigma`. That is a fault worth alarming on, and it is what the
    Phase 4 drift detectors are scored against. Returns the true onset index too.
    """
    rng = np.random.default_rng(seed)
    T_stream = rng.uniform(0, 40, n)
    r_stream = a_true * T_stream + b_true + rng.normal(0, sigma_true, n)

    drift = np.zeros(n)
    drift[drift_start:] = drift_rate * np.arange(n - drift_start)
    r_stream += drift

    labels = np.zeros(n, dtype=bool)
    idx = rng.choice(n, n_anomalies, replace=False)
    r_stream[idx] += rng.choice([-8.0, 8.0], n_anomalies)
    labels[idx] = True

    return T_stream, r_stream, labels, drift_start
