"""Phase 2 - Least-squares calibration with confidence intervals.

The model is `r = a*T + b + eps`, `eps ~ N(0, sigma^2)`. Because the noise is
Gaussian and additive, maximising the likelihood

    log L = -n/2 log(2 pi sigma^2) - 1/(2 sigma^2) sum_i (r_i - a T_i - b)^2

over `(a, b)` is *exactly* minimising the sum of squared residuals: the sigma term
does not involve `a` or `b`, so the MLE is the least-squares solution. That is the
bridge from notebook 04 (maximum likelihood) to notebook 06 (parameter covariance),
and it is why this project can talk about "the MLE" and "the least-squares fit"
interchangeably.

Solving in matrix form with the design matrix `X = [T, 1]`:

    theta_hat = (X'X)^-1 X'r          [a, b]
    Cov(theta_hat) = sigma^2 (X'X)^-1

The covariance is the deliverable that matters. Its diagonal gives `se_a, se_b`;
its off-diagonal is what Phase 3 needs and what a naive solution drops.
"""

import numpy as np
from scipy import stats

from sensor import CalibrationParams


def design_matrix(T):
    """`X = [T, 1]`, so that `X @ [a, b] == a*T + b`.

    Column order is (slope, intercept) throughout - it fixes the meaning of every
    covariance entry downstream, so it is worth stating once and never varying.
    """
    T = np.asarray(T, dtype=float)
    return np.column_stack([T, np.ones_like(T)])


def calibrate(T_true, r_measured, confidence=0.95):
    """Fit the calibration model and quantify uncertainty in every parameter.

    Returns a `CalibrationParams` (a superset of the README's 5-tuple deliverable -
    call `.as_tuple()` for exactly `(a, b, sigma, CI_a, CI_b)`). The extra fields,
    especially the full 2x2 `cov`, are required by Phases 3-5.

    Two deliberate choices:

    **The solve.** `lstsq` (QR-based) rather than forming and inverting `X'X`. The
    normal equations square the condition number; here the columns `T` and `1` are
    far from orthogonal (T averages ~25, nowhere near 0), so `X'X` is already
    ill-conditioned enough to be worth avoiding. `(X'X)^-1` is still needed for the
    covariance, but it is computed from the well-conditioned Gram matrix directly
    and only after the solve.

    **sigma.** The MLE of sigma^2 is `RSS/n`, but it is *biased low* by exactly the
    factor `(n-2)/n` - it does not know that two degrees of freedom were spent
    fitting `a` and `b`. The unbiased `s^2 = RSS/(n-2)` is what goes into the
    covariance and the intervals, because using the MLE there would shrink every CI
    by ~2% at n=50 and break coverage. Both are reported; `sigma_mle` is the
    README's requested MLE, `sigma` is the one you should use.
    """
    T = np.asarray(T_true, dtype=float)
    r = np.asarray(r_measured, dtype=float)
    if T.shape != r.shape:
        raise ValueError(f'T and r must match: got {T.shape} and {r.shape}')
    n = len(T)
    if n < 3:
        raise ValueError(f'need at least 3 points to estimate a, b and sigma; got {n}')

    X = design_matrix(T)
    dof = n - 2
    theta, *_ = np.linalg.lstsq(X, r, rcond=None)
    a, b = float(theta[0]), float(theta[1])

    resid = r - X @ theta
    rss = float(resid @ resid)
    s2 = rss / dof                       # unbiased -> used for all inference
    sigma_mle = np.sqrt(rss / n)         # the literal MLE, reported for comparison

    cov = s2 * np.linalg.inv(X.T @ X)
    se_a, se_b = np.sqrt(np.diag(cov))

    t_crit = stats.t.ppf(0.5 + confidence / 2, dof)
    ci_a = (a - t_crit * se_a, a + t_crit * se_a)
    ci_b = (b - t_crit * se_b, b + t_crit * se_b)

    ss_tot = float(np.sum((r - r.mean()) ** 2))
    r2 = 1.0 - rss / ss_tot if ss_tot > 0 else np.nan

    return CalibrationParams(
        a=a, b=b, sigma=float(np.sqrt(s2)), se_a=float(se_a), se_b=float(se_b), n=n,
        cov=cov, dof=dof, t_mean=float(T.mean()), sxx=float(np.sum((T - T.mean()) ** 2)),
        sigma_mle=float(sigma_mle), ci_a=ci_a, ci_b=ci_b, r2=float(r2),
    )


def residuals(T, r, params):
    """Residuals `r - (a T + b)` under a fitted calibration."""
    return np.asarray(r, dtype=float) - params.predict_reading(T)


def confidence_interval(estimate, std_error, dof, confidence=0.95):
    """A Student-t interval. Use this, not +-1.96*se, whenever sigma was estimated.

    The t-distribution's heavier tails are the price of not knowing sigma. At
    dof=48 the 95% multiplier is 2.011 vs the normal's 1.960 - 2.6% wider. At dof=5
    it is 2.571, 31% wider, and using 1.96 there would badly overstate confidence.
    """
    t_crit = stats.t.ppf(0.5 + confidence / 2, dof)
    return (estimate - t_crit * std_error, estimate + t_crit * std_error)


def qq_points(residuals_):
    """Sample quantiles vs theoretical normal quantiles, for a QQ-plot.

    Straight line = Gaussian. Curved ends = heavy or light tails. This is a far more
    sensitive read on normality than a histogram at n=50, where the histogram is
    mostly bin-choice noise.
    """
    resid = np.sort(np.asarray(residuals_, dtype=float))
    n = len(resid)
    # Blom plotting positions: (i - 3/8)/(n + 1/4) is near-unbiased for normal order
    # statistics, and unlike i/n it never asks for the (undefined) 100th percentile.
    probs = (np.arange(1, n + 1) - 0.375) / (n + 0.25)
    theoretical = stats.norm.ppf(probs) * np.std(resid, ddof=1) + np.mean(resid)
    return theoretical, resid


def coverage_study(n_trials=2000, n=50, confidence=0.95, seed_base=1000,
                   a_true=None, b_true=None):
    """Re-run the whole calibration `n_trials` times and count CI hits.

    This is the project's own evaluation criterion ("CIs contain the true a, b >=90%
    of the time"), and it is the only honest way to check an interval: a 95% CI is
    *defined* by its long-run coverage, so you validate it by simulating the long
    run. A single dataset can never tell you whether its interval was right.

    Returns `(coverage_a, coverage_b)`. Both should land near `confidence`.
    """
    from sensor import A_TRUE, B_TRUE, generate_sensor_data

    a_true = A_TRUE if a_true is None else a_true
    b_true = B_TRUE if b_true is None else b_true

    hits_a = hits_b = 0
    for i in range(n_trials):
        T, r = generate_sensor_data(n=n, seed=seed_base + i)
        p = calibrate(T, r, confidence=confidence)
        hits_a += p.ci_a[0] <= a_true <= p.ci_a[1]
        hits_b += p.ci_b[0] <= b_true <= p.ci_b[1]
    return hits_a / n_trials, hits_b / n_trials


def sigma_bias_study(n_trials=2000, n=8, seed_base=5000):
    """Show that the MLE of sigma^2 is biased and `RSS/(n-2)` is not.

    Uses a deliberately small n, because the bias factor is `(n-2)/n` - invisible at
    n=50 (4%), unmissable at n=8 (25%). Returns the mean of each estimator over
    trials, divided by the true sigma^2, so the answers should be ~0.75 and ~1.00.
    """
    from sensor import SIGMA_TRUE, generate_sensor_data

    mle, unbiased = [], []
    for i in range(n_trials):
        T, r = generate_sensor_data(n=n, seed=seed_base + i)
        p = calibrate(T, r)
        mle.append(p.sigma_mle ** 2)
        unbiased.append(p.sigma ** 2)
    return (float(np.mean(mle) / SIGMA_TRUE ** 2),
            float(np.mean(unbiased) / SIGMA_TRUE ** 2))
