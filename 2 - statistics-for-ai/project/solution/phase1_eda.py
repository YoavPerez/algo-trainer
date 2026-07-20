"""Phase 1 - Exploratory data analysis and model selection.

The point of EDA is not to make a scatter plot. It is to check, *before* fitting,
the four assumptions that the rest of the project depends on:

    1. linearity        - is `r = a*T + b` the right mean function?
    2. homoscedasticity - is `sigma` constant, or does it grow with T?
    3. normality        - are the residuals Gaussian? (this is what makes least
                          squares the maximum-likelihood estimator)
    4. no gross outliers - least squares squares the residuals, so one bad point
                          moves the fit more than many good ones

Every one of these has a numerical test here, not just a picture. A test that
never fires proves nothing, so `main.py` runs all of them against deliberately
broken datasets from `sensor.py` and checks that each fires on the right one.
"""

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass
class EDAReport:
    """Everything Phase 1 learned about a dataset, before any careful fitting."""

    n: int
    t_range: tuple
    r_range: tuple
    slope: float
    intercept: float
    sigma_hat: float
    r2: float
    normality_p: float
    heteroscedasticity_p: float
    nonlinearity_p: float
    outlier_idx: np.ndarray
    residuals: np.ndarray

    @property
    def looks_linear(self):
        return self.nonlinearity_p > 0.01

    @property
    def looks_homoscedastic(self):
        return self.heteroscedasticity_p > 0.01

    @property
    def looks_gaussian(self):
        return self.normality_p > 0.01

    @property
    def looks_clean(self):
        return len(self.outlier_idx) == 0

    @property
    def ok_for_ols(self):
        """True when nothing objects to plain OLS with Gaussian-MLE intervals."""
        return (self.looks_linear and self.looks_homoscedastic
                and self.looks_gaussian and self.looks_clean)

    def summary_lines(self):
        def verdict(ok, good, bad):
            return f'{"OK " if ok else "!! "} {good if ok else bad}'

        return [
            f'n = {self.n}   T in [{self.t_range[0]:.2f}, {self.t_range[1]:.2f}] C   '
            f'r in [{self.r_range[0]:.2f}, {self.r_range[1]:.2f}]',
            f'rough fit: r = {self.slope:.4f} T {self.intercept:+.4f}   '
            f'sigma ~ {self.sigma_hat:.4f}   R2 = {self.r2:.5f}',
            verdict(self.looks_linear, 'linear', 'NONLINEAR')
            + f' (quadratic-term p = {self.nonlinearity_p:.3g})',
            verdict(self.looks_homoscedastic, 'constant variance', 'HETEROSCEDASTIC')
            + f' (Breusch-Pagan p = {self.heteroscedasticity_p:.3g})',
            verdict(self.looks_gaussian, 'Gaussian residuals', 'NON-GAUSSIAN')
            + f' (Shapiro-Wilk p = {self.normality_p:.3g})',
            verdict(self.looks_clean, 'no outliers',
                    f'OUTLIERS at index {[int(i) for i in self.outlier_idx]}')
            + f' ({len(self.outlier_idx)} flagged)',
        ]


def rough_fit(T, r):
    """A quick least-squares line, used only to get residuals to look at.

    Phase 2 does this properly with uncertainties. Here it is scaffolding: you
    cannot inspect residuals without *some* fit, and the diagnostics below are all
    about the residuals.
    """
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    X = np.column_stack([T, np.ones_like(T)])
    theta, *_ = np.linalg.lstsq(X, r, rcond=None)
    resid = r - X @ theta
    return float(theta[0]), float(theta[1]), resid


def estimate_noise(residuals, dof_used=2):
    """Residual std with the right denominator.

    `n - dof_used`, not `n`: two degrees of freedom were spent estimating the slope
    and intercept, and dividing by `n` would under-state sigma. With n=50 that is a
    2% effect; with n=5 it is 40%.
    """
    resid = np.asarray(residuals, dtype=float)
    return float(np.sqrt(resid @ resid / (len(resid) - dof_used)))


def test_normality(residuals):
    """Shapiro-Wilk. Small p = residuals are not Gaussian.

    This is what licenses the whole MLE story: least squares *is* maximum
    likelihood precisely when the noise is Gaussian. If this fails, the point
    estimates may still be reasonable but the confidence intervals are fiction.
    """
    return float(stats.shapiro(np.asarray(residuals, dtype=float)).pvalue)


def test_heteroscedasticity(T, residuals):
    """Breusch-Pagan test. Small p = variance changes with T.

    Regress the squared residuals on T. If the noise is constant, T should explain
    none of them; the test statistic `n * R^2` of that auxiliary regression is
    chi-squared with 1 dof under the null.

    Why it matters here: OLS stays unbiased under heteroscedasticity, so the fitted
    line still looks fine. What breaks is `cov = sigma^2 (X'X)^-1`, which assumes one
    single sigma. The CIs then quietly under-cover, and Phase 3 inherits the error.
    """
    T = np.asarray(T, dtype=float)
    resid = np.asarray(residuals, dtype=float)
    u = resid ** 2
    X = np.column_stack([T, np.ones_like(T)])
    beta, *_ = np.linalg.lstsq(X, u, rcond=None)
    fitted = X @ beta
    ss_tot = np.sum((u - u.mean()) ** 2)
    if ss_tot <= 0:
        return 1.0
    r2 = 1.0 - np.sum((u - fitted) ** 2) / ss_tot
    return float(stats.chi2.sf(len(u) * r2, df=1))


def test_nonlinearity(T, r):
    """t-test on the T^2 coefficient of a quadratic fit. Small p = the line is wrong.

    Fitting `r = c2 T^2 + c1 T + c0` and asking whether `c2` is distinguishable from
    zero is a direct test of "is a straight line enough", and it is more sensitive
    than squinting at a residual plot. T is centred first so the quadratic column is
    not near-collinear with the linear one, which would inflate the standard error
    and hide a real curvature.
    """
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    Tc = T - T.mean()
    X = np.column_stack([Tc ** 2, Tc, np.ones_like(Tc)])
    n, p = X.shape
    if n <= p:
        return 1.0
    theta, *_ = np.linalg.lstsq(X, r, rcond=None)
    resid = r - X @ theta
    s2 = resid @ resid / (n - p)
    cov = s2 * np.linalg.inv(X.T @ X)
    t_stat = theta[0] / np.sqrt(cov[0, 0])
    return float(2 * stats.t.sf(abs(t_stat), df=n - p))


def find_outliers(T, r, threshold=4.0):
    """Flag points by robust standardized residual.

    The subtlety: you cannot find outliers using a fit that the outliers have
    already corrupted. So the scale comes from the **MAD** (median absolute
    deviation) of the residuals rather than their std - the median survives a few
    wild points, the mean and std do not.

    `0.6745` converts MAD to a std-equivalent for Gaussian data. At threshold 4 a
    clean n=50 dataset flags nothing ~99.7% of the time.
    """
    _, _, resid = rough_fit(T, r)
    mad = np.median(np.abs(resid - np.median(resid)))
    scale = mad / 0.6745
    if scale <= 0:                       # degenerate: >half the points identical
        scale = np.std(resid) or 1.0
    z_robust = np.abs(resid - np.median(resid)) / scale
    return np.where(z_robust > threshold)[0]


def explore(T, r):
    """Run every Phase 1 diagnostic and bundle the answers."""
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    slope, intercept, resid = rough_fit(T, r)
    ss_tot = np.sum((r - r.mean()) ** 2)
    r2 = 1.0 - (resid @ resid) / ss_tot if ss_tot > 0 else np.nan

    return EDAReport(
        n=len(T),
        t_range=(float(T.min()), float(T.max())),
        r_range=(float(r.min()), float(r.max())),
        slope=slope,
        intercept=intercept,
        sigma_hat=estimate_noise(resid),
        r2=float(r2),
        normality_p=test_normality(resid),
        heteroscedasticity_p=test_heteroscedasticity(T, resid),
        nonlinearity_p=test_nonlinearity(T, r),
        outlier_idx=find_outliers(T, r),
        residuals=resid,
    )
