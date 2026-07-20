"""Phase 3 - Inverse prediction with error propagation.

Calibration fits `r = a*T + b`, but in use the sensor hands you `r` and you want
`T`. Inverting is trivial arithmetic:

    T_hat = (r - b) / a

Getting its *uncertainty* right is not, and this is the phase where the module's
covariance material earns its keep. Three independent things are uncertain:

    1. `a` - estimated, with standard error se_a
    2. `b` - estimated, with standard error se_b
    3. `r` - a single new reading, carrying its own N(0, sigma^2) noise

and crucially `a` and `b` are **strongly anti-correlated** (rho ~ -0.73 for this
calibration set). Ignoring that correlation gets the calibration's contribution to
the error wrong by up to 1.9x here - in *both* directions: the diagonal-only
formula over-states it for `T_hat > 0` and under-states it for `T_hat < 0`, being
accidentally exact only at `T_hat = 0`. See `predict_temperature_diagonal`.

Matrix form of first-order (delta-method) propagation:

    J_theta = [dT/da, dT/db] = [-(r - b)/a^2, -1/a] = [-T_hat/a, -1/a]
    var(T_hat) = J_theta Sigma_theta J_theta'  +  (dT/dr)^2 sigma^2
                 \__________________________/     \_______________/
                  uncertainty in the calibration    noise in this reading
                                                    (dT/dr = 1/a)
"""

import numpy as np
from scipy import stats


def invert(r_new, params):
    """Point estimate `T_hat = (r - b) / a`. No uncertainty, just the inversion."""
    if params.a == 0:
        raise ZeroDivisionError('gain a is exactly zero; the sensor carries no signal')
    return (np.asarray(r_new, dtype=float) - params.b) / params.a


def inverse_jacobian(r_new, params):
    """`[dT/da, dT/db]` evaluated at each new reading, shape (..., 2).

    `dT/da = -(r - b)/a^2 = -T_hat/a` grows linearly with T_hat, so a gain error
    matters more the further you are from the offset - a 1% error in `a` is 0.01 C
    at 1 C and 0.5 C at 50 C. `dT/db = -1/a` is constant. Their opposite-sign
    interaction with `cov(a,b) < 0` is exactly what the cross term captures.
    """
    T_hat = invert(r_new, params)
    return np.stack([-T_hat / params.a,
                     -np.ones_like(T_hat) / params.a], axis=-1)


def predict_temperature(r_new, calibration_params, confidence=0.95,
                        include_reading_noise=True, n_average=1):
    """Estimate `T` from a new reading, with correctly propagated uncertainty.

    Returns `(T_hat, sigma_T, CI_95)` exactly as the README asks. Scalars in,
    scalars out; arrays in, arrays out (with `CI_95` a pair of arrays).

    `include_reading_noise=False` drops the `(dT/dr)^2 sigma^2` term, which answers
    a *different* question: "where is the calibration line", not "where is the
    temperature that produced this reading". The first is a confidence band, the
    second a prediction band. Use the default unless you know why you want the other.

    `n_average > 1` says `r_new` is the mean of that many readings at one
    temperature, shrinking the reading-noise term to `sigma^2/(n_average a^2)` by
    the standard error of the mean (notebook 05 section 5). This matters more than
    it looks: with a single reading the `sigma/a = 0.35` noise floor **dominates**
    the total, so getting the calibration term wrong barely moves the answer (6% at
    T=60). Average 100 readings and the noise floor drops tenfold, the calibration
    term takes over, and the diagonal-only formula's 1.9x error passes straight
    through to the final interval. Precise instruments are exactly where the
    correlation stops being ignorable.

    The interval uses Student-t with `n-2` dof, matching Phase 2. It is a
    first-order (linearised) interval; `fieller_interval` gives the exact one, and
    `delta_vs_fieller` shows when the difference matters.
    """
    p = calibration_params
    if n_average < 1:
        raise ValueError(f'n_average must be >= 1; got {n_average}')
    T_hat = invert(r_new, p)
    J = inverse_jacobian(r_new, p)

    # J Sigma J' for each reading, without materialising an (n, n) matrix.
    var_params = np.einsum('...i,ij,...j->...', J, p.cov, J)
    var_reading = (p.sigma ** 2 / (n_average * p.a ** 2)) if include_reading_noise else 0.0
    sigma_T = np.sqrt(var_params + var_reading)

    t_crit = stats.t.ppf(0.5 + confidence / 2, p.dof)
    ci = (T_hat - t_crit * sigma_T, T_hat + t_crit * sigma_T)
    return T_hat, sigma_T, ci


def predict_temperature_diagonal(r_new, calibration_params,
                                 include_reading_noise=True, n_average=1):
    """The **wrong** diagonal-only propagation, kept for comparison.

    This is the textbook formula from notebook 05 section 4 applied without
    checking its assumption:

        sigma_T^2 = (dT/da)^2 se_a^2 + (dT/db)^2 se_b^2 + (dT/dr)^2 sigma^2

    valid only when the inputs are **independent**, which `a` and `b` from a line
    fit never are. The missing piece is the cross term

        2 (dT/da)(dT/db) cov(a,b) = (2 T_hat / a^2) cov(a,b)

    which is **signed**, so the error is not a uniform inflation:

        T_hat > 0 : cov(a,b) < 0 makes the true variance *smaller*
                    -> diagonal-only over-states it (1.9x at T=25 here)
        T_hat = 0 : dT/da = 0, cross term vanishes, both formulas agree exactly
        T_hat < 0 : -> diagonal-only *under*-states it (0.77x at T=-20)

    Under-stating is the dangerous half, and note it happens at negative T_hat, not
    "far from the data" - the sign flip is at `T_hat = 0`, wherever the calibration
    centroid happens to be. `monte_carlo_sigma_T` settles it empirically.
    """
    p = calibration_params
    T_hat = invert(r_new, p)
    J = inverse_jacobian(r_new, p)
    var = J[..., 0] ** 2 * p.cov[0, 0] + J[..., 1] ** 2 * p.cov[1, 1]
    if include_reading_noise:
        var = var + p.sigma ** 2 / (n_average * p.a ** 2)
    return T_hat, np.sqrt(var)


def classical_variance(r_new, params):
    """The closed-form inverse-prediction variance, as a cross-check on the algebra.

    Statistics textbooks derive, for the calibration/discrimination problem:

        var(T_hat) = (s^2 / a^2) [ 1 + 1/n + (T_hat - T_bar)^2 / Sxx ]

    This is *algebraically identical* to `predict_temperature`'s matrix form - and
    that identity is the best possible check that the cross term is handled right,
    because the diagonal-only version does not reduce to it. Reading the three
    terms answers the README's "when is uncertainty large vs small":

        1        -> noise in the new reading; irreducible, the floor
        1/n      -> uncertainty in the line's height; shrinks with more calibration
        (T-Tbar)^2/Sxx -> **extrapolation penalty**; zero at the centroid of the
                    calibration temperatures and growing quadratically away from it

    And all of it is divided by `a^2`: a low-gain sensor amplifies every error when
    inverted. The practical lesson is to calibrate over the range you will measure
    in, and over as wide a span as possible (large Sxx).
    """
    T_hat = invert(r_new, params)
    return (params.sigma ** 2 / params.a ** 2) * (
        1.0 + 1.0 / params.n + (T_hat - params.t_mean) ** 2 / params.sxx)


def monte_carlo_sigma_T(r_new, params, n_samples=200_000, seed=0,
                        include_reading_noise=True, n_average=1):
    """Ground truth for `sigma_T` by simulation - no linearisation anywhere.

    Draw `(a, b)` from their joint posterior `N(theta_hat, Sigma_theta)` **with the
    full covariance** (that is what `multivariate_normal` does and what makes this a
    valid reference), draw the reading noise, invert, and take the spread.

    Sampling from the full covariance is the entire point: sample `a` and `b`
    independently instead and you reproduce the diagonal-only answer, which is how
    you can tell the two formulas apart empirically rather than by arguing.
    """
    rng = np.random.default_rng(seed)
    theta = rng.multivariate_normal(params.theta, params.cov, size=n_samples)
    r = np.atleast_1d(np.asarray(r_new, dtype=float))

    out = np.empty(r.shape)
    for i, ri in enumerate(r.ravel()):
        draw = ri
        if include_reading_noise:
            draw = ri + rng.normal(0.0, params.sigma / np.sqrt(n_average), n_samples)
        samples = (draw - theta[:, 1]) / theta[:, 0]
        out.ravel()[i] = np.std(samples, ddof=1)
    return out if np.ndim(r_new) else float(out.ravel()[0])


def fieller_interval(r_new, params, confidence=0.95):
    """The **exact** inverse-prediction interval (Fieller's theorem).

    `T_hat = (r - b)/a` is a ratio of random quantities, and a ratio's distribution
    is not normal - the delta method only linearises it. Fieller inverts the exact
    t-test instead: the set of `T` values not rejected by

        (r - b - a T)^2  <=  t^2 s^2 [1 + 1/n + (T - T_bar)^2 / Sxx]

    which is a quadratic in `T`. Solving it gives an interval that is slightly
    asymmetric about `T_hat`.

    The governing quantity is `g = t^2 var(a) / a^2` - roughly "how significant is
    the gain". When `g -> 0` (gain many standard errors from zero, as here, g ~ 3e-5)
    this reduces to the delta-method interval and the linearisation is harmless.
    When `g -> 1` the sensor's gain is not significantly different from zero, the
    quadratic stops having two real roots, and the honest answer is an unbounded
    interval - a possibility the delta method cannot express at all.

    Returns `(lo, hi)`, or `(-inf, +inf)` when `g >= 1`.
    """
    p = params
    t_crit = stats.t.ppf(0.5 + confidence / 2, p.dof)
    g = t_crit ** 2 * p.cov[0, 0] / p.a ** 2
    T_hat = invert(r_new, p)

    if g >= 1.0:
        shape = np.shape(T_hat)
        return (np.full(shape, -np.inf), np.full(shape, np.inf))

    centre = p.t_mean + (T_hat - p.t_mean) / (1.0 - g)
    disc = (T_hat - p.t_mean) ** 2 / p.sxx + (1.0 - g) * (1.0 + 1.0 / p.n)
    half = (t_crit * p.sigma / (abs(p.a) * (1.0 - g))) * np.sqrt(disc)
    return (centre - half, centre + half)


def delta_vs_fieller(r_new, params, confidence=0.95):
    """Max absolute difference between the two interval endpoints, in degrees C."""
    _, _, ci_delta = predict_temperature(r_new, params, confidence)
    ci_fieller = fieller_interval(r_new, params, confidence)
    return float(np.max([np.max(np.abs(ci_delta[0] - ci_fieller[0])),
                         np.max(np.abs(ci_delta[1] - ci_fieller[1]))]))


def uncertainty_profile(params, r_lo=None, r_hi=None, n_points=200):
    """`sigma_T` across a span of readings - the U-shaped curve to plot.

    Defaults span the calibration temperature range extended 40% on each side, so
    the extrapolation penalty is visible rather than merely asserted.
    """
    if r_lo is None or r_hi is None:
        half = 0.7 * np.sqrt(params.sxx / params.n) * 2.0
        t_lo, t_hi = params.t_mean - 2.4 * half, params.t_mean + 2.4 * half
        r_lo = params.predict_reading(t_lo) if r_lo is None else r_lo
        r_hi = params.predict_reading(t_hi) if r_hi is None else r_hi

    r_grid = np.linspace(r_lo, r_hi, n_points)
    T_hat, sigma_T, ci = predict_temperature(r_grid, params)
    _, sigma_diag = predict_temperature_diagonal(r_grid, params)
    return r_grid, T_hat, sigma_T, sigma_diag, ci
