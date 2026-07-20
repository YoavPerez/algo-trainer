"""Phase 5 - Online (recursive) calibration.

Notebook 08 teaches the *batch* Bayesian posterior: given all the data, compute
`p(theta | D)`. Refitting from scratch on every new reading costs O(n) work and
O(n) memory forever, which a sensor running for months cannot afford.

The recursive form does the same job in O(1) per observation, by exploiting the
one property that makes Bayes sequential:

    posterior after n observations  ==  prior for observation n+1

So you never store data - you store the posterior, and each new `(T, r)` pair
updates it. This is not an approximation to the batch answer, it is *algebraically
identical* to it (`test_solution.py` asserts equality to 1e-10), and it is the same
Gaussian conjugate update the Kalman filter performs in Module 6. Recognising that
now makes the Kalman filter a special case rather than a new idea.

**Why a Normal-Inverse-Gamma prior.** `sigma` is unknown too, and pretending
otherwise would give overconfident intervals early on when very little is known
about the noise. The conjugate prior for `(theta, sigma^2)` under Gaussian
likelihood is Normal-Inverse-Gamma:

    theta | sigma^2 ~ N(mu_0, sigma^2 Lambda_0^-1)
    sigma^2         ~ InvGamma(alpha_0, beta_0)

which stays closed-form under the recursive update and makes the marginal posterior
of `theta` a **Student-t** - the t-distribution appearing for exactly the reason it
does in Phase 2, from estimating the scale rather than knowing it.

**Information form.** State is carried as `Lambda = Lambda_0 + X'X` (precision) and
`eta = Lambda_0 mu_0 + X'r`, not as `mu` and `Sigma`. This is what lets the default
prior be the *uninformative* one (`Lambda_0 = 0`), which has no covariance matrix at
all - infinite variance is not representable, but zero precision is. The payoff is
that the default prior reproduces ordinary least squares exactly, so Phase 5 and
Phase 2 provably agree. In Module 6 this same trick is called the information filter.
"""

import numpy as np
from scipy import stats

from sensor import CalibrationParams

# Reference prior: Lambda_0 = 0, eta_0 = 0, alpha_0 = -p/2, beta_0 = 0, i.e.
# p(theta, sigma^2) ~ 1/sigma^2. With p=2 parameters, alpha_0 = -1. After n updates
# alpha_n = (n-2)/2 and beta_n = RSS/2, so beta_n/alpha_n = RSS/(n-2) = s^2 exactly,
# and 2*alpha_n = n-2 is exactly the dof of the Phase 2 t-intervals.
N_PARAMS = 2
ALPHA_REFERENCE = -N_PARAMS / 2.0


class OnlineCalibrator:
    """Recursive Bayesian calibration - `update` one pair at a time, never refit.

        cal = OnlineCalibrator()
        for T, r in stream:
            cal.update(T, r)
        T_hat, sigma_T, ci = cal.predict(r_new)

    With default arguments this is the reference (uninformative) prior, and after
    `n >= 3` observations `cal.params` matches `phase2_calibrate.calibrate` on the
    same data to machine precision. Supply `mu0`/`lambda0` to encode real prior
    knowledge - e.g. a factory datasheet - and it will be blended in properly,
    dominating early and washing out as data accumulates.
    """

    def __init__(self, mu0=None, lambda0=None, alpha0=None, beta0=None):
        self.Lambda = np.zeros((N_PARAMS, N_PARAMS)) if lambda0 is None \
            else np.array(lambda0, dtype=float)
        if mu0 is None:
            self.eta = np.zeros(N_PARAMS)
            mu0_vec = np.zeros(N_PARAMS)
        else:
            mu0_vec = np.asarray(mu0, dtype=float)
            self.eta = self.Lambda @ mu0_vec

        self.alpha = ALPHA_REFERENCE if alpha0 is None else float(alpha0)
        beta0 = 0.0 if beta0 is None else float(beta0)
        # Carrying `c = beta_0 + mu_0' Lambda_0 mu_0 / 2` and the running sum of
        # squares lets beta_n be recovered in closed form at any time:
        #     beta_n = c + (sum r^2)/2 - (mu_n' Lambda_n mu_n)/2
        # because the quadratic terms telescope across updates.
        self._c = beta0 + 0.5 * mu0_vec @ self.Lambda @ mu0_vec
        self._sum_rr = 0.0

        self.n = 0
        self._sum_t = 0.0
        self._sum_tt = 0.0
        self.history = []

    # ---------------------------------------------------------------- updating

    def update(self, T_true, r_measured):
        """Fold in one observation (or a batch - order never changes the result).

        The whole update is a rank-1 addition to the precision matrix:

            Lambda <- Lambda + x x',    eta <- eta + x r,    alpha <- alpha + 1/2

        with `x = [T, 1]`. O(1) in time and memory, independent of how much data has
        already been seen. Batching is exactly equivalent to looping - a direct
        consequence of the posterior-becomes-prior property, and asserted in the
        tests.
        """
        T = np.atleast_1d(np.asarray(T_true, dtype=float))
        r = np.atleast_1d(np.asarray(r_measured, dtype=float))
        if T.shape != r.shape:
            raise ValueError(f'T and r must match: got {T.shape} and {r.shape}')

        for Ti, ri in zip(T, r):
            x = np.array([Ti, 1.0])
            self.Lambda += np.outer(x, x)
            self.eta += x * ri
            self.alpha += 0.5
            self._sum_rr += ri * ri
            self._sum_t += Ti
            self._sum_tt += Ti * Ti
            self.n += 1
            self.history.append(self._snapshot())
        return self

    def _snapshot(self):
        """Record `(n, a, b, se_a, se_b, sigma)` for the CI-shrinkage plot."""
        if not self.is_determined:
            return {'n': self.n, 'a': np.nan, 'b': np.nan, 'se_a': np.nan,
                    'se_b': np.nan, 'sigma': np.nan}
        p = self.params
        return {'n': self.n, 'a': p.a, 'b': p.b, 'se_a': p.se_a, 'se_b': p.se_b,
                'sigma': p.sigma}

    # ---------------------------------------------------------------- posterior

    @property
    def is_determined(self):
        """True once the posterior is proper - i.e. usable.

        With the uninformative prior this needs 3 well-spread points: 2 to determine
        the line and a 3rd to say anything about sigma (`alpha > 0` requires n > 2).
        `Lambda` also has to be invertible, which fails if every T is identical - a
        real failure mode, since calibrating at a single temperature genuinely cannot
        separate gain from offset.
        """
        if self.alpha <= 0:
            return False
        return np.linalg.matrix_rank(self.Lambda, tol=1e-10) == N_PARAMS

    @property
    def mu(self):
        """Posterior mean of `[a, b]`."""
        return np.linalg.solve(self.Lambda, self.eta)

    @property
    def beta(self):
        """Posterior InvGamma rate. Equals RSS/2 under the reference prior."""
        mu = self.mu
        return self._c + 0.5 * self._sum_rr - 0.5 * mu @ self.Lambda @ mu

    @property
    def sigma2(self):
        """Posterior estimate of the noise variance, `beta/alpha`.

        `beta/alpha` (not the InvGamma mean `beta/(alpha-1)`) because it is the scale
        that makes the marginal t-posterior match Phase 2's frequentist intervals:
        under the reference prior it is exactly `RSS/(n-2) = s^2`.
        """
        return float(self.beta / self.alpha)

    @property
    def cov(self):
        """Posterior covariance of `[a, b]` - `s^2 Lambda^-1`, full 2x2."""
        return self.sigma2 * np.linalg.inv(self.Lambda)

    @property
    def dof(self):
        """Degrees of freedom of the marginal t-posterior, `2 alpha`."""
        return 2.0 * self.alpha

    @property
    def params(self):
        """Current posterior as a `CalibrationParams`, usable by Phases 3 and 4."""
        if not self.is_determined:
            raise RuntimeError(
                f'posterior is not yet proper after n={self.n} observation(s): need '
                'at least 3 points at 2+ distinct temperatures under the default prior')
        mu, cov = self.mu, self.cov
        se_a, se_b = np.sqrt(np.diag(cov))
        dof = self.dof
        t_crit = stats.t.ppf(0.975, dof)
        t_mean = self._sum_t / self.n
        sxx = self._sum_tt - self.n * t_mean ** 2

        return CalibrationParams(
            a=float(mu[0]), b=float(mu[1]), sigma=float(np.sqrt(self.sigma2)),
            se_a=float(se_a), se_b=float(se_b), n=self.n, cov=cov, dof=dof,
            t_mean=float(t_mean), sxx=float(sxx),
            sigma_mle=float(np.sqrt(self.sigma2 * max(dof, 1) / self.n)),
            ci_a=(float(mu[0] - t_crit * se_a), float(mu[0] + t_crit * se_a)),
            ci_b=(float(mu[1] - t_crit * se_b), float(mu[1] + t_crit * se_b)),
        )

    # --------------------------------------------------------------- prediction

    def predict(self, r_new, confidence=0.95):
        """Inverse prediction from the current posterior. Same contract as Phase 3."""
        from phase3_inverse import predict_temperature
        return predict_temperature(r_new, self.params, confidence=confidence)

    # ------------------------------------------------------------ Kalman parity

    def kalman_update(self, T_true, r_measured, sigma_known):
        """The same update written in Kalman (gain) form, for known `sigma`.

        Included to make the Module 6 connection concrete rather than asserted. With
        `x = [T, 1]`, `H = x'`, `R = sigma^2` and no process model (`F = I, Q = 0`):

            S = x' P x + R                  innovation covariance
            K = P x / S                     Kalman gain
            mu <- mu + K (r - x' mu)        state update, weighted by innovation
            P  <- (I - K x') P              covariance update

        This returns exactly what the information-form update produces, which is the
        point: **the Kalman filter is recursive Bayesian linear regression**, applied
        to a state that also happens to move between measurements. `test_solution.py`
        checks the two agree to 1e-10.

        Does not mutate the calibrator - it returns `(mu, P)` for comparison.
        """
        if not self.is_determined:
            raise RuntimeError('need a proper posterior before a Kalman-form update')
        mu = self.mu
        P = np.linalg.inv(self.Lambda) * sigma_known ** 2
        x = np.array([float(T_true), 1.0])

        S = x @ P @ x + sigma_known ** 2
        K = P @ x / S
        mu_new = mu + K * (float(r_measured) - x @ mu)
        P_new = (np.eye(N_PARAMS) - np.outer(K, x)) @ P
        return mu_new, P_new


# ------------------------------------------------------------------- studies

def ci_shrinkage(T, r, param='a', min_n=5, shuffle=True, seed=0):
    """CI half-width for a parameter as a function of `n`, by feeding data in.

    Used to verify the `1/sqrt(n)` rate from the CLT. Returns `(ns, half_widths)`.

    **`shuffle=True` is not cosmetic, and getting it wrong silently breaks the
    result.** `generate_sensor_data` returns temperatures *sorted*, so replaying it
    in order is not i.i.d. sampling - it is a calibration whose temperature *range*
    keeps widening. Then `Sxx = sum (T - Tbar)^2` grows like `n^3` rather than `n`
    (the count grows linearly and the spread grows quadratically), and since
    `se_a = sigma / sqrt(Sxx)` the CI narrows like `n^-1.5`, not `n^-0.5`.

    That is a genuinely faster rate, and the practical lesson is worth more than the
    plot: **widening the temperature range you calibrate over beats taking more
    readings at the temperatures you already have.** Experimental design beats
    sample size. But it is not what the CLT describes, so verifying the `1/sqrt(n)`
    claim requires shuffling to restore i.i.d. arrival. Pass `shuffle=False` to see
    the `-1.5` slope instead.
    """
    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    if shuffle:
        order = np.random.default_rng(seed).permutation(len(T))
        T, r = T[order], r[order]

    cal = OnlineCalibrator()
    cal.update(T, r)
    ns, widths = [], []
    se_key = f'se_{param}'
    for h in cal.history:
        if h['n'] < min_n or not np.isfinite(h[se_key]):
            continue
        ns.append(h['n'])
        widths.append(stats.t.ppf(0.975, h['n'] - 2) * h[se_key])
    return np.array(ns), np.array(widths)


def shrinkage_rate_study(n=400, param='a', n_repeats=8, min_n=20, seed=42):
    """Estimate the CI-shrinkage exponent, averaged over several arrival orders.

    A single replay of n=50 points gives a slope with a standard deviation of ~0.22
    - it would agree with -0.5 by luck as often as by physics, and any pass/fail
    gate on it would be a coin flip. Two fixes, both needed:

      * a larger calibration set (the exponent is a large-n statement, and the
        Student-t multiplier is still moving at small n), and
      * averaging over shuffles, since the order data arrives in is itself noise.

    Returns `(mean_slope, std_slope, ns, widths, sorted_slope)`, where
    `sorted_slope` is the ~-1.5 obtained without shuffling - see `ci_shrinkage`.
    """
    from sensor import generate_sensor_data

    T, r = generate_sensor_data(n=n, seed=seed)
    slopes, ns, widths = [], None, None
    for i in range(n_repeats):
        ns_i, w_i = ci_shrinkage(T, r, param=param, shuffle=True, seed=i)
        slopes.append(shrinkage_slope(ns_i, w_i, min_n=min_n))
        if ns is None:
            ns, widths = ns_i, w_i

    ns_sorted, w_sorted = ci_shrinkage(T, r, param=param, shuffle=False)
    return (float(np.mean(slopes)), float(np.std(slopes)), ns, widths,
            shrinkage_slope(ns_sorted, w_sorted, min_n=min_n))


def shrinkage_slope(ns, widths, min_n=20):
    """Log-log slope of CI width vs n. Theory says -0.5.

    Fitted only for `n >= min_n`. Below that the Student-t multiplier is still
    falling fast toward 1.96 (2.78 at n=5, 2.09 at n=20), which steepens the
    apparent slope - a transient from estimating sigma, not from the CLT rate. The
    README asks for a log-log plot precisely because a power law is a straight line
    there and the slope is readable.
    """
    ns = np.asarray(ns, dtype=float)
    widths = np.asarray(widths, dtype=float)
    keep = ns >= min_n
    if keep.sum() < 2:
        raise ValueError(f'not enough points with n >= {min_n} to fit a slope')
    slope, _ = np.polyfit(np.log(ns[keep]), np.log(widths[keep]), 1)
    return float(slope)
