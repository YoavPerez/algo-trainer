"""Phase 4 - Anomaly and drift detection.

Two genuinely different failure modes, needing two different detectors:

    spikes - one reading, wildly wrong. Large residual *now*. Caught pointwise.
    drift  - every reading slightly wrong, getting worse. Each residual on its own
             is unremarkable; only the *accumulation* gives it away.

A pointwise test can never catch drift (that is what "slow" means), and an
accumulating test is slow to catch spikes. So: a z-test for spikes, CUSUM and a
windowed refit for drift.

The threshold question is where most solutions go wrong, so it gets its own
section below.
"""

import numpy as np
from scipy import stats


# ------------------------------------------------------------------- thresholds

def anomaly_threshold(alpha=0.01, n_tests=None):
    """The |z| cutoff for a given false-alarm rate.

    **This is the subtle part of Phase 4.** The README asks "what threshold gives a
    1% false alarm rate?" and the literal answer is the two-sided normal quantile,
    `z = 2.576` - 1% of *individual* good readings exceed it.

    But you do not test one reading. You test 200. At 1% each the expected number of
    false alarms is 2, and the count is Poisson, so `P(>= 4) = 14%`. Measured over
    400 simulated streams, the per-reading threshold averages **3.1 false alarms**
    and satisfies the project's "<= 3 false alarms" criterion only **60%** of the
    time - a criterion that fails on four streams in ten is not a detector you can
    ship. Not a bug, just the multiple-comparisons problem: the threshold does
    exactly what was asked, and what was asked was the wrong question.

    Passing `n_tests` applies a **Sidak correction**, solving instead for a 1%
    false-alarm rate *for the whole stream*:

        alpha_per_reading = 1 - (1 - alpha)^(1/n_tests)

    At alpha=0.01, n=200 that is `z = 4.054`, which over the same 400 streams still
    catches 100% of the +-20 sigma spikes while averaging 0.05 false alarms and
    meeting the criterion every single time.

    (Sidak assumes independent tests, which holds here since each reading's noise is
    drawn independently. Bonferroni, `alpha/n_tests`, needs no independence and
    gives 4.056 - the two agree to three digits at this alpha.)
    """
    if not 0 < alpha < 1:
        raise ValueError(f'alpha must be in (0, 1); got {alpha}')
    if n_tests is not None:
        if n_tests < 1:
            raise ValueError(f'n_tests must be >= 1; got {n_tests}')
        alpha = 1.0 - (1.0 - alpha) ** (1.0 / n_tests)
    return float(stats.norm.ppf(1.0 - alpha / 2.0))


def standardized_residual(r, T, params, include_fit_uncertainty=True):
    """z-score of a reading under the calibration model.

    The residual is `r - (a T + b)`. Dividing by `sigma` alone would assume the
    fitted line is exact, but `a` and `b` were estimated. The variance of a *new*
    reading's residual is

        var = sigma^2 [ 1 + 1/n + (T - T_bar)^2 / Sxx ]

    - the same three terms as Phase 3's prediction variance, for the same reasons.
    The correction is ~1-2% inside the calibration range but grows quadratically
    outside it, which stops the detector from crying wolf on out-of-range readings.
    """
    T = np.asarray(T, dtype=float)
    resid = np.asarray(r, dtype=float) - params.predict_reading(T)
    var = params.sigma ** 2
    if include_fit_uncertainty:
        var = var * (1.0 + 1.0 / params.n + (T - params.t_mean) ** 2 / params.sxx)
    return resid / np.sqrt(var)


def detect_anomaly(r, T, calibration_params, threshold=None):
    """Flag readings inconsistent with the calibration model.

    Returns `(is_anomaly, z_score)` per the README - a bool and float for scalar
    input, boolean and float arrays for array input.

    `threshold=None` picks the stream-level Sidak cutoff sized to the number of
    readings being tested, which is the right default for scoring a whole stream.
    Pass `anomaly_threshold(0.01)` explicitly for the per-reading version.
    """
    z = standardized_residual(r, T, calibration_params)
    if threshold is None:
        threshold = anomaly_threshold(0.01, n_tests=max(1, np.size(z)))
    flags = np.abs(z) > threshold
    if np.ndim(z) == 0:
        return bool(flags), float(z)
    return flags, z


def score_detections(flags, labels):
    """Confusion counts for a detector run against known labels."""
    flags = np.asarray(flags, dtype=bool)
    labels = np.asarray(labels, dtype=bool)
    tp = int(np.sum(flags & labels))
    fp = int(np.sum(flags & ~labels))
    fn = int(np.sum(~flags & labels))
    return {'true_positives': tp, 'false_positives': fp, 'false_negatives': fn,
            'recall': tp / max(1, tp + fn),
            'precision': tp / max(1, tp + fp)}


# ------------------------------------------------------------------------ CUSUM

def _cusum_run(z, k, h):
    """Two-sided CUSUM; returns the first index crossing `h`, or None.

    `S+ = max(0, S+ + z - k)` accumulates evidence of a positive mean shift while
    the `max(0, .)` keeps in-control noise from building up a score. `k` is a
    deadband in sigma units: shifts smaller than `k` never accumulate, shifts larger
    than `k` grow linearly and cross `h` in about `h/(shift - k)` samples.
    """
    s_pos = s_neg = 0.0
    for i, zi in enumerate(np.asarray(z, dtype=float)):
        s_pos = max(0.0, s_pos + zi - k)
        s_neg = max(0.0, s_neg - zi - k)
        if s_pos > h or s_neg > h:
            return i
    return None


def cusum_paths(z, k=0.5):
    """The two CUSUM statistics over time, for plotting."""
    z = np.asarray(z, dtype=float)
    s_pos = np.zeros(len(z))
    s_neg = np.zeros(len(z))
    p = n = 0.0
    for i, zi in enumerate(z):
        p = max(0.0, p + zi - k)
        n = max(0.0, n - zi - k)
        s_pos[i], s_neg[i] = p, n
    return s_pos, s_neg


def cusum_threshold(k=0.5, target_arl0=2000.0, n_streams=400, max_len=8000, seed=0):
    """Calibrate `h` so in-control false alarms are as rare as you specified.

    `h` is not a magic constant - it is set by the false-alarm budget, expressed as
    the **in-control average run length** (ARL0): the mean number of good samples
    before a spurious alarm. ARL0=2000 on a 600-sample stream means a ~26% chance of
    one false drift alarm per stream.

    Found by simulating pure noise, since ARL0 has no simple closed form. The
    simulation is vectorised across streams and bisected over `h`. Sanity check:
    this reproduces the textbook `k=0.5, h=4 -> ARL0 ~ 168` and `h=5 -> ~465`.

    Getting this wrong is not academic. A first attempt here used `k=0.25, h=6`,
    which has ARL0 ~ 123 - it "detected" drift at index 38 of a stream whose drift
    starts at 150, i.e. it was pure noise-chasing.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((n_streams, max_len))

    def arl0(h):
        s_pos = np.zeros(n_streams)
        s_neg = np.zeros(n_streams)
        fired = np.full(n_streams, max_len, dtype=float)
        alive = np.ones(n_streams, dtype=bool)
        for t in range(max_len):
            if not alive.any():
                break
            z = noise[:, t]
            s_pos = np.maximum(0.0, s_pos + z - k)
            s_neg = np.maximum(0.0, s_neg - z - k)
            hit = alive & ((s_pos > h) | (s_neg > h))
            fired[hit] = t
            alive &= ~hit
        return float(np.mean(fired))

    lo, hi = 1.0, 20.0
    for _ in range(24):
        mid = 0.5 * (lo + hi)
        if arl0(mid) < target_arl0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def cusum_drift(z, k=0.5, h=6.7, suppress_above=None):
    """Detect a sustained mean shift in the z-sequence. Returns onset index or None.

    `suppress_above` zeroes out readings already flagged as spikes. Without it a
    single +20 sigma spike dumps 20 units into the CUSUM at once and trips it
    instantly - the detector would report "drift" every time it saw a spike. Spikes
    and drift are different faults and must not be allowed to alias.
    """
    z = np.asarray(z, dtype=float)
    if suppress_above is not None:
        z = np.where(np.abs(z) > suppress_above, 0.0, z)
    return _cusum_run(z, k, h)


# -------------------------------------------------------------- windowed refit

def windowed_drift_test(T, r, params, window=100, step=25, alpha=0.01):
    """Refit `(a, b)` on a rolling window and test them against the calibration.

    The README suggests comparing confidence intervals for overlap. Both are
    computed, because they disagree in an instructive way:

    **CI overlap** is the intuitive test and it is *conservative* - two 95% CIs can
    overlap while the difference is still significant at 5%. Non-overlap implies
    significance, but overlap does not imply its absence. It is the weaker test.

    **A z-test on the difference** is the correct one. Under the null the two fits
    are independent, so `var(b_win - b_cal) = se_win^2 + se_cal^2` and

        z_shift = (b_win - b_cal) / sqrt(se_win^2 + se_cal^2)

    On the strong-drift stream the z-test fires at window-end 425 while overlap
    holds out until 450 - a 25-sample-later alarm for the same data.

    Returns a list of per-window dicts.
    """
    from phase2_calibrate import calibrate

    T = np.asarray(T, dtype=float)
    r = np.asarray(r, dtype=float)
    z_crit = stats.norm.ppf(1.0 - alpha / 2.0)
    out = []

    for start in range(0, len(T) - window + 1, step):
        sl = slice(start, start + window)
        try:
            win = calibrate(T[sl], r[sl])
        except (ValueError, np.linalg.LinAlgError):
            continue

        rec = {'start': start, 'end': start + window, 'a': win.a, 'b': win.b,
               'se_a': win.se_a, 'se_b': win.se_b}
        for name in ('a', 'b'):
            est_w, se_w = getattr(win, name), getattr(win, f'se_{name}')
            est_c, se_c = getattr(params, name), getattr(params, f'se_{name}')
            rec[f'z_{name}'] = (est_w - est_c) / np.sqrt(se_w ** 2 + se_c ** 2)
            rec[f'shift_{name}'] = abs(rec[f'z_{name}']) > z_crit
            ci_w = (est_w - z_crit * se_w, est_w + z_crit * se_w)
            ci_c = getattr(params, f'ci_{name}')
            rec[f'overlap_{name}'] = not (ci_w[1] < ci_c[0] or ci_c[1] < ci_w[0])
        rec['drift'] = rec['shift_a'] or rec['shift_b']
        out.append(rec)
    return out


def first_drift_window(windows, key='drift'):
    """Index (`end`) of the first window flagged as drifted, or None."""
    for w in windows:
        if w[key]:
            return w['end']
    return None
