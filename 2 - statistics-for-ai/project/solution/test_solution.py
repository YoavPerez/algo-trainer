"""Tests for the sensor calibration project.

    python test_solution.py     # standalone, no pytest needed
    pytest test_solution.py     # also works

These check the *statistics*, not just that the code runs. The distinction matters
here more than usual: an uncertainty estimate that is silently wrong by 2x still
produces plausible-looking numbers and pretty plots. So wherever there is an
independent way to know the answer, it is used:

  * the delta-method covariance against the textbook closed form  (algebra)
  * both against a Monte-Carlo simulation                          (empirical)
  * the recursive posterior against the batch least-squares fit    (exact identity)
  * the Kalman-form update against the information-form update     (exact identity)
  * confidence intervals against their own coverage definition     (simulation)
  * estimator bias against its known theoretical factor            (simulation)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from scipy import stats

import phase1_eda as p1
import phase3_inverse as p3
import phase4_anomaly as p4
from phase2_calibrate import (calibrate, coverage_study, design_matrix, qq_points,
                              residuals, sigma_bias_study)
from phase5_online import OnlineCalibrator, ci_shrinkage, shrinkage_slope
from sensor import (A_TRUE, B_TRUE, SIGMA_TRUE, generate_contaminated_data,
                    generate_drift_stream, generate_heteroscedastic_data,
                    generate_sensor_data, generate_sensor_stream)

T_CAL, R_CAL = generate_sensor_data()
PARAMS = calibrate(T_CAL, R_CAL)


# ------------------------------------------------------------------ generators

def test_generators_are_reproducible():
    """The README generators must be seed-stable, or nothing below is reproducible."""
    assert np.allclose(generate_sensor_data()[1], generate_sensor_data()[1])
    T1, r1, l1 = generate_sensor_stream()
    T2, r2, l2 = generate_sensor_stream()
    assert np.allclose(r1, r2) and np.array_equal(l1, l2)


def test_stream_has_the_advertised_anomalies():
    _, r, labels = generate_sensor_stream(n_anomalies=5)
    assert labels.sum() == 5
    # The injected spikes really are +-8 units, i.e. +-20 sigma.
    T, r, labels = generate_sensor_stream()
    z = p4.standardized_residual(r, T, PARAMS)
    assert np.abs(z[labels]).min() > 10


def test_broken_datasets_are_actually_broken():
    """Guard the guards: the diagnostic datasets must differ from the clean one."""
    _, _, sigma_of_T = generate_heteroscedastic_data()
    assert sigma_of_T.max() / sigma_of_T.min() > 3      # variance really does change
    _, _, mask = generate_contaminated_data(n_outliers=3)
    assert mask.sum() == 3


# --------------------------------------------------------------------- phase 1

def test_rough_fit_recovers_truth():
    slope, intercept, resid = p1.rough_fit(T_CAL, R_CAL)
    assert abs(slope - A_TRUE) < 0.02
    assert abs(intercept - B_TRUE) < 0.25
    assert abs(resid.mean()) < 1e-10      # OLS residuals are orthogonal to the ones column


def test_noise_estimate_uses_the_right_denominator():
    _, _, resid = p1.rough_fit(T_CAL, R_CAL)
    n = len(resid)
    naive = np.sqrt(resid @ resid / n)
    corrected = p1.estimate_noise(resid, dof_used=2)
    assert corrected > naive
    assert np.isclose(corrected, naive * np.sqrt(n / (n - 2)))


def test_diagnostics_pass_on_clean_data():
    rep = p1.explore(T_CAL, R_CAL)
    assert rep.looks_linear and rep.looks_gaussian
    assert rep.looks_homoscedastic and rep.looks_clean
    assert rep.ok_for_ols
    assert rep.r2 > 0.99


def test_heteroscedasticity_test_fires_only_when_it_should():
    T, r, _ = generate_heteroscedastic_data()
    assert p1.test_heteroscedasticity(T, p1.rough_fit(T, r)[2]) < 0.01
    assert p1.test_heteroscedasticity(T_CAL, p1.rough_fit(T_CAL, R_CAL)[2]) > 0.05


def test_nonlinearity_test_fires_only_when_it_should():
    assert p1.test_nonlinearity(T_CAL, R_CAL) > 0.05
    rng = np.random.default_rng(0)
    T = np.sort(rng.uniform(-10, 60, 50))
    r_curved = 1.05 * T - 2.3 + 0.004 * T ** 2 + rng.normal(0, 0.4, 50)
    assert p1.test_nonlinearity(T, r_curved) < 0.01


def test_outlier_detector_finds_injected_outliers():
    T, r, mask = generate_contaminated_data()
    found = set(p1.find_outliers(T, r))
    assert found >= set(np.where(mask)[0])          # every injected one caught
    assert len(found - set(np.where(mask)[0])) <= 1  # and hardly any spurious ones
    assert len(p1.find_outliers(T_CAL, R_CAL)) == 0  # none on clean data


def test_outlier_detector_uses_a_robust_scale():
    """A non-robust scale would be inflated by the outliers and hide them.

    Ten copies of one huge outlier: the residual *std* is dominated by them, so a
    std-based rule flags nothing. The MAD is not, so the MAD-based rule works.
    """
    T, r = generate_sensor_data(n=60, seed=3)
    r = r.copy()
    r[::6] += 12.0                                   # 10 gross outliers
    found = p1.find_outliers(T, r)
    assert len(found) >= 8
    _, _, resid = p1.rough_fit(T, r)
    naive = np.sum(np.abs(resid - resid.mean()) / resid.std() > 4.0)
    assert naive < len(found)


# --------------------------------------------------------------------- phase 2

def test_design_matrix_shape_and_meaning():
    X = design_matrix([1.0, 2.0, 3.0])
    assert X.shape == (3, 2)
    assert np.allclose(X @ np.array([2.0, 5.0]), [7.0, 9.0, 11.0])   # a*T + b


def test_calibrate_recovers_truth_within_its_own_error_bars():
    assert PARAMS.ci_a[0] <= A_TRUE <= PARAMS.ci_a[1]
    assert PARAMS.ci_b[0] <= B_TRUE <= PARAMS.ci_b[1]
    assert abs(PARAMS.sigma - SIGMA_TRUE) < 0.1
    assert PARAMS.n == 50 and PARAMS.dof == 48


def test_calibrate_matches_the_normal_equations():
    """Cross-check the QR-based solve against the textbook closed form."""
    X = design_matrix(T_CAL)
    theta = np.linalg.inv(X.T @ X) @ X.T @ R_CAL
    assert np.allclose(PARAMS.theta, theta, atol=1e-10)

    resid = R_CAL - X @ theta
    s2 = resid @ resid / (len(T_CAL) - 2)
    assert np.allclose(PARAMS.cov, s2 * np.linalg.inv(X.T @ X), atol=1e-12)
    assert np.isclose(PARAMS.sigma ** 2, s2)


def test_calibrate_matches_scipy_linregress():
    """An independent implementation should agree on every shared quantity."""
    lr = stats.linregress(T_CAL, R_CAL)
    assert np.isclose(PARAMS.a, lr.slope)
    assert np.isclose(PARAMS.b, lr.intercept)
    assert np.isclose(PARAMS.se_a, lr.stderr)
    assert np.isclose(PARAMS.se_b, lr.intercept_stderr)
    assert np.isclose(PARAMS.r2, lr.rvalue ** 2)


def test_parameters_are_anticorrelated():
    """rho(a,b) = -T_bar / sqrt(mean(T^2)) - the sign is what Phase 3 depends on."""
    assert PARAMS.rho < -0.5
    expected = -PARAMS.t_mean / np.sqrt(np.mean(T_CAL ** 2))
    assert np.isclose(PARAMS.rho, expected, atol=1e-10)


def test_covariance_is_a_valid_covariance_matrix():
    assert np.allclose(PARAMS.cov, PARAMS.cov.T)
    assert np.all(np.linalg.eigvalsh(PARAMS.cov) > 0)
    assert np.allclose(np.sqrt(np.diag(PARAMS.cov)), [PARAMS.se_a, PARAMS.se_b])


def test_mle_sigma_is_biased_low_by_the_known_factor():
    n = PARAMS.n
    assert np.isclose(PARAMS.sigma_mle ** 2, PARAMS.sigma ** 2 * (n - 2) / n)
    assert PARAMS.sigma_mle < PARAMS.sigma


def test_sigma_bias_is_visible_in_simulation():
    """E[RSS/n] = sigma^2 (n-2)/n exactly; E[RSS/(n-2)] = sigma^2."""
    mle_ratio, unbiased_ratio = sigma_bias_study(n_trials=800, n=8)
    assert abs(mle_ratio - 6 / 8) < 0.05
    assert abs(unbiased_ratio - 1.0) < 0.06


def test_confidence_intervals_actually_cover():
    """The defining property of a 95% CI, checked the only way it can be."""
    cov_a, cov_b = coverage_study(n_trials=600)
    assert 0.92 < cov_a < 0.98
    assert 0.92 < cov_b < 0.98


def test_intervals_use_t_not_normal():
    """At dof=48 the t multiplier is 2.011, not 1.960 - a 2.6% difference."""
    half_width = (PARAMS.ci_a[1] - PARAMS.ci_a[0]) / 2
    assert np.isclose(half_width, stats.t.ppf(0.975, 48) * PARAMS.se_a)
    assert not np.isclose(half_width, 1.96 * PARAMS.se_a, rtol=1e-3)


def test_calibrate_rejects_bad_input():
    for bad in (lambda: calibrate([1.0, 2.0], [1.0]),
                lambda: calibrate([1.0, 2.0], [1.0, 2.0])):
        try:
            bad()
        except ValueError:
            continue
        raise AssertionError('expected ValueError')


def test_as_tuple_matches_the_readme_signature():
    a, b, sigma, ci_a, ci_b = PARAMS.as_tuple()
    assert (a, b, sigma) == (PARAMS.a, PARAMS.b, PARAMS.sigma)
    assert ci_a == PARAMS.ci_a and ci_b == PARAMS.ci_b


def test_qq_points_are_sorted_and_paired():
    theoretical, sample = qq_points(residuals(T_CAL, R_CAL, PARAMS))
    assert len(theoretical) == len(sample) == PARAMS.n
    assert np.all(np.diff(sample) >= 0) and np.all(np.diff(theoretical) >= 0)
    assert np.corrcoef(theoretical, sample)[0, 1] > 0.97      # residuals are Gaussian


# --------------------------------------------------------------------- phase 3

def test_inversion_round_trips():
    T = np.array([-5.0, 0.0, 25.0, 60.0])
    assert np.allclose(p3.invert(PARAMS.predict_reading(T), PARAMS), T)


def test_jacobian_matches_finite_differences():
    """The analytic dT/da and dT/db against numerical derivatives."""
    r_new = PARAMS.predict_reading(35.0)
    J = p3.inverse_jacobian(r_new, PARAMS)
    eps = 1e-6
    for i, name in enumerate(('a', 'b')):
        hi, lo = calibrate(T_CAL, R_CAL), calibrate(T_CAL, R_CAL)
        setattr(hi, name, getattr(PARAMS, name) + eps)
        setattr(lo, name, getattr(PARAMS, name) - eps)
        numeric = (p3.invert(r_new, hi) - p3.invert(r_new, lo)) / (2 * eps)
        assert abs(J[i] - numeric) < 1e-5


def test_delta_method_equals_the_textbook_closed_form():
    """The single most important test in the file.

    The matrix form `J Sigma J' + (dT/dr)^2 sigma^2` must reduce *exactly* to
    (s^2/a^2)[1 + 1/n + (T-Tbar)^2/Sxx]. It only does so when the off-diagonal of
    Sigma is included, so this is a direct test that the cross term is present and
    correctly signed.
    """
    r_grid = PARAMS.predict_reading(np.linspace(-30, 90, 40))
    _, sigma_T, _ = p3.predict_temperature(r_grid, PARAMS)
    assert np.allclose(sigma_T ** 2, p3.classical_variance(r_grid, PARAMS), rtol=1e-12)


def test_diagonal_only_does_not_equal_the_closed_form():
    """Guard against the cross term being dropped without any test noticing."""
    r_grid = PARAMS.predict_reading(np.linspace(10, 60, 20))
    _, sigma_diag = p3.predict_temperature_diagonal(r_grid, PARAMS)
    assert not np.allclose(sigma_diag ** 2, p3.classical_variance(r_grid, PARAMS),
                           rtol=1e-3)


def test_full_propagation_matches_monte_carlo():
    """Empirical ground truth, with no linearisation anywhere."""
    for T_query in (-20.0, 0.0, 25.0, 60.0):
        r_q = PARAMS.predict_reading(T_query)
        _, s_full, _ = p3.predict_temperature(r_q, PARAMS, include_reading_noise=False)
        s_mc = p3.monte_carlo_sigma_T(r_q, PARAMS, n_samples=150_000, seed=5,
                                      include_reading_noise=False)
        assert abs(s_full / s_mc - 1.0) < 0.02, f'T={T_query}: {s_full} vs {s_mc}'


def test_diagonal_only_is_wrong_in_both_directions():
    """It over-states for T_hat > 0, under-states for T_hat < 0, exact at 0."""
    def ratio(T_query):
        r_q = PARAMS.predict_reading(T_query)
        _, full, _ = p3.predict_temperature(r_q, PARAMS, include_reading_noise=False)
        _, diag = p3.predict_temperature_diagonal(r_q, PARAMS,
                                                  include_reading_noise=False)
        return diag / full

    assert ratio(25.0) > 1.5          # badly over-states near the centroid
    assert ratio(-20.0) < 0.85        # under-states below zero - the dangerous side
    assert np.isclose(ratio(0.0), 1.0, atol=1e-9)   # exact where dT/da = 0


def test_uncertainty_is_smallest_at_the_calibration_centroid():
    """The (T - Tbar)^2/Sxx term: extrapolation costs, interpolation does not."""
    centre = np.sqrt(p3.classical_variance(PARAMS.predict_reading(PARAMS.t_mean), PARAMS))
    for T_far in (-30.0, 90.0):
        assert np.sqrt(p3.classical_variance(PARAMS.predict_reading(T_far), PARAMS)) > centre


def test_noisier_gain_estimate_gives_more_uncertain_temperature():
    """The project's Phase 3 criterion, stated directly.

    A calibration over a *narrow* temperature span has a small Sxx and therefore a
    poorly determined gain. Inverse predictions from it must be correspondingly
    less certain.
    """
    T_wide, r_wide = generate_sensor_data(n=50, seed=1)
    rng = np.random.default_rng(1)
    T_narrow = np.sort(rng.uniform(20, 30, 50))          # 10 C span instead of 70
    r_narrow = A_TRUE * T_narrow + B_TRUE + rng.normal(0, SIGMA_TRUE, 50)

    wide, narrow = calibrate(T_wide, r_wide), calibrate(T_narrow, r_narrow)
    assert narrow.se_a > 5 * wide.se_a

    r_q = wide.predict_reading(60.0)
    _, s_wide, _ = p3.predict_temperature(r_q, wide)
    _, s_narrow, _ = p3.predict_temperature(narrow.predict_reading(60.0), narrow)
    assert s_narrow > s_wide


def test_averaging_readings_shrinks_only_the_reading_noise_term():
    r_q = PARAMS.predict_reading(25.0)
    _, s1, _ = p3.predict_temperature(r_q, PARAMS, n_average=1)
    _, s100, _ = p3.predict_temperature(r_q, PARAMS, n_average=100)
    assert s100 < s1
    # The calibration term is a floor that averaging cannot cross.
    _, s_floor, _ = p3.predict_temperature(r_q, PARAMS, include_reading_noise=False)
    assert s100 > s_floor
    assert np.isclose(s100 ** 2, s_floor ** 2 + (PARAMS.sigma / PARAMS.a) ** 2 / 100)


def test_averaging_matches_monte_carlo():
    r_q = PARAMS.predict_reading(40.0)
    _, s_full, _ = p3.predict_temperature(r_q, PARAMS, n_average=25)
    s_mc = p3.monte_carlo_sigma_T(r_q, PARAMS, n_samples=150_000, seed=7, n_average=25)
    assert abs(s_full / s_mc - 1.0) < 0.02


def test_predict_temperature_vectorizes():
    r_grid = PARAMS.predict_reading(np.array([0.0, 25.0, 50.0]))
    T_hat, sigma_T, ci = p3.predict_temperature(r_grid, PARAMS)
    assert T_hat.shape == sigma_T.shape == (3,)
    for i, r_q in enumerate(r_grid):
        T_i, s_i, _ = p3.predict_temperature(float(r_q), PARAMS)
        assert np.isclose(T_hat[i], T_i) and np.isclose(sigma_T[i], s_i)


def test_fieller_reduces_to_the_delta_interval_when_the_gain_is_sharp():
    """g = t^2 var(a)/a^2 ~ 3e-5 here, so the linearisation is safe."""
    r_grid = PARAMS.predict_reading(np.linspace(-20, 80, 20))
    assert p3.delta_vs_fieller(r_grid, PARAMS) < 0.01


def test_fieller_is_unbounded_when_the_gain_is_not_significant():
    """The honest answer the delta method cannot give.

    If the gain cannot be distinguished from zero, the reading carries no
    information about temperature and the interval must be infinite.
    """
    rng = np.random.default_rng(4)
    T = np.sort(rng.uniform(20, 21, 40))       # 1 C span: gain is undetermined
    r = A_TRUE * T + B_TRUE + rng.normal(0, 3.0, 40)
    weak = calibrate(T, r)
    assert abs(weak.a / weak.se_a) < 2.0       # gain not significant
    lo, hi = p3.fieller_interval(weak.predict_reading(20.5), weak)
    assert lo == -np.inf and hi == np.inf


def test_zero_gain_is_rejected():
    broken = calibrate(T_CAL, R_CAL)
    broken.a = 0.0
    try:
        p3.invert(1.0, broken)
    except ZeroDivisionError:
        return
    raise AssertionError('expected ZeroDivisionError for a zero-gain sensor')


# --------------------------------------------------------------------- phase 4

def test_threshold_matches_the_requested_false_alarm_rate():
    assert np.isclose(p4.anomaly_threshold(0.01), 2.5758, atol=1e-3)
    assert np.isclose(p4.anomaly_threshold(0.05), 1.9600, atol=1e-3)
    # Two-sided: the tail mass beyond +-z is exactly alpha.
    assert np.isclose(2 * stats.norm.sf(p4.anomaly_threshold(0.01)), 0.01)


def test_sidak_correction_is_stricter_and_controls_the_stream():
    per = p4.anomaly_threshold(0.01)
    stream = p4.anomaly_threshold(0.01, n_tests=200)
    assert stream > per
    # P(no false alarm anywhere in 200 readings) = 99%.
    p_flag = 2 * stats.norm.sf(stream)
    assert np.isclose((1 - p_flag) ** 200, 0.99, atol=1e-6)
    assert np.isclose(stream, p4.anomaly_threshold(0.01, n_tests=200))


def test_threshold_rejects_bad_alpha():
    for bad in (0.0, 1.0, -0.5):
        try:
            p4.anomaly_threshold(bad)
        except ValueError:
            continue
        raise AssertionError(f'expected ValueError for alpha={bad}')


def test_standardized_residual_accounts_for_fit_uncertainty():
    """var = sigma^2 [1 + 1/n + (T-Tbar)^2/Sxx] - inflated away from the centroid."""
    T_far = 100.0
    r_q = PARAMS.predict_reading(T_far) + 1.0
    z_naive = p4.standardized_residual(r_q, T_far, PARAMS, include_fit_uncertainty=False)
    z_full = p4.standardized_residual(r_q, T_far, PARAMS, include_fit_uncertainty=True)
    assert abs(z_full) < abs(z_naive)
    # At the centroid the inflation is just the 1/n term.
    z_c = p4.standardized_residual(PARAMS.predict_reading(PARAMS.t_mean) + 1.0,
                                   PARAMS.t_mean, PARAMS)
    assert np.isclose(abs(z_c), 1.0 / (PARAMS.sigma * np.sqrt(1 + 1 / PARAMS.n)))


def test_detector_catches_every_spike_with_few_false_alarms():
    """The project's Phase 4 criterion, exactly as written."""
    T, r, labels = generate_sensor_stream()
    flags, z = p4.detect_anomaly(r, T, PARAMS)
    s = p4.score_detections(flags, labels)
    assert s['true_positives'] == 5
    assert s['false_positives'] <= 3
    assert z.shape == r.shape


def test_stream_threshold_beats_per_reading_threshold_across_streams():
    """The claim in `anomaly_threshold`'s docstring, verified rather than asserted."""
    per, stream = p4.anomaly_threshold(0.01), p4.anomaly_threshold(0.01, n_tests=200)
    fp_per, fp_stream, recall = [], [], []
    for seed in range(60):
        T, r, labels = generate_sensor_stream(seed=seed)
        z = p4.standardized_residual(r, T, PARAMS)
        fp_per.append(np.sum((np.abs(z) > per) & ~labels))
        fp_stream.append(np.sum((np.abs(z) > stream) & ~labels))
        recall.append(np.all(np.abs(z[labels]) > stream))
    assert np.mean(recall) == 1.0                 # loses nothing
    assert np.mean(fp_stream) < 0.5 < np.mean(fp_per)
    assert np.mean(np.array(fp_stream) <= 3) == 1.0


def test_detect_anomaly_scalar_and_array_agree():
    T, r, _ = generate_sensor_stream(n=20)
    flags, z = p4.detect_anomaly(r, T, PARAMS, threshold=3.0)
    for i in range(len(r)):
        f_i, z_i = p4.detect_anomaly(float(r[i]), float(T[i]), PARAMS, threshold=3.0)
        assert isinstance(f_i, bool) and np.isclose(z_i, z[i])
        assert f_i == flags[i]


def test_cusum_threshold_reproduces_textbook_arl():
    """Calibration sanity: k=0.5 with ARL0=168 is the published h=4 case."""
    h = p4.cusum_threshold(k=0.5, target_arl0=168.0, n_streams=300, max_len=3000, seed=1)
    assert 3.6 < h < 4.4


def test_cusum_ignores_pure_noise():
    """In-control streams must not raise drift alarms at the calibrated threshold."""
    rng = np.random.default_rng(2)
    h = 6.7
    alarms = sum(p4.cusum_drift(rng.standard_normal(400), k=0.5, h=h) is not None
                 for _ in range(40))
    assert alarms <= 6          # ARL0 ~ 2000 => ~18% of 400-sample streams


def test_cusum_detects_a_real_drift_after_it_starts():
    T, r, labels, onset = generate_drift_stream()
    z = p4.standardized_residual(r, T, PARAMS)
    thr = p4.anomaly_threshold(0.01, n_tests=len(z))
    found = p4.cusum_drift(z, k=0.5, h=6.7, suppress_above=thr)
    assert found is not None
    assert onset <= found < onset + 100      # after the true onset, and promptly


def test_spikes_do_not_masquerade_as_drift():
    """A spike must not be reported as drift - they are different faults.

    Stated as an invariant rather than a fixed expected index: injecting a spike
    into a stream must not change what the *drift* detector says. Comparing against
    the same noise without the spike keeps the test from depending on whether that
    particular noise draw happened to alarm on its own.
    """
    for seed in range(6):
        clean = np.random.default_rng(seed).standard_normal(300)
        spiked = clean.copy()
        spiked[100] = 20.0                   # one spike, no drift anywhere

        # Unsuppressed, the spike alone dumps ~20 units into the CUSUM and trips it.
        assert p4.cusum_drift(spiked, k=0.5, h=6.7) == 100
        # Suppressed, the spike is invisible to the drift detector.
        assert (p4.cusum_drift(spiked, k=0.5, h=6.7, suppress_above=4.05)
                == p4.cusum_drift(clean, k=0.5, h=6.7, suppress_above=4.05))


def test_windowed_refit_finds_the_offset_shift():
    T, r, labels, onset = generate_drift_stream()
    windows = p4.windowed_drift_test(T, r, PARAMS, window=100, step=25)
    assert windows
    assert not any(w['drift'] for w in windows if w['end'] <= onset)   # no early alarm
    assert any(w['shift_b'] for w in windows if w['end'] > onset)      # but it is found


def test_ci_overlap_is_the_weaker_test():
    """Non-overlap implies significance; overlap does not imply its absence."""
    T, r, labels, onset = generate_drift_stream()
    windows = p4.windowed_drift_test(T, r, PARAMS, window=100, step=25)
    z_first = p4.first_drift_window(windows, key='shift_b')
    overlap_first = next((w['end'] for w in windows if not w['overlap_b']), None)
    assert z_first is not None and overlap_first is not None
    assert z_first <= overlap_first
    # Every window the overlap rule flags is also flagged by the z-test.
    for w in windows:
        if not w['overlap_b']:
            assert w['shift_b']


def test_no_drift_alarm_on_a_stable_stream():
    T, r, _, _ = generate_drift_stream(n=300, drift_start=300, drift_rate=0.0,
                                       n_anomalies=0)
    windows = p4.windowed_drift_test(T, r, PARAMS, window=100, step=25)
    assert not any(w['drift'] for w in windows)


# --------------------------------------------------------------------- phase 5

def test_online_reproduces_the_batch_fit_exactly():
    """The headline property: recursion is not an approximation."""
    cal = OnlineCalibrator()
    cal.update(T_CAL, R_CAL)
    online = cal.params
    assert np.isclose(online.a, PARAMS.a, atol=1e-10)
    assert np.isclose(online.b, PARAMS.b, atol=1e-10)
    assert np.isclose(online.sigma, PARAMS.sigma, atol=1e-10)
    assert np.allclose(online.cov, PARAMS.cov, atol=1e-10)
    assert np.isclose(online.dof, PARAMS.dof)
    assert np.allclose(online.ci_a, PARAMS.ci_a, atol=1e-9)


def test_online_is_order_invariant_and_batch_invariant():
    """Posterior-becomes-prior means grouping and ordering cannot matter."""
    one_at_a_time = OnlineCalibrator()
    for T, r in zip(T_CAL, R_CAL):
        one_at_a_time.update(T, r)

    all_at_once = OnlineCalibrator()
    all_at_once.update(T_CAL, R_CAL)

    shuffled = OnlineCalibrator()
    order = np.random.default_rng(0).permutation(len(T_CAL))
    shuffled.update(T_CAL[order], R_CAL[order])

    for other in (all_at_once, shuffled):
        assert np.allclose(one_at_a_time.mu, other.mu, atol=1e-10)
        assert np.allclose(one_at_a_time.cov, other.cov, atol=1e-9)


def test_online_is_incremental_not_a_refit():
    """Updating costs the same whether it is the 5th or the 5000th observation."""
    cal = OnlineCalibrator()
    cal.update(T_CAL, R_CAL)
    lam_before = cal.Lambda.copy()
    cal.update(30.0, 30.0)
    x = np.array([30.0, 1.0])
    assert np.allclose(cal.Lambda, lam_before + np.outer(x, x))
    assert cal.n == 51


def test_kalman_form_matches_information_form():
    """The Module 6 connection, as an exact identity."""
    cal = OnlineCalibrator()
    cal.update(T_CAL, R_CAL)
    T_new, r_new = 33.0, PARAMS.predict_reading(33.0) + 0.2

    mu_kalman, P_kalman = cal.kalman_update(T_new, r_new, PARAMS.sigma)
    after = OnlineCalibrator()
    after.update(T_CAL, R_CAL)
    after.update(T_new, r_new)

    assert np.allclose(mu_kalman, after.mu, atol=1e-10)
    P_info = np.linalg.inv(after.Lambda) * PARAMS.sigma ** 2
    assert np.allclose(P_kalman, P_info, atol=1e-10)


def test_posterior_is_improper_until_enough_data():
    cal = OnlineCalibrator()
    assert not cal.is_determined
    cal.update(10.0, 8.0)
    assert not cal.is_determined            # one point cannot fix a line
    cal.update(20.0, 18.0)
    assert not cal.is_determined            # two fix the line but say nothing about sigma
    cal.update(30.0, 29.0)
    assert cal.is_determined
    assert cal.params.n == 3


def test_identical_temperatures_never_determine_the_posterior():
    """Calibrating at one temperature genuinely cannot separate gain from offset."""
    cal = OnlineCalibrator()
    for _ in range(50):
        cal.update(25.0, 24.0)
    assert not cal.is_determined
    try:
        cal.params
    except RuntimeError:
        return
    raise AssertionError('expected RuntimeError for a rank-deficient posterior')


def test_informative_prior_is_washed_out_by_data():
    biased = OnlineCalibrator(mu0=[0.5, 5.0], lambda0=np.diag([50.0, 50.0]),
                              alpha0=2.0, beta0=0.5)
    biased.update(T_CAL, R_CAL)
    after_50 = abs(biased.params.a - A_TRUE)

    T_big, r_big = generate_sensor_data(n=2000, seed=17)
    biased_more = OnlineCalibrator(mu0=[0.5, 5.0], lambda0=np.diag([50.0, 50.0]),
                                   alpha0=2.0, beta0=0.5)
    biased_more.update(T_big, r_big)
    assert abs(biased_more.params.a - A_TRUE) < after_50


def test_informative_prior_beats_no_prior_when_data_is_scarce():
    """The reason to have a prior at all: it regularises the small-n regime."""
    T, r = generate_sensor_data(n=4, seed=23)
    good_prior = OnlineCalibrator(mu0=[A_TRUE, B_TRUE],
                                  lambda0=np.diag([1000.0, 10.0]), alpha0=3.0, beta0=0.4)
    good_prior.update(T, r)
    flat = OnlineCalibrator()
    flat.update(T, r)
    assert abs(good_prior.params.a - A_TRUE) < abs(flat.params.a - A_TRUE)


def test_online_predict_matches_phase3():
    cal = OnlineCalibrator()
    cal.update(T_CAL, R_CAL)
    r_q = PARAMS.predict_reading(30.0)
    T_on, s_on, ci_on = cal.predict(r_q)
    T_ba, s_ba, ci_ba = p3.predict_temperature(r_q, PARAMS)
    assert np.isclose(T_on, T_ba, atol=1e-9) and np.isclose(s_on, s_ba, atol=1e-9)
    assert np.allclose(ci_on, ci_ba, atol=1e-9)


def test_ci_width_shrinks_as_one_over_sqrt_n():
    """The CLT rate - but only under i.i.d. arrival, hence shuffle=True."""
    T, r = generate_sensor_data(n=400, seed=42)
    slopes = [shrinkage_slope(*ci_shrinkage(T, r, 'a', shuffle=True, seed=s), min_n=20)
              for s in range(6)]
    assert abs(np.mean(slopes) + 0.5) < 0.1


def test_sorted_arrival_beats_the_clt_rate():
    """Widening the calibration range shrinks the CI faster than 1/sqrt(n).

    Not a bug - a different (and better) experiment. Sxx grows like n^3 rather than
    n, so se_a falls like n^-1.5. This test exists so the distinction is deliberate
    rather than an accident nobody noticed.
    """
    T, r = generate_sensor_data(n=400, seed=42)
    ns, widths = ci_shrinkage(T, r, 'a', shuffle=False)
    assert shrinkage_slope(ns, widths, min_n=20) < -1.2


def test_ci_width_actually_halves_with_four_times_the_data():
    T, r = generate_sensor_data(n=400, seed=42)
    ns, widths = ci_shrinkage(T, r, 'a', shuffle=True, seed=0)
    w25 = widths[ns == 25][0]
    w100 = widths[ns == 100][0]
    assert 1.6 < w25 / w100 < 2.5          # theory: exactly 2


# ------------------------------------------------------------------------ runner

def _run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith('test_') and callable(fn)]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f'  PASS  {name}')
        except Exception as exc:                                  # noqa: BLE001
            failures.append((name, exc))
            print(f'  FAIL  {name}\n          {type(exc).__name__}: {exc}')

    print(f'\n{len(tests) - len(failures)}/{len(tests)} passed')
    if failures:
        print('\nfailed:')
        for name, exc in failures:
            print(f'  {name}: {type(exc).__name__}: {exc}')
    return not failures


if __name__ == '__main__':
    print('Running sensor calibration tests\n')
    sys.exit(0 if _run_all() else 1)
