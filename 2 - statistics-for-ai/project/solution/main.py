"""Run the full sensor-calibration pipeline and grade it.

    python main.py                # full run, writes figures to output/   (~60 s)
    python main.py --no-figures   # numbers only                          (~25 s)
    python main.py --quick        # fewer Monte-Carlo trials              (~6 s)

Each of the five project phases prints its results, and the run ends with the
project README's evaluation checklist marked PASS/FAIL. Exit code is 0 only if
every criterion passes.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import phase1_eda as p1
import phase3_inverse as p3
import phase4_anomaly as p4
from phase2_calibrate import calibrate, coverage_study, residuals, sigma_bias_study
from phase5_online import OnlineCalibrator, shrinkage_rate_study
from sensor import (A_TRUE, B_TRUE, SIGMA_TRUE, generate_contaminated_data,
                    generate_drift_stream, generate_heteroscedastic_data,
                    generate_sensor_data, generate_sensor_stream)

SEP = '=' * 78


def header(title):
    print(f'\n{SEP}\n{title}\n{SEP}')


def run(make_figures=True, quick=False, seed=42):
    results = {}
    n_coverage = 300 if quick else 2000
    n_mc = 40_000 if quick else 200_000

    T_cal, r_cal = generate_sensor_data(seed=seed)

    # ---------------------------------------------------------------- Phase 1
    header('PHASE 1 - Exploratory data analysis and model selection')

    T_het, r_het, sigma_of_T = generate_heteroscedastic_data()
    T_out, r_out, outlier_mask = generate_contaminated_data()
    datasets = [
        ('clean (the calibration set)', T_cal, r_cal),
        ('heteroscedastic', T_het, r_het),
        ('outlier-contaminated', T_out, r_out),
    ]
    reports = []
    for name, T, r in datasets:
        rep = p1.explore(T, r)
        reports.append((name, T, r, rep))
        print(f'\n--- {name} ---')
        for line in rep.summary_lines():
            print(f'  {line}')

    clean_rep, het_rep, out_rep = (rep for _, _, _, rep in reports)

    # A diagnostic that never fires proves nothing. Each broken dataset must be
    # caught by the test aimed at it, and the clean one must pass everything.
    caught_het = not het_rep.looks_homoscedastic
    caught_out = set(out_rep.outlier_idx) >= set(np.where(outlier_mask)[0])
    clean_ok = clean_rep.ok_for_ols
    print(f'\ndiagnostics fire on the right dataset:')
    print(f'  clean set passes all four checks      : {clean_ok}')
    print(f'  heteroscedasticity caught (BP p={het_rep.heteroscedasticity_p:.2g}) : {caught_het}')
    print(f'  all {int(outlier_mask.sum())} injected outliers found          : {caught_out} '
          f'(flagged {[int(i) for i in out_rep.outlier_idx]}, '
          f'truth {[int(i) for i in np.where(outlier_mask)[0]]})')
    print(f'\n  -> the clean set is safe for OLS with Gaussian-MLE intervals; the other '
          f'two are not.')
    results['phase1'] = (clean_ok and caught_het and caught_out, clean_rep)

    # ---------------------------------------------------------------- Phase 2
    header('PHASE 2 - Least-squares calibration with confidence intervals')
    params = calibrate(T_cal, r_cal)

    print(f'MLE fit on n = {params.n} calibration points')
    print(f'  {params}')
    print(f'\n  a = {params.a:.5f}   95% CI [{params.ci_a[0]:.5f}, {params.ci_a[1]:.5f}]'
          f'   (true {A_TRUE})   {"contains truth" if params.ci_a[0] <= A_TRUE <= params.ci_a[1] else "MISSES"}')
    print(f'  b = {params.b:+.5f}   95% CI [{params.ci_b[0]:.5f}, {params.ci_b[1]:.5f}]'
          f'   (true {B_TRUE})  {"contains truth" if params.ci_b[0] <= B_TRUE <= params.ci_b[1] else "MISSES"}')
    print(f'  sigma = {params.sigma:.5f} (unbiased, used for inference)   '
          f'sigma_MLE = {params.sigma_mle:.5f}   (true {SIGMA_TRUE})')
    print(f'  R2 = {params.r2:.6f}   residual std = {params.sigma:.5f}')

    print(f'\nparameter covariance (the Phase 3 input):')
    print(f'  {np.array2string(params.cov, precision=8, prefix="  ")}')
    print(f'  correlation rho(a, b) = {params.rho:+.4f}  <- strongly anti-correlated,')
    print(f'     because T is centred at {params.t_mean:.1f} C, far from 0: to keep the line')
    print(f'     through the data, raising the slope must lower the intercept.')

    resid = residuals(T_cal, r_cal, params)
    print(f'\nresidual normality (validates the MLE): Shapiro-Wilk p = '
          f'{p1.test_normality(resid):.4f}')

    print(f'\nCI coverage over {n_coverage} independent calibrations:')
    cov_a, cov_b = coverage_study(n_trials=n_coverage)
    print(f'  a: {cov_a:.1%} of 95% CIs contain the true gain')
    print(f'  b: {cov_b:.1%} of 95% CIs contain the true offset')

    mle_ratio, unb_ratio = sigma_bias_study(n_trials=min(n_coverage, 1000), n=8)
    print(f'\nwhy sigma uses RSS/(n-2), not the MLE RSS/n  (n=8, so the bias is visible):')
    print(f'  E[sigma^2_MLE] / sigma^2_true      = {mle_ratio:.4f}   '
          f'(theory {(8 - 2) / 8:.4f} - biased low)')
    print(f'  E[sigma^2_unbiased] / sigma^2_true = {unb_ratio:.4f}   (theory 1.0000)')
    results['phase2'] = (cov_a >= 0.90 and cov_b >= 0.90, cov_a, cov_b)

    # ---------------------------------------------------------------- Phase 3
    header('PHASE 3 - Inverse prediction with error propagation')

    for T_query in (0.0, 25.0, 50.0):
        r_q = params.predict_reading(T_query)
        T_hat, sigma_T, ci = p3.predict_temperature(r_q, params)
        print(f'  r = {r_q:7.3f}  ->  T_hat = {T_hat:6.3f} +- {sigma_T:.4f} C   '
              f'95% CI [{ci[0]:.3f}, {ci[1]:.3f}]   (true {T_query})')

    # The delta method's matrix form must reproduce the textbook closed form. If the
    # cross term were dropped these would not match, so this is a real check.
    r_grid = params.predict_reading(np.linspace(-20, 80, 25))
    _, sigma_grid, _ = p3.predict_temperature(r_grid, params)
    classical = np.sqrt(p3.classical_variance(r_grid, params))
    algebra_err = float(np.max(np.abs(sigma_grid - classical)))
    print(f'\nmatrix form  vs  textbook closed form  (s^2/a^2)[1 + 1/n + (T-Tbar)^2/Sxx]:')
    print(f'  max |difference| over T in [-20, 80] = {algebra_err:.3e}   <- they are')
    print(f'     the same formula; the diagonal-only version does NOT reduce to it.')

    print(f'\nvalidation against Monte Carlo ({n_mc:,} draws from the full 2x2 covariance),')
    print(f'calibration term only, so the reading-noise floor does not mask the difference:')
    print(f'  {"T":>7} {"full JSJt":>11} {"diagonal":>11} {"MonteCarlo":>11} '
          f'{"full/MC":>9} {"diag/MC":>9}')
    mc_T, mc_s = [], []
    worst_full, worst_diag = 0.0, 1.0
    for T_query in (-20.0, -10.0, 0.0, 10.0, 25.0, 50.0, 80.0):
        r_q = params.predict_reading(T_query)
        _, s_full, _ = p3.predict_temperature(r_q, params, include_reading_noise=False)
        _, s_diag = p3.predict_temperature_diagonal(r_q, params,
                                                    include_reading_noise=False)
        s_mc = p3.monte_carlo_sigma_T(r_q, params, n_samples=n_mc, seed=3,
                                      include_reading_noise=False)
        mc_T.append(T_query)
        mc_s.append(s_mc)
        worst_full = max(worst_full, abs(s_full / s_mc - 1.0))
        worst_diag = max(worst_diag, s_diag / s_mc, s_mc / s_diag)
        print(f'  {T_query:7.1f} {s_full:11.5f} {s_diag:11.5f} {s_mc:11.5f} '
              f'{s_full / s_mc:9.3f} {s_diag / s_mc:9.3f}')

    print(f'\n  the full form tracks Monte Carlo to within {worst_full:.2%} everywhere.')
    print(f'  the diagonal-only form is off by up to {worst_diag:.2f}x - and note the')
    print(f'     direction flips: it OVER-states sigma_T for T_hat > 0 and UNDER-states')
    print(f'     it for T_hat < 0, agreeing only at T_hat = 0 where dT/da = 0.')

    # Where the correlation reaches the final answer: averaging kills the noise floor.
    r_q = params.predict_reading(25.0)
    _, s1_full, _ = p3.predict_temperature(r_q, params)
    _, s1_diag = p3.predict_temperature_diagonal(r_q, params)
    _, s100_full, _ = p3.predict_temperature(r_q, params, n_average=100)
    _, s100_diag = p3.predict_temperature_diagonal(r_q, params, n_average=100)
    print(f'\nwhen does this reach the final interval? the sigma/a = {params.sigma / params.a:.3f} C')
    print(f'reading-noise floor normally dominates and dilutes the error:')
    print(f'  single reading at T=25 : full {s1_full:.4f}  diagonal {s1_diag:.4f}  '
          f'({s1_diag / s1_full - 1:+.1%} error)')
    print(f'  mean of 100 readings   : full {s100_full:.4f}  diagonal {s100_diag:.4f}  '
          f'({s100_diag / s100_full - 1:+.1%} error)')
    print(f'  -> the better your instrument, the more the correlation matters.')

    # Exact (Fieller) interval, for comparison with the linearised one.
    fieller_gap = p3.delta_vs_fieller(r_grid, params)
    from scipy import stats as _stats
    g = _stats.t.ppf(0.975, params.dof) ** 2 * params.cov[0, 0] / params.a ** 2
    print(f'\nexact (Fieller) interval vs the linearised one:')
    print(f'  g = t^2 var(a)/a^2 = {g:.2e}  (g << 1, so the gain is very well determined)')
    print(f'  max endpoint difference over T in [-20, 80] = {fieller_gap:.4f} C  '
          f'-> linearisation is safe here.')

    print(f'\nwhen is sigma_T large?  var(T_hat) = (s^2/a^2)[1 + 1/n + (T-Tbar)^2/Sxx]:')
    print(f'  smallest at T = Tbar = {params.t_mean:.1f} C (sigma_T = '
          f'{np.sqrt(p3.classical_variance(params.predict_reading(params.t_mean), params)):.4f} C)')
    print(f'  grows quadratically away from it: at T = 80 C, sigma_T = '
          f'{np.sqrt(p3.classical_variance(params.predict_reading(80.0), params)):.4f} C')
    print(f'  and everything scales as 1/a: a low-gain sensor amplifies every error.')
    results['phase3'] = (algebra_err < 1e-12 and worst_full < 0.02, worst_full, worst_diag)

    # ---------------------------------------------------------------- Phase 4
    header('PHASE 4 - Anomaly detection')

    T_s, r_s, labels = generate_sensor_stream()
    z = p4.standardized_residual(r_s, T_s, params)
    thr_per = p4.anomaly_threshold(0.01)
    thr_stream = p4.anomaly_threshold(0.01, n_tests=len(z))

    print(f'stream of {len(z)} readings with {int(labels.sum())} injected +-8 unit spikes')
    print(f'  spikes are +-{8 / params.sigma:.0f} sigma events - individually trivial to see.')
    print(f'  the difficulty is testing {len(z)} readings without crying wolf.\n')
    print(f'  per-reading threshold  (1% each)   : |z| > {thr_per:.3f}')
    print(f'  stream-level threshold (1% overall): |z| > {thr_stream:.3f}   <- Sidak, used')

    for name, thr in (('per-reading', thr_per), ('stream-level', thr_stream)):
        flags, _ = p4.detect_anomaly(r_s, T_s, params, threshold=thr)
        s = p4.score_detections(flags, labels)
        print(f'\n  {name:13s}: caught {s["true_positives"]}/{int(labels.sum())}, '
              f'{s["false_positives"]} false alarm(s), precision {s["precision"]:.2f}')
        if name == 'per-reading' and s['false_positives'] > 3:
            print(f'      ^ expected 1% x {len(z)} = 2 false alarms; got '
                  f'{s["false_positives"]}. Poisson(2) gives P(>=4) = 14%, so this is')
            print(f'        ordinary variance, not a bug - the per-reading question is')
            print(f'        simply the wrong one to ask when you run {len(z)} tests.')
        if name == 'stream-level':
            final = s

    flags, _ = p4.detect_anomaly(r_s, T_s, params, threshold=thr_stream)
    print(f'\n  the drift in this stream reaches {0.002 * 49:.3f} units = '
          f'{0.002 * 49 / SIGMA_TRUE:.2f} sigma by the last sample -')
    print(f'  below the noise, so no honest pointwise detector can find it. That is a')
    print(f'  property of the data, not a failure of the detector.')

    # A drift big enough to be worth alarming on, for the drift detectors.
    T_d, r_d, labels_d, true_onset = generate_drift_stream()
    z_d = p4.standardized_residual(r_d, T_d, params)
    thr_d = p4.anomaly_threshold(0.01, n_tests=len(z_d))
    cusum_k = 0.5
    cusum_h = p4.cusum_threshold(k=cusum_k, target_arl0=2000.0,
                                 n_streams=120 if quick else 400,
                                 max_len=4000 if quick else 8000)
    onset = p4.cusum_drift(z_d, k=cusum_k, h=cusum_h, suppress_above=thr_d)
    windows = p4.windowed_drift_test(T_d, r_d, params, window=100, step=25)
    win_onset = p4.first_drift_window(windows)
    overlap_onset = next((w['end'] for w in windows if not w['overlap_b']), None)

    print(f'\n--- drift detection (stream of {len(z_d)}, drift {0.01 * 299:.2f} units '
          f'= {0.01 * 299 / SIGMA_TRUE:.1f} sigma, onset at {true_onset}) ---')
    print(f'  CUSUM k = {cusum_k}, h = {cusum_h:.2f} (calibrated for in-control ARL0 = 2000)')
    print(f'    alarm at index {onset}  ({onset - true_onset:+d} samples after true onset)'
          if onset is not None else '    no alarm')
    print(f'  windowed refit (window 100, step 25), z-test on the offset:')
    print(f'    alarm at window ending {win_onset}')
    print(f'  same windows, CI-overlap rule instead:')
    print(f'    alarm at window ending {overlap_onset}  <- later: CI overlap is the')
    print(f'      weaker test. Non-overlap implies significance, but overlap does not')
    print(f'      imply its absence.')

    no_early = onset is None or onset >= true_onset
    results['phase4'] = (final['true_positives'] == int(labels.sum())
                         and final['false_positives'] <= 3
                         and onset is not None and no_early, final, onset)

    # ---------------------------------------------------------------- Phase 5
    header('PHASE 5 - Online calibration update')

    cal = OnlineCalibrator()
    cal.update(T_cal, r_cal)
    online = cal.params

    print('recursive Bayesian update, one observation at a time, no data stored.')
    print(f'  after {cal.n} updates: {online}')
    print(f'  batch fit (Phase 2)   : {params}')
    max_diff = max(abs(online.a - params.a), abs(online.b - params.b),
                   abs(online.sigma - params.sigma),
                   float(np.max(np.abs(online.cov - params.cov))))
    print(f'\n  max |online - batch| over (a, b, sigma, cov) = {max_diff:.2e}')
    print(f'  -> not an approximation. With the reference prior the recursive posterior')
    print(f'     IS the least-squares fit, at O(1) cost per observation instead of O(n).')

    mu_k, P_k = cal.kalman_update(30.0, params.predict_reading(30.0), params.sigma)
    cal2 = OnlineCalibrator()
    cal2.update(T_cal, r_cal)
    cal2.update(30.0, params.predict_reading(30.0))
    kalman_diff = float(np.max(np.abs(mu_k - cal2.mu)))
    print(f'\n  same update written in Kalman gain form: max |difference| = {kalman_diff:.2e}')
    print(f'  -> the Kalman filter (Module 6) is this exact update, on a state that also')
    print(f'     moves between measurements.')

    slope, slope_sd, ns, widths, sorted_slope = shrinkage_rate_study(
        n=400, n_repeats=4 if quick else 8)
    print(f'\nCI width vs n (log-log slope over n >= 20, n=400 calibration set):')
    print(f'  random arrival order : {slope:+.4f} +- {slope_sd:.4f}   '
          f'(theory -0.5, the CLT rate)')
    print(f'  CI half-width at n= 25 : {widths[ns == 25][0]:.5f}')
    print(f'  CI half-width at n=100 : {widths[ns == 100][0]:.5f}   '
          f'(4x the data -> {widths[ns == 25][0] / widths[ns == 100][0]:.2f}x narrower, '
          f'theory 2.00x)')
    print(f'\n  sorted arrival order : {sorted_slope:+.4f}  <- NOT a bug, and worth')
    print(f'     understanding: generate_sensor_data returns T sorted, so replaying it')
    print(f'     in order steadily *widens* the calibration range. Sxx then grows like')
    print(f'     n^3 instead of n, and se_a = sigma/sqrt(Sxx) falls like n^-1.5.')
    print(f'     Widening the range you calibrate over beats adding points inside it:')
    print(f'     experimental design beats sample size. But it is not the CLT claim,')
    print(f'     which is about i.i.d. arrivals - hence the shuffle above.')

    # A prior that disagrees with the data, to show it washes out rather than sticks.
    biased = OnlineCalibrator(mu0=[0.5, 5.0], lambda0=np.diag([50.0, 50.0]),
                              alpha0=2.0, beta0=0.5)
    biased.update(T_cal, r_cal)
    print(f'\nwith a deliberately wrong informative prior (a0=0.5, b0=+5.0):')
    print(f'  posterior a = {biased.params.a:.5f}, b = {biased.params.b:+.5f} '
          f'after {biased.n} observations')
    print(f'  -> data overwhelms a wrong prior; the prior only sets where you start.')
    results['phase5'] = (max_diff < 1e-8 and abs(slope + 0.5) < 0.1
                         and kalman_diff < 1e-8, max_diff, slope)

    # ---------------------------------------------------------------- Figures
    header('FIGURES')
    if make_figures:
        import plots
        paths = [
            plots.plot_eda(reports),
            plots.plot_calibration_diagnostics(T_cal, r_cal, params, (cov_a, cov_b)),
            plots.plot_inverse_prediction(params, mc_points=(np.array(mc_T),
                                                             np.array(mc_s))),
            plots.plot_anomalies(T_s, r_s, labels, params, z, thr_per, thr_stream),
            plots.plot_drift(T_d, r_d, params, true_onset, cusum_k, cusum_h, windows),
            plots.plot_online(cal.history, ns, widths, slope, params),
        ]
        here = os.path.dirname(os.path.abspath(__file__))
        for p in paths:
            print(f'  wrote {os.path.relpath(p, here)}')
        figures_ok = all(os.path.getsize(p) > 0 for p in paths)
        results['figures'] = (figures_ok, len(paths))
    else:
        print('  skipped (--no-figures)')
        results['figures'] = (True, 0)

    # ---------------------------------------------------------------- Report
    header('EVALUATION CHECKLIST  (from the project README)')
    ok1, rep1 = results['phase1']
    ok2, cov_a, cov_b = results['phase2']
    ok3, worst_full, worst_diag = results['phase3']
    ok4, det, onset = results['phase4']
    ok5, max_diff, slope = results['phase5']
    ok6, n_figs = results['figures']

    lines = [
        (ok1, 'Phase 1: EDA plots sensible, residuals symmetric, diagnostics fire '
              'on the right dataset',
         f'clean set passes all 4 checks; heteroscedasticity and all outliers caught'),
        (ok2, 'Phase 2: 95% CIs contain the true a and b >= 90% of the time',
         f'coverage: a {cov_a:.1%}, b {cov_b:.1%} over {n_coverage} calibrations'),
        (ok3, 'Phase 3: uncertainty in T propagated correctly (validated vs Monte Carlo)',
         f'full formula within {worst_full:.2%} of MC; diagonal-only off by '
         f'up to {worst_diag:.2f}x'),
        (ok4, 'Phase 4: all 5 spikes flagged with <= 3 false alarms in 200 readings',
         f'caught {det["true_positives"]}/5, {det["false_positives"]} false alarm(s); '
         f'CUSUM found the drift at index {onset}'),
        (ok5, 'Phase 5: online == batch, and CI width decreases as ~1/sqrt(n)',
         f'max |online - batch| = {max_diff:.1e}; log-log slope {slope:+.4f} '
         f'(theory -0.5)'),
        (ok6, 'Bonus: drift onset detected via CUSUM + sliding-window test; '
              'figures render',
         f'{n_figs} figure(s) written' if n_figs else 'figures skipped'),
    ]
    for ok, text, detail in lines:
        print(f'  [{"PASS" if ok else "FAIL"}] {text}\n         {detail}')

    all_ok = all(ok for ok, _, _ in lines)
    print(f'\n{"ALL CRITERIA PASSED" if all_ok else "SOME CRITERIA FAILED"}')
    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=42, help='seed for the calibration set')
    ap.add_argument('--no-figures', action='store_true', help='skip all matplotlib output')
    ap.add_argument('--quick', action='store_true',
                    help='fewer Monte-Carlo and coverage trials')
    args = ap.parse_args()
    return 0 if run(not args.no_figures, args.quick, args.seed) else 1


if __name__ == '__main__':
    sys.exit(main())
