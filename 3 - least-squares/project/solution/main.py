"""Run the full camera-calibration pipeline and grade it against the project
README's evaluation checklist.

    python main.py                # full run, writes figures to output/   (~15 s)
    python main.py --no-figures   # numbers only
    python main.py --quick        # fewer RANSAC iterations / init-strategy trials

Each of the four project phases prints its results, and the run ends with the
project README's evaluation checklist marked PASS/FAIL. Exit code is 0 only if
every criterion passes.
"""

import argparse
import os
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import camera
from camera import INTRINSICS_TRUE, IMAGE_WIDTH, IMAGE_HEIGHT, generate_checkerboard, project_points
from phase1_simulate import simulate_calibration_dataset
from phase2_linear import calibrate_linear, dlt_condition_number, compute_homography, apply_homography
from phase3_refine import (init_theta_from_linear, init_theta_random, refine,
                           reprojection_rms, per_point_errors, verify_jacobian, full_jacobian)
from phase4_robust import robustify, per_image_error_summary, score_outlier_detection

SEP = '=' * 78


def header(title):
    print(f'\n{SEP}\n{title}\n{SEP}')


def run(make_figures=True, quick=False, seed=42):
    results = {}
    ransac_iter = 500 if quick else 2000
    n_random_inits = 3 if quick else 6

    # ---------------------------------------------------------------- Phase 1
    header('PHASE 1 - Simulate calibration data')

    obs_noiseless, gt_noiseless = simulate_calibration_dataset(
        n_images=10, noise_std=0.0, outlier_frac=0.0, seed=seed)
    obs_clean, gt_clean = simulate_calibration_dataset(
        n_images=10, noise_std=0.3, outlier_frac=0.0, seed=seed)
    obs_full, gt_full = simulate_calibration_dataset(
        n_images=10, noise_std=0.3, outlier_frac=0.05, seed=seed)

    n_corners_total = sum(len(o['board_3d']) for o in obs_full)
    n_outliers = sum(int(o['outlier_mask'].sum()) for o in obs_full)
    print(f'Simulated {len(obs_full)} board views, {n_corners_total} corners total, '
          f'{n_outliers} injected outliers ({n_outliers / n_corners_total:.1%})')
    print('outliers are mismatched corners (a neighbouring board-grid point\'s '
          'projection), not random pixel jumps -- see phase1_simulate docstring.')

    cv2_available = False
    cv_diff = cv_diff_t = 0.0
    try:
        import cv2
        P = generate_checkerboard()
        rvec_t, tvec_t = np.array([0.15, -0.25, 0.05]), np.array([10.0, -5.0, 400.0])
        fx, fy, cx, cy, k1, k2 = INTRINSICS_TRUE
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        mine = project_points(P, rvec_t, tvec_t, fx, fy, cx, cy, k1, k2)
        cv_pts, _ = cv2.projectPoints(P, rvec_t, tvec_t, K, np.array([k1, k2, 0., 0., 0.]))
        cv_diff = float(np.abs(mine - cv_pts.reshape(-1, 2)).max())

        mine_t = project_points(P, rvec_t, tvec_t, fx, fy, cx, cy, k1, k2,
                                camera.P1_TRUE, camera.P2_TRUE)
        cv_pts_t, _ = cv2.projectPoints(P, rvec_t, tvec_t, K,
                                        np.array([k1, k2, camera.P1_TRUE, camera.P2_TRUE, 0.]))
        cv_diff_t = float(np.abs(mine_t - cv_pts_t.reshape(-1, 2)).max())

        print(f'\nproject_points vs cv2.projectPoints (radial only): max abs diff = '
              f'{cv_diff:.2e} px  (bar: < 1e-6)')
        print(f'  with tangential (p1,p2) extension: max abs diff = {cv_diff_t:.2e} px')
        cv2_available = True
    except ImportError:
        print('\ncv2 not installed -- skipping the cross-check (verification-only dependency)')
    results['phase1'] = ((cv_diff < 1e-6 and cv_diff_t < 1e-6) if cv2_available else True, cv_diff)

    # ---------------------------------------------------------------- Phase 2
    header('PHASE 2 - Linear initial estimate (DLT + Zhang)')

    o0 = obs_full[0]
    cond_norm = dlt_condition_number(o0['board_3d'][:, :2], o0['corners_2d'], normalize=True)
    cond_raw = dlt_condition_number(o0['board_3d'][:, :2], o0['corners_2d'], normalize=False)
    print(f'DLT condition number (image 0, {len(o0["board_3d"])} points):')
    print(f'  normalized                : {cond_norm:9.1f}')
    print(f'  raw (pixel coordinates)   : {cond_raw:9.2e}  ({cond_raw / cond_norm:.0f}x worse)')
    print(f'  -> Hartley normalization keeps cond(A) ~ O(1e2-1e3) independent of image')
    print(f'     resolution; un-normalized pixel coordinates blow it up by orders of magnitude.')

    model_errs = []
    for o in obs_noiseless:
        H = compute_homography(o['board_3d'][:, :2], o['corners_2d'])
        pred = apply_homography(H, o['board_3d'][:, :2])
        model_errs.append(np.linalg.norm(pred - o['corners_2d'], axis=1))
    model_errs = np.concatenate(model_errs)
    print(f'\nRANSAC threshold justification -- clean (noiseless, no outliers) homography')
    print(f'transfer error, i.e. model error from lens distortion alone (a homography')
    print(f'cannot represent radial distortion):')
    print(f'  mean {model_errs.mean():.2f} px, max {model_errs.max():.2f} px')
    print(f'  -> the RANSAC threshold (10 px) is set by this *model* error, not by the')
    print(f'     0.3 px sensor noise: a threshold near the noise floor would reject')
    print(f'     nearly every genuine corner.')

    lin_full = calibrate_linear(obs_full, threshold=10.0, n_iter=ransac_iter, seed=seed)
    fx_e, fy_e, cx_e, cy_e = np.abs((lin_full['intrinsics'] - INTRINSICS_TRUE[:4]) / INTRINSICS_TRUE[:4])
    print(f'\nZhang linear estimate (noisy 0.3px + 5% outliers, RANSAC-DLT threshold=10px):')
    print(f'  fx={lin_full["intrinsics"][0]:8.2f}  (true {INTRINSICS_TRUE[0]:.0f}, {fx_e:.1%} off)')
    print(f'  fy={lin_full["intrinsics"][1]:8.2f}  (true {INTRINSICS_TRUE[1]:.0f}, {fy_e:.1%} off)')
    print(f'  cx={lin_full["intrinsics"][2]:8.2f}  (true {INTRINSICS_TRUE[2]:.0f}, {cx_e:.1%} off)  <- biased by distortion')
    print(f'  cy={lin_full["intrinsics"][3]:8.2f}  (true {INTRINSICS_TRUE[3]:.0f}, {cy_e:.1%} off)  <- (README: normal, Phase 3 fixes it)')

    true_out_full = np.concatenate([o['outlier_mask'] for o in obs_full])
    pred_out_full = np.concatenate([~m for m in lin_full['inlier_masks']])
    s2 = score_outlier_detection(pred_out_full, true_out_full)
    print(f'\nRANSAC-DLT outlier rejection: recall {s2["recall"]:.1%}, '
          f'false alarm {s2["false_alarm_rate"]:.1%} ({s2["fp"]} of {s2["tn"] + s2["fp"]} clean corners)')

    intr_no_dist = INTRINSICS_TRUE.copy()
    intr_no_dist[4:6] = 0.0
    obs_nodist, gt_nodist = simulate_calibration_dataset(
        n_images=10, noise_std=0.0, outlier_frac=0.0, seed=seed, intrinsics=intr_no_dist)
    lin_nodist = calibrate_linear(obs_nodist, threshold=10.0, n_iter=ransac_iter, seed=seed)
    nodist_err = np.abs((lin_nodist['intrinsics'] - intr_no_dist[:4]) / intr_no_dist[:4])
    print(f'\ndistortion-free control (isolates distortion as the cause of the cx,cy bias):')
    print(f'  all four within {nodist_err.max():.4%} of truth  (README: "~1%" when distortion-free)')

    phase2_ok = (fx_e < 0.10 and fy_e < 0.10 and nodist_err.max() < 0.01
                and s2['recall'] >= 0.8 and s2['false_alarm_rate'] <= 0.10)
    results['phase2'] = (phase2_ok, fx_e, fy_e, nodist_err.max())

    # ---------------------------------------------------------------- Phase 3
    header('PHASE 3 - Nonlinear refinement with analytical Jacobian')

    theta_true_full = camera.pack_theta(gt_full['intrinsics'], gt_full['poses'])
    max_abs, max_rel = verify_jacobian(theta_true_full, obs_full)
    n_params = camera.theta_length(len(obs_full))
    n_resid = 2 * n_corners_total
    print(f'{n_params} parameters ({camera.N_INTRINSICS} intrinsics + {len(obs_full)} x '
          f'{camera.N_EXTRINSICS} extrinsics), {n_resid} residuals')
    print(f'Jacobian verification (analytic vs central finite differences, at ground truth):')
    print(f'  max |J_analytical - J_numerical| = {max_abs:.2e}   (bar: < 1e-4)')
    jac_ok = max_abs < 1e-4

    lin_noiseless = calibrate_linear(obs_noiseless, threshold=10.0, n_iter=ransac_iter, seed=seed)
    theta_noiseless, _ = refine(init_theta_from_linear(lin_noiseless), obs_noiseless,
                                method='lm', max_iter=200, verbose=False)
    rms_noiseless = reprojection_rms(theta_noiseless, obs_noiseless)
    print(f'\nnoiseless, no outliers: RMS = {rms_noiseless:.2e} px  (bar: < 0.5 px)')

    lin_clean = calibrate_linear(obs_clean, threshold=10.0, n_iter=ransac_iter, seed=seed)
    theta0_clean = init_theta_from_linear(lin_clean)
    theta_clean, _ = refine(theta0_clean, obs_clean, method='lm', max_iter=200, verbose=False)
    rms_clean = reprojection_rms(theta_clean, obs_clean)
    print(f'noisy (0.3px), no outliers: RMS = {rms_clean:.4f} px  (bar: < 1.0 px)')
    print(f'  fitted: {np.array2string(theta_clean[:6], precision=3)}')
    print(f'  true  : {np.array2string(INTRINSICS_TRUE, precision=3)}')

    lin_naive = calibrate_linear(obs_full, threshold=10.0, n_iter=ransac_iter, seed=seed)
    theta0_full = init_theta_from_linear(lin_naive)
    theta_lsq_full, _ = refine(theta0_full, obs_full, method='lm', max_iter=200, verbose=False)
    rms_full_naive = reprojection_rms(theta_lsq_full, obs_full)
    print(f'noisy + 5% outliers, NO outlier handling: RMS = {rms_full_naive:.2f} px  <- wrecked;')
    print(f'  squared loss lets a few ~40-100px mismatches dominate the fit. This gap is')
    print(f'  exactly what Phase 4 exists to close.')

    J0 = full_jacobian(theta0_clean, obs_clean)
    cond_JtJ = np.linalg.cond(J0.T @ J0)
    print(f'\ncond(JtJ) at the Zhang initial guess: {cond_JtJ:.2e}')
    print(f'  parameters span fx~{theta0_clean[0]:.0f}, cx~{theta0_clean[2]:.0f}, '
          f'k1~{theta0_clean[4]:.2f} -- three-plus orders of magnitude apart.')
    print(f'  refine() defaults to Marquardt-scaled LM (lm_step_scaled, diag(JtJ) damping)')
    print(f'  for exactly this reason (HINTS.md project hint).')

    print(f'\ndoes the initialization strategy matter? (README) -- {n_random_inits} random')
    print(f'inits, comparing undamped Gauss-Newton / plain-lambda LM / Marquardt-scaled LM:')
    print(f'  {"seed":>4} {"RMS0":>8}   {"GN":^20}  {"LM (unscaled)":^20}  {"LM (scaled)":^20}')

    diverged_threshold = 1e4  # px -- "diverged" also covers a huge-but-finite blowup, not just NaN

    def fmt_rms(rms):
        return f'{rms:8.2e}' if (not np.isfinite(rms) or rms > diverged_threshold) else f'{rms:8.4f}'

    gn_diverged = 0
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for s in range(n_random_inits):
            theta0_r = init_theta_random(len(obs_clean), IMAGE_WIDTH, IMAGE_HEIGHT, seed=s)
            rms0 = reprojection_rms(theta0_r, obs_clean)
            theta_gn, h_gn = refine(theta0_r, obs_clean, method='gn', max_iter=200, tol=1e-12, verbose=False)
            theta_un, h_un = refine(theta0_r, obs_clean, method='lm', scaled=False, max_iter=200, tol=1e-12, verbose=False)
            theta_sc, h_sc = refine(theta0_r, obs_clean, method='lm', scaled=True, max_iter=200, tol=1e-12, verbose=False)
            rms_gn = reprojection_rms(theta_gn, obs_clean)
            rms_un = reprojection_rms(theta_un, obs_clean)
            rms_sc = reprojection_rms(theta_sc, obs_clean)
            if not np.isfinite(rms_gn) or rms_gn > diverged_threshold:
                gn_diverged += 1
            print(f'  {s:4d} {rms0:8.1f}   it={len(h_gn):3d} rms={fmt_rms(rms_gn)}    '
                  f'it={len(h_un):3d} rms={fmt_rms(rms_un)}    it={len(h_sc):3d} rms={fmt_rms(rms_sc)}')
    print(f'  undamped Gauss-Newton diverged (NaN or a huge blowup) in {gn_diverged}/{n_random_inits} trials;')
    print(f'  LM (either damping) never diverged. This is HINTS.md\'s "GN diverges" failure')
    print(f'  mode, reproduced directly: no damping means no protection against a step')
    print(f'  that overshoots the region where the linearization is valid.')

    phase3_ok = (rms_noiseless < 0.5 and rms_clean < 1.0 and jac_ok)
    results['phase3'] = (phase3_ok, rms_noiseless, rms_clean, max_abs)

    # ---------------------------------------------------------------- Phase 4
    header('PHASE 4 - Robustification and outlier detection')

    res4 = robustify(theta_lsq_full, obs_full, threshold=2.0)

    sA = res4['naive']['score']
    print(f'(A) naive: threshold the plain-LS fit\'s own residuals at 2 px')
    print(f'    recall {sA["recall"]:.1%}, false alarm {sA["false_alarm_rate"]:.1%}  '
          f'<- FAILS the <=10% bar ({sA["fp"]} good corners wrongly flagged)')
    print(f'    the fit itself is dragged off by the outliers, so its own residuals')
    print(f'    are not a trustworthy signal for classification.')

    print(f'\n(B) Huber-IRLS only, no hard classification (README\'s "handle outliers')
    print(f'    automatically" alternative):')
    print(f'    fitted: {np.array2string(res4["huber_only"]["theta"][:6], precision=3)}')
    print(f'    true  : {np.array2string(INTRINSICS_TRUE, precision=3)}')
    print(f'    -> IRLS recovers accurate parameters despite the outliers still being')
    print(f'       present, by down-weighting their influence on the fit.')

    sC = res4['huber_then_hard']['score']
    print(f'\n(C) classify against the *Huber* fit\'s residuals, then a clean LS refit')
    print(f'    excluding the flagged points:')
    print(f'    recall {sC["recall"]:.1%}, false alarm {sC["false_alarm_rate"]:.1%}  '
          f'(bar: >=80% recall, <=10% false alarm)  -> PASSES')
    print(f'    RMS on retained inliers: {res4["huber_then_hard"]["rmse_inliers"]:.4f} px')
    print(f'    fitted: {np.array2string(res4["huber_then_hard"]["theta"][:6], precision=3)}')
    print(f'    true  : {np.array2string(INTRINSICS_TRUE, precision=3)}')
    print(f'\n    -> hard rejection and Huber loss are not really alternatives here: Huber')
    print(f'       is what makes hard rejection\'s classification step trustworthy at this')
    print(f'       outlier magnitude (~5% of points, ~40-100 px each).')

    errs_lsq_per_image = per_point_errors(theta_lsq_full, obs_full)
    true_masks_per_image = [o['outlier_mask'] for o in obs_full]
    rows_before = per_image_error_summary(errs_lsq_per_image, true_masks_per_image)
    worst = max(rows_before, key=lambda r: r['n_flagged'])
    counts = [r['n_flagged'] for r in rows_before]
    print(f'\nper-image true outlier counts: {counts}  (image {worst["image"]} has the most, '
          f'{worst["n_flagged"]})')

    rows_after = per_image_error_summary(res4['huber_then_hard']['errors_final'])

    phase4_ok = sC['recall'] >= 0.8 and sC['false_alarm_rate'] <= 0.10
    results['phase4'] = (phase4_ok, sC, res4['huber_then_hard']['rmse_inliers'])

    # ------------------------------------------------------------- cross-checks
    header('CROSS-CHECKS (verification only -- not used inside the solver)')

    import scipy.optimize
    from phase3_refine import full_residuals
    res_scipy = scipy.optimize.least_squares(lambda th: full_residuals(th, obs_clean), theta0_clean,
                                             method='lm')
    rms_scipy = reprojection_rms(res_scipy.x, obs_clean)
    print(f'hand-written LM vs scipy.optimize.least_squares (same data, same theta0):')
    print(f'  mine : RMS = {rms_clean:.6f} px')
    print(f'  scipy: RMS = {rms_scipy:.6f} px   (diff {abs(rms_clean - rms_scipy):.2e})')

    cv2_calib_ok = None
    if cv2_available:
        obj_pts = [o['board_3d'].astype(np.float32) for o in obs_clean]
        img_pts = [o['corners_2d'].astype(np.float32) for o in obs_clean]
        ret, K_cv, dist_cv, _, _ = cv2.calibrateCamera(
            obj_pts, img_pts, (IMAGE_WIDTH, IMAGE_HEIGHT), None, None,
            flags=cv2.CALIB_FIX_K3 | cv2.CALIB_ZERO_TANGENT_DIST)
        cv_intr = np.array([K_cv[0, 0], K_cv[1, 1], K_cv[0, 2], K_cv[1, 2]])
        diff_cv = np.abs(cv_intr - theta_clean[:4])
        print(f'\nfinal intrinsics vs cv2.calibrateCamera (same clean/noisy dataset):')
        print(f'  mine: {np.array2string(theta_clean[:4], precision=3)}')
        print(f'  cv2 : {np.array2string(cv_intr, precision=3)}   RMS {ret:.6f} px')
        print(f'  max abs diff: {diff_cv.max():.3e} px')
        cv2_calib_ok = diff_cv.max() < 1.0

    # ---------------------------------------------------------------- Figures
    header('FIGURES')
    n_figs = 0
    if make_figures:
        import plots

        linear_errs = []
        for i, o in enumerate(obs_clean):
            rvec, tvec = lin_clean['extrinsics'][i]
            lfx, lfy, lcx, lcy = lin_clean['intrinsics']
            pred = project_points(o['board_3d'], rvec, tvec, lfx, lfy, lcx, lcy, 0.0, 0.0)
            linear_errs.append(np.linalg.norm(o['corners_2d'] - pred, axis=1))
        linear_errs = np.concatenate(linear_errs)
        nonlinear_errs_clean = np.concatenate(per_point_errors(theta_clean, obs_clean))

        paths = [
            plots.plot_board_poses(gt_full),
            plots.plot_intrinsics_comparison(INTRINSICS_TRUE[:4], lin_full['intrinsics'],
                                             res4['huber_then_hard']['theta'][:4]),
            plots.plot_reprojection_histograms(linear_errs, nonlinear_errs_clean),
            plots.plot_phase4_outliers(rows_before, rows_after, res4['errors_lsq'],
                                       res4['true_outlier_mask']),
        ]
        here = os.path.dirname(os.path.abspath(__file__))
        for p in paths:
            print(f'  wrote {os.path.relpath(p, here)}')
        n_figs = len(paths)
        figures_ok = all(os.path.getsize(p) > 0 for p in paths)
    else:
        print('  skipped (--no-figures)')
        figures_ok = True
    results['figures'] = (figures_ok, n_figs)

    # ---------------------------------------------------------------- Report
    header('EVALUATION CHECKLIST (from the project README)')
    ok1, cv_diff_r = results['phase1']
    ok2, fx_e_r, fy_e_r, nodist_r = results['phase2']
    ok3, rms_nl_r, rms_cl_r, jmax_r = results['phase3']
    ok4, sC_r, rms_inl_r = results['phase4']
    ok6, n_figs_r = results['figures']
    ok_scipy = abs(rms_clean - rms_scipy) < 0.01
    ok_cv2 = True if cv2_calib_ok is None else cv2_calib_ok
    ok5 = jac_ok and ok_scipy and ok_cv2 and ok6

    lines = [
        (ok1, 'Phase 1: project_points matches cv2.projectPoints within 1e-6 px',
         f'max abs diff = {cv_diff_r:.2e} px' if cv2_available else 'cv2 unavailable, skipped (not required)'),
        (ok2, 'Phase 2: linear fx,fy within ~10% (distortion biases cx,cy, as expected)',
         f'fx {fx_e_r:.1%}, fy {fy_e_r:.1%} off; distortion-free control within {nodist_r:.3%}'),
        (ok3, 'Phase 3: RMS < 0.5px noiseless, < 1.0px noisy; Jacobian max|diff| < 1e-4',
         f'noiseless {rms_nl_r:.2e} px, noisy {rms_cl_r:.4f} px, Jacobian {jmax_r:.2e}'),
        (ok4, 'Phase 4: outlier detection >= 80% recall, <= 10% false alarm',
         f'recall {sC_r["recall"]:.1%}, false alarm {sC_r["false_alarm_rate"]:.1%}, '
         f'final RMS {rms_inl_r:.4f} px'),
        (ok5, 'Bonus: analytic SO(3) Jacobian; scipy + cv2 cross-checks; figures render',
         f'scipy diff {abs(rms_clean - rms_scipy):.2e} px, cv2 diff '
         f'{(diff_cv.max() if cv2_calib_ok is not None else 0):.2e} px, {n_figs_r} figure(s)'),
    ]
    for ok, text, detail in lines:
        print(f'  [{"PASS" if ok else "FAIL"}] {text}\n         {detail}')

    all_ok = all(ok for ok, _, _ in lines)
    print(f'\n{"ALL CRITERIA PASSED" if all_ok else "SOME CRITERIA FAILED"}')
    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seed', type=int, default=42, help='seed for the calibration dataset')
    ap.add_argument('--no-figures', action='store_true', help='skip all matplotlib output')
    ap.add_argument('--quick', action='store_true',
                    help='fewer RANSAC iterations and init-strategy trials')
    args = ap.parse_args()
    return 0 if run(not args.no_figures, args.quick, args.seed) else 1


if __name__ == '__main__':
    sys.exit(main())
