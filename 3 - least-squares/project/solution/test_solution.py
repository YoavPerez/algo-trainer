"""Tests for the camera-calibration pipeline.

    python test_solution.py     # standalone, no pytest needed
    pytest test_solution.py     # also works

These check the *math*, not just that the code runs: the analytic Jacobian against
finite differences, Zhang's method and the DLT against synthetic ground truth built
independently of the code under test, the solvers' convergence and sign
conventions, and the outlier-detection pipeline's precision/recall against a known
injected mask.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import camera
from camera import (hat, rotation_matrix, left_jacobian, project_points,
                    generate_checkerboard, pack_theta, unpack_theta, extrinsics_offset,
                    theta_length, INTRINSICS_TRUE, IMAGE_WIDTH, IMAGE_HEIGHT,
                    N_INTRINSICS, N_EXTRINSICS)
import solvers
from solvers import (gauss_newton, levenberg_marquardt, lm_step, lm_step_scaled,
                     huber_weights, robust_scale, huber_delta, jacobian_numerical,
                     ransac_n_iterations, covariance, irls)
import phase1_simulate as p1
from phase1_simulate import simulate_calibration_dataset, true_pose, BOARD_3D
import phase2_linear as p2
from phase2_linear import (normalize_points, compute_homography, apply_homography,
                           ransac_homography, zhang_intrinsics, extrinsics_from_homography,
                           calibrate_linear, dlt_condition_number)
import phase3_refine as p3
from phase3_refine import (full_residuals, full_jacobian, verify_jacobian, refine,
                           reprojection_rms, per_point_errors, init_theta_from_linear,
                           init_theta_random)
import phase4_robust as p4
from phase4_robust import (classify_outliers, classify_outliers_adaptive,
                           score_outlier_detection, per_image_error_summary, robustify)

RNG = np.random.default_rng(0)


# ------------------------------------------------------------- shared fixtures

def _small_dataset(noise_std=0.3, outlier_frac=0.05, seed=0, n_images=10):
    return simulate_calibration_dataset(n_images=n_images, noise_std=noise_std,
                                        outlier_frac=outlier_frac, seed=seed)


_OBS_CLEAN, _GT_CLEAN = _small_dataset(noise_std=0.0, outlier_frac=0.0, seed=1)
_OBS_NOISY, _GT_NOISY = _small_dataset(noise_std=0.3, outlier_frac=0.0, seed=1)
_OBS_FULL, _GT_FULL = _small_dataset(noise_std=0.3, outlier_frac=0.05, seed=1)


# =========================================================================== camera

def test_hat_matches_cross_product():
    v = RNG.normal(size=3)
    x = RNG.normal(size=3)
    assert np.allclose(hat(v) @ x, np.cross(v, x), atol=1e-12)


def test_rotation_matrix_is_orthogonal():
    for _ in range(10):
        rvec = RNG.normal(size=3) * RNG.uniform(0.01, 2.5)
        R = rotation_matrix(rvec)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        assert abs(np.linalg.det(R) - 1.0) < 1e-10


def test_rotation_matrix_zero_is_identity():
    assert np.allclose(rotation_matrix(np.zeros(3)), np.eye(3))
    assert np.allclose(rotation_matrix(np.full(3, 1e-12)), np.eye(3), atol=1e-9)


def test_rotation_matrix_known_90deg_about_z():
    rvec = np.array([0.0, 0.0, np.pi / 2])
    R = rotation_matrix(rvec)
    # 90deg about z: x-axis -> y-axis, y-axis -> -x-axis
    assert np.allclose(R @ [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], atol=1e-10)
    assert np.allclose(R @ [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], atol=1e-10)


def test_rotation_vector_inverts_rotation_matrix():
    for _ in range(10):
        rvec = RNG.normal(size=3)
        rvec = rvec / np.linalg.norm(rvec) * RNG.uniform(0.05, 3.0)
        R = rotation_matrix(rvec)
        rvec_back = camera.rotation_vector(R)
        assert np.allclose(rotation_matrix(rvec_back), R, atol=1e-8)


def test_left_jacobian_small_angle_limit():
    Jl = left_jacobian(np.full(3, 1e-9))
    assert np.allclose(Jl, np.eye(3), atol=1e-6)


def test_left_jacobian_matches_rotation_derivative():
    """The identity full_jacobian's derivation rests on:
    d(R(phi) p)/d(phi) = -hat(R(phi) p) @ left_jacobian(phi). Check it directly
    against central finite differences of rotation_matrix -- independent of
    anything in phase3_refine.
    """
    rvec = np.array([0.3, -0.5, 0.2])
    p = np.array([1.3, -0.7, 2.1])
    eps = 1e-6
    analytic = -hat(rotation_matrix(rvec) @ p) @ left_jacobian(rvec)
    numeric = np.zeros((3, 3))
    for j in range(3):
        step = np.zeros(3)
        step[j] = eps
        f_plus = rotation_matrix(rvec + step) @ p
        f_minus = rotation_matrix(rvec - step) @ p
        numeric[:, j] = (f_plus - f_minus) / (2 * eps)
    assert np.allclose(analytic, numeric, atol=1e-5)


def test_project_points_zero_distortion_is_pinhole():
    P = np.array([[10.0, -5.0, 200.0], [0.0, 0.0, 100.0]])
    fx, fy, cx, cy = 800.0, 810.0, 320.0, 240.0
    pred = project_points(P, np.zeros(3), np.zeros(3), fx, fy, cx, cy, 0.0, 0.0)
    expected = np.array([[fx * P[0, 0] / P[0, 2] + cx, fy * P[0, 1] / P[0, 2] + cy],
                         [cx, cy]])
    assert np.allclose(pred, expected, atol=1e-10)


def test_project_points_tangential_defaults_to_zero_effect():
    P = generate_checkerboard()[:5]
    rvec, tvec = np.array([0.1, 0.2, -0.1]), np.array([5.0, -3.0, 300.0])
    a = project_points(P, rvec, tvec, 800, 810, 320, 240, -0.2, 0.05)
    b = project_points(P, rvec, tvec, 800, 810, 320, 240, -0.2, 0.05, 0.0, 0.0)
    assert np.allclose(a, b)


def test_generate_checkerboard_shape_and_spacing():
    board = generate_checkerboard(rows=6, cols=7, square_size=25.0)
    assert board.shape == (42, 3)
    assert np.allclose(board[:, 2], 0.0)
    assert np.isclose(board[:, 0].max(), 6 * 25.0)
    assert np.isclose(board[:, 1].max(), 5 * 25.0)


def test_pack_unpack_theta_roundtrip():
    intr = np.array([800.0, 810.0, 320.0, 240.0, -0.28, 0.09])
    ext = [(RNG.normal(size=3), RNG.normal(size=3) * 100) for _ in range(4)]
    theta = pack_theta(intr, ext)
    assert theta.shape == (theta_length(4),)
    intr2, ext2 = unpack_theta(theta, 4)
    assert np.allclose(intr, intr2)
    for (r1, t1), (r2, t2) in zip(ext, ext2):
        assert np.allclose(r1, r2) and np.allclose(t1, t2)


def test_extrinsics_offset_matches_layout():
    assert extrinsics_offset(0) == N_INTRINSICS
    assert extrinsics_offset(1) == N_INTRINSICS + N_EXTRINSICS
    assert extrinsics_offset(3) == N_INTRINSICS + 3 * N_EXTRINSICS


# ========================================================================== solvers

def test_gauss_newton_recovers_exponential_fit():
    """The FINAL_ASSESSMENT Gate 2 problem, exact parameterization: y = a*exp(b*t)."""
    t = np.linspace(0, 2, 50)
    rng = np.random.default_rng(0)
    y = 2.0 * np.exp(-1.3 * t) + rng.normal(0, 0.01, 50)

    def residual_fn(theta):
        a, b = theta
        return y - a * np.exp(b * t)

    def jacobian_fn(theta):
        a, b = theta
        e = np.exp(b * t)
        return np.column_stack([-e, -a * t * e])

    theta, hist = gauss_newton(residual_fn, jacobian_fn, np.array([1.0, -0.5]), verbose=False)
    assert np.allclose(theta, [2.0, -1.3], atol=0.05)
    costs = [c for c, _ in hist]
    assert all(c2 <= c1 + 1e-9 for c1, c2 in zip(costs, costs[1:])), 'cost must decrease monotonically'


def test_levenberg_marquardt_recovers_exponential_fit():
    t = np.linspace(0, 2, 50)
    rng = np.random.default_rng(0)
    y = 2.0 * np.exp(-1.3 * t) + rng.normal(0, 0.01, 50)

    def residual_fn(theta):
        a, b = theta
        return y - a * np.exp(b * t)

    def jacobian_fn(theta):
        a, b = theta
        e = np.exp(b * t)
        return np.column_stack([-e, -a * t * e])

    theta, _ = levenberg_marquardt(residual_fn, jacobian_fn, np.array([1.0, -0.5]), verbose=False)
    assert np.allclose(theta, [2.0, -1.3], atol=0.05)


def test_lm_step_formulas():
    J = np.array([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    r = np.array([1.0, -2.0, 0.5])
    lam = 0.1
    JtJ, Jtr = J.T @ J, J.T @ r
    expected_plain = np.linalg.solve(JtJ + lam * np.eye(2), -Jtr)
    expected_scaled = np.linalg.solve(JtJ + lam * np.diag(np.diag(JtJ)), -Jtr)
    assert np.allclose(lm_step(J, r, lam), expected_plain)
    assert np.allclose(lm_step_scaled(J, r, lam), expected_scaled)


def test_lm_never_accepts_a_worse_step():
    """The classic bug HINTS.md warns about: keeping a rejected step."""
    t = np.linspace(0, 2, 50)
    y = 2.0 * np.exp(-1.3 * t)

    def residual_fn(theta):
        A, k = theta
        return y - A * np.exp(-k * t)

    def jacobian_fn(theta):
        A, k = theta
        e = np.exp(-k * t)
        return np.column_stack([-e, A * t * e])

    _, hist = levenberg_marquardt(residual_fn, jacobian_fn, np.array([5.0, 3.0]),
                                  max_iter=60, verbose=False)
    costs = [h['cost'] for h in hist]
    assert all(c2 <= c1 + 1e-12 for c1, c2 in zip(costs, costs[1:])), \
        'LM cost must be non-increasing regardless of accept/reject'


def test_huber_weights():
    r = np.array([0.5, 1.0, 3.0, -5.0])
    delta = 1.0
    w = huber_weights(r, delta)
    assert np.isclose(w[0], 1.0) and np.isclose(w[1], 1.0)
    assert np.isclose(w[2], delta / 3.0, atol=1e-6)
    assert np.isclose(w[3], delta / 5.0, atol=1e-6)


def test_robust_scale_matches_mad_formula():
    r = np.array([1.0, 2.0, 2.0, 3.0, 100.0])  # one gross outlier
    mad = np.median(np.abs(r - np.median(r)))
    assert np.isclose(robust_scale(r), 1.4826 * mad)
    assert huber_delta(r) == 1.345 * robust_scale(r)


def test_jacobian_numerical_matches_linear_residual_exactly():
    A = RNG.normal(size=(20, 4))
    b = RNG.normal(size=20)

    def residual_fn(theta):
        return A @ theta - b

    theta0 = RNG.normal(size=4)
    J = jacobian_numerical(residual_fn, theta0, eps=1e-6)
    assert np.allclose(J, A, atol=1e-4)


def test_ransac_n_iterations_matches_self_test_worked_example():
    """SELF_TEST.md Q7: p=0.99, w=0.5, n=8 -> N ~ 1177."""
    N = ransac_n_iterations(epsilon=0.5, s=8, p=0.99)
    assert 1100 <= N <= 1250


def test_covariance_sigma2_formula():
    J = RNG.normal(size=(30, 4))
    r = RNG.normal(size=30) * 0.5
    cov, sigma2 = covariance(J, r)
    assert np.isclose(sigma2, np.dot(r, r) / (30 - 4))
    assert np.allclose(cov, sigma2 * np.linalg.inv(J.T @ J))


def test_irls_downweights_outliers_in_linear_fit():
    x = np.linspace(0, 10, 40)
    rng = np.random.default_rng(2)
    y = 2.0 * x + 1.0 + rng.normal(0, 0.1, 40)
    y[0] += 30.0  # one gross outlier
    y[1] -= 25.0

    X = np.column_stack([x, np.ones_like(x)])

    def residual_fn(theta):
        return y - X @ theta

    def jacobian_fn(theta):
        return -X

    theta0, *_ = np.linalg.lstsq(X, y, rcond=None)
    theta_robust, _ = irls(residual_fn, jacobian_fn, theta0, max_iter=30)
    assert np.allclose(theta_robust, [2.0, 1.0], atol=0.2)


def test_gauss_newton_stops_early_on_divergence():
    """A residual/jacobian pair engineered to blow up in one step -- gauss_newton
    must not burn the full max_iter once cost goes non-finite (see solvers.py's
    'undamped GN has no protection' comment)."""

    def residual_fn(theta):
        x = theta[0]
        if abs(x) > 1e150:
            return np.array([np.inf])
        return np.array([x ** 3])

    def jacobian_fn(theta):
        x = theta[0]
        return np.array([[3 * x ** 2 if abs(x) < 1e150 else np.inf]])

    theta, hist = gauss_newton(residual_fn, jacobian_fn, np.array([10.0]),
                               max_iter=500, verbose=False)
    assert len(hist) < 500, 'should stop well before max_iter once cost is non-finite'


# ==================================================================== phase1_simulate

def test_simulate_shapes_and_counts():
    obs, gt = _OBS_FULL, _GT_FULL
    assert len(obs) == 10
    for o in obs:
        assert o['corners_2d'].shape == (42, 2)
        assert o['board_3d'].shape == (42, 3)
        assert o['outlier_mask'].shape == (42,)
    assert len(gt['poses']) == 10


def test_simulate_noiseless_clean_matches_project_points_exactly():
    obs, gt = _small_dataset(noise_std=0.0, outlier_frac=0.0, seed=5)
    for i, o in enumerate(obs):
        rvec, tvec = gt['poses'][i]
        expected = project_points(o['board_3d'], rvec, tvec, *gt['intrinsics'])
        assert np.allclose(o['corners_2d'], expected, atol=1e-10)


def test_simulate_all_corners_within_frame():
    for o in _OBS_FULL:
        assert np.all(o['corners_2d'][:, 0] >= -5) and np.all(o['corners_2d'][:, 0] <= IMAGE_WIDTH + 5)
        assert np.all(o['corners_2d'][:, 1] >= -5) and np.all(o['corners_2d'][:, 1] <= IMAGE_HEIGHT + 5)


def test_simulate_outlier_rate_is_close_to_requested():
    obs, _ = _small_dataset(noise_std=0.3, outlier_frac=0.05, seed=7, n_images=20)
    total = sum(len(o['board_3d']) for o in obs)
    n_out = sum(int(o['outlier_mask'].sum()) for o in obs)
    assert 0.02 < n_out / total < 0.09


def test_simulate_intrinsics_override():
    intr = INTRINSICS_TRUE.copy()
    intr[4:6] = 0.0
    obs, gt = simulate_calibration_dataset(n_images=4, noise_std=0.0, outlier_frac=0.0,
                                           seed=0, intrinsics=intr)
    assert np.allclose(gt['intrinsics'][4:6], 0.0)


# ====================================================================== phase2_linear

def test_normalize_points_centroid_and_scale():
    pts = RNG.normal(size=(20, 2)) * 50 + np.array([300, 200])
    normalized, T = normalize_points(pts)
    assert np.allclose(normalized.mean(axis=0), 0.0, atol=1e-8)
    assert np.isclose(np.mean(np.linalg.norm(normalized, axis=1)), np.sqrt(2.0), atol=1e-8)
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    assert np.allclose((T @ pts_h.T).T[:, :2], normalized, atol=1e-8)


def test_compute_homography_recovers_known_transform():
    rng = np.random.default_rng(3)
    src = rng.uniform(-1, 1, size=(20, 2)) * 100
    H_true = np.array([[1.2, 0.1, 30.0], [-0.05, 0.9, -10.0], [0.0003, -0.0002, 1.0]])
    dst = apply_homography(H_true, src)

    H_est = compute_homography(src, dst)
    dst_est = apply_homography(H_est, src)
    assert np.allclose(dst_est, dst, atol=1e-6)


def test_compute_homography_satisfies_dlt_constraint():
    rng = np.random.default_rng(4)
    src = rng.uniform(-1, 1, size=(10, 2)) * 50
    H_true = np.array([[1.0, 0.2, 10.0], [-0.1, 1.1, 5.0], [0.0001, 0.0002, 1.0]])
    dst = apply_homography(H_true, src)
    H = compute_homography(src, dst)
    # H maps src->dst, so each correspondence's DLT constraint row must vanish on it.
    for (x1, y1), (x2, y2) in zip(src, dst):
        row1 = np.array([-x1, -y1, -1, 0, 0, 0, x2 * x1, x2 * y1, x2])
        row2 = np.array([0, 0, 0, -x1, -y1, -1, y2 * x1, y2 * y1, y2])
        h = H.flatten()
        assert abs(row1 @ h) < 1e-6 * max(1, abs(x2))
        assert abs(row2 @ h) < 1e-6 * max(1, abs(y2))


def test_dlt_condition_number_normalization_helps():
    o = _OBS_FULL[0]
    cond_norm = dlt_condition_number(o['board_3d'][:, :2], o['corners_2d'], normalize=True)
    cond_raw = dlt_condition_number(o['board_3d'][:, :2], o['corners_2d'], normalize=False)
    assert cond_norm < cond_raw / 100


def test_ransac_homography_finds_injected_outliers():
    rng = np.random.default_rng(6)
    src = rng.uniform(-1, 1, size=(40, 2)) * 100
    H_true = np.array([[1.1, 0.0, 5.0], [0.0, 0.9, -3.0], [0.0001, 0.0, 1.0]])
    dst = apply_homography(H_true, src) + rng.normal(0, 0.2, size=(40, 2))
    true_outliers = np.zeros(40, dtype=bool)
    true_outliers[[3, 10, 22]] = True
    dst[true_outliers] += rng.normal(0, 40, size=(3, 2))

    H_est, inliers = ransac_homography(src, dst, threshold=5.0, n_iter=1000, seed=1)
    assert np.array_equal(inliers, ~true_outliers)


def test_zhang_intrinsics_exact_on_noiseless_distortion_free_data():
    intr = INTRINSICS_TRUE.copy()
    intr[4:6] = 0.0
    obs, gt = simulate_calibration_dataset(n_images=6, noise_std=0.0, outlier_frac=0.0,
                                           seed=0, intrinsics=intr)
    Hs = [compute_homography(o['board_3d'][:, :2], o['corners_2d']) for o in obs]
    est = zhang_intrinsics(Hs)
    assert np.allclose(est, intr[:4], atol=1e-4)


def test_extrinsics_from_homography_recovers_pose():
    intr = INTRINSICS_TRUE.copy()
    intr[4:6] = 0.0
    obs, gt = simulate_calibration_dataset(n_images=1, noise_std=0.0, outlier_frac=0.0,
                                           seed=0, intrinsics=intr)
    o = obs[0]
    H = compute_homography(o['board_3d'][:, :2], o['corners_2d'])
    rvec_est, tvec_est = extrinsics_from_homography(H, intr[:4])

    R_est = camera.rotation_matrix(rvec_est)
    assert np.allclose(R_est @ R_est.T, np.eye(3), atol=1e-8)
    assert np.isclose(np.linalg.det(R_est), 1.0, atol=1e-8)

    true_rvec, true_tvec = gt['poses'][0]
    R_true = camera.rotation_matrix(true_rvec)
    assert np.allclose(R_est, R_true, atol=1e-4)
    assert np.allclose(tvec_est, true_tvec, atol=1e-2)


def test_calibrate_linear_end_to_end_recall():
    result = calibrate_linear(_OBS_FULL, threshold=10.0, n_iter=1000, seed=0)
    true_mask = np.concatenate([o['outlier_mask'] for o in _OBS_FULL])
    pred_mask = np.concatenate([~m for m in result['inlier_masks']])
    score = score_outlier_detection(pred_mask, true_mask)
    assert score['recall'] >= 0.8
    assert score['false_alarm_rate'] <= 0.10
    fx_err = abs(result['intrinsics'][0] - INTRINSICS_TRUE[0]) / INTRINSICS_TRUE[0]
    assert fx_err < 0.10


# ====================================================================== phase3_refine

def test_full_residuals_zero_at_ground_truth_noiseless():
    obs, gt = _small_dataset(noise_std=0.0, outlier_frac=0.0, seed=8)
    theta_true = pack_theta(gt['intrinsics'], gt['poses'])
    r = full_residuals(theta_true, obs)
    assert np.max(np.abs(r)) < 1e-8


def test_full_jacobian_matches_finite_differences():
    theta_true = pack_theta(_GT_NOISY['intrinsics'], _GT_NOISY['poses'])
    max_abs, _ = verify_jacobian(theta_true, _OBS_NOISY)
    assert max_abs < 1e-4, f'README Phase 3 bar is 1e-4, got {max_abs:.2e}'


def test_full_jacobian_matches_finite_differences_away_from_truth():
    """The Jacobian must be right during optimization too, not just at the answer."""
    theta_true = pack_theta(_GT_NOISY['intrinsics'], _GT_NOISY['poses'])
    rng = np.random.default_rng(9)
    theta_pert = theta_true + rng.normal(0, 0.02, size=theta_true.shape) * np.maximum(1, np.abs(theta_true))
    max_abs, _ = verify_jacobian(theta_pert, _OBS_NOISY)
    assert max_abs < 1e-4


def test_full_jacobian_extrinsics_block_diagonal():
    """Column block for image i must be all-zero in rows belonging to image j != i."""
    obs = _OBS_NOISY[:3]
    theta = pack_theta(_GT_NOISY['intrinsics'], _GT_NOISY['poses'][:3])
    J = full_jacobian(theta, obs)
    n_pts = 42
    off1 = extrinsics_offset(1)
    # rows for image 0's u-residuals (0:42) must be zero in image 1's extrinsics columns
    assert np.allclose(J[0:n_pts, off1:off1 + N_EXTRINSICS], 0.0)


def test_reprojection_rms_matches_manual_computation():
    theta = pack_theta(_GT_NOISY['intrinsics'], _GT_NOISY['poses'])
    rms = reprojection_rms(theta, _OBS_NOISY)
    errs = per_point_errors(theta, _OBS_NOISY)
    manual = np.sqrt(np.mean(np.concatenate(errs) ** 2))
    assert np.isclose(rms, manual)


def test_refine_converges_on_noiseless_data():
    obs, gt = _small_dataset(noise_std=0.0, outlier_frac=0.0, seed=11)
    lin = calibrate_linear(obs, threshold=10.0, n_iter=500, seed=0)
    theta0 = init_theta_from_linear(lin)
    theta_fit, _ = refine(theta0, obs, method='lm', max_iter=100, verbose=False)
    assert reprojection_rms(theta_fit, obs) < 0.5
    assert np.allclose(theta_fit[:6], gt['intrinsics'], atol=0.1)


def test_refine_gn_and_lm_reach_same_minimum_from_good_init():
    lin = calibrate_linear(_OBS_NOISY, threshold=10.0, n_iter=500, seed=0)
    theta0 = init_theta_from_linear(lin)
    theta_gn, _ = refine(theta0, _OBS_NOISY, method='gn', max_iter=100, verbose=False)
    theta_lm, _ = refine(theta0, _OBS_NOISY, method='lm', max_iter=100, verbose=False)
    assert np.isclose(reprojection_rms(theta_gn, _OBS_NOISY),
                      reprojection_rms(theta_lm, _OBS_NOISY), atol=1e-3)


def test_init_theta_helpers_shapes():
    lin = calibrate_linear(_OBS_NOISY, threshold=10.0, n_iter=200, seed=0)
    theta0 = init_theta_from_linear(lin)
    assert theta0.shape == (theta_length(10),)
    theta_r = init_theta_random(10, IMAGE_WIDTH, IMAGE_HEIGHT, seed=0)
    assert theta_r.shape == (theta_length(10),)


def test_per_point_errors_matches_euclidean_distance():
    theta = pack_theta(_GT_NOISY['intrinsics'], _GT_NOISY['poses'])
    errs = per_point_errors(theta, _OBS_NOISY)
    o = _OBS_NOISY[0]
    rvec, tvec = _GT_NOISY['poses'][0]
    pred = project_points(o['board_3d'], rvec, tvec, *_GT_NOISY['intrinsics'])
    manual = np.linalg.norm(o['corners_2d'] - pred, axis=1)
    assert np.allclose(errs[0], manual)


def test_descent_direction_decreases_cost():
    """Sign-convention sanity (SELF_TEST.md Q8's classic bug: +Jtr instead of -Jtr).
    A small step in the -J^T r direction from a non-optimal theta must lower cost."""
    lin = calibrate_linear(_OBS_NOISY, threshold=10.0, n_iter=200, seed=0)
    theta0 = init_theta_from_linear(lin)
    r = full_residuals(theta0, _OBS_NOISY)
    J = full_jacobian(theta0, _OBS_NOISY)
    cost0 = 0.5 * np.dot(r, r)

    direction = -J.T @ r
    step = 1e-10 * direction / np.linalg.norm(direction)
    r1 = full_residuals(theta0 + step, _OBS_NOISY)
    cost1 = 0.5 * np.dot(r1, r1)
    assert cost1 < cost0


# ====================================================================== phase4_robust

def test_classify_outliers_threshold():
    errors = np.array([0.1, 0.5, 2.5, 1.9, 3.0])
    mask = classify_outliers(errors, threshold=2.0)
    assert list(mask) == [False, False, True, False, True]


def test_classify_outliers_list_input():
    errors = [np.array([0.1, 5.0]), np.array([0.2, 0.3])]
    masks = classify_outliers(errors, threshold=2.0)
    assert isinstance(masks, list)
    assert list(masks[0]) == [False, True]
    assert list(masks[1]) == [False, False]


def test_classify_outliers_adaptive_uses_robust_scale():
    errors = np.concatenate([np.full(100, 0.3), [50.0, 60.0]])
    mask, threshold = classify_outliers_adaptive(errors, k=3.0)
    assert mask[-1] and mask[-2]
    assert not np.any(mask[:100])


def test_score_outlier_detection_confusion_matrix():
    pred = np.array([True, True, False, False, True])
    true = np.array([True, False, False, False, True])
    s = score_outlier_detection(pred, true)
    assert s == {'tp': 2, 'fn': 0, 'fp': 1, 'tn': 2,
                'recall': 1.0, 'false_alarm_rate': 1 / 3, 'precision': 2 / 3}


def test_per_image_error_summary_values():
    errs = [np.array([1.0, 2.0, 3.0]), np.array([10.0])]
    rows = per_image_error_summary(errs)
    assert rows[0]['mean'] == 2.0 and rows[0]['median'] == 2.0 and rows[0]['max'] == 3.0
    assert rows[1]['mean'] == 10.0


def test_robustify_meets_readme_bar():
    lin = calibrate_linear(_OBS_FULL, threshold=10.0, n_iter=1000, seed=0)
    theta0 = init_theta_from_linear(lin)
    theta_lsq, _ = refine(theta0, _OBS_FULL, method='lm', max_iter=200, verbose=False)

    result = robustify(theta_lsq, _OBS_FULL, threshold=2.0)
    s = result['huber_then_hard']['score']
    assert s['recall'] >= 0.8
    assert s['false_alarm_rate'] <= 0.10
    assert result['huber_then_hard']['rmse_inliers'] < 1.0


def test_robustify_naive_strategy_has_worse_precision_than_huber_strategy():
    """Documents the module's central Phase-4 finding: thresholding the raw
    least-squares fit's own residuals is measurably worse than thresholding the
    Huber-IRLS fit's residuals, on the same contaminated data."""
    lin = calibrate_linear(_OBS_FULL, threshold=10.0, n_iter=1000, seed=0)
    theta0 = init_theta_from_linear(lin)
    theta_lsq, _ = refine(theta0, _OBS_FULL, method='lm', max_iter=200, verbose=False)
    result = robustify(theta_lsq, _OBS_FULL, threshold=2.0)
    assert result['naive']['score']['false_alarm_rate'] > result['huber_then_hard']['score']['false_alarm_rate']


# ------------------------------------------------------------------------- runner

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
    print('Running camera-calibration tests\n')
    sys.exit(0 if _run_all() else 1)
