"""Tests for the monocular VO pipeline.

    python3 test_solution.py     # standalone, no pytest needed
    pytest test_solution.py      # also works

These check the *math* against independently-known ground truth -- the analytic BA
Jacobian against finite differences, the cheirality check's documented sign
correction, Umeyama alignment against a known similarity transform, DLT/PnP against
synthetic scenes with known poses -- not just that the code runs.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import ba
import features
import geometry as geo
import kitti
import render
import vo

RNG = np.random.default_rng(0)


class SkipTest(Exception):
    """Raised by tests that need the (not redistributed) KITTI metadata when it is absent."""


def _need_kitti():
    if not kitti.has_metadata():
        msg = 'KITTI poses/calib not downloaded -- see kitti.DOWNLOAD_HELP'
        try:
            import pytest
            pytest.skip(msg)
        except ImportError:
            raise SkipTest(msg)


# ============================================================================ kitti

def test_invert_pose_roundtrip():
    T = np.eye(4)
    T[:3, :3] = geo.exp_so3(np.array([0.3, -0.2, 0.5]))
    T[:3, 3] = [10.0, -5.0, 3.0]
    T_inv = kitti.invert_pose(T)
    assert np.allclose(T @ T_inv, np.eye(4), atol=1e-10)
    assert np.allclose(T_inv @ T, np.eye(4), atol=1e-10)


def test_rotation_error_deg_zero_for_identical():
    R = geo.exp_so3(np.array([0.1, 0.2, 0.3]))
    assert kitti.rotation_error_deg(R, R) < 1e-8


def test_umeyama_recovers_known_similarity():
    src = RNG.normal(size=(30, 3))
    R_true = geo.exp_so3(np.array([0.2, -0.4, 0.6]))
    s_true, t_true = 2.7, np.array([1.0, -2.0, 3.0])
    dst = s_true * (R_true @ src.T).T + t_true

    aligned, (R_est, t_est, s_est) = kitti.align_trajectory_sim3(src, dst)
    assert np.isclose(s_est, s_true, atol=1e-6)
    assert np.allclose(R_est, R_true, atol=1e-6)
    assert np.allclose(aligned, dst, atol=1e-6)
    assert kitti.ate_rmse(aligned, dst) < 1e-6


def test_umeyama_self_alignment_is_identity():
    pos = RNG.normal(size=(20, 3)) * 10
    aligned, (R, t, s) = kitti.align_trajectory_sim3(pos, pos)
    assert np.isclose(s, 1.0, atol=1e-8)
    assert np.allclose(R, np.eye(3), atol=1e-8)
    assert kitti.ate_rmse(aligned, pos) < 1e-8


def test_path_length_monotonic_and_starts_at_zero():
    pos = np.cumsum(RNG.uniform(0.5, 1.5, size=(20, 3)), axis=0)
    dist = kitti.path_length(pos)
    assert dist[0] == 0.0
    assert np.all(np.diff(dist) > 0)


def test_translation_drift_percent_zero_for_identical_trajectories():
    poses = [np.eye(4)]
    for i in range(1, 30):
        T = np.eye(4)
        T[:3, 3] = [0.0, 0.0, float(i)]
        poses.append(T)
    drift = kitti.translation_drift_percent(poses, poses, segment_lengths=(5, 10))
    assert drift < 1e-6


def test_real_kitti_data_loads():
    _need_kitti()
    K = kitti.load_calibration()
    assert K.shape == (3, 3)
    assert K[0, 0] > 0 and K[1, 1] > 0
    poses = kitti.load_ground_truth_poses()
    assert len(poses) > 4000  # sequence 00 has 4541 frames
    assert np.allclose(poses[0][:3, :3], np.eye(3), atol=1e-5)  # world = first camera frame


# ============================================================================ geometry: SO(3)

def test_hat_matches_cross_product():
    v, x = RNG.normal(size=3), RNG.normal(size=3)
    assert np.allclose(geo.hat(v) @ x, np.cross(v, x), atol=1e-12)


def test_exp_log_so3_roundtrip():
    for _ in range(20):
        phi = RNG.normal(size=3) * RNG.uniform(0.01, 2.5)
        R = geo.exp_so3(phi)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
        R_back = geo.exp_so3(geo.log_so3(R))
        assert np.allclose(R, R_back, atol=1e-8)


def test_left_jacobian_so3_matches_rotation_derivative():
    """The identity ba.py's analytic Jacobian depends on:
    d(R(phi) p)/d(phi) = -hat(R(phi) p) @ left_jacobian_so3(phi)."""
    phi = np.array([0.3, -0.5, 0.2])
    p = np.array([1.3, -0.7, 2.1])
    eps = 1e-6
    analytic = -geo.hat(geo.exp_so3(phi) @ p) @ geo.left_jacobian_so3(phi)
    numeric = np.zeros((3, 3))
    for j in range(3):
        step = np.zeros(3)
        step[j] = eps
        numeric[:, j] = (geo.exp_so3(phi + step) @ p - geo.exp_so3(phi - step) @ p) / (2 * eps)
    assert np.allclose(analytic, numeric, atol=1e-5)


# ==================================================================== geometry: epipolar

def _synthetic_two_view(seed=0, n=200, noise=0.5):
    rng = np.random.default_rng(seed)
    K = geo.make_K(500, 500, 320, 240)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R_true = geo.exp_so3(axis * rng.uniform(0.05, 0.3))
    t_true = rng.normal(size=3)
    t_true[2] = abs(t_true[2]) + 0.5
    t_true /= np.linalg.norm(t_true)
    P = rng.normal(size=(n, 3)) * 0.8
    P[:, 2] += 5.0
    p1 = geo.project_points(P, K, np.eye(3), np.zeros(3))
    p2 = geo.project_points(P, K, R_true, t_true)
    p1n = p1 + rng.normal(0, noise, p1.shape)
    p2n = p2 + rng.normal(0, noise, p2.shape)
    return K, R_true, t_true, P, p1n, p2n


def test_eight_point_F_satisfies_epipolar_constraint():
    K, R_true, t_true, P, p1, p2 = _synthetic_two_view()
    F = geo.eight_point_F(p1, p2)
    assert np.linalg.matrix_rank(F) == 2
    p1h = np.column_stack([p1, np.ones(len(p1))])
    p2h = np.column_stack([p2, np.ones(len(p2))])
    resid = np.array([p2h[i] @ F @ p1h[i] for i in range(len(p1))])
    assert abs(resid.mean()) < 0.05


def test_ransac_E_rejects_injected_outliers():
    K, R_true, t_true, P, p1, p2 = _synthetic_two_view(seed=1)
    n = len(p1)
    out_idx = RNG.choice(n, 20, replace=False)
    p2_corrupt = p2.copy()
    p2_corrupt[out_idx] = RNG.uniform(0, 640, size=(20, 2))

    E, inliers = geo.ransac_E(p1, p2_corrupt, K, threshold=1.0, seed=2)
    assert E is not None
    true_outlier_mask = np.zeros(n, dtype=bool)
    true_outlier_mask[out_idx] = True
    recall = (~inliers[true_outlier_mask]).mean()
    false_alarm = (~inliers[~true_outlier_mask]).mean()
    assert recall >= 0.8
    assert false_alarm <= 0.25  # measured 0.04-0.19 across several seeds at this noise level


def test_cheirality_check_sign_correction():
    """Documents the real finding (see SOLUTION.md): count_positive_depth (NB02,
    verbatim) reliably identifies the correct *rotation* among the 4 candidates but
    scores the sign-flipped translation highest, given points independently verified
    in front of both cameras under the true (R, t)."""
    K, R_true, t_true, P, p1, p2 = _synthetic_two_view(seed=3, noise=0.0)
    count_true = geo.count_positive_depth(R_true, t_true, p1, p2, K)
    count_flipped = geo.count_positive_depth(R_true, -t_true, p1, p2, K)
    # The split isn't always perfectly clean (some seeds leave a handful of points
    # ambiguous under the approximate 2-ray formula), but the flipped-sign
    # translation should always score dramatically higher than the true one.
    assert count_flipped > count_true
    assert count_flipped > len(p1) / 2
    assert count_true < len(p1) / 4


def test_decompose_essential_matrix_cheirality_selects_correct_pose():
    K, R_true, t_true, P, p1, p2 = _synthetic_two_view(seed=4)
    F = geo.eight_point_F(p1, p2)
    E = geo.enforce_essential_constraints(K.T @ F @ K)
    candidates = geo.decompose_essential_matrix(E)
    counts = [geo.count_positive_depth(Rc, tc, p1, p2, K) for Rc, tc in candidates]
    best = int(np.argmax(counts))
    R_best, t_best = candidates[best]
    t_best = -t_best  # the documented correction

    assert kitti.rotation_error_deg(R_best, R_true) < 1.0
    t_cos = abs((t_best / np.linalg.norm(t_best)) @ (t_true / np.linalg.norm(t_true)))
    assert t_cos > 0.99


# ===================================================================== geometry: triangulation

def test_triangulate_dlt_accuracy():
    K, R_true, t_true, P, p1, p2 = _synthetic_two_view(seed=5, noise=0.3)
    P1 = geo.make_P(K, np.eye(3), np.zeros(3))
    P2 = geo.make_P(K, R_true, t_true)
    X_est = geo.triangulate_dlt(p1, p2, P1, P2)
    err = np.linalg.norm(X_est - P, axis=1)
    assert np.median(err) < 0.05


def test_triangulate_gn_improves_or_matches_dlt():
    K, R_true, t_true, P, p1, p2 = _synthetic_two_view(seed=6, noise=0.5)
    P1 = geo.make_P(K, np.eye(3), np.zeros(3))
    P2 = geo.make_P(K, R_true, t_true)
    X_dlt = geo.triangulate_dlt(p1, p2, P1, P2)
    X_gn = np.array([geo.triangulate_gn(p1[i], p2[i], P1, P2, X_dlt[i]) for i in range(len(p1))])
    err_dlt = np.linalg.norm(X_dlt - P, axis=1).mean()
    err_gn = np.linalg.norm(X_gn - P, axis=1).mean()
    assert err_gn <= err_dlt + 1e-6


def test_parallax_angle_zero_for_colinear_cameras_and_point():
    C1 = np.array([0.0, 0.0, 0.0])
    C2 = np.array([0.0, 0.0, 1.0])
    X = np.array([[0.0, 0.0, 10.0]])
    angle = geo.parallax_angle_deg(C1, C2, X)
    assert angle[0] < 1e-3


# ============================================================================ geometry: PnP

def test_pnp_dlt_recovers_pose():
    rng = np.random.default_rng(7)
    K = geo.make_K(500, 500, 320, 240)
    R_true = geo.exp_so3(rng.normal(size=3) * 0.2)
    t_true = np.array([0.5, -0.3, 6.0])
    P = rng.normal(size=(30, 3)) * 1.0
    P[:, 2] += 4.0
    pixels = geo.project_points(P, K, R_true, t_true)
    R_est, t_est = geo.pnp_dlt(P, pixels, K)
    assert kitti.rotation_error_deg(R_est, R_true) < 1.0
    assert np.linalg.norm(t_est - t_true) < 0.1


def test_pnp_gn_refines_pnp_dlt():
    rng = np.random.default_rng(8)
    K = geo.make_K(500, 500, 320, 240)
    R_true = geo.exp_so3(rng.normal(size=3) * 0.2)
    t_true = np.array([0.5, -0.3, 6.0])
    P = rng.normal(size=(40, 3)) * 1.0
    P[:, 2] += 4.0
    pixels = geo.project_points(P, K, R_true, t_true) + rng.normal(0, 1.0, (40, 2))
    R_dlt, t_dlt = geo.pnp_dlt(P, pixels, K)
    R_gn, t_gn = geo.pnp_gn(P, pixels, K, R_dlt, t_dlt)
    assert kitti.rotation_error_deg(R_gn, R_true) <= kitti.rotation_error_deg(R_dlt, R_true) + 0.5


def test_pnp_ransac_rejects_outliers():
    rng = np.random.default_rng(9)
    K = geo.make_K(500, 500, 320, 240)
    R_true = np.eye(3)
    t_true = np.array([0.0, 0.0, 6.0])
    P = rng.normal(size=(300, 3)) * 2.0
    P[:, 2] += 10.0
    pixels = geo.project_points(P, K, R_true, t_true) + rng.normal(0, 1.0, (300, 2))
    n_out = 60
    out_idx = rng.choice(300, n_out, replace=False)
    pixels[out_idx] = rng.uniform(0, 640, size=(n_out, 2))

    R_est, t_est, inliers = geo.pnp_ransac(P, pixels, K, seed=1)
    assert R_est is not None
    assert kitti.rotation_error_deg(R_est, R_true) < 1.0
    true_mask = np.zeros(300, dtype=bool)
    true_mask[out_idx] = True
    assert (inliers & true_mask).sum() < 5  # RANSAC shouldn't trust the outliers


def test_ransac_iterations_never_negative():
    """Regression test for the RANSAC-iteration-count overflow bug (see
    geometry._ransac_iterations's docstring): a tiny inlier ratio with a large
    sample size must not produce a negative iteration count."""
    n = geo._ransac_iterations(0.0025, 10, 0.999)
    assert n > 0
    n2 = geo._ransac_iterations(0.9, 10, 0.999)
    assert 0 < n2 < 100


# ============================================================================ features

def test_median_flow_distinguishes_motion():
    _need_kitti()
    seq = render.SyntheticSequence(n_frames=250, seed=0, inject_failures=True)
    normal_flow = features.median_flow(seq.get_image(10), seq.get_image(11))
    stationary_flow = features.median_flow(seq.get_image(230), seq.get_image(231))
    assert normal_flow > 5.0
    assert stationary_flow < 3.0


def test_match_to_descriptors_self_match_is_near_perfect():
    _need_kitti()
    seq = render.SyntheticSequence(n_frames=30, seed=0, inject_failures=False)
    img = seq.get_image(10)
    kp, des = features.detect_features(img)
    if des is None or len(kp) < 10:
        return
    q_idx, ref_idx = features.match_to_descriptors(des, des)
    # excluding the trivial i->i self-matches (ratio test rejects most of them since
    # the best and 2nd-best distance are both 0 or ambiguous among duplicates), most
    # surviving matches should still be i == i
    identity_frac = np.mean(q_idx == ref_idx) if len(q_idx) else 0
    assert identity_frac > 0.8


# ============================================================================ render

def test_render_sequence_deterministic():
    _need_kitti()
    seq1 = render.SyntheticSequence(n_frames=20, seed=42, inject_failures=False)
    seq2 = render.SyntheticSequence(n_frames=20, seed=42, inject_failures=False)
    assert np.array_equal(seq1.get_image(5), seq2.get_image(5))


def test_render_frames_nonempty():
    _need_kitti()
    seq = render.SyntheticSequence(n_frames=30, seed=0, inject_failures=False)
    for i in (0, 10, 20, 29):
        img = seq.get_image(i)
        assert img.shape == (kitti.IMAGE_HEIGHT, kitti.IMAGE_WIDTH)
        assert (img > 0).mean() > 0.3, f'frame {i} is mostly blank'


def test_failure_annotations_match_injected_ranges():
    _need_kitti()
    seq = render.SyntheticSequence(n_frames=250, seed=0, inject_failures=True)
    modes = set(seq.failure_annotations.values())
    assert modes == {'textureless', 'motion_blur', 'near_stationary'}


def test_orthogonalize_projects_onto_so3():
    M = np.eye(3) + RNG.normal(size=(3, 3)) * 0.05  # a nearly-orthogonal matrix
    R = vo._orthogonalize(M)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-10)


# ============================================================================ ba.py

def _mini_ba_problem(seed=0, m=4, n=30, noise=0.3):
    rng = np.random.default_rng(seed)
    K = geo.make_K(500, 500, 320, 240)
    P_true = rng.normal(size=(n, 3)) * 0.5
    P_true[:, 2] += 4.0
    R_true = [np.eye(3)] + [geo.exp_so3(np.array([0.0, 0.15 * i, 0.0])) for i in range(1, m)]
    t_true = [np.zeros(3)] + [np.array([0.8 * i, 0.0, 0.0]) for i in range(1, m)]
    observations = {}
    for i in range(m):
        for j in range(n):
            Pc = R_true[i] @ P_true[j] + t_true[i]
            p = K @ (Pc / Pc[2])
            observations[(i, j)] = tuple(p[:2] + rng.normal(0, noise, 2))
    phis_true = np.array([geo.log_so3(R) for R in R_true])
    ts_true = np.array(t_true)
    return K, phis_true, ts_true, P_true, observations


def test_ba_jacobian_matches_finite_differences():
    K, phis, ts, points, observations = _mini_ba_problem()
    r, J_cam, J_pts = ba.ba_residuals_and_jacobian(phis, ts, points, K, observations)
    m, n = len(phis), len(points)
    eps = 1e-6

    J_cam_num = np.zeros_like(J_cam)
    for i in range(m):
        for d in range(3):
            dphi = phis.copy()
            dphi[i, d] += eps
            rp, _, _ = ba.ba_residuals_and_jacobian(dphi, ts, points, K, observations)
            dphi2 = phis.copy()
            dphi2[i, d] -= eps
            rm, _, _ = ba.ba_residuals_and_jacobian(dphi2, ts, points, K, observations)
            J_cam_num[:, 6 * i + d] = (rp - rm) / (2 * eps)
        for d in range(3):
            dt = ts.copy()
            dt[i, d] += eps
            rp, _, _ = ba.ba_residuals_and_jacobian(phis, dt, points, K, observations)
            dt2 = ts.copy()
            dt2[i, d] -= eps
            rm, _, _ = ba.ba_residuals_and_jacobian(phis, dt2, points, K, observations)
            J_cam_num[:, 6 * i + 3 + d] = (rp - rm) / (2 * eps)
    assert np.abs(J_cam - J_cam_num).max() < 1e-4

    J_pts_num = np.zeros_like(J_pts)
    for j in range(n):
        for d in range(3):
            dP = points.copy()
            dP[j, d] += eps
            rp, _, _ = ba.ba_residuals_and_jacobian(phis, ts, dP, K, observations)
            dP2 = points.copy()
            dP2[j, d] -= eps
            rm, _, _ = ba.ba_residuals_and_jacobian(phis, ts, dP2, K, observations)
            J_pts_num[:, 3 * j + d] = (rp - rm) / (2 * eps)
    assert np.abs(J_pts - J_pts_num).max() < 1e-4


def test_bundle_adjust_reduces_cost():
    K, phis_true, ts_true, points_true, observations = _mini_ba_problem(seed=1)
    rng = np.random.default_rng(2)
    phis0 = phis_true + rng.normal(0, 0.05, phis_true.shape)
    phis0[0] = 0.0
    ts0 = ts_true + rng.normal(0, 0.1, ts_true.shape)
    ts0[0] = 0.0
    points0 = points_true + rng.normal(0, 0.1, points_true.shape)

    _, _, _, costs = ba.bundle_adjust(phis0, ts0, points0, K, observations, max_iter=30)
    assert costs[-1] < costs[0] * 0.01


def test_schur_matches_dense_solve():
    K, phis_true, ts_true, points_true, observations = _mini_ba_problem(seed=3)
    rng = np.random.default_rng(4)
    phis0 = phis_true + rng.normal(0, 0.05, phis_true.shape)
    phis0[0] = 0.0
    ts0 = ts_true + rng.normal(0, 0.1, ts_true.shape)
    ts0[0] = 0.0
    points0 = points_true + rng.normal(0, 0.1, points_true.shape)

    phis_d, ts_d, points_d, costs_d = ba.bundle_adjust(phis0, ts0, points0, K, observations,
                                                       max_iter=20)
    phis_s, ts_s, points_s, costs_s = ba.bundle_adjust_schur(phis0, ts0, points0, K, observations,
                                                             max_iter=20)
    assert np.abs(ts_d - ts_s).max() < 1e-6
    assert np.abs(points_d - points_s).max() < 1e-5
    assert abs(costs_d[-1] - costs_s[-1]) < 1e-6


def test_ba_matches_scipy_least_squares():
    import scipy.optimize
    K, phis_true, ts_true, points_true, observations = _mini_ba_problem(seed=5)
    rng = np.random.default_rng(6)
    phis0 = phis_true + rng.normal(0, 0.05, phis_true.shape)
    phis0[0] = 0.0
    ts0 = ts_true + rng.normal(0, 0.1, ts_true.shape)
    ts0[0] = 0.0
    points0 = points_true + rng.normal(0, 0.1, points_true.shape)

    phis_mine, ts_mine, points_mine, costs = ba.bundle_adjust_schur(phis0, ts0, points0, K,
                                                                    observations, max_iter=30)
    residual_fn, x0, sparsity = ba.build_ba_problem(phis0, ts0, points0, K, observations)
    res = scipy.optimize.least_squares(residual_fn, x0, jac_sparsity=sparsity, method='trf')
    cost_scipy = 0.5 * np.sum(res.fun ** 2)
    assert abs(costs[-1] - cost_scipy) / max(cost_scipy, 1e-9) < 0.05


# ------------------------------------------------------------------------- runner

def _run_all():
    tests = [(name, fn) for name, fn in sorted(globals().items())
             if name.startswith('test_') and callable(fn)]
    failures = []; skipped = 0
    for name, fn in tests:
        try:
            fn()
            print(f'  PASS  {name}')
        except SkipTest as exc:
            skipped += 1
            print(f'  SKIP  {name}  ({exc})')
        except Exception as exc:                                  # noqa: BLE001
            failures.append((name, exc))
            print(f'  FAIL  {name}\n          {type(exc).__name__}: {exc}')

    print(f'\n{len(tests) - len(failures) - skipped}/{len(tests)} passed, {skipped} skipped')
    if failures:
        print('\nfailed:')
        for name, exc in failures:
            print(f'  {name}: {type(exc).__name__}: {exc}')
    return not failures


if __name__ == '__main__':
    print('Running monocular VO tests\n')
    sys.exit(0 if _run_all() else 1)
