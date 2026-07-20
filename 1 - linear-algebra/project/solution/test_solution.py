"""Tests for the motion-capture pose estimator.

    python test_solution.py     # standalone, no pytest needed
    pytest test_solution.py     # also works

These check the *math*, not just that the code runs: analytic derivatives against
finite differences, SVD truncation against the Eckart-Young optimum, PCA against
its defining orthogonality properties, and IK against targets whose exact answer
is known by construction.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import phase1_transforms as p1
import phase2_denoise as p2
import phase3_ik as p3
from phase4_pca import PoseSpaceModel
from skeleton import ARM_CHAIN, SkeletonModel, synthesize_pose_sequence

MODEL = SkeletonModel()


def _data(n=100, noise_scale=1.0, seed=42):
    return MODEL.sequence_to_matrix(synthesize_pose_sequence(n, noise_scale, seed))


# --------------------------------------------------------------- skeleton model

def test_model_structure():
    assert MODEL.n_joints == 16 and MODEL.n_bones == 15
    assert MODEL.n_dof == 17
    # Every joint except the root is some bone's child exactly once.
    children = [c for _, c, _ in MODEL.bones]
    assert len(set(children)) == len(children)
    assert set(MODEL.joints) == set(children) | {MODEL.root}
    # Bone paths start at the root and grow by one bone per level.
    assert MODEL.bone_path['hip'] == []
    assert [MODEL.bones[b][1] for b in MODEL.bone_path['l_wrist']] == \
        ['spine', 'neck', 'l_shoulder', 'l_elbow', 'l_wrist']


def test_topological_order_enforced():
    """A bone listed before its parent must be rejected, not silently mis-solved."""
    try:
        SkeletonModel([('a', 'b', 1.0), ('root', 'a', 1.0)], root='root')
    except ValueError:
        return
    raise AssertionError('expected ValueError for a non-topological bone list')


def test_noise_scale_zero_is_clean():
    noisy, clean = _data(50, 1.0), _data(50, 0.0)
    assert not np.allclose(noisy, clean)
    # The clean signal is smooth; the noisy one is not. Second differences expose it.
    assert np.abs(np.diff(clean, 2, axis=0)).max() < np.abs(np.diff(noisy, 2, axis=0)).max() / 10


# -------------------------------------------------------------------- phase 1

def test_transforms_are_rigid():
    T = p1.build_skeleton_transforms(MODEL.frame(_data(5, 0.0), 0), MODEL)
    for joint, M in T.items():
        R = M[:3, :3]
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12), f'{joint} rotation not orthogonal'
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12), f'{joint} is a reflection'
        assert np.allclose(M[3], [0, 0, 0, 1]), f'{joint} bottom row is not [0,0,0,1]'


def test_transform_translation_matches_keypoints():
    """The whole point of Phase 1: the transforms must reproduce the input."""
    frame = MODEL.frame(_data(5, 1.0), 0)          # noisy input, exact reconstruction
    T = p1.build_skeleton_transforms(frame, MODEL)
    recon = p1.joint_positions_from_transforms(T, MODEL)
    assert np.allclose(recon, frame, atol=1e-12)


def test_chain_composition():
    """Composing local transforms root->joint equals the global transform."""
    frame = MODEL.frame(_data(5, 1.0), 0)
    fm = MODEL.with_lengths(p1.measure_lengths(frame, MODEL))
    theta, root_angle = p1.extract_angles(frame, fm)
    T_global = p1.forward_transforms(frame[MODEL.joint_index[MODEL.root]], root_angle, theta, fm)
    T_local = p1.local_transforms(theta, fm)
    T_root = p1.translation(*frame[MODEL.joint_index[MODEL.root]]) @ p1.rot_z(root_angle)
    for joint in MODEL.joints:
        assert np.allclose(p1.chain_product(T_local, T_root, fm, joint), T_global[joint],
                           atol=1e-12), f'chain to {joint} does not compose'


def test_transform_helpers():
    assert np.allclose(p1.rot_z(np.pi / 2) @ np.array([1, 0, 0, 1]), [0, 1, 0, 1], atol=1e-12)
    assert np.allclose(p1.transform_point(p1.translation(3, 4), [1, 1]), [4, 5])
    pos, ang = p1.decompose(p1.translation(2, 5) @ p1.rot_z(0.7))
    assert np.allclose(pos, [2, 5]) and np.isclose(ang, 0.7)
    # A bone transform moves the origin exactly L along the rotated x-axis.
    L, th = 0.4, 0.9
    assert np.allclose(p1.bone_transform(th, L)[:2, 3], [L * np.cos(th), L * np.sin(th)])


# -------------------------------------------------------------------- phase 2

def test_truncated_svd_is_optimal_rank_k():
    """Eckart-Young: no rank-k matrix beats the truncated SVD in Frobenius norm."""
    X = _data(60)
    k = 3
    approx = p2.denoise_keypoints(X, k)
    centred = approx - approx.mean(axis=0)
    assert np.linalg.matrix_rank(centred, tol=1e-9) <= k
    err = np.linalg.norm(X - approx)
    rng = np.random.RandomState(0)
    for _ in range(20):                        # random rank-k competitors
        A = rng.randn(X.shape[0], k)
        B = rng.randn(k, X.shape[1])
        cand = X.mean(axis=0) + A @ B
        assert np.linalg.norm(X - cand) >= err - 1e-9


def test_full_rank_reconstruction_is_exact():
    X = _data(40)
    assert np.allclose(p2.denoise_keypoints(X, min(X.shape)), X, atol=1e-10)


def test_denoising_beats_raw():
    noisy, clean = _data(100, 1.0), _data(100, 0.0)
    k = p2.choose_rank(noisy)
    assert k == 1, f'gait is driven by one phase variable, expected rank 1, got {k}'
    den = p2.denoise_keypoints(noisy, k)
    assert p2.rmse(den, clean) < p2.rmse(noisy, clean) / 2
    # And k from the spectrum should be the k that the ground-truth sweep prefers.
    ks, sweep = p2.rank_sweep(noisy, clean)
    assert int(ks[np.argmin(sweep)]) == k


def test_rank_selection_is_robust_to_sequence_length():
    """Short sequences must not defeat the elbow rule.

    Centring costs a rank, so with N <= n_coordinates the spectrum ends in exact
    zeros; the cliff into those zeros is a bigger ratio than the real elbow and
    used to pull `choose_rank` up to the maximum rank, denoising nothing.
    """
    for n in (20, 30, 33, 40, 100, 200):
        noisy, clean = _data(n, 1.0), _data(n, 0.0)
        k = p2.choose_rank(noisy)
        assert k == 1, f'n={n}: expected rank 1, got {k}'
        assert p2.rmse(p2.denoise_keypoints(noisy, k), clean) < p2.rmse(noisy, clean) / 2


def test_rank_selection_on_degenerate_input():
    X = np.ones((10, 6))                       # zero variance: centred spectrum is all zeros
    assert p2.choose_rank(X) == 1
    assert np.allclose(p2.denoise_keypoints(X, 1), X)


def test_denoising_preserves_motion():
    noisy, clean = _data(100, 1.0), _data(100, 0.0)
    den = p2.denoise_keypoints(noisy, p2.choose_rank(noisy))
    m_true = clean - clean.mean(axis=0)
    m_den = den - den.mean(axis=0)
    assert np.corrcoef(m_den.ravel(), m_true.ravel())[0, 1] > 0.98
    assert 0.9 < np.linalg.norm(m_den) / np.linalg.norm(m_true) < 1.15


def test_denoise_rejects_bad_rank():
    X = _data(20)
    for bad in (-1, X.shape[1] + 1):
        try:
            p2.denoise_keypoints(X, bad)
        except ValueError:
            continue
        raise AssertionError(f'expected ValueError for k={bad}')


# -------------------------------------------------------------------- phase 3

def test_analytic_jacobian_matches_finite_differences():
    rng = np.random.RandomState(3)
    for _ in range(5):
        x = np.concatenate([rng.randn(2), rng.uniform(-np.pi, np.pi, MODEL.n_bones)])
        err = np.max(np.abs(p3.kinematic_jacobian(x, MODEL) - p3.numerical_jacobian(x, MODEL)))
        assert err < 1e-6, f'Jacobian mismatch {err:.2e}'


def test_jacobian_sparsity():
    """A joint angle can only move joints below it in the tree."""
    x = p3.initial_guess(MODEL.frame(_data(5, 0.0), 0), MODEL)
    J = p3.kinematic_jacobian(x, MODEL)
    # The left elbow angle must not move anything in the right leg.
    b = MODEL.bone_of_joint['l_elbow']
    for joint in ('r_knee', 'r_ankle', 'head', 'hip'):
        j = MODEL.joint_index[joint]
        assert np.allclose(J[2 * j:2 * j + 2, 2 + b], 0.0)
    # ...but it must move the left wrist.
    j = MODEL.joint_index['l_wrist']
    assert np.linalg.norm(J[2 * j:2 * j + 2, 2 + b]) > 1e-6


def test_dls_step_matches_pinv_at_zero_damping():
    x = p3.initial_guess(MODEL.frame(_data(5, 1.0), 0), MODEL)
    J = p3.kinematic_jacobian(x, MODEL)
    e = np.random.RandomState(1).randn(J.shape[0]) * 0.01
    assert np.allclose(p3.dls_step(J, e, 1e-9), np.linalg.pinv(J) @ e, atol=1e-6)


def test_dls_dual_forms_agree():
    """J^T(JJ^T + l^2 I)^-1 e == (J^TJ + l^2 I)^-1 J^T e, the identity dls_step relies on."""
    rng = np.random.RandomState(7)
    for m, n in ((30, 12), (6, 20)):
        J = rng.randn(m, n)
        e = rng.randn(m)
        lam = 0.37
        primal = np.linalg.solve(J.T @ J + lam ** 2 * np.eye(n), J.T @ e)
        dual = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(m), e)
        assert np.allclose(primal, dual, atol=1e-9)
        assert np.allclose(p3.dls_step(J, e, lam), primal, atol=1e-9)


def test_fk_round_trip():
    """initial_guess is the exact inverse of forward_kinematics on rigid data."""
    rng = np.random.RandomState(11)
    x = np.concatenate([rng.randn(2), rng.uniform(-2, 2, MODEL.n_bones)])
    P = p3.forward_kinematics(x, MODEL)
    x_rec = p3.initial_guess(P, MODEL)
    assert np.allclose(p3.forward_kinematics(x_rec, MODEL), P, atol=1e-10)


def test_arm_ik_converges_cold_start():
    """The graded Phase 3 gate: residual < 1e-3 from a cold start."""
    arm = MODEL.subchain(ARM_CHAIN)
    x_true = np.array([0.0, 0.0, np.deg2rad(-115.0), np.deg2rad(55.0)])
    target = p3.forward_kinematics(x_true, arm)
    res = p3.estimate_angles(target, arm, x0=np.zeros(arm.n_dof))
    assert res.converged
    assert res.residual_per_joint.max() < 1e-3
    assert np.allclose(res.angles_deg, np.degrees(x_true[2:]), atol=1e-3)


def test_full_body_ik_recovers_exact_angles():
    """On perfectly rigid synthetic input the solver must recover the true angles."""
    rng = np.random.RandomState(5)
    x_true = np.concatenate([rng.randn(2), rng.uniform(-1.0, 1.0, MODEL.n_bones)])
    P = p3.forward_kinematics(x_true, MODEL)
    res = p3.estimate_angles(P, MODEL, x0=np.zeros(MODEL.n_dof))
    assert res.residual_per_joint.max() < 1e-6
    assert np.allclose(p3.wrap_angle(res.theta - x_true[2:]), 0.0, atol=1e-5)


def test_ik_handles_unreachable_target_gracefully():
    """Damping must keep the solve finite when the target cannot be reached."""
    arm = MODEL.subchain(ARM_CHAIN)
    target = np.array([[0.0, 0.0], [5.0, 0.0], [10.0, 0.0]])   # far beyond arm length
    res = p3.estimate_angles(target, arm, x0=np.zeros(arm.n_dof))
    assert np.all(np.isfinite(res.theta)) and np.all(np.isfinite(res.residual_per_joint))
    assert res.cost_history[-1] <= res.cost_history[0]


def test_damping_tames_near_singular_step():
    arm = MODEL.subchain(ARM_CHAIN)
    x0 = np.array([0.0, 0.0, 0.0, 1e-3])
    target = p3.forward_kinematics(x0, arm)[arm.joint_index['l_wrist']] + [0.05, 0.0]
    cmp = p3.compare_pinv_vs_dls(arm, 'l_wrist', x0, target, lam=0.05, steps=30)
    assert cmp['pinv']['smallest_singular_value'] < 1e-3, 'test pose is not near-singular'
    assert cmp['dls']['max_joint_step_rad'] < cmp['pinv']['max_joint_step_rad'] / 100
    assert cmp['dls']['final_error'] <= cmp['pinv']['final_error']
    # The damped solve should end pointing straight at the unreachable target, so
    # the residual is exactly the distance by which it is out of reach.
    assert np.isclose(cmp['dls']['final_error'], 0.05, atol=1e-3)


def test_sequence_angles_are_continuous():
    """Warm-started tracking must not jump branches between adjacent frames."""
    X = p2.denoise_keypoints(_data(100), 1)
    fitted = MODEL.with_lengths(MODEL.calibrate_lengths(X))
    thetas, roots, residuals = p3.estimate_angles_sequence(X, fitted)
    assert thetas.shape == (100, MODEL.n_bones)
    assert roots.shape == (100, 2)
    assert residuals.max() < 0.05
    assert np.abs(np.diff(thetas, axis=0)).max() < np.deg2rad(30.0)


# -------------------------------------------------------------------- phase 4

def _pose_data():
    X = p2.denoise_keypoints(_data(100), 1)
    fitted = MODEL.with_lengths(MODEL.calibrate_lengths(X))
    return p3.estimate_angles_sequence(X, fitted)[0]


def test_pca_components_are_orthonormal():
    pca = PoseSpaceModel().fit(_pose_data())
    V = pca.components_
    assert np.allclose(V.T @ V, np.eye(V.shape[1]), atol=1e-10)
    assert np.all(np.diff(pca.variances_) <= 1e-12), 'variances must be descending'
    assert np.all(pca.variances_ >= 0.0), 'covariance eigenvalues cannot be negative'
    assert np.isclose(pca.explained_variance_ratio_.sum(), 1.0)


def test_pca_variance_matches_projection_variance():
    """Eigenvalue i must equal the sample variance of the data projected on PC i."""
    poses = _pose_data()
    pca = PoseSpaceModel().fit(poses)
    codes = pca.encode(poses, 5)
    assert np.allclose(codes.var(axis=0, ddof=1), pca.variances_[:5], rtol=1e-8)


def test_pca_full_rank_round_trip_is_exact():
    poses = _pose_data()
    pca = PoseSpaceModel().fit(poses)
    assert np.allclose(pca.reconstruct(poses, poses.shape[1]), poses, atol=1e-10)
    one = poses[7]
    assert np.allclose(pca.decode(pca.encode(one, poses.shape[1])), one, atol=1e-10)
    assert pca.encode(one, 3).shape == (3,)      # 1D in -> 1D out


def test_pca_compresses_the_gait():
    """The Phase 4 gate: 90% of variance in at most 5 components."""
    pca = PoseSpaceModel().fit(_pose_data())
    assert pca.n_components_for(0.90) <= 5
    assert pca.cumulative_variance()[4] > 0.90


def test_pca_reconstruction_error_decreases_with_k():
    poses = _pose_data()
    pca = PoseSpaceModel().fit(poses)
    errs = [pca.reconstruction_error(poses, k) for k in range(1, 8)]
    assert all(b <= a + 1e-12 for a, b in zip(errs, errs[1:]))


def test_anomaly_detection_flags_a_bad_pose():
    poses = _pose_data()
    pca = PoseSpaceModel().fit(poses)
    k = pca.n_components_for(0.90)
    normal = pca.anomaly_score(poses, k)
    odd = poses[50].copy()
    odd[MODEL.bone_of_joint['l_elbow']] += np.deg2rad(70.0)
    assert pca.anomaly_score(odd, k) > 3 * normal.max()


def test_anomaly_score_catches_off_subspace_outliers():
    """Mahalanobis alone misses these; the Q term is why anomaly_score exists."""
    poses = _pose_data()
    pca = PoseSpaceModel().fit(poses)
    k = 1
    # Perturb purely along a discarded component: invisible to the top-k projection.
    odd = poses[50] + 0.5 * pca.components_[:, 10]
    assert np.isclose(pca.mahalanobis(odd, k), pca.mahalanobis(poses[50], k), rtol=1e-6), \
        'Mahalanobis should be blind to an off-subspace perturbation'
    baseline = pca.anomaly_score(poses[50], k)
    assert pca.anomaly_score(odd, k) > 5 * baseline
    assert pca.anomaly_score(odd, k) > pca.anomaly_score(poses, k).max(), \
        'off-subspace outlier must outrank every normal frame'


def test_pca_requires_fit():
    for call in (lambda m: m.encode(np.zeros(3)),
                 lambda m: m.decode(np.zeros(2)),
                 lambda m: m.n_components_for(0.9)):
        try:
            call(PoseSpaceModel())
        except RuntimeError:
            continue
        raise AssertionError('expected RuntimeError before fit()')


# -------------------------------------------------------------------- phase 5

def test_figures_and_animation_render(tmp_dir=None):
    import phase5_visualize as p5
    noisy, clean = _data(12, 1.0), _data(12, 0.0)
    den = p2.denoise_keypoints(noisy, 1)
    fitted = MODEL.with_lengths(MODEL.calibrate_lengths(den))
    thetas, roots, _ = p3.estimate_angles_sequence(den, fitted)
    pca = PoseSpaceModel().fit(thetas)
    codes = pca.encode(thetas, 2)
    for path in (p5.plot_singular_spectrum(noisy, clean, 1),
                 p5.plot_pose_space(pca, codes),
                 p5.plot_summary_frame(noisy, den, thetas, roots, fitted),
                 p5.animate_pipeline(noisy, den, thetas, roots, fitted, codes, fps=5)):
        assert os.path.getsize(path) > 0, f'{path} is empty'


# ------------------------------------------------------------------ end to end

def test_pipeline_passes_all_criteria():
    import main
    assert main.run(n_frames=60, make_figures=False) is True


def _run_all():
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith('test_') and callable(f)]
    failures = []
    for name, fn in tests:
        try:
            fn()
            print(f'  PASS  {name}')
        except Exception as exc:                      # noqa: BLE001 - report, keep going
            failures.append((name, exc))
            print(f'  FAIL  {name}: {type(exc).__name__}: {exc}')
    print(f'\n{len(tests) - len(failures)}/{len(tests)} tests passed')
    return not failures


if __name__ == '__main__':
    print('Running solution tests\n' + '-' * 60)
    sys.exit(0 if _run_all() else 1)
