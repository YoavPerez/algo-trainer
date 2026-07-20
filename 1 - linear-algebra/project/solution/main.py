"""Run the full motion-capture pose-estimation pipeline and grade it.

    python main.py                # full run, writes figures + animation to output/
    python main.py --no-figures   # numbers only, no matplotlib

Each of the five project phases prints its result, and the run ends with the
evaluation criteria from the project README marked PASS/FAIL. Exit code is 0 only
if every criterion passes.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import phase1_transforms as p1
import phase2_denoise as p2
import phase3_ik as p3
from phase4_pca import PoseSpaceModel
from skeleton import ARM_CHAIN, SkeletonModel, synthesize_pose_sequence

SEP = '=' * 72


def header(title):
    print(f'\n{SEP}\n{title}\n{SEP}')


def run(n_frames=100, make_figures=True, seed=42):
    results = {}
    model = SkeletonModel()

    noisy = model.sequence_to_matrix(synthesize_pose_sequence(n_frames, 1.0, seed))
    clean = model.sequence_to_matrix(synthesize_pose_sequence(n_frames, 0.0, seed))

    # ---------------------------------------------------------------- Phase 1
    header('PHASE 1 - Coordinate frames as 4x4 transforms')
    frame0 = model.frame(clean, 0)
    T_global = p1.build_skeleton_transforms(frame0, model)

    print(f'built {len(T_global)} global transforms (one per joint)')
    print('\nT_global["l_wrist"] =')
    print(np.array2string(T_global['l_wrist'], precision=4, suppress_small=True))

    # Criterion: composing local transforms down the root->wrist chain must
    # reproduce the global transform, and the global transform's translation must
    # equal the observed keypoint.
    frame_model = model.with_lengths(p1.measure_lengths(frame0, model))
    theta0, root_angle0 = p1.extract_angles(frame0, frame_model)
    T_local = p1.local_transforms(theta0, frame_model)
    T_root = p1.translation(*frame0[model.joint_index[model.root]]) @ p1.rot_z(root_angle0)

    chain_err = 0.0
    for joint in ('l_wrist', 'r_ankle', 'head'):
        T_chain = p1.chain_product(T_local, T_root, frame_model, joint)
        chain_err = max(chain_err, float(np.max(np.abs(T_chain - T_global[joint]))))
    recon = p1.joint_positions_from_transforms(T_global, model)
    pos_err = float(np.max(np.linalg.norm(recon - frame0, axis=1)))

    chain = ' -> '.join([model.root] + [model.bones[b][1] for b in model.bone_path['l_wrist']])
    print(f'\nchain: {chain}')
    print(f'max |chain product - global transform| : {chain_err:.3e}')
    print(f'max |transform translation - keypoint| : {pos_err:.3e}')
    results['phase1'] = (chain_err < 1e-10 and pos_err < 1e-10, chain_err, pos_err)

    # ---------------------------------------------------------------- Phase 2
    header('PHASE 2 - SVD denoising')
    k = p2.choose_rank(noisy)
    denoised = p2.denoise_keypoints(noisy, k)

    s = p2.singular_values(noisy)
    print(f'sequence matrix: {noisy.shape[0]} frames x {noisy.shape[1]} coordinates')
    print(f'top singular values: {np.array2string(s[:8], precision=3)}')
    print(f'  drop after #1: {s[0] / s[1]:.1f}x, then a flat plateau (the noise floor)')
    print(f'rank from spectral elbow : k = {k}          <- used')
    print(f'rank from noise floor    : k = {p2.noise_floor_rank(noisy)}')
    print(f'rank from 95% energy     : k = {p2.rank_by_energy(noisy, 0.95)}'
          f'         <- the rule of thumb that fails here')

    err_raw = p2.rmse(noisy, clean)
    err_den = p2.rmse(denoised, clean)
    ks, sweep = p2.rank_sweep(noisy, clean)
    print(f'\nRMSE vs ground truth, raw      : {err_raw:.5f}')
    print(f'RMSE vs ground truth, denoised : {err_den:.5f}   ({err_raw / err_den:.1f}x better)')
    print(f'best rank in sweep             : k = {int(ks[np.argmin(sweep)])} '
          f'(RMSE {sweep.min():.5f})')

    # Noise removal is only half the criterion - the *motion* has to survive. Compare
    # the mean-removed (i.e. purely dynamic) part of each sequence against the truth.
    motion_true = clean - clean.mean(axis=0)
    motion_den = denoised - denoised.mean(axis=0)
    fidelity = float(np.corrcoef(motion_den.ravel(), motion_true.ravel())[0, 1])
    kept = float(np.linalg.norm(motion_den) / np.linalg.norm(motion_true))
    print(f'motion fidelity (corr with true motion): {fidelity:.4f}')
    print(f'motion energy retained                 : {kept:.4f} of truth')
    results['phase2'] = (err_den < err_raw / 2 and fidelity > 0.96 and 0.85 < kept < 1.15,
                         err_raw, err_den)

    # ---------------------------------------------------------------- Phase 3
    header('PHASE 3 - Joint angles via Jacobian IK')

    # (a) analytic Jacobian == finite differences
    x_probe = p3.initial_guess(model.frame(denoised, 0), model)
    J_err = float(np.max(np.abs(p3.kinematic_jacobian(x_probe, model)
                                - p3.numerical_jacobian(x_probe, model))))
    print(f'analytic vs numerical Jacobian, max error: {J_err:.3e}')

    # (b) the graded gate: cold-start IK on the arm chain, exactly-reachable target
    arm = model.subchain(ARM_CHAIN)
    x_true = np.array([0.0, 0.0, np.deg2rad(-115.0), np.deg2rad(55.0)])
    target = p3.forward_kinematics(x_true, arm)
    x_cold = np.array([0.0, 0.0, 0.0, 0.0])
    arm_res = p3.estimate_angles(target, arm, x0=x_cold)
    arm_resid = float(np.max(arm_res.residual_per_joint))
    print(f'\narm chain {ARM_CHAIN}, cold start from theta = 0:')
    print(f'  true angles (deg)  : {np.array2string(np.degrees(x_true[2:]), precision=3)}')
    print(f'  solved angles (deg): {np.array2string(arm_res.angles_deg, precision=3)}')
    print(f'  iterations         : {arm_res.iterations}')
    print(f'  max per-joint reprojection residual: {arm_resid:.3e}')

    # (c) damping vs plain pseudoinverse at a near-singular (outstretched) pose
    x_straight = np.array([0.0, 0.0, 0.0, 1e-3])     # arm all but fully extended
    reach = p3.forward_kinematics(x_straight, arm)[arm.joint_index['l_wrist']] + [0.05, 0.0]
    cmp = p3.compare_pinv_vs_dls(arm, 'l_wrist', x_straight, reach, lam=0.05, steps=30)
    print(f'\nnear-singular pose (arm straight, root pinned, target 0.05 out of reach):')
    print(f'  smallest singular value of J: {cmp["pinv"]["smallest_singular_value"]:.2e}')
    for name in ('pinv', 'dls'):
        c = cmp[name]
        print(f'  {name:5s}: max joint step {c["max_joint_step_rad"]:10.4f} rad, '
              f'final error {c["final_error"]:.4f}')
    damping_helps = (cmp['dls']['max_joint_step_rad'] < cmp['pinv']['max_joint_step_rad'] / 10
                     and cmp['dls']['final_error'] <= cmp['pinv']['final_error'] + 1e-9)

    # (d) the real job: fit every frame of the denoised sequence
    lengths = model.calibrate_lengths(denoised)
    fitted = model.with_lengths(lengths)
    print('\ncalibrated bone lengths (median observed vs nominal):')
    for b, (parent, child, nominal) in enumerate(model.bones[:5]):
        print(f'  {parent:>10s} -> {child:<11s} {lengths[b]:.4f}  (nominal {nominal:.2f})')
    print(f'  ... {model.n_bones - 5} more')

    thetas, roots, residuals = p3.estimate_angles_sequence(denoised, fitted)
    print(f'\nfitted {len(thetas)} frames, {fitted.n_dof} DOF each '
          f'({2 * fitted.n_joints} residuals per frame)')
    print(f'reprojection residual per joint: mean {residuals.mean():.5f}, '
          f'max {residuals.max():.5f}')
    print(f'  (bounded below by the ~{np.mean(np.abs(clean - denoised)):.4f} '
          f'model/data mismatch - the synthetic limbs are not perfectly rigid)')
    results['phase3'] = (J_err < 1e-6 and arm_resid < 1e-3 and damping_helps, J_err, arm_resid)

    # ---------------------------------------------------------------- Phase 4
    header('PHASE 4 - Pose space via PCA')
    pca = PoseSpaceModel().fit(thetas)
    n90 = pca.n_components_for(0.90)
    n99 = pca.n_components_for(0.99)
    print(f'pose matrix: {thetas.shape[0]} frames x {thetas.shape[1]} joint angles')
    print(f'explained variance ratio (top 6): '
          f'{np.array2string(pca.explained_variance_ratio_[:6], precision=4)}')
    print(f'components for 90% variance: {n90}')
    print(f'components for 99% variance: {n99}')

    codes = pca.encode(thetas, max(2, n90))
    err90 = pca.reconstruction_error(thetas, n90)
    spread = float(np.std(thetas))
    print(f'\nrank-{n90} reconstruction RMS error: {np.degrees(err90):.4f} deg '
          f'(pose std {np.degrees(spread):.3f} deg)')
    print(f'compression: {thetas.shape[1]} angles -> {n90} coefficients per frame')

    # Anomaly detection: corrupt one frame and check it stands out.
    odd = thetas[len(thetas) // 2].copy()
    odd[model.bone_of_joint['l_elbow']] += np.deg2rad(70.0)
    scores = pca.anomaly_score(thetas, n90)
    odd_score = pca.anomaly_score(odd, n90)
    print(f'anomaly score: normal frames max {scores.max():.2f}, '
          f'injected bad pose {odd_score:.2f} ({odd_score / scores.max():.0f}x)')
    results['phase4'] = (n90 <= 5 and odd_score > scores.max(), n90, odd_score / scores.max())

    # ---------------------------------------------------------------- Phase 5
    header('PHASE 5 - Visualization')
    if make_figures:
        import phase5_visualize as p5
        paths = [
            p5.plot_singular_spectrum(noisy, clean, k),
            p5.plot_ik_convergence(
                [arm_res.cost_history,
                 p3.estimate_angles(model.frame(denoised, 0), fitted,
                                    x0=np.zeros(fitted.n_dof)).cost_history],
                ['arm chain, cold start', 'full body, cold start']),
            p5.plot_pose_space(pca, codes),
            p5.plot_summary_frame(noisy, denoised, thetas, roots, fitted),
            p5.animate_pipeline(noisy, denoised, thetas, roots, fitted, codes),
        ]
        for p in paths:
            print(f'  wrote {os.path.relpath(p, os.path.dirname(os.path.abspath(__file__)))}')
        results['phase5'] = (all(os.path.getsize(p) > 0 for p in paths), len(paths), 0)
    else:
        print('  skipped (--no-figures)')
        results['phase5'] = (True, 0, 0)

    # ---------------------------------------------------------------- Report
    header('EVALUATION CRITERIA')
    ok1, chain_err, pos_err = results['phase1']
    ok2, err_raw, err_den = results['phase2']
    ok3, J_err, arm_resid = results['phase3']
    ok4, n90, ratio = results['phase4']
    ok5, n_figs, _ = results['phase5']
    lines = [
        (ok1, 'Phase 1: transforms compose correctly along root->wrist',
         f'max error {chain_err:.1e}'),
        (ok2, 'Phase 2: SVD denoising cuts noise without losing motion',
         f'RMSE {err_raw:.4f} -> {err_den:.4f}'),
        (ok3, 'Phase 3: arm-chain IK residual < 1e-3, damping handles singularities',
         f'residual {arm_resid:.1e}, Jacobian error {J_err:.1e}'),
        (ok4, 'Phase 4: PCA retains 90% of variance in <= 5 components',
         f'{n90} component(s), anomaly {ratio:.1f}x the normal max'),
        (ok5, 'Phase 5: animation and figures render without crashing',
         f'{n_figs} file(s) written' if n_figs else 'skipped'),
    ]
    for ok, text, detail in lines:
        print(f'  [{"PASS" if ok else "FAIL"}] {text}\n         {detail}')

    all_ok = all(ok for ok, _, _ in lines)
    print(f'\n{"ALL CRITERIA PASSED" if all_ok else "SOME CRITERIA FAILED"}')
    return all_ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--frames', type=int, default=100, help='number of frames to synthesize')
    ap.add_argument('--seed', type=int, default=42, help='random seed for the synthetic data')
    ap.add_argument('--no-figures', action='store_true', help='skip all matplotlib output')
    args = ap.parse_args()
    return 0 if run(args.frames, not args.no_figures, args.seed) else 1


if __name__ == '__main__':
    sys.exit(main())
