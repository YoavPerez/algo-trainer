"""Phase 2 -- essential matrix and relative pose recovery.

`geometry.recover_relative_pose` *is* the README's `recover_relative_pose(img1, img2,
K)` deliverable; this module runs it over a sequence and scores it against ground
truth, and separately tests the cheirality check in isolation (the README's other
Phase 2 deliverable: "implement the cheirality check yourself in a test").
"""

import numpy as np

import features
import geometry as geo
import kitti


def per_frame_pose_errors(sequence, K, n_frames, ransac_threshold=1.0, seed=0):
    """Run recover_relative_pose on every consecutive pair; compare to the ground
    truth relative motion. Returns a list of per-frame dicts."""
    rows = []
    for i in range(n_frames - 1):
        img1, img2 = sequence.get_image(i), sequence.get_image(i + 1)
        R, t, n_in = geo.recover_relative_pose(img1, img2, K, ransac_threshold=ransac_threshold,
                                               seed=seed + i)

        T_cw_1 = kitti.invert_pose(sequence.poses[i])
        T_cw_2 = kitti.invert_pose(sequence.poses[i + 1])
        R_true = T_cw_2[:3, :3] @ T_cw_1[:3, :3].T
        t_true = T_cw_2[:3, 3] - R_true @ T_cw_1[:3, 3]

        if R is None:
            rows.append({'frame': i, 'rot_err_deg': None, 't_err_deg': None, 'n_inliers': 0})
            continue

        rot_err = geo.rotation_error_deg(R, R_true)
        t_n = t / np.linalg.norm(t)
        t_true_n = t_true / (np.linalg.norm(t_true) + 1e-12)
        t_err = np.degrees(np.arccos(np.clip(t_n @ t_true_n, -1.0, 1.0)))
        rows.append({'frame': i, 'rot_err_deg': rot_err, 't_err_deg': t_err, 'n_inliers': n_in})
    return rows


def cheirality_test(sequence, K, frame_idx, seed=0):
    """Test the cheirality check directly: build the 4 `decompose_essential_matrix`
    candidates for one real frame pair, verify exactly one scores far above the
    other three under `count_positive_depth`, and check that the selected candidate
    (after the sign correction `recover_relative_pose` applies -- see its docstring
    and SOLUTION.md) matches ground truth.

    Returns a dict: counts (the 4 candidates' cheirality scores), winner_margin
    (winner's count / second-best's count), rot_err_deg, t_err_deg (after the sign
    correction, vs GT).
    """
    img1, img2 = sequence.get_image(frame_idx), sequence.get_image(frame_idx + 1)
    p1, p2 = features.match_features(img1, img2)
    E, inliers = geo.ransac_E(p1, p2, K, seed=seed)
    if E is None:
        return None

    p1_in, p2_in = p1[inliers], p2[inliers]
    candidates = geo.decompose_essential_matrix(E)
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(p1_in), min(30, len(p1_in)), replace=False)
    counts = [geo.count_positive_depth(Rc, tc, p1_in[sample], p2_in[sample], K)
             for Rc, tc in candidates]

    sorted_counts = sorted(counts, reverse=True)
    margin = sorted_counts[0] / max(sorted_counts[1], 1)
    winner = int(np.argmax(counts))
    R_est, t_est = candidates[winner]
    t_est = -t_est  # geometry.recover_relative_pose's documented correction

    T_cw_1 = kitti.invert_pose(sequence.poses[frame_idx])
    T_cw_2 = kitti.invert_pose(sequence.poses[frame_idx + 1])
    R_true = T_cw_2[:3, :3] @ T_cw_1[:3, :3].T
    t_true = T_cw_2[:3, 3] - R_true @ T_cw_1[:3, 3]

    rot_err = geo.rotation_error_deg(R_est, R_true)
    t_cos = np.clip((t_est / np.linalg.norm(t_est)) @ (t_true / np.linalg.norm(t_true)), -1, 1)
    t_err = np.degrees(np.arccos(t_cos))

    return {'counts': counts, 'winner': winner, 'winner_margin': margin,
           'rot_err_deg': rot_err, 't_err_deg': t_err, 'n_inliers': int(inliers.sum())}
