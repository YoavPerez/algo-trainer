"""Phase 5 -- failure analysis: drift vs distance, degenerate-motion frames,
feature starvation, and a cv2.solvePnPRansac baseline comparison.
"""

import cv2
import numpy as np

import features
import geometry as geo
import kitti


def drift_vs_distance(est_poses, gt_poses):
    """Cumulative translation error (m, after Sim(3) alignment) as a function of
    distance traveled (m). Returns distance/error arrays plus the first distance at
    which the error exceeds 1% and 5% of distance traveled (README Phase 5.1)."""
    gt_pos = np.array([p[:3, 3] for p in gt_poses])
    est_pos = np.array([p[:3, 3] for p in est_poses])
    aligned, _ = kitti.align_trajectory_sim3(est_pos, gt_pos)
    dist = kitti.path_length(gt_pos)
    err = np.linalg.norm(aligned - gt_pos, axis=1)
    err_pct = 100.0 * err / np.maximum(dist, 1e-6)

    def first_exceed(pct, skip=10):
        idx = np.where(err_pct[skip:] > pct)[0]
        return float(dist[skip + idx[0]]) if len(idx) else None

    return {'distance': dist, 'error': err, 'error_pct': err_pct,
           'dist_at_1pct': first_exceed(1.0), 'dist_at_5pct': first_exceed(5.0)}


def _diagnose(vo_result, sequence, f):
    """Short, stable category key + a human-readable explanation for frame f's
    pose anomaly. If f falls inside one of render.py's injected ranges, that IS the
    diagnosis. Otherwise, the solver's own diagnostics for that frame usually still
    say something: a coherent-looking `pnp_map` "success" that nonetheless produced
    a wildly wrong pose is a real, distinct failure mode in its own right (bad data
    association agreeing with itself past RANSAC, not a low-texture or
    low-parallax problem) -- every bit as worth reporting as the deliberately
    injected ones, and in practice the *dominant* one in testing (see SOLUTION.md).
    """
    diag = vo_result['diagnostics'][f] if f < len(vo_result['diagnostics']) else {}
    injected = sequence.failure_annotations.get(f)
    if injected:
        return injected, diag
    mode = diag.get('mode')
    if mode == 'pnp_map':
        return 'pnp_map_misassociation', diag
    if mode in ('fallback_E_direction', 'constant_velocity_fallback'):
        return 'primary_tracking_lost', diag
    return 'unexplained', diag


def find_failure_frames(vo_result, sequence, n_worst=5):
    """Failure frames with evidence (README Phase 5.2), from two sources: (1) the
    single worst-anomaly frame *within* each injected failure range (guarantees
    every injected mode gets a representative if it caused any detectable anomaly
    at all, however small), and (2) the top organic anomalies *outside* every
    injected range (frames where something went wrong that wasn't deliberately
    caused -- see `_diagnose`). A correct, constant-ish-speed trajectory shouldn't
    have wild position jumps, so step-size anomaly is used as the "this pose looks
    wrong" signal throughout.
    """
    poses = vo_result['poses']
    pos = np.array([p[:3, 3] for p in poses])
    step = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    anomaly = np.abs(step - np.median(step))

    def make_row(f):
        category, diag = _diagnose(vo_result, sequence, f)
        return {'frame': f, 'step_size_m': float(step[f - 1]), 'mode': diag.get('mode'),
               'n_inliers': diag.get('n_inliers'), 'median_flow': diag.get('median_flow'),
               'injected_failure': category}

    rows, seen = [], set()
    ranges = {}
    for f, mode in sequence.failure_annotations.items():
        ranges.setdefault(mode, []).append(f)
    for mode, frames_in_range in ranges.items():
        candidates = [f for f in frames_in_range if 0 < f <= len(step)]
        if not candidates:
            continue
        best_f = max(candidates, key=lambda f: anomaly[f - 1])
        rows.append(make_row(best_f))
        seen.add(best_f)

    for s in np.argsort(-anomaly):
        f = int(s) + 1
        if f in seen or f in sequence.failure_annotations:
            continue
        rows.append(make_row(f))
        seen.add(f)
        if len(rows) >= max(n_worst, len(ranges)):
            break

    return sorted(rows, key=lambda r: -r['step_size_m'])


def feature_count_series(sequence, n_frames, max_corners=2000, min_active=800):
    """Number of KLT-tracked features per frame (README Phase 5.3)."""
    tracker = features.KLTTracker(max_corners=max_corners, min_active=min_active)
    counts = np.zeros(n_frames, dtype=int)
    for i in range(n_frames):
        ids, _ = tracker.step(sequence.get_image(i))
        counts[i] = len(ids)
    return counts


def solvepnpransac_baseline(K, vo_result, frame_indices, threshold=4.0):
    """README Phase 5.4: cv2.solvePnPRansac vs our pnp_ransac, on identical
    correspondences (the 2D-3D pairs `vo.run_vo_pnp_map` recorded for each
    successful PnP-against-map frame)."""
    obs_by_frame = vo_result.get('observations_by_frame', {})
    all_points = vo_result['all_map_points']

    rows = []
    for f in frame_indices:
        obs = obs_by_frame.get(f)
        if not obs or len(obs) < 6:
            continue
        lm_ids = list(obs.keys())
        pts_3d = np.array([all_points[i] for i in lm_ids], dtype=np.float64)
        pts_2d = np.array([obs[i] for i in lm_ids], dtype=np.float64)

        ok, rvec, tvec, inliers_cv = cv2.solvePnPRansac(pts_3d, pts_2d, K, None,
                                                         reprojectionError=threshold)
        if not ok:
            continue
        R_cv, _ = cv2.Rodrigues(rvec)
        t_cv = tvec.ravel()

        R_mine, t_mine, inliers_mine = geo.pnp_ransac(pts_3d, pts_2d, K, threshold=threshold)
        if R_mine is None:
            continue

        rows.append({
            'frame': f, 'n_corr': len(lm_ids),
            'cv2_inliers': int(len(inliers_cv)) if inliers_cv is not None else 0,
            'mine_inliers': int(inliers_mine.sum()),
            'rot_diff_deg': geo.rotation_error_deg(R_mine, R_cv),
            't_diff': float(np.linalg.norm(t_mine - t_cv)),
        })
    return rows
