"""Phase 3 -- scale recovery and trajectory integration.

Runs both VO variants from `vo.py` over the same frames and scores each against
ground truth: `run_vo_pairwise_scale` (the README's own median-depth-ratio scheme,
which it explicitly says drifts) and `run_vo_pnp_map` (the primary pipeline, scale
fixed once at bootstrap and propagated via PnP against a running map).
"""

import numpy as np

import kitti
import vo


def per_step_translation_magnitude(poses):
    """(N-1,) per-step translation magnitude (meters) -- the closest analogue to
    "scale" that both VO variants share: the naive method has an explicit per-step
    scale factor to destabilize, the primary method doesn't (poses come straight out
    of PnP against a metrically-fixed map), so comparing what actually reaches the
    trajectory -- consecutive step size -- is the fair, common ground."""
    pos = np.array([p[:3, 3] for p in poses])
    return np.linalg.norm(np.diff(pos, axis=0), axis=1)


def _score(result, gt_poses, gt_pos):
    est_pos = np.array([p[:3, 3] for p in result['poses']])
    aligned, (R, t, s) = kitti.align_trajectory_sim3(est_pos, gt_pos)
    ate = kitti.ate_rmse(aligned, gt_pos)
    drift = kitti.translation_drift_percent(result['poses'], gt_poses)
    step_mag = per_step_translation_magnitude(result['poses'])
    stability = float(np.std(step_mag) / (np.mean(step_mag) + 1e-12))
    return {'est_pos': est_pos, 'aligned_pos': aligned, 'ate': ate, 'drift_pct': drift,
           'sim3_scale': s, 'step_magnitude': step_mag, 'scale_stability': stability}


def run_comparison(sequence, K, n_frames, seed=0):
    """Run both VO variants and score them against ground truth.

    Returns a dict: 'naive'/'primary' (raw vo.py results), 'naive_score'/
    'primary_score' (ATE, drift%, scale stability, ...), 'gt_pos'.
    """
    gt_poses = sequence.poses[:n_frames]
    gt_pos = np.array([p[:3, 3] for p in gt_poses])

    naive = vo.run_vo_pairwise_scale(sequence, K, n_frames=n_frames, seed=seed)
    primary = vo.run_vo_pnp_map(sequence, K, n_frames=n_frames, seed=seed)

    naive_scale_series = np.array([d.get('scale', 1.0) for d in naive['diagnostics'][2:]])
    naive_explicit_stability = float(np.std(naive_scale_series) /
                                     (np.mean(naive_scale_series) + 1e-12))

    return {
        'naive': naive, 'primary': primary,
        'naive_score': _score(naive, gt_poses, gt_pos),
        'primary_score': _score(primary, gt_poses, gt_pos),
        'naive_explicit_scale_series': naive_scale_series,
        'naive_explicit_scale_stability': naive_explicit_stability,
        'gt_pos': gt_pos,
    }
