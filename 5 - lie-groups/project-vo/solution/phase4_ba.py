"""Phase 4 -- local bundle adjustment: sliding-window joint refinement vs
chained pairwise-only estimation, using the real per-frame 2D-3D observations
`vo.run_vo_pnp_map` already recorded (`ba.windowed_bundle_adjust` does the actual
optimization; this module scans a sequence for usable windows and aggregates).
"""

import numpy as np

import ba
import kitti


def windowed_rmse_comparison(vo_result, K, n_frames, window_size, min_shared_frames=2):
    """Slide a `window_size`-frame window across [0, n_frames) and run BA on every
    window that has enough recorded PnP observations (README: "only landmarks
    visible in >= 2 window frames"). Returns the list of successful
    `windowed_bundle_adjust` outputs (empty if none had enough shared geometry)."""
    results = []
    for start in range(0, max(n_frames - window_size + 1, 0)):
        window = list(range(start, start + window_size))
        out = ba.windowed_bundle_adjust(vo_result, K, window, min_shared_frames=min_shared_frames)
        if out is not None:
            results.append(out)
    return results


def apply_ba_to_trajectory(vo_result, ba_results, n_frames):
    """A 'with-BA' trajectory: start from vo_result's poses, and for every frame
    refined by at least one BA window, take the refined pose from the *last* such
    window (the one with the most temporal context)."""
    poses = [T.copy() for T in vo_result['poses'][:n_frames]]
    for out in ba_results:
        for f, T_refined in out['poses'].items():
            poses[f] = T_refined
    return poses


def rmse_table(vo_result, K, n_frames, gt_poses, window_sizes=(3, 5, 10), min_shared_frames=2):
    """README Phase 4 deliverable: reprojection RMSE (pairwise-only vs windowed BA)
    for W in {3, 5, 10}, plus each window size's effect on whole-trajectory ATE.

    Returns a list of per-W dicts: W, n_windows, rmse_before/after (mean over all
    successfully-optimized windows, reprojection px), reduction_pct, ate_before/after
    (whole-trajectory Sim(3)-aligned ATE, m).
    """
    gt_pos = np.array([p[:3, 3] for p in gt_poses])
    est_pos = np.array([p[:3, 3] for p in vo_result['poses'][:n_frames]])
    aligned_before, _ = kitti.align_trajectory_sim3(est_pos, gt_pos)
    ate_before = kitti.ate_rmse(aligned_before, gt_pos)

    rows = []
    for W in window_sizes:
        results = windowed_rmse_comparison(vo_result, K, n_frames, W, min_shared_frames)
        if not results:
            rows.append({'W': W, 'n_windows': 0, 'rmse_before': None, 'rmse_after': None,
                        'reduction_pct': None, 'ate_before': ate_before, 'ate_after': None})
            continue

        before = float(np.mean([r['rmse_before'] for r in results]))
        after = float(np.mean([r['rmse_after'] for r in results]))
        ba_traj = apply_ba_to_trajectory(vo_result, results, n_frames)
        ba_pos = np.array([p[:3, 3] for p in ba_traj])
        aligned_after, _ = kitti.align_trajectory_sim3(ba_pos, gt_pos)
        ate_after = kitti.ate_rmse(aligned_after, gt_pos)

        rows.append({'W': W, 'n_windows': len(results), 'rmse_before': before, 'rmse_after': after,
                    'reduction_pct': 100.0 * (before - after) / before if before > 0 else None,
                    'ate_before': ate_before, 'ate_after': ate_after, 'results': results})
    return rows
