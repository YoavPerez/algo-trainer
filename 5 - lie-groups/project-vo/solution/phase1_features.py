"""Phase 1 -- feature tracking pipeline: ORB+ratio-test matching (Option A) vs KLT
optical flow (Option B), compared head-to-head on identical frame pairs, plus the
persistent multi-frame track-length distribution KLT gives for free.
"""

import numpy as np

import features
import geometry as geo


def compare_strategies(sequence, K, frame_indices, ransac_threshold=1.0):
    """For each i in frame_indices, match frame i -> i+1 both ways, RANSAC-E both,
    and report match/inlier counts. Returns a list of per-pair dicts."""
    rows = []
    for i in frame_indices:
        img1, img2 = sequence.get_image(i), sequence.get_image(i + 1)

        p1_orb, p2_orb = features.match_features(img1, img2)
        n_orb_inliers = 0
        if len(p1_orb) >= 8:
            E, inliers = geo.ransac_E(p1_orb, p2_orb, K, threshold=ransac_threshold, seed=i)
            n_orb_inliers = int(inliers.sum()) if E is not None else 0

        p1_klt, p2_klt, _ = features.klt_track(img1, img2)
        n_klt_inliers = 0
        if len(p1_klt) >= 8:
            E, inliers = geo.ransac_E(p1_klt, p2_klt, K, threshold=ransac_threshold, seed=i)
            n_klt_inliers = int(inliers.sum()) if E is not None else 0

        rows.append({'frame': i, 'orb_matches': len(p1_orb), 'orb_inliers': n_orb_inliers,
                    'klt_matches': len(p1_klt), 'klt_inliers': n_klt_inliers})
    return rows


def track_length_histogram(sequence, n_frames, max_corners=2000, min_active=800):
    """Persistent KLT tracks over `n_frames`; returns the list of track lengths
    (README deliverable: 'how many frames does a typical feature survive?')."""
    tracker = features.KLTTracker(max_corners=max_corners, min_active=min_active)
    for i in range(n_frames):
        tracker.step(sequence.get_image(i))
    return tracker.all_lengths()


def minimum_correspondences_experiment(sequence, K, frame_idx, ransac_threshold=1.0, seed=0,
                                       sample_sizes=(8, 12, 20, 30, 50, 100, 300)):
    """README key question: what's the minimum number of correspondences needed for
    a reliable essential matrix? Subsample a real, full correspondence set down to
    increasing sizes, re-estimate E each time, and compare rotation error against
    the full-sample estimate (the best available reference, since exact per-match
    ground truth doesn't exist for real feature matches).
    """
    img1, img2 = sequence.get_image(frame_idx), sequence.get_image(frame_idx + 1)
    p1, p2 = features.match_features(img1, img2)
    if len(p1) < max(sample_sizes):
        return []

    R_ref, t_ref, _ = geo.recover_relative_pose(img1, img2, K, ransac_threshold=ransac_threshold,
                                                seed=seed)
    if R_ref is None:
        return []

    rng = np.random.default_rng(seed)
    rows = []
    for n_sub in sample_sizes:
        idx = rng.choice(len(p1), n_sub, replace=False)
        p1_sub, p2_sub = p1[idx], p2[idx]
        E_sub, inl_sub = geo.ransac_E(p1_sub, p2_sub, K, threshold=ransac_threshold,
                                      n_iter=500, seed=seed)
        if E_sub is None or inl_sub.sum() < 8:
            rows.append({'n': n_sub, 'n_inliers': int(inl_sub.sum()), 'rot_err_deg': None})
            continue
        candidates = geo.decompose_essential_matrix(E_sub)
        p1_in, p2_in = p1_sub[inl_sub], p2_sub[inl_sub]
        sample = np.arange(min(20, len(p1_in)))
        counts = [geo.count_positive_depth(Rc, tc, p1_in[sample], p2_in[sample], K)
                 for Rc, tc in candidates]
        R_sub, t_sub = candidates[int(np.argmax(counts))]
        rows.append({'n': n_sub, 'n_inliers': int(inl_sub.sum()),
                    'rot_err_deg': geo.rotation_error_deg(R_sub, R_ref)})
    return rows
