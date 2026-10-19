"""The visual odometry pipeline: two implementations of README Phase 3's trajectory
integration, so the "does scale drift?" comparison the README asks for has real
numbers behind it, not just a plausible-sounding claim.

`run_vo_pairwise_scale` is the README's own described scale-recovery strategy taken
literally: bootstrap-and-forget every consecutive pair via a fresh essential-matrix
decomposition (unit translation), then rescale each step by the median-depth ratio of
landmarks triangulated from the previous and current pairs. The README itself flags
this as unreliable ("drifts badly over a long run"), and the comparison in
`phase3_trajectory.py` is what turns that into a measured number instead of a
disclaimer.

`run_vo_pnp_map` is `HINTS.md`'s fix: maintain a running map of triangulated 3D
landmarks (in a fixed world frame = frame 0's camera pose) and estimate every new
frame's pose by **PnP against that map**, not by re-decomposing a fresh essential
matrix. Because the map's scale is fixed once (at the bootstrap step) and never
re-guessed, scale flows through the whole chain instead of compounding a fresh guess
every frame. This is the primary pipeline `main.py` reports as "the" VO result.

Both guard against two degenerate-motion failure modes `HINTS.md` calls out
explicitly: low RANSAC/PnP inlier counts (implausible pose -> constant-velocity
fallback, reusing the last relative motion) and near-zero median optical flow (no
parallax -> don't even attempt an essential-matrix estimate, which is undefined for
pure rotation/stationary frames -- go straight to the fallback).
"""

import numpy as np

import features
import geometry as geo
import kitti


def _orthogonalize(R):
    """Project onto the nearest proper rotation (SVD). `kitti.invert_pose`'s R^T
    inverse is only exact for an exactly-orthogonal R; composing many poses in a row
    (as a multi-hundred-frame VO chain does) accumulates float error in R fast enough
    that skipping this eventually breaks that assumption -- see SOLUTION.md for a
    worked repro (an unchecked 1e-15-per-step rotation error, round-tripped through
    `_rel_pose_from_absolute` every frame, compounds into a diverging trajectory well
    within a few dozen frames, not the thousands one might expect from float64 alone).
    """
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0:
        R_ortho = U @ np.diag([1.0, 1.0, -1.0]) @ Vt
    return R_ortho


def _rel_pose_from_absolute(T_prev_cw, T_curr_cw):
    """T_rel such that T_curr_cw = T_rel @ T_prev_cw."""
    return T_curr_cw @ kitti.invert_pose(T_prev_cw)


def _to_T(R, t):
    T = np.eye(4)
    T[:3, :3] = _orthogonalize(R)
    T[:3, 3] = t
    return T


def _reprojection_errors(X, p_obs, P):
    """Vectorized reprojection error (px) for N points against one camera -- a
    batched version of `geometry.reprojection_error`'s single-point loop, used here
    (not that function) purely for speed over hundreds of points per frame."""
    Xh = np.column_stack([X, np.ones(len(X))])
    ph = (P @ Xh.T).T
    p_proj = ph[:, :2] / ph[:, 2:3]
    return np.linalg.norm(p_proj - p_obs, axis=1)


# --------------------------------------------------------------- naive baseline

def estimate_scale_via_depth_ratio(img_a, img_b, img_c, K, Rab, tab_scaled, Rbc, tbc_unit,
                                   min_common=8, min_depth=0.1):
    """README Phase 3's median-depth-ratio scale recovery: triangulate points common
    to (a,b) and (b,c), express both sets of depths *at camera b*, and take the
    median ratio metric-depth-at-b / unit-scale-depth-at-b as the scale to apply to
    `tbc_unit`.

    `common_a/b/c` are found by matching a-b and b-c independently, then pairing
    the two matches whose image-b pixel coordinates coincide (within 2 px) --
    ORB's `detectAndCompute` is not guaranteed to return the same keypoint indices
    across two separate calls on the same image, so index-based reuse would silently
    drop most of the overlap.

    Returns a scalar scale, or None if there isn't enough common geometry to trust.
    """
    p_a, p_b1 = features.match_features(img_a, img_b)
    p_b2, p_c = features.match_features(img_b, img_c)
    if len(p_b1) < min_common or len(p_b2) < min_common:
        return None

    diffs = np.linalg.norm(p_b1[:, None, :] - p_b2[None, :, :], axis=2)
    nearest = np.argmin(diffs, axis=1)
    nearest_dist = diffs[np.arange(len(p_b1)), nearest]
    keep = nearest_dist < 2.0
    if keep.sum() < min_common:
        return None

    common_a, common_b, common_c = p_a[keep], p_b1[keep], p_c[nearest[keep]]

    P_a = geo.make_P(K, np.eye(3), np.zeros(3))
    P_b_from_a = geo.make_P(K, Rab, tab_scaled)
    X_at_a = geo.triangulate_dlt(common_a, common_b, P_a, P_b_from_a)
    metric_depth_at_b = ((Rab @ X_at_a.T).T + tab_scaled)[:, 2]

    P_b = geo.make_P(K, np.eye(3), np.zeros(3))
    P_c_from_b = geo.make_P(K, Rbc, tbc_unit)
    X_at_b = geo.triangulate_dlt(common_b, common_c, P_b, P_c_from_b)
    unit_depth_at_b = X_at_b[:, 2]

    valid = (metric_depth_at_b > min_depth) & (unit_depth_at_b > min_depth) & \
        np.isfinite(metric_depth_at_b) & np.isfinite(unit_depth_at_b)
    if valid.sum() < 5:
        return None
    return float(np.median(metric_depth_at_b[valid] / unit_depth_at_b[valid]))


def run_vo_pairwise_scale(sequence, K, n_frames=None, ransac_threshold=1.0, seed=0):
    """Naive baseline: fresh E-decomposition every pair, median-depth-ratio rescaling.
    Returns a dict with 'poses' (T_wc list) and 'diagnostics' (per-frame dicts)."""
    n = n_frames if n_frames is not None else sequence.n_frames
    imgs = [sequence.get_image(i) for i in range(n)]

    poses_cw = [np.eye(4)]
    diagnostics = [{'mode': 'origin', 'n_inliers': 0, 'scale': 1.0}]

    R01, t01, n_in = geo.recover_relative_pose(imgs[0], imgs[1], K,
                                               ransac_threshold=ransac_threshold, seed=seed)
    if R01 is None:
        raise RuntimeError('bootstrap (frame 0->1) failed')
    poses_cw.append(_to_T(R01, t01) @ poses_cw[0])
    diagnostics.append({'mode': 'bootstrap_E', 'n_inliers': n_in, 'scale': 1.0})

    prev_rel = (R01, t01)
    scale_prev = 1.0

    for k in range(2, n):
        R_rel, t_rel, n_in = geo.recover_relative_pose(imgs[k - 1], imgs[k], K,
                                                       ransac_threshold=ransac_threshold,
                                                       seed=seed + k)
        mflow = features.median_flow(imgs[k - 1], imgs[k])
        degenerate = mflow < 2.0

        if R_rel is None or n_in < 20 or degenerate:
            R_rel, t_rel = prev_rel
            scale = scale_prev
            mode = 'constant_velocity_fallback'
        else:
            R_ab, t_ab_scaled = prev_rel[0], prev_rel[1] * scale_prev
            scale = estimate_scale_via_depth_ratio(imgs[k - 2], imgs[k - 1], imgs[k], K,
                                                   R_ab, t_ab_scaled, R_rel, t_rel)
            if scale is None or not np.isfinite(scale) or scale <= 0:
                scale = scale_prev
            mode = 'pairwise_E_depth_ratio'

        T_rel = _to_T(R_rel, t_rel * scale)
        poses_cw.append(T_rel @ poses_cw[-1])
        diagnostics.append({'mode': mode, 'n_inliers': n_in, 'scale': scale})
        prev_rel = (R_rel, t_rel)
        scale_prev = scale

    poses_wc = [kitti.invert_pose(T) for T in poses_cw]
    return {'poses': poses_wc, 'diagnostics': diagnostics}


# ---------------------------------------------------------------- primary pipeline

def run_vo_pnp_map(sequence, K, n_frames=None, feature_method='orb', max_features=2000,
                   pnp_threshold=4.0, min_pnp_matches=20, min_parallax_deg=1.0,
                   median_flow_threshold=2.0, map_max_age=8, seed=0):
    """Primary VO: bootstrap via E (unit scale, arbitrary -- Sim(3) alignment absorbs
    it for evaluation), then PnP against a running triangulated-landmark map for
    every later frame, so scale is set once and propagated rather than re-guessed.

    Returns a dict: 'poses' (T_wc list, length n_frames), 'diagnostics' (per-frame
    dicts: mode, n_inliers, median_flow, n_map_points), 'map_points' (final, pruned,
    active map), 'all_map_points' (every landmark ever added, id -> 3D position,
    *never* pruned -- ba.py's windowed BA needs a landmark's position even if it was
    later dropped from the active matching map), 'observations_by_frame' (frame_idx
    -> {landmark_id: (u,v)} for each frame's PnP *inlier* correspondences -- the raw
    material `ba.py`'s windowed bundle adjustment runs on; only present for frames
    where PnP-against-map actually succeeded).
    """
    n = n_frames if n_frames is not None else sequence.n_frames
    imgs = [sequence.get_image(i) for i in range(n)]

    poses_cw = [np.eye(4)]
    diagnostics = [{'mode': 'origin', 'n_inliers': 0, 'median_flow': None, 'n_map_points': 0}]

    # Bootstrap is done directly here (not via geometry.recover_relative_pose) because
    # the map needs the *actual* E-RANSAC-verified correspondences and their keypoint
    # indices (for descriptors) -- recover_relative_pose's README-mandated signature
    # only returns (R, t, n_inliers). Triangulating from the *raw*, un-RANSAC'd match
    # set instead (an earlier version of this function did exactly that) corrupts
    # roughly the outlier fraction of the map with internally-consistent-looking but
    # geometrically wrong (descriptor, 3D position) pairs -- plausible-looking
    # descriptors tied to nonsense positions, poisoning every later frame's PnP
    # against them. See SOLUTION.md for the measured before/after.
    match01 = features.match_features_full(imgs[0], imgs[1], feature_method, max_features)
    E01, inlier01 = geo.ransac_E(match01['p1'], match01['p2'], K, seed=seed)
    if E01 is None or inlier01.sum() < 8:
        raise RuntimeError('bootstrap (frame 0->1) failed -- insufficient features/inliers')

    p1_in, p2_in = match01['p1'][inlier01], match01['p2'][inlier01]
    idx2_in = match01['idx2'][inlier01]
    candidates = geo.decompose_essential_matrix(E01)
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(p1_in), min(30, len(p1_in)), replace=False)
    counts = [geo.count_positive_depth(Rc, tc, p1_in[sample], p2_in[sample], K) for Rc, tc in candidates]
    R01, t01 = candidates[int(np.argmax(counts))]
    t01 = -t01  # see geometry.recover_relative_pose's docstring for this correction
    n_in01 = int(inlier01.sum())

    poses_cw.append(_to_T(R01, t01) @ poses_cw[0])
    diagnostics.append({'mode': 'bootstrap_E', 'n_inliers': n_in01,
                       'median_flow': features.median_flow(imgs[0], imgs[1]), 'n_map_points': 0})

    P0 = geo.make_P(K, np.eye(3), np.zeros(3))
    P1 = geo.make_P(K, R01, t01)
    X01 = geo.triangulate_dlt(p1_in, p2_in, P0, P1)
    C0 = geo.camera_center(np.eye(3), np.zeros(3))
    C1 = geo.camera_center(R01, t01)
    par = geo.parallax_angle_deg(C0, C1, X01)
    good = (par > min_parallax_deg) & (X01[:, 2] > 0.1)

    map_pts, map_desc, map_last_frame = {}, {}, {}
    all_map_points = {}
    observations_by_frame = {1: {}}
    next_id = 0
    for j in np.where(good)[0]:
        map_pts[next_id] = X01[j]
        map_desc[next_id] = match01['des2'][idx2_in[j]]
        map_last_frame[next_id] = 1
        all_map_points[next_id] = X01[j]
        observations_by_frame[1][next_id] = tuple(p2_in[j])
        next_id += 1
    diagnostics[-1]['n_map_points'] = len(map_pts)

    prev_img = imgs[1]
    prev_pose_cw = poses_cw[1]
    prev_rel = (R01, t01)
    prev_kp, prev_des = match01['kp2'], match01['des2']

    for k in range(2, n):
        img_k = imgs[k]
        mflow = features.median_flow(prev_img, img_k)
        degenerate = mflow < median_flow_threshold
        kp_k, des_k = features.detect_features(img_k, feature_method, max_features)

        mode, R_k, t_k, n_inliers = None, None, None, 0
        # Keypoint indices in img_k already tied to an existing map landmark this
        # frame -- excluded below from "new landmark" triangulation. Without this,
        # every already-tracked point gets *re*-triangulated and re-added as if new,
        # every single frame; the map then balloons (hundreds of duplicate entries
        # per frame, thousands within ~15 frames) and matching against it degrades
        # fast as near-duplicate descriptors make the ratio test increasingly
        # ambiguous -- this was the actual reason PnP kept failing, not RANSAC bad
        # luck (see SOLUTION.md for the measured map-growth-vs-PnP-success curve).
        used_k_idx = set()

        if not degenerate and len(map_desc) >= min_pnp_matches and des_k is not None:
            landmark_ids = np.array(list(map_desc.keys()))
            if len(landmark_ids) >= 2:
                map_des_arr = np.array([map_desc[i] for i in landmark_ids])
                q_idx, ref_idx = features.match_to_descriptors(des_k, map_des_arr, feature_method)
                if len(q_idx) >= min_pnp_matches:
                    corr_2d = np.float32([kp_k[i].pt for i in q_idx])
                    corr_3d = np.array([map_pts[landmark_ids[i]] for i in ref_idx])
                    R_c, t_c, inlier_mask = geo.pnp_ransac(corr_3d, corr_2d, K,
                                                           threshold=pnp_threshold,
                                                           seed=seed + k)
                    if R_c is not None and inlier_mask.sum() >= min_pnp_matches:
                        R_k, t_k = R_c, t_c
                        n_inliers = int(inlier_mask.sum())
                        mode = 'pnp_map'
                        frame_obs = {}
                        for lm_id, keep, qi in zip(landmark_ids[ref_idx], inlier_mask, q_idx):
                            if keep:
                                map_last_frame[lm_id] = k
                                frame_obs[int(lm_id)] = tuple(kp_k[int(qi)].pt)
                        observations_by_frame[k] = frame_obs
                        used_k_idx.update(int(qi) for qi in q_idx)

        if mode is None:
            # Fallback, in two tiers. A pure "reuse the last relative motion forever"
            # constant-velocity model can't track genuine speed or turn-rate changes
            # over a run where PnP-against-map succeeds only occasionally (frame-to-
            # frame-only mapping with no keyframing is, honestly, fragile -- see
            # SOLUTION.md), so first try a fresh E-based *direction* estimate (cheap,
            # no map needed) and inherit only the *scale* from the last known-good
            # step (E alone can't recover scale; this is still honestly monocular --
            # no ground truth involved). Only fall back to true constant-velocity
            # (reusing prev_rel verbatim) if even that fails or the motion is
            # degenerate.
            R_rel = t_rel = None
            if not degenerate:
                R_dir, t_dir, n_e = geo.recover_relative_pose(
                    prev_img, img_k, K, seed=seed + k,
                    precomputed1=(prev_kp, prev_des), precomputed2=(kp_k, des_k))
                if R_dir is not None and n_e >= min_pnp_matches:
                    scale = np.linalg.norm(prev_rel[1])
                    R_rel, t_rel = R_dir, t_dir * scale
                    mode = 'fallback_E_direction'
                    n_inliers = n_e
            if R_rel is None:
                # True constant-velocity: prev_rel is reused directly rather than
                # round-tripped through _rel_pose_from_absolute -- see
                # _orthogonalize's docstring for why that round-trip is the thing
                # that actually blows up a long constant-velocity run (it, not plain
                # repeated composition, is where the feedback loop lives).
                R_rel, t_rel = prev_rel
                mode = 'constant_velocity_fallback'

            T_k_cw = _to_T(R_rel, t_rel) @ prev_pose_cw
            R_k, t_k = T_k_cw[:3, :3], T_k_cw[:3, 3]
            new_rel = (R_rel, t_rel)
        else:
            T_k_cw = _to_T(R_k, t_k)
            rel_T = _rel_pose_from_absolute(prev_pose_cw, T_k_cw)
            new_rel = (rel_T[:3, :3], rel_T[:3, 3])

        poses_cw.append(T_k_cw)
        prev_rel = new_rel

        # New landmarks: match the previous frame's descriptors directly against
        # this frame's (both already detected above -- no second detectAndCompute),
        # keeping only correspondences that (a) aren't already covered by an
        # existing landmark and (b) triangulate to a geometrically consistent point.
        if prev_des is not None and des_k is not None:
            pi_idx, ki_idx = features.match_to_descriptors(prev_des, des_k, feature_method)
            fresh = np.array([ki not in used_k_idx for ki in ki_idx]) if len(ki_idx) else \
                np.zeros(0, dtype=bool)
            if fresh.sum() >= 8:
                pi_f, ki_f = pi_idx[fresh], ki_idx[fresh]
                p_prev = np.float32([prev_kp[i].pt for i in pi_f])
                p_k = np.float32([kp_k[i].pt for i in ki_f])

                P_prev = geo.make_P(K, prev_pose_cw[:3, :3], prev_pose_cw[:3, 3])
                P_k = geo.make_P(K, R_k, t_k)
                X_new = geo.triangulate_dlt(p_prev, p_k, P_prev, P_k)
                C_prev = geo.camera_center(prev_pose_cw[:3, :3], prev_pose_cw[:3, 3])
                C_k = geo.camera_center(R_k, t_k)
                par = geo.parallax_angle_deg(C_prev, C_k, X_new)
                Pc_k = (R_k @ X_new.T).T + t_k
                # Reprojection-consistency filter, not another 8-point RANSAC: the
                # poses are already trusted (from PnP), so a genuinely-correct
                # correspondence must reproject accurately into *both* of them,
                # while a wrong one generally won't (the same reasoning, and the
                # same bug before this was added, as the bootstrap map above).
                err_prev = _reprojection_errors(X_new, p_prev, P_prev)
                err_k = _reprojection_errors(X_new, p_k, P_k)
                good_new = ((par > min_parallax_deg) & (Pc_k[:, 2] > 0.1) &
                           (err_prev < pnp_threshold) & (err_k < pnp_threshold))
                for j in np.where(good_new)[0]:
                    map_pts[next_id] = X_new[j]
                    map_desc[next_id] = des_k[ki_f[j]]
                    map_last_frame[next_id] = k
                    all_map_points[next_id] = X_new[j]
                    next_id += 1

        prev_kp, prev_des = kp_k, des_k

        stale = [i for i, last in map_last_frame.items() if k - last > map_max_age]
        for i in stale:
            del map_pts[i]
            del map_desc[i]
            del map_last_frame[i]

        diagnostics.append({'mode': mode, 'n_inliers': n_inliers, 'median_flow': mflow,
                           'n_map_points': len(map_pts)})
        prev_img = img_k
        prev_pose_cw = T_k_cw

    poses_wc = [kitti.invert_pose(T) for T in poses_cw]
    return {'poses': poses_wc, 'diagnostics': diagnostics, 'map_points': map_pts,
           'all_map_points': all_map_points, 'observations_by_frame': observations_by_frame}
