"""Bundle adjustment: README Phase 4's local, windowed refinement of a sliding
window of recent poses and their shared landmarks.

`ba_residuals_and_jacobian(phis, ts, points, K, observations)` matches NB07's
signature exactly (same three separate `(m,3)`/`(m,3)`/`(n,3)` arrays, same
`observations` dict keyed `(cam_idx, pt_idx) -> (u, v)`, same `pred - obs` residual
sign, same `[phi(3), t(3)]` per-camera column layout) -- but NB07 differentiates by
finite differences; this Jacobian is analytic, via the same SO(3) left-Jacobian
identity `camera.py` in the Module 4 calibration project solution uses:

    d(R(phi) p)/d(phi) = -hat(R(phi) p) @ left_jacobian_so3(phi)

`bundle_adjust` is NB07's hand-rolled Levenberg-Marquardt loop (gauge-fixed by
pinning camera 0, `lambda_lm` 0.5x/10x accept/reject) restated verbatim in structure.
`bundle_adjust_schur` solves the *same* normal equations via the Schur complement
(camera-point block elimination) instead of a dense solve -- NB07 demonstrates the
two agree on a toy problem; here it is the one actually used for windowed BA, since
a window's point count usually dwarfs its camera count. `build_ba_problem` packs
everything into `scipy.optimize.least_squares`'s flat-vector + sparsity-pattern
interface, exactly as the README's Phase 4 starter code sketches -- used only as a
cross-check, never as the primary solver (this module's own LM is that).
"""

import numpy as np
from scipy.sparse import lil_matrix

import geometry as geo
import kitti


# ------------------------------------------------------------------- core BA math

def ba_residuals_and_jacobian(phis, ts, points, K, observations):
    """NB07's interface, analytic Jacobian.

    Args:
        phis: (m,3) rotation vectors (world-to-camera)
        ts: (m,3) translations (world-to-camera)
        points: (n,3) 3D landmark positions
        K: (3,3) intrinsics (no skew: K[0,1] == 0)
        observations: dict (cam_idx, pt_idx) -> (u, v), iterated in sorted-key order

    Returns:
        r: (2k,) residuals, pred - obs
        J_cam: (2k, 6m), column block i = [d(r)/d(phi_i), d(r)/d(t_i)]
        J_pts: (2k, 3n)
    """
    m, n = len(phis), len(points)
    obs_list = sorted(observations.keys())
    k = len(obs_list)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

    r = np.zeros(2 * k)
    J_cam = np.zeros((2 * k, 6 * m))
    J_pts = np.zeros((2 * k, 3 * n))

    for idx, (i, j) in enumerate(obs_list):
        phi, t, X = phis[i], ts[i], points[j]
        R = geo.exp_so3(phi)
        Rp = R @ X
        Pc = Rp + t
        Xc, Yc, Zc = Pc

        u = fx * Xc / Zc + cx
        v = fy * Yc / Zc + cy
        obs_u, obs_v = observations[(i, j)]
        r[2 * idx] = u - obs_u
        r[2 * idx + 1] = v - obs_v

        dp_dPc = np.array([[fx / Zc, 0.0, -fx * Xc / Zc ** 2],
                           [0.0, fy / Zc, -fy * Yc / Zc ** 2]])
        dp_dt = dp_dPc                      # d(Pc)/d(t) = I
        dp_dX = dp_dPc @ R                  # d(Pc)/d(X) = R
        Jl = geo.left_jacobian_so3(phi)
        dp_dphi = dp_dPc @ (-geo.hat(Rp) @ Jl)

        J_cam[2 * idx:2 * idx + 2, 6 * i:6 * i + 3] = dp_dphi
        J_cam[2 * idx:2 * idx + 2, 6 * i + 3:6 * i + 6] = dp_dt
        J_pts[2 * idx:2 * idx + 2, 3 * j:3 * j + 3] = dp_dX

    return r, J_cam, J_pts


def bundle_adjust(phis0, ts0, points0, K, observations, lam0=0.01, max_iter=30, fix_gauge=True):
    """NB07's LM loop, verbatim structure: dense normal equations, gauge-fixed by
    pinning camera 0 (zero its rows/cols, identity on the diagonal block), accept
    iff cost strictly decreases (lam *= 0.5), else reject and lam *= 10.

    Returns (phis, ts, points, costs) -- costs is the per-iteration cost *before*
    each step (NB07 convention), length max_iter + 1 (includes the final cost).
    """
    m, n = len(phis0), len(points0)
    phis, ts, points = phis0.copy(), ts0.copy(), points0.copy()
    lam = lam0
    costs = []

    r, J_cam, J_pts = ba_residuals_and_jacobian(phis, ts, points, K, observations)
    cost = 0.5 * r @ r

    for _ in range(max_iter):
        costs.append(cost)
        J = np.column_stack([J_cam, J_pts])
        H = J.T @ J
        b = J.T @ r
        if fix_gauge:
            H[:6, :] = 0.0
            H[:, :6] = 0.0
            H[:6, :6] = np.eye(6)
            b[:6] = 0.0

        delta = np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-10), -b)
        cam_delta = delta[:6 * m].reshape(m, 6)
        phis_new = phis + cam_delta[:, :3]
        ts_new = ts + cam_delta[:, 3:]
        points_new = points + delta[6 * m:].reshape(n, 3)

        r_new, J_cam_new, J_pts_new = ba_residuals_and_jacobian(phis_new, ts_new, points_new, K,
                                                                observations)
        cost_new = 0.5 * r_new @ r_new
        if cost_new < cost:
            phis, ts, points = phis_new, ts_new, points_new
            r, J_cam, J_pts, cost = r_new, J_cam_new, J_pts_new, cost_new
            lam *= 0.5
        else:
            lam *= 10.0

    costs.append(cost)
    return phis, ts, points, costs


# ---------------------------------------------------------------- Schur complement

def _invert_block_diagonal(V, block_size=3):
    """Invert a block-diagonal matrix block by block -- O(n) for n 3x3 blocks
    instead of O(n^3) for a dense inverse, which is the entire point of the Schur
    complement (README: "Schur is O(m^3) vs O((m+n)^3)"; NB07 calls `np.linalg.inv`
    on the full point-point block directly, "cheap since V is block diagonal" -- true
    only if you actually exploit the block structure, which this does and NB07's
    demo code does not)."""
    n_blocks = V.shape[0] // block_size
    V_inv = np.zeros_like(V)
    for b in range(n_blocks):
        s = slice(b * block_size, (b + 1) * block_size)
        V_inv[s, s] = np.linalg.inv(V[s, s])
    return V_inv


def bundle_adjust_schur(phis0, ts0, points0, K, observations, lam0=0.01, max_iter=30,
                        fix_gauge=True):
    """Same LM loop as `bundle_adjust`, but each step solves the normal equations via
    the Schur complement (eliminate the point block first) rather than a dense
    `(6m+3n) x (6m+3n)` solve -- the actual solver `windowed_bundle_adjust` uses,
    since a BA window's point count `n` usually dwarfs its camera count `m`.
    """
    m, n = len(phis0), len(points0)
    nc = 6 * m
    phis, ts, points = phis0.copy(), ts0.copy(), points0.copy()
    lam = lam0
    costs = []

    r, J_cam, J_pts = ba_residuals_and_jacobian(phis, ts, points, K, observations)
    cost = 0.5 * r @ r

    for _ in range(max_iter):
        costs.append(cost)
        J = np.column_stack([J_cam, J_pts])
        H = J.T @ J
        b = J.T @ r
        if fix_gauge:
            H[:6, :] = 0.0
            H[:, :6] = 0.0
            H[:6, :6] = np.eye(6)
            b[:6] = 0.0
        H_lm = H + lam * np.diag(np.diag(H) + 1e-10)

        U = H_lm[:nc, :nc]
        W = H_lm[:nc, nc:]
        V = H_lm[nc:, nc:]
        b_c, b_p = b[:nc], b[nc:]

        V_inv = _invert_block_diagonal(V, block_size=3)
        S = U - W @ V_inv @ W.T
        b_s = b_c - W @ V_inv @ b_p
        if fix_gauge:
            S[:6, :] = 0.0
            S[:, :6] = 0.0
            S[:6, :6] = np.eye(6)
            b_s[:6] = 0.0

        delta_cam = np.linalg.solve(S, -b_s)
        delta_pts = V_inv @ (-b_p - W.T @ delta_cam)

        cam_delta = delta_cam.reshape(m, 6)
        phis_new = phis + cam_delta[:, :3]
        ts_new = ts + cam_delta[:, 3:]
        points_new = points + delta_pts.reshape(n, 3)

        r_new, J_cam_new, J_pts_new = ba_residuals_and_jacobian(phis_new, ts_new, points_new, K,
                                                                observations)
        cost_new = 0.5 * r_new @ r_new
        if cost_new < cost:
            phis, ts, points = phis_new, ts_new, points_new
            r, J_cam, J_pts, cost = r_new, J_cam_new, J_pts_new, cost_new
            lam *= 0.5
        else:
            lam *= 10.0

    costs.append(cost)
    return phis, ts, points, costs


# -------------------------------------------------------------- scipy cross-check

def _pack(phis, ts, points):
    m = len(phis)
    cam = np.empty((m, 6))
    cam[:, :3], cam[:, 3:] = phis, ts
    return np.concatenate([cam.ravel(), points.ravel()])


def _unpack(x, m, n):
    cam = x[:6 * m].reshape(m, 6)
    return cam[:, :3], cam[:, 3:], x[6 * m:].reshape(n, 3)


def build_ba_problem(phis0, ts0, points0, K, observations):
    """README Phase 4's starter interface: pack a windowed BA problem for
    `scipy.optimize.least_squares(residual_fn, x0, jac_sparsity=sparsity,
    method='trf', loss='huber')`. Verification only -- `bundle_adjust_schur` is the
    solver this module actually uses.

    Returns (residual_fn, x0, sparsity): sparsity is a boolean (2k, 6m+3n)
    `scipy.sparse` matrix; row 2*idx:2*idx+2 (observation idx = (i,j)) is nonzero
    only in camera i's 6 columns and point j's 3 columns.
    """
    m, n = len(phis0), len(points0)
    x0 = _pack(phis0, ts0, points0)
    obs_list = sorted(observations.keys())
    k = len(obs_list)

    def residual_fn(x):
        phis, ts, points = _unpack(x, m, n)
        r, _, _ = ba_residuals_and_jacobian(phis, ts, points, K, observations)
        return r

    sparsity = lil_matrix((2 * k, 6 * m + 3 * n), dtype=bool)
    for idx, (i, j) in enumerate(obs_list):
        sparsity[2 * idx:2 * idx + 2, 6 * i:6 * i + 6] = True
        sparsity[2 * idx:2 * idx + 2, 6 * m + 3 * j:6 * m + 3 * j + 3] = True

    return residual_fn, x0, sparsity


# ------------------------------------------------------------------ windowed BA

def _pose_to_phi_t(T_wc):
    """T_wc (camera-to-world) -> (phi, t) world-to-camera, this module's convention."""
    T_cw = kitti.invert_pose(T_wc)
    return geo.log_so3(T_cw[:3, :3]), T_cw[:3, 3]


def _phi_t_to_pose(phi, t):
    """(phi, t) world-to-camera -> T_wc (camera-to-world)."""
    T_cw = np.eye(4)
    T_cw[:3, :3] = geo.exp_so3(phi)
    T_cw[:3, 3] = t
    return kitti.invert_pose(T_cw)


def windowed_bundle_adjust(vo_result, K, frame_indices, min_shared_frames=2, max_iter=20):
    """README Phase 4: jointly refine the poses in `frame_indices` and the landmarks
    they share (visible in >= `min_shared_frames` of them), using the observations
    `vo.run_vo_pnp_map` recorded (its PnP-inlier correspondences -- real per-frame
    2D-3D data, not re-derived here).

    Returns None if there isn't enough shared geometry in this window to bother
    (fewer than 2 usable frames or fewer than 5 shared landmarks), else a dict:
    'frames' (the frame indices actually used), 'poses' ({frame_idx: T_wc}, refined),
    'points' ({landmark_id: X}, refined), 'costs' (LM cost per iteration),
    'rmse_before'/'rmse_after' (px, over exactly the observations optimized).
    """
    obs_by_frame = vo_result.get('observations_by_frame', {})
    all_points = vo_result['all_map_points']

    frames = [f for f in frame_indices if f in obs_by_frame and obs_by_frame[f]]
    if len(frames) < 2:
        return None

    landmark_count = {}
    for f in frames:
        for lm_id in obs_by_frame[f]:
            landmark_count[lm_id] = landmark_count.get(lm_id, 0) + 1
    shared = [lm for lm, c in landmark_count.items() if c >= min_shared_frames and lm in all_points]
    if len(shared) < 5:
        return None

    lm_local = {lm: idx for idx, lm in enumerate(shared)}
    frame_local = {f: idx for idx, f in enumerate(frames)}

    observations = {}
    for f in frames:
        for lm_id, uv in obs_by_frame[f].items():
            if lm_id in lm_local:
                observations[(frame_local[f], lm_local[lm_id])] = uv

    phis0 = np.zeros((len(frames), 3))
    ts0 = np.zeros((len(frames), 3))
    for f, i in frame_local.items():
        phis0[i], ts0[i] = _pose_to_phi_t(vo_result['poses'][f])
    points0 = np.array([all_points[lm] for lm in shared])

    r0, _, _ = ba_residuals_and_jacobian(phis0, ts0, points0, K, observations)
    rmse_before = float(np.sqrt(np.mean(np.sum(r0.reshape(-1, 2) ** 2, axis=1))))

    phis, ts, points, costs = bundle_adjust_schur(phis0, ts0, points0, K, observations,
                                                  max_iter=max_iter)
    r1, _, _ = ba_residuals_and_jacobian(phis, ts, points, K, observations)
    rmse_after = float(np.sqrt(np.mean(np.sum(r1.reshape(-1, 2) ** 2, axis=1))))

    poses_out = {f: _phi_t_to_pose(phis[i], ts[i]) for f, i in frame_local.items()}
    points_out = {lm: points[i] for lm, i in lm_local.items()}

    return {'frames': frames, 'poses': poses_out, 'points': points_out, 'costs': costs,
           'rmse_before': rmse_before, 'rmse_after': rmse_after}
