"""From-scratch multi-view geometry: camera model, epipolar geometry, triangulation,
and PnP -- the module 4 (NB01-04) and module 5 (NB02, NB06) notebook functions,
restated verbatim where the course already defines them, so they are recognizable,
plus the handful of pieces the VO project needs that no notebook provides
(`ransac_E`, `decompose_essential_matrix`'s RANSAC/cheirality wrapper
`recover_relative_pose`, and a parallax filter for triangulation).

**Convention** (see `kitti.py`'s module docstring for the full T_wc/T_cw discussion):
every `(R, t)` pair here is **world-to-camera** (`T_cw`: `X_cam = R @ X_world + t`),
matching every notebook in modules 4-5. **Residuals are `pred - obs`**
(`reprojection_error`, `residual_pnp`) -- also the notebooks' convention, and the
*opposite* of the `obs - pred` used in the Module 4 calibration project solution (that
was *that* module's README convention; flagged here so the two solutions don't read as
contradictory).
"""

import numpy as np

from kitti import rotation_error_deg  # noqa: F401 -- re-exported, single definition

# ------------------------------------------------------------------------------ SO(3)
# Verbatim NB02 (module 5) / NB06 / NB07: analytic Rodrigues exp map and its inverse.


def hat(phi):
    """Skew-symmetric matrix from a 3-vector."""
    return np.array([[0.0, -phi[2], phi[1]],
                     [phi[2], 0.0, -phi[0]],
                     [-phi[1], phi[0], 0.0]])


def exp_so3(phi):
    """Rodrigues formula: rotation vector -> rotation matrix."""
    theta = np.linalg.norm(phi)
    if theta < 1e-10:
        return np.eye(3) + hat(phi)  # first-order approximation, per NB02
    k = phi / theta
    K = hat(k)
    return np.eye(3) + np.sin(theta) * K + (1 - np.cos(theta)) * (K @ K)


def log_so3(R):
    """Logarithm: rotation matrix -> rotation vector."""
    cos_theta = np.clip((np.trace(R) - 1) / 2, -1, 1)
    theta = np.arccos(cos_theta)
    if abs(theta) < 1e-10:
        return np.zeros(3)
    if abs(theta - np.pi) < 1e-6:
        # R is (nearly) symmetric here; use (R + I)/2 = k kᵀ to recover the axis
        B = (R + np.eye(3)) / 2
        i = np.argmax(np.diag(B))
        k = B[:, i] / np.sqrt(B[i, i])
        w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        if np.dot(w, k) < 0:
            k = -k
        return theta * k
    return theta / (2 * np.sin(theta)) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def left_jacobian_so3(phi):
    """SO(3) left Jacobian J_l(phi), defined so that
    R(phi + delta) ~= exp((J_l(phi) delta)^) R(phi) for small delta, which gives the
    exact identity `ba.py`'s analytic Jacobian uses:
    d(R(phi) p)/d(phi) = -hat(R(phi) p) @ J_l(phi).

    Module 5 NB03 defines this function (by this name) but NB07's bundle adjustment
    uses finite differences instead of calling it -- this module's BA uses it for a
    closed-form Jacobian (same identity and the same module-3 derivation as
    the Module 4 calibration project's `camera.py`'s `left_jacobian`, restated here
    to keep this module import-independent of that project).
    """
    theta = np.linalg.norm(phi)
    K = hat(phi)
    if theta < 1e-6:
        return np.eye(3) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    a = (1.0 - np.cos(theta)) / theta ** 2
    b = (theta - np.sin(theta)) / theta ** 3
    return np.eye(3) + a * K + b * (K @ K)


# ------------------------------------------------------------------------- camera model
# Verbatim NB01.

def make_K(fx, fy, cx, cy):
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


def project_points(P_world, K, R, t):
    """(N,3) world points -> (N,2) pixels. Does NOT cull points behind the camera
    (NB01's version) -- callers working with real tracks should filter by depth > 0
    themselves; `count_positive_depth` and `pnp_ransac` etc. do this explicitly."""
    P_cam = (R @ P_world.T).T + t
    P_cam_norm = P_cam / P_cam[:, 2:3]
    p_h = (K @ P_cam_norm.T).T
    return p_h[:, :2]


def pixel_to_ray(pixels, K):
    """Unit ray directions in the camera frame for each pixel."""
    K_inv = np.linalg.inv(K)
    p_h = np.column_stack([pixels, np.ones(len(pixels))])
    rays = (K_inv @ p_h.T).T
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    return rays


# --------------------------------------------------------------------- epipolar geometry
# Verbatim NB02, with NB03's "+1e-10" scale-denominator guard folded in (a strict
# superset of NB02's version -- avoids a division by zero on a degenerate all-identical
# point set, never changes behaviour otherwise). NB02 normalizes the returned F by
# F[2,2]; NB03's copy does not (a real inconsistency between the two notebooks) -- NB02's
# convention is used here since it is the primary two-view-geometry notebook, but note
# neither choice matters for anything downstream: E-decomposition and Sampson distance
# are both invariant to a uniform rescaling of F (see `ransac_E`'s docstring).

def normalize_points(pts):
    """Hartley normalization (NB02/03 form: zero mean, RMS spread sqrt(2) via a single
    flattened np.std over both coordinates -- not the per-point-mean-distance form used
    in the Module 4 calibration project's `normalize_points`; the two are close but not
    identical, and this one is what modules 4-5 teach)."""
    mu = pts.mean(axis=0)
    scale = np.sqrt(2) / (np.std(pts - mu) + 1e-10)
    T = np.array([[scale, 0, -scale * mu[0]],
                 [0, scale, -scale * mu[1]],
                 [0, 0, 1]])
    pts_n = (T @ np.column_stack([pts, np.ones(len(pts))]).T).T[:, :2]
    return pts_n, T


def eight_point_F(p1, p2):
    """Normalized 8-point algorithm. Returns F (3x3, rank 2, F[2,2] = 1)."""
    p1_n, T1 = normalize_points(p1)
    p2_n, T2 = normalize_points(p2)

    x1, y1 = p1_n[:, 0], p1_n[:, 1]
    x2, y2 = p2_n[:, 0], p2_n[:, 1]
    A = np.column_stack([x2 * x1, x2 * y1, x2, y2 * x1, y2 * y1, y2, x1, y1, np.ones(len(x1))])

    _, _, Vt = np.linalg.svd(A)
    F = Vt[-1].reshape(3, 3)

    U, S, Vt2 = np.linalg.svd(F)
    S[2] = 0
    F = U @ np.diag(S) @ Vt2

    F = T2.T @ F @ T1
    if abs(F[2, 2]) < 1e-12:
        raise np.linalg.LinAlgError('degenerate F (F[2,2] ~ 0)')
    return F / F[2, 2]


def sampson_distance(F, p1, p2):
    """Squared Sampson distance for each correspondence (NB03) -- so the RANSAC inlier
    test is `dist < threshold**2`, not `dist < threshold`."""
    p1h = np.column_stack([p1, np.ones(len(p1))])
    p2h = np.column_stack([p2, np.ones(len(p2))])
    Fp1 = (F @ p1h.T).T
    Ftp2 = (F.T @ p2h.T).T
    num = np.sum(p2h * Fp1, axis=1) ** 2
    denom = Fp1[:, 0] ** 2 + Fp1[:, 1] ** 2 + Ftp2[:, 0] ** 2 + Ftp2[:, 1] ** 2
    return num / (denom + 1e-10)


def epipolar_line(F, p):
    """Epipolar line (a,b,c) in image 2 for a point p in image 1: l2 = F @ [p,1]."""
    return F @ np.array([p[0], p[1], 1.0])


# ---------------------------------------------------------------------- essential matrix
# `ransac_E` and `enforce_essential_constraints` are NOT in any notebook (only
# `ransac_F` exists) -- introduced because Phase 2 needs output directly comparable to
# `cv2.findEssentialMat`. `enforce_essential_constraints` is NB02's inline
# "S should be [s,s,0]" cleanup, extracted into a function since it's used twice here
# (after the RANSAC winner and, in `recover_relative_pose`, nowhere else needed).

def enforce_essential_constraints(E):
    """Project onto the essential-matrix manifold: equal top-two singular values,
    third zeroed (NB02)."""
    U, S, Vt = np.linalg.svd(E)
    s = (S[0] + S[1]) / 2.0
    return U @ np.diag([s, s, 0.0]) @ Vt


def ransac_E(p1, p2, K, n_iter=500, threshold=1.0, seed=0):
    """RANSAC-robust essential matrix: `ransac_F`'s exact structure (8-point minimal
    samples, Sampson-distance inlier counting, refit on all inliers), then convert the
    winning F to E and enforce its singular-value structure. Because Sampson distance
    is invariant to a uniform rescaling of F (`dist(cF) == dist(F)`: the numerator
    scales as c^2 and so does the denominator, being built from squared F-derived
    terms), it makes no difference whether F is normalized by F[2,2] or by anything
    else before this conversion.

    Returns (E, inlier_mask). E is None if no valid model was found.
    """
    rng = np.random.default_rng(seed)
    n = len(p1)
    best_inliers = np.zeros(n, dtype=bool)
    best_F = None

    for _ in range(n_iter):
        idx = rng.choice(n, 8, replace=False)
        try:
            F_cand = eight_point_F(p1[idx], p2[idx])
        except np.linalg.LinAlgError:
            continue
        dist = sampson_distance(F_cand, p1, p2)
        inliers = dist < threshold ** 2
        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            best_F = F_cand

    if best_F is None or best_inliers.sum() < 8:
        return None, best_inliers

    F_refit = eight_point_F(p1[best_inliers], p2[best_inliers])
    E = enforce_essential_constraints(K.T @ F_refit @ K)
    return E, best_inliers


def decompose_essential_matrix(E):
    """The 4 candidate (R, t) pairs (NB02, verbatim structure including the literal
    duplication: candidates 0-1 share U@W@Vt, candidates 2-3 share U@W.T@Vt). t is
    unit-norm (translation is only recoverable up to scale from E). Each R is
    determinant-sign-corrected independently.

    Returns a list of 4 (R (3,3), t (3,)) tuples.
    """
    U, _, Vt = np.linalg.svd(E)
    W = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    R_candidates = [U @ W @ Vt, U @ W @ Vt, U @ W.T @ Vt, U @ W.T @ Vt]
    t_candidates = [U[:, 2], -U[:, 2], U[:, 2], -U[:, 2]]

    out = []
    for R_c, t_c in zip(R_candidates, t_candidates):
        if np.linalg.det(R_c) < 0:
            R_c = -R_c
        out.append((R_c, t_c))
    return out


def count_positive_depth(R_c, t_c, p1, p2, K):
    """Cheirality check (NB02, verbatim): approximate per-point 2-ray least squares
    (not a full DLT triangulation -- the comment in NB02 calls it "approx"), counting
    points with positive depth along both rays. Used only to rank the 4
    `decompose_essential_matrix` candidates; empirically (see test_solution.py and
    SOLUTION.md) it cleanly identifies which of the 4 candidates has the correct
    *rotation* -- but consistently selects that candidate's sign-flipped
    *translation* (t instead of -t) under this module's "X2 = R@X1 + t" convention.
    `recover_relative_pose`, the only caller, corrects for this (negates t) and
    documents the derivation; `count_positive_depth` itself is left exactly as NB02
    teaches it.
    """
    K_inv = np.linalg.inv(K)
    count = 0
    for q1, q2 in zip(p1, p2):
        d1 = K_inv @ np.array([q1[0], q1[1], 1.0])
        d2 = K_inv @ np.array([q2[0], q2[1], 1.0])
        A = np.column_stack([d1, -R_c.T @ d2])
        if np.linalg.matrix_rank(A) < 2:
            continue
        depths, *_ = np.linalg.lstsq(A, t_c, rcond=None)
        if depths[0] > 0 and depths[1] > 0:
            count += 1
    return count


def recover_relative_pose(img1, img2, K, ransac_threshold=1.0, cheirality_sample=30, seed=0,
                          precomputed1=None, precomputed2=None):
    """The project README's Phase 2 deliverable: images in, relative pose out.

    Not in any notebook (nothing in modules 4-5 takes raw images as input). Wraps
    feature matching (`features.detect_features`/`match_features`), `ransac_E`,
    `decompose_essential_matrix`, and `count_positive_depth` into one call.

    `precomputed1`/`precomputed2`, if given, are (keypoints, descriptors) pairs
    already computed by the caller (e.g. `vo.py`'s per-frame loop already runs
    `detect_features` on every frame for the map-matching step) -- passing them here
    skips a second, redundant `detectAndCompute` call, which is where most of this
    function's cost is.

    Returns (R, t, n_inliers) -- R, t map camera1 -> camera2 (world-to-camera
    convention, with camera1 as the local "world"); t is unit-norm (scale unknown).
    Returns (None, None, 0) if matching or E-estimation fails outright.
    """
    import features  # local import: avoids a geometry<->features import-order dependency

    if precomputed1 is not None and precomputed2 is not None:
        kp1, des1 = precomputed1
        kp2, des2 = precomputed2
        if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
            return None, None, 0
        q_idx, ref_idx = features.match_to_descriptors(des1, des2)
        p1 = np.float32([kp1[i].pt for i in q_idx]) if len(q_idx) else np.zeros((0, 2), np.float32)
        p2 = np.float32([kp2[i].pt for i in ref_idx]) if len(ref_idx) else np.zeros((0, 2), np.float32)
    else:
        p1, p2 = features.match_features(img1, img2)
    if len(p1) < 8:
        return None, None, 0

    E, inlier_mask = ransac_E(p1, p2, K, threshold=ransac_threshold, seed=seed)
    if E is None:
        return None, None, 0

    p1_in, p2_in = p1[inlier_mask], p2[inlier_mask]
    candidates = decompose_essential_matrix(E)

    rng = np.random.default_rng(seed)
    n_sample = min(cheirality_sample, len(p1_in))
    sample_idx = rng.choice(len(p1_in), n_sample, replace=False)
    counts = [count_positive_depth(R_c, t_c, p1_in[sample_idx], p2_in[sample_idx], K)
             for R_c, t_c in candidates]
    R, t = candidates[int(np.argmax(counts))]

    # NB02's count_positive_depth is verified (test_solution.py, and see SOLUTION.md)
    # to reliably pick the candidate with the CORRECT rotation but the SIGN-FLIPPED
    # translation, on ground truth where the true (R, t) is known: e.g. with points
    # independently confirmed in front of both cameras (z > 0 for both), the true
    # (R, t) scores count=0/100 while (R, -t) scores 100/100, consistently across
    # random trials. This traces to the function's b = t_c versus the b = -R_c^T t_c
    # that "X2 = R_c @ X1 + t_c" (this module's convention throughout) actually
    # requires -- see the derivation in SOLUTION.md. The rotation is unaffected (it
    # doesn't appear in the flipped equation), so only t needs correcting here.
    t = -t

    return R, t, int(inlier_mask.sum())


# ------------------------------------------------------------------------- triangulation
# Verbatim NB04.

def make_P(K, R, t):
    """3x4 camera projection matrix."""
    return K @ np.column_stack([R, t])


def triangulate_dlt(p1, p2, P1, P2):
    """DLT triangulation for N point pairs. p1, p2: (N,2) pixels. P1, P2: (3,4).
    Returns (N,3)."""
    N = len(p1)
    points_3d = np.zeros((N, 3))
    for i in range(N):
        u1, v1 = p1[i]
        u2, v2 = p2[i]
        A = np.array([
            v1 * P1[2] - P1[1],
            P1[0] - u1 * P1[2],
            v2 * P2[2] - P2[1],
            P2[0] - u2 * P2[2],
        ])
        _, _, Vt = np.linalg.svd(A)
        X_h = Vt[-1]
        points_3d[i] = X_h[:3] / X_h[3]
    return points_3d


def reprojection_error(X, p_obs, P_mat):
    """pred - obs, for one 3D point and one camera (NB04)."""
    X_h = np.append(X, 1.0)
    p_h = P_mat @ X_h
    p_proj = p_h[:2] / p_h[2]
    return p_proj - p_obs


def triangulate_gn(p1, p2, P1, P2, X_init, n_iters=5):
    """One-point Gauss-Newton reprojection-error refinement of a DLT triangulation
    (NB04), finite-difference Jacobian."""
    X = X_init.copy()
    for _ in range(n_iters):
        r1 = reprojection_error(X, p1, P1)
        r2 = reprojection_error(X, p2, P2)
        r = np.concatenate([r1, r2])

        eps = 1e-6
        J = np.zeros((4, 3))
        for j in range(3):
            dX = np.zeros(3)
            dX[j] = eps
            J[:2, j] = (reprojection_error(X + dX, p1, P1) - r1) / eps
            J[2:, j] = (reprojection_error(X + dX, p2, P2) - r2) / eps

        dX = -np.linalg.solve(J.T @ J, J.T @ r)
        X = X + dX
    return X


def parallax_angle_deg(C1, C2, X):
    """Angle (degrees) between the two viewing rays from camera centers C1, C2 to
    triangulated points X (N,3). Not in the notebooks -- HINTS.md NB04 hint 2
    recommends filtering "pairs with < 1 deg parallax" rather than trusting every
    small-baseline triangulation; this is that filter's underlying measurement.
    """
    v1 = X - C1
    v2 = X - C2
    cos_a = np.sum(v1 * v2, axis=1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1) + 1e-12)
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))


def camera_center(R, t):
    """World-frame camera center C, from world-to-camera (R, t): 0 = R@C + t -> C = -R^T t."""
    return -R.T @ t


# ------------------------------------------------------------------------------------ PnP
# Verbatim NB06.

def pnp_dlt(P_world, pixels, K):
    """DLT solution for PnP. Returns (R, t) -- R only approximately in SO(3) (fixed
    up via SVD projection)."""
    n = len(P_world)
    K_inv = np.linalg.inv(K)
    p_n = (K_inv @ np.column_stack([pixels, np.ones(n)]).T).T[:, :2]

    A = np.zeros((2 * n, 12))
    for i, (X, p) in enumerate(zip(P_world, p_n)):
        Xh = np.append(X, 1.0)
        A[2 * i, :4] = Xh
        A[2 * i, 8:] = -p[0] * Xh
        A[2 * i + 1, 4:8] = Xh
        A[2 * i + 1, 8:] = -p[1] * Xh

    _, _, Vt = np.linalg.svd(A)
    M = Vt[-1].reshape(3, 4)

    scale = np.linalg.norm(M[0, :3])
    R_est = M[:3, :3] / scale
    t_est = M[:3, 3] / scale

    U, _, Vt2 = np.linalg.svd(R_est)
    R_est = U @ Vt2
    if np.linalg.det(R_est) < 0:
        R_est = -R_est
        t_est = -t_est

    return R_est, t_est


def residual_pnp(phi, t, P_world, pixels_obs, K):
    """pred - obs, flattened [u0,v0,u1,v1,...] (NB06)."""
    R = exp_so3(phi)
    P_cam = (R @ P_world.T).T + t
    p_proj = (K @ (P_cam / P_cam[:, 2:3]).T).T[:, :2]
    return (p_proj - pixels_obs).ravel()


def pnp_gn(P_world, pixels_obs, K, R_init, t_init, n_iters=10):
    """Gauss-Newton PnP refinement on SO(3) x R^3 (NB06): finite-difference Jacobian,
    delta = [rotation(3), translation(3)] (note: opposite twist ordering from
    `exp_se3`'s [rho; phi] elsewhere in module 5 -- this is what NB06 teaches and what
    this project's PnP follows)."""
    t = t_init.copy()
    R_curr = R_init.copy()
    eps = 1e-6

    for _ in range(n_iters):
        r0 = residual_pnp(np.zeros(3), t, (R_curr @ P_world.T).T, pixels_obs, K)
        n = len(P_world)

        J = np.zeros((2 * n, 6))
        for j in range(3):
            dphi = np.zeros(3)
            dphi[j] = eps
            P_rot = (exp_so3(dphi) @ R_curr @ P_world.T).T
            r_plus = residual_pnp(np.zeros(3), t, P_rot, pixels_obs, K)
            J[:, j] = (r_plus - r0) / eps
        for j in range(3):
            dt = np.zeros(3)
            dt[j] = eps
            r_plus = residual_pnp(np.zeros(3), t + dt, (R_curr @ P_world.T).T, pixels_obs, K)
            J[:, 3 + j] = (r_plus - r0) / eps

        H = J.T @ J
        b = J.T @ r0
        delta = -np.linalg.solve(H + 1e-8 * np.eye(6), b)
        R_curr = exp_so3(delta[:3]) @ R_curr
        t = t + delta[3:]

    return R_curr, t


def _ransac_iterations(inlier_ratio, sample_size, p=0.999):
    """N = log(1-p) / log(1 - w^s) -- the standard adaptive-RANSAC iteration count
    (module 3's `ransac_n_iterations`, restated here to avoid a cross-project import).

    `w**sample_size` underflows to exactly 0.0 in float64 whenever `w` is small and
    `sample_size` isn't (0.0025**10 ~ 1e-26, indistinguishable from 0 at this scale),
    so `1 - w**sample_size` rounds to exactly 1.0 and `log(1.0) == 0.0` exactly ->
    division by zero. Naively adding a `+eps` *before* the subtraction (module 3's
    version does this, harmlessly, only because its usage never hit this regime)
    instead pushes the argument *above* 1, flipping `denom` positive and making N a
    huge *negative* number -- which silently breaks any `min(n_iter, N)` adaptive cap
    by handing it a huge negative number instead of a huge positive one. The fix is to
    clamp the log's argument strictly inside (0, 1), on *both* ends.
    """
    w = max(min(inlier_ratio, 0.999), 1e-3)
    arg = 1.0 - w ** sample_size
    arg = min(max(arg, 1e-15), 1.0 - 1e-15)
    return int(np.ceil(np.log(1.0 - p) / np.log(arg)))


def pnp_ransac(P_world, pixels, K, n_iter=1000, threshold=4.0, min_pts=10, seed=0, p=0.999):
    """RANSAC PnP (NB06's structure: minimal-sample DLT, plain-L2 reprojection inlier
    test, not squared, refit with `pnp_gn` on all inliers) with two deviations from
    NB06's literal defaults, both evidence-based (see test_solution.py and
    SOLUTION.md): `min_pts=10` rather than the textbook-minimal 6 -- empirically,
    6-point PnP DLT samples are numerically fragile (frequently land the point cloud
    behind the camera or give large rotation errors even on all-inlier data), while
    10-point samples are dramatically more stable; and adaptive early stopping
    (module 3's RANSAC pattern) once the best-inlier-ratio-so-far implies `n_iter` is
    no longer needed, which is what keeps this affordable to call once per frame in a
    ~1000-frame pipeline.

    Returns (R, t, inlier_mask).
    """
    rng = np.random.default_rng(seed)
    n = len(P_world)
    best_inliers = np.zeros(n, dtype=bool)
    best_R, best_t = None, None

    max_iter = n_iter
    it = 0
    while it < max_iter:
        idx = rng.choice(n, min_pts, replace=False)
        try:
            R_c, t_c = pnp_dlt(P_world[idx], pixels[idx], K)
        except np.linalg.LinAlgError:
            it += 1
            continue

        P_cam = (R_c @ P_world.T).T + t_c
        if np.any(P_cam[:, 2] <= 0):
            it += 1
            continue
        p_proj = (K @ (P_cam / P_cam[:, 2:3]).T).T[:, :2]
        err = np.linalg.norm(p_proj - pixels, axis=1)
        inliers = err < threshold

        if inliers.sum() > best_inliers.sum():
            best_inliers = inliers
            best_R, best_t = R_c, t_c
            ratio = inliers.sum() / n
            max_iter = min(n_iter, _ransac_iterations(ratio, min_pts, p))
        it += 1

    if best_R is not None and best_inliers.sum() >= min_pts:
        best_R, best_t = pnp_gn(P_world[best_inliers], pixels[best_inliers], K, best_R, best_t)
    return best_R, best_t, best_inliers
