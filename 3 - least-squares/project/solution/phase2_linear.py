"""Phase 2 -- linear initial estimate: normalized-DLT homographies (RANSAC-wrapped,
since Phase 1 injected outliers) followed by Zhang's method.

`compute_homography` and `apply_homography` follow NB07's DLT row layout and
`Vt[-1]` convention exactly. Two things go beyond the notebook, both flagged in
HINTS.md as needed for this project specifically:

  - Hartley normalization (HINTS.md project hint 1) -- NB07 only *describes* it in
    prose (exercise 2); there is no `normalize_points` anywhere in the module.
  - RANSAC around the DLT (project README Phase 2) -- with ~5% of corners
    mismatched, an un-robust DLT is corrupted before Zhang's method ever runs.

Zhang's method itself (`zhang_intrinsics`, `extrinsics_from_homography`) is not in
the notebooks at all (README:73 says so explicitly) and is derived here from the
two orthonormality constraints per homography, following Zhang (2000) Appendix B.
"""

import numpy as np

from camera import rotation_vector
from solvers import ransac_n_iterations


# ----------------------------------------------------------------- normalization

def normalize_points(pts):
    """Hartley normalization: translate the centroid to the origin and scale so the
    mean distance from the origin is sqrt(2) (the standard 2D convention).

    Returns (normalized_pts (n,2), T (3,3)) where T maps homogeneous pts_src to
    normalized_pts: [x_n; y_n; 1] = T @ [x; y; 1].
    """
    pts = np.asarray(pts, dtype=float)
    centroid = pts.mean(axis=0)
    shifted = pts - centroid
    mean_dist = np.mean(np.linalg.norm(shifted, axis=1))
    scale = np.sqrt(2.0) / mean_dist if mean_dist > 1e-12 else 1.0

    T = np.array([[scale, 0.0, -scale * centroid[0]],
                  [0.0, scale, -scale * centroid[1]],
                  [0.0, 0.0, 1.0]])
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    normalized_h = (T @ pts_h.T).T
    return normalized_h[:, :2], T


def _dlt_matrix(pts_src, pts_dst):
    """The 2n x 9 DLT constraint matrix, NB07's row layout: for each correspondence
    (x1,y1) -> (x2,y2), two rows encoding x2 x h = 0."""
    A = []
    for (x1, y1), (x2, y2) in zip(pts_src, pts_dst):
        A.append([-x1, -y1, -1.0, 0.0, 0.0, 0.0, x2 * x1, x2 * y1, x2])
        A.append([0.0, 0.0, 0.0, -x1, -y1, -1.0, y2 * x1, y2 * y1, y2])
    return np.array(A)


def dlt_condition_number(pts_src, pts_dst, normalize=True):
    """cond(A) of the DLT constraint matrix -- the README's Phase-2 key question.
    Compare `normalize=True` vs `normalize=False` to see what Hartley normalization
    buys: pixel-scale coordinates (centroid far from the origin, spread ~hundreds of
    pixels) blow up cond(A); normalized coordinates (centred, RMS radius sqrt(2))
    keep it small regardless of image resolution.
    """
    pts_src = np.asarray(pts_src, dtype=float)
    pts_dst = np.asarray(pts_dst, dtype=float)
    if normalize:
        pts_src, _ = normalize_points(pts_src)
        pts_dst, _ = normalize_points(pts_dst)
    return np.linalg.cond(_dlt_matrix(pts_src, pts_dst))


def compute_homography(pts_src, pts_dst, normalize=True):
    """Direct Linear Transform: >= 4 point correspondences -> 3x3 homography H with
    pts_dst ~ H @ pts_src (homogeneous). The homogeneous solution is the
    right-singular vector of the *smallest* singular value: `Vt[-1]`, not `Vt[0]`
    (HINTS.md: an off-by-one here "produces perfectly plausible-looking nonsense").
    """
    pts_src = np.asarray(pts_src, dtype=float)
    pts_dst = np.asarray(pts_dst, dtype=float)

    if normalize:
        src_n, T_src = normalize_points(pts_src)
        dst_n, T_dst = normalize_points(pts_dst)
    else:
        src_n, dst_n = pts_src, pts_dst
        T_src = T_dst = np.eye(3)

    A = _dlt_matrix(src_n, dst_n)
    _, _, Vt = np.linalg.svd(A)
    H_n = Vt[-1].reshape(3, 3)

    H = np.linalg.inv(T_dst) @ H_n @ T_src  # denormalize
    if abs(H[2, 2]) < 1e-12:
        # A degenerate sample (near-collinear points in a minimal RANSAC draw).
        # Treat it the same as an SVD failure so the caller's except clause skips it.
        raise np.linalg.LinAlgError('degenerate homography (H[2,2] ~ 0)')
    return H / H[2, 2]


def apply_homography(H, pts):
    """Map (n,2) points through homography H, returning (n,2) Cartesian points.

    A RANSAC minimal-sample H can be near-degenerate for points *other* than the
    ones it was fit from, sending them towards infinity (w ~ 0) when evaluated here
    -- not an error, just a candidate that will lose the inlier count and never be
    selected, so the resulting inf/nan is suppressed rather than warned about.
    """
    pts = np.asarray(pts, dtype=float)
    pts_h = np.column_stack([pts, np.ones(len(pts))])
    projected = (H @ pts_h.T).T
    with np.errstate(divide='ignore', invalid='ignore'):
        return projected[:, :2] / projected[:, [2]]


def ransac_homography(pts_src, pts_dst, threshold=10.0, n_iter=2000, p=0.99, seed=0):
    """RANSAC-robust homography: sample 4 correspondences, fit, count inliers under
    one-way transfer error, refit on all inliers, keep the best. Adaptively shrinks
    the iteration budget as the best inlier ratio improves (NB07's
    `adaptive_ransac_line` pattern, generalised to homographies per HINTS.md NB07
    hint 2), and always refits on all inliers before storing the candidate
    (HINTS.md NB07 hint 3).

    Returns (best_H, inlier_mask).
    """
    rng = np.random.default_rng(seed)
    pts_src = np.asarray(pts_src, dtype=float)
    pts_dst = np.asarray(pts_dst, dtype=float)
    n = len(pts_src)

    best_H, best_inliers, best_count = None, np.zeros(n, dtype=bool), 0
    max_iter = n_iter
    it = 0
    while it < max_iter:
        idx = rng.choice(n, 4, replace=False)
        try:
            H = compute_homography(pts_src[idx], pts_dst[idx])
        except np.linalg.LinAlgError:
            it += 1
            continue

        pred = apply_homography(H, pts_src)
        errors = np.linalg.norm(pred - pts_dst, axis=1)
        inliers = errors < threshold
        count = int(inliers.sum())

        if count > best_count:
            best_count = count
            best_inliers = inliers
            best_H = compute_homography(pts_src[inliers], pts_dst[inliers])
            eps = min(max(1.0 - count / n, 0.0), 0.99)
            max_iter = min(n_iter, ransac_n_iterations(eps, 4, p))

        it += 1

    if best_H is None:
        best_H = compute_homography(pts_src, pts_dst)
        best_inliers = np.ones(n, dtype=bool)
    return best_H, best_inliers


# ------------------------------------------------------------------ Zhang's method

def _v_ij(H, i, j):
    """The v_ij row vector from Zhang (2000) eq. 8: h_i^T B h_j = v_ij^T b, with
    b = [B11, B12, B22, B13, B23, B33] the unknowns of B = K^-T K^-1 (up to scale).
    """
    h = H
    return np.array([
        h[0, i] * h[0, j],
        h[0, i] * h[1, j] + h[1, i] * h[0, j],
        h[1, i] * h[1, j],
        h[2, i] * h[0, j] + h[0, i] * h[2, j],
        h[2, i] * h[1, j] + h[1, i] * h[2, j],
        h[2, i] * h[2, j],
    ])


def zhang_intrinsics(homographies):
    """Recover [fx, fy, cx, cy] from >= 3 homographies via Zhang's method.

    Each homography contributes 2 constraints from the orthonormality of the first
    two columns of its rotation matrix (h1 orthogonal to h2, and |h1| = |h2|,
    expressed through B = K^-T K^-1):

        h1^T B h2 = 0
        h1^T B h1 = h2^T B h2

    which are linear in b = [B11,B12,B22,B13,B23,B33]. Stack 2 rows per image into
    V b = 0 and solve for the null space (again `Vt[-1]`), then recover K in closed
    form (Zhang 2000, Appendix B).
    """
    V = []
    for H in homographies:
        V.append(_v_ij(H, 0, 1))
        V.append(_v_ij(H, 0, 0) - _v_ij(H, 1, 1))
    V = np.array(V)

    _, _, Vt = np.linalg.svd(V)
    b = Vt[-1]
    if b[0] < 0.0 or b[2] < 0.0:  # B11, B22 must both be > 0 (B is PD); fix the
        b = -b                    # SVD's arbitrary overall sign if they aren't.
    B11, B12, B22, B13, B23, B33 = b

    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12 ** 2)
    lam = B33 - (B13 ** 2 + v0 * (B12 * B13 - B11 * B23)) / B11
    fx = np.sqrt(lam / B11)
    fy = np.sqrt(lam * B11 / (B11 * B22 - B12 ** 2))
    gamma = -B12 * fx ** 2 * fy / lam           # skew; not modelled downstream (0 here)
    cx = gamma * v0 / fy - B13 * fx ** 2 / lam
    cy = v0

    return np.array([fx, fy, cx, cy])


def extrinsics_from_homography(H, intrinsics):
    """Recover (rvec, tvec) of the board pose from a homography and known intrinsics
    (Zhang 2000, Section 3.1): r1 = lambda K^-1 h1, r2 = lambda K^-1 h2, r3 = r1 x r2,
    t = lambda K^-1 h3, with lambda = 1/|K^-1 h1| (averaged with the h2 estimate for
    stability), then [r1 r2 r3] is orthogonalized to the nearest proper rotation via
    SVD -- [r1 r2] alone are only orthonormal in the noise-free limit.
    """
    fx, fy, cx, cy = intrinsics[:4]
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    Kinv = np.linalg.inv(K)
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]

    lam = 0.5 * (1.0 / np.linalg.norm(Kinv @ h1) + 1.0 / np.linalg.norm(Kinv @ h2))
    r1 = lam * (Kinv @ h1)
    r2 = lam * (Kinv @ h2)
    t = lam * (Kinv @ h3)
    if t[2] < 0.0:  # homography sign is ambiguous; the board must be in front (Z>0)
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)

    R = np.column_stack([r1, r2, r3])
    U, _, Vt = np.linalg.svd(R)
    R_ortho = U @ Vt
    if np.linalg.det(R_ortho) < 0.0:
        R_ortho = U @ np.diag([1.0, 1.0, -1.0]) @ Vt

    return rotation_vector(R_ortho), t


def calibrate_linear(observations, threshold=10.0, n_iter=2000, seed=0):
    """Run RANSAC-DLT + Zhang's method over a full dataset.

    Returns a dict: {'intrinsics': (4,) [fx,fy,cx,cy], 'homographies': list of (3,3),
    'inlier_masks': list of (42,) bool, 'extrinsics': list of (rvec, tvec)}.
    """
    homographies, inlier_masks = [], []
    for i, obs in enumerate(observations):
        H, inliers = ransac_homography(obs['board_3d'][:, :2], obs['corners_2d'],
                                       threshold=threshold, n_iter=n_iter, seed=seed + i)
        homographies.append(H)
        inlier_masks.append(inliers)

    intrinsics = zhang_intrinsics(homographies)
    extrinsics = [extrinsics_from_homography(H, intrinsics) for H in homographies]

    return {
        'intrinsics': intrinsics,
        'homographies': homographies,
        'inlier_masks': inlier_masks,
        'extrinsics': extrinsics,
    }
