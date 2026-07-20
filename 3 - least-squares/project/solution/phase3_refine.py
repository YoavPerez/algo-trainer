"""Phase 3 -- nonlinear refinement with an analytical Jacobian.

Parameter vector: theta = [fx,fy,cx,cy,k1,k2, r1,t1, r2,t2, ..., rN,tN]
(camera.pack_theta/unpack_theta). Residual: r = obs - pred, stacked all-u-then-all-v
across every image (NB06's convention: `np.concatenate([u_obs-u_pred, v_obs-v_pred])`,
extended here from one image to N).

The Jacobian is derived by hand, chaining through the four projection steps. The one
piece that is not in the notebooks is the rotation term: instead of differentiating
the elementwise Rodrigues formula, we use the SO(3) left-Jacobian identity

    d(R(phi) p)/d(phi) = -[R(phi) p]_x @ J_l(phi)

(camera.left_jacobian), which is exact, compact, and is the same object Module 5
calls the "left Jacobian of SO(3)".
"""

import numpy as np

from camera import (rotation_matrix, left_jacobian, hat, project_points,
                    pack_theta, unpack_theta, extrinsics_offset, theta_length,
                    N_INTRINSICS, N_EXTRINSICS)
from solvers import gauss_newton, levenberg_marquardt, jacobian_numerical, covariance


# --------------------------------------------------------------------- residuals

def full_residuals(theta, observations, masks=None):
    """r = obs - pred, stacked as [all u-residuals; all v-residuals], each part in
    (image, point) order. `masks[i]` (bool, per-image) selects which of image i's
    corners contribute -- used by Phase 4 to exclude flagged outliers.
    """
    n_images = len(observations)
    intrinsics, extrinsics = unpack_theta(theta, n_images)
    fx, fy, cx, cy, k1, k2 = intrinsics

    u_parts, v_parts = [], []
    for i, obs in enumerate(observations):
        mask = masks[i] if masks is not None else slice(None)
        P = obs['board_3d'][mask]
        obs2d = obs['corners_2d'][mask]
        rvec, tvec = extrinsics[i]
        pred = project_points(P, rvec, tvec, fx, fy, cx, cy, k1, k2)
        u_parts.append(obs2d[:, 0] - pred[:, 0])
        v_parts.append(obs2d[:, 1] - pred[:, 1])

    return np.concatenate(u_parts + v_parts)


# --------------------------------------------------------------------- Jacobian

def _point_jacobian(P_w, rvec, tvec, fx, fy, cx, cy, k1, k2):
    """d(u_pred, v_pred) / d[fx,fy,cx,cy,k1,k2, rx,ry,rz, tx,ty,tz] for one point.

    Returns (J_u (12,), J_v (12,)). A thin wrapper around `_image_jacobian` (which
    does the same thing for a whole image at once, in numpy rather than a Python
    loop) -- kept as the single-point version because it is the easiest form to
    read the chain rule off of; see `_image_jacobian`'s docstring for the identical
    vectorized derivation `full_jacobian` actually uses.
    """
    J_u, J_v = _image_jacobian(P_w[None, :], rvec, tvec, fx, fy, cx, cy, k1, k2)
    return J_u[0], J_v[0]


def _image_jacobian(P_w, rvec, tvec, fx, fy, cx, cy, k1, k2):
    """Vectorized `_point_jacobian` over every point in one image at once.

    Same chain rule, applied to arrays instead of scalars:

      1. (xd,yd) = distort(x,y): d(xd,yd)/d(x,y) is the 2x2 matrix D below.
      2. (x,y) = perspective_divide(Pc): d(x,y)/d(Pc) is (1/Zc)*[[1,0,-x],[0,1,-y]].
      3. Pc = R(phi) P_w + t: d(Pc)/d(t) = I, and d(Pc)/d(phi) = -hat(R P_w) @ J_l(phi)
         (camera.left_jacobian) -- computed per point via hat(v) @ M's columns being
         v x M[:,k], i.e. col_k = -(R_p x J_l[:,k]), batched with np.cross.

    Returns (J_u (n,12), J_v (n,12)), columns
    [fx,fy,cx,cy,k1,k2, rx,ry,rz, tx,ty,tz].
    """
    P_w = np.atleast_2d(P_w)
    R = rotation_matrix(rvec)
    Rp = (R @ P_w.T).T                    # (n,3)
    Pc = Rp + tvec
    Xc, Yc, Zc = Pc[:, 0], Pc[:, 1], Pc[:, 2]
    x, y = Xc / Zc, Yc / Zc

    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * r2 * r2
    xd, yd = x * radial, y * radial

    c = k1 + 2.0 * k2 * r2
    du_dx = fx * (radial + 2.0 * x * x * c)
    du_dy = fx * (2.0 * x * y * c)
    dv_dx = fy * (2.0 * x * y * c)
    dv_dy = fy * (radial + 2.0 * y * y * c)

    invZ = 1.0 / Zc
    dU_dXc, dU_dYc = du_dx * invZ, du_dy * invZ
    dU_dZc = -(du_dx * x + du_dy * y) * invZ
    dV_dXc, dV_dYc = dv_dx * invZ, dv_dy * invZ
    dV_dZc = -(dv_dx * x + dv_dy * y) * invZ

    Jl = left_jacobian(rvec)  # (3,3), constant across all points in this image
    col = [-np.cross(Rp, Jl[:, k]) for k in range(3)]  # each (n,3): d(Pc)/d(phi_k)

    dU_dr = [dU_dXc * c_[:, 0] + dU_dYc * c_[:, 1] + dU_dZc * c_[:, 2] for c_ in col]
    dV_dr = [dV_dXc * c_[:, 0] + dV_dYc * c_[:, 1] + dV_dZc * c_[:, 2] for c_ in col]

    dU_dk1, dU_dk2 = fx * x * r2, fx * x * r2 * r2
    dV_dk1, dV_dk2 = fy * y * r2, fy * y * r2 * r2

    n = P_w.shape[0]
    zeros, ones = np.zeros(n), np.ones(n)
    J_u = np.column_stack([xd, zeros, ones, zeros, dU_dk1, dU_dk2,
                           dU_dr[0], dU_dr[1], dU_dr[2], dU_dXc, dU_dYc, dU_dZc])
    J_v = np.column_stack([zeros, yd, zeros, ones, dV_dk1, dV_dk2,
                           dV_dr[0], dV_dr[1], dV_dr[2], dV_dXc, dV_dYc, dV_dZc])
    return J_u, J_v


def full_jacobian(theta, observations, masks=None):
    """Analytic d(residuals)/d(theta), same row order as full_residuals. Dense
    (66 columns is small enough that sparsity isn't worth exploiting here), but each
    row is nonzero only in the 6 intrinsics columns plus its own image's 6-column
    extrinsics block -- block-diagonal in the extrinsics, exactly as the README's
    parameter count implies. Vectorized per-image (`_image_jacobian`) rather than
    per-point: the Python loop below only has n_images iterations, not
    n_images * n_points.
    """
    n_images = len(observations)
    intrinsics, extrinsics = unpack_theta(theta, n_images)
    fx, fy, cx, cy, k1, k2 = intrinsics
    p = theta_length(n_images)

    masks_ = masks if masks is not None else [slice(None)] * n_images
    counts = [len(obs['board_3d'][masks_[i]]) for i, obs in enumerate(observations)]
    n_total = sum(counts)

    J = np.zeros((2 * n_total, p))
    row = 0
    for i, obs in enumerate(observations):
        P_all = obs['board_3d'][masks_[i]]
        rvec, tvec = extrinsics[i]
        off = extrinsics_offset(i)
        n_i = len(P_all)
        J_u, J_v = _image_jacobian(P_all, rvec, tvec, fx, fy, cx, cy, k1, k2)
        J[row:row + n_i, 0:N_INTRINSICS] = -J_u[:, 0:N_INTRINSICS]
        J[n_total + row:n_total + row + n_i, 0:N_INTRINSICS] = -J_v[:, 0:N_INTRINSICS]
        J[row:row + n_i, off:off + N_EXTRINSICS] = -J_u[:, N_INTRINSICS:]
        J[n_total + row:n_total + row + n_i, off:off + N_EXTRINSICS] = -J_v[:, N_INTRINSICS:]
        row += n_i

    return J


def verify_jacobian(theta, observations, masks=None, eps=1e-6):
    """Compare full_jacobian against central finite differences. Returns
    (max_abs_diff, max_rel_diff)."""
    J_analytical = full_jacobian(theta, observations, masks)
    J_numerical = jacobian_numerical(lambda th: full_residuals(th, observations, masks),
                                     theta, eps=eps)
    diff = np.abs(J_analytical - J_numerical)
    denom = np.maximum(np.abs(J_analytical), np.abs(J_numerical))
    denom[denom < 1e-8] = 1.0
    return float(diff.max()), float((diff / denom).max())


# ------------------------------------------------------------------- initial guess

def init_theta_from_linear(linear_result):
    """theta0 from Phase 2: Zhang's [fx,fy,cx,cy], distortion started at 0, per-image
    extrinsics from the homography decomposition."""
    fx, fy, cx, cy = linear_result['intrinsics']
    intrinsics0 = np.array([fx, fy, cx, cy, 0.0, 0.0])
    return pack_theta(intrinsics0, linear_result['extrinsics'])


def init_theta_random(n_images, image_width, image_height, seed=0):
    """A deliberately crude theta0 (README: 'Does the initialization strategy
    matter? Try random initialization too.') -- focal length guessed from image
    size, zero distortion, and per-image poses drawn from a wide Gaussian around a
    generic 'board somewhere in front of the camera' prior."""
    rng = np.random.default_rng(seed)
    f0 = 0.8 * max(image_width, image_height)
    intrinsics0 = np.array([f0, f0, image_width / 2.0, image_height / 2.0, 0.0, 0.0])
    extrinsics0 = []
    for _ in range(n_images):
        rvec = rng.normal(0.0, 0.3, size=3)
        tvec = np.array([0.0, 0.0, 400.0]) + rng.normal(0.0, 60.0, size=3)
        extrinsics0.append((rvec, tvec))
    return pack_theta(intrinsics0, extrinsics0)


# ----------------------------------------------------------------------- solving

def refine(theta0, observations, masks=None, method='lm', max_iter=200, tol=1e-10,
          verbose=False, scaled=True):
    """Run the calibration solver (README Phase 3: hand-written GN/LM, no
    scipy.optimize). `method='lm'` (default) uses Marquardt-scaled damping, which
    the project needs -- fx ~ 800, k1 ~ -0.28, tz ~ 500 span >3 orders of magnitude,
    and plain Gauss-Newton's raw normal equations are correspondingly ill-conditioned
    (see main.py's cond(JtJ) report). `method='gn'` is kept for comparison.
    """
    def residual_fn(th):
        return full_residuals(th, observations, masks)

    def jacobian_fn(th):
        return full_jacobian(th, observations, masks)

    if method == 'gn':
        return gauss_newton(residual_fn, jacobian_fn, theta0, max_iter=max_iter,
                            tol=tol, verbose=verbose)
    return levenberg_marquardt(residual_fn, jacobian_fn, theta0, max_iter=max_iter,
                               tol=tol, verbose=verbose, scaled=scaled)


def reprojection_rms(theta, observations, masks=None):
    """RMS reprojection error in pixels: sqrt(mean over all included points of
    ||obs - pred||^2) -- the standard 'RMS reprojection error' convention (e.g.
    OpenCV's calibrateCamera). NOT sqrt(mean(full_residuals**2)): that flat vector
    treats each of the 2N u/v components as its own sample, which is smaller by a
    factor of sqrt(2) for the same errors and is not the quantity the README's
    checklist (< 0.5 / < 1.0 px RMS) means.
    """
    n_images = len(observations)
    intrinsics, extrinsics = unpack_theta(theta, n_images)
    fx, fy, cx, cy, k1, k2 = intrinsics
    masks_ = masks if masks is not None else [slice(None)] * n_images

    sq_errs = []
    for i, obs in enumerate(observations):
        rvec, tvec = extrinsics[i]
        P = obs['board_3d'][masks_[i]]
        obs2d = obs['corners_2d'][masks_[i]]
        pred = project_points(P, rvec, tvec, fx, fy, cx, cy, k1, k2)
        sq_errs.append(np.sum((obs2d - pred) ** 2, axis=1))
    sq_errs = np.concatenate(sq_errs)
    return float(np.sqrt(np.mean(sq_errs)))


def per_point_errors(theta, observations, masks=None):
    """Per-(image, point) Euclidean reprojection error. Returns a list of (n_i,)
    arrays, one per image, in the *original* (unmasked) point order unless masks are
    given -- used both for Phase 3 reporting and Phase 4's outlier classification.
    """
    n_images = len(observations)
    intrinsics, extrinsics = unpack_theta(theta, n_images)
    fx, fy, cx, cy, k1, k2 = intrinsics
    masks_ = masks if masks is not None else [slice(None)] * n_images

    errors = []
    for i, obs in enumerate(observations):
        rvec, tvec = extrinsics[i]
        P = obs['board_3d'][masks_[i]]
        obs2d = obs['corners_2d'][masks_[i]]
        pred = project_points(P, rvec, tvec, fx, fy, cx, cy, k1, k2)
        errors.append(np.linalg.norm(obs2d - pred, axis=1))
    return errors


def refine_report(theta, observations, masks=None):
    """Covariance (sigma^2 (J^T J)^-1, sigma^2 = RSS/dof -- see solvers.covariance)
    and RMS reprojection error at the converged theta."""
    r = full_residuals(theta, observations, masks)
    J = full_jacobian(theta, observations, masks)
    dof = len(r) - len(theta)
    cov, sigma2 = covariance(J, r, dof=dof)
    return {
        'residuals': r,
        'jacobian': J,
        'cov': cov,
        'sigma2': sigma2,
        'rmse_px': reprojection_rms(theta, observations, masks),
        'param_std': np.sqrt(np.clip(np.diag(cov), 0.0, None)),
    }
