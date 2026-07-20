"""The camera model: projection, Rodrigues rotations, and the parameter vector layout
shared by every phase.

Everything downstream (DLT, Zhang, the analytic Jacobian, the solvers) is written
against the pinhole-plus-radial-distortion model from the project README:

    P_c = R @ P_w + t                              (rigid transform)
    (x, y) = (X_c/Z_c, Y_c/Z_c)                     (perspective divide)
    r^2 = x^2 + y^2
    (x'', y'') = (x, y) * (1 + k1 r^2 + k2 r^4)     (radial distortion)
    (u, v) = (fx x'' + cx, fy y'' + cy)              (intrinsics)

Tangential distortion (p1, p2) is included as an optional extension (README calls it
out as optional): it defaults to 0, so `project_points` is bit-for-bit the README's
radial-only model unless a caller explicitly passes p1/p2.
"""

import numpy as np

# --------------------------------------------------------------------- ground truth

IMAGE_WIDTH = 640
IMAGE_HEIGHT = 480

FX_TRUE, FY_TRUE = 800.0, 810.0
CX_TRUE, CY_TRUE = 320.0, 240.0
K1_TRUE, K2_TRUE = -0.28, 0.09
# Not part of the required (radial-only) model; used only by the tangential-distortion
# extension in phase3_refine.fit_tangential to show the parameterisation generalises.
P1_TRUE, P2_TRUE = 4.0e-4, -3.0e-4

INTRINSICS_TRUE = np.array([FX_TRUE, FY_TRUE, CX_TRUE, CY_TRUE, K1_TRUE, K2_TRUE])

BOARD_ROWS, BOARD_COLS = 6, 7
SQUARE_SIZE = 25.0  # mm
N_CORNERS = BOARD_ROWS * BOARD_COLS  # 42

N_INTRINSICS = 6   # fx, fy, cx, cy, k1, k2
N_EXTRINSICS = 6   # rx, ry, rz, tx, ty, tz per image


# ------------------------------------------------------------------------- SO(3)

def hat(v):
    """(3,) rotation/axis vector -> (3,3) skew-symmetric matrix, so hat(v) @ x == v x x."""
    v = np.asarray(v, dtype=float)
    return np.array([[0.0, -v[2], v[1]],
                      [v[2], 0.0, -v[0]],
                      [-v[1], v[0], 0.0]])


def rotation_matrix(rvec):
    """Rodrigues formula: rotation vector (3,) -> rotation matrix (3,3).

    Identical to the project README's `rotation_matrix`, restated here so this
    module is self-contained.
    """
    rvec = np.asarray(rvec, dtype=float)
    angle = np.linalg.norm(rvec)
    if angle < 1e-10:
        return np.eye(3)
    axis = rvec / angle
    K = hat(axis)
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)


def left_jacobian(rvec):
    """SO(3) left Jacobian J_l(phi), phi = theta*axis:

        J_l = I + ((1-cos theta)/theta^2) [phi]_x + ((theta-sin theta)/theta^3) [phi]_x^2

    Defined so that R(phi + delta) ~= exp((J_l(phi) delta)^) R(phi) for small delta,
    which gives the exact identity used by `project_points_jacobian`:

        d(R(phi) p)/d phi = -[R(phi) p]_x @ J_l(phi)

    Falls back to the theta -> 0 Taylor series (J_l -> I + K/2 + K^2/6) to avoid 0/0.
    """
    rvec = np.asarray(rvec, dtype=float)
    theta = np.linalg.norm(rvec)
    K = hat(rvec)
    if theta < 1e-6:
        return np.eye(3) + 0.5 * K + (1.0 / 6.0) * (K @ K)
    a = (1.0 - np.cos(theta)) / theta ** 2
    b = (theta - np.sin(theta)) / theta ** 3
    return np.eye(3) + a * K + b * (K @ K)


def rotation_vector(R):
    """Inverse of rotation_matrix (the SO(3) log map): proper rotation matrix (3,3)
    -> Rodrigues vector (3,). Used to convert the rotation Zhang's method recovers
    (a matrix, from an SVD orthogonalisation) back into the theta parameterisation.
    """
    R = np.asarray(R, dtype=float)
    cos_theta = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_theta)
    if theta < 1e-8:
        return np.zeros(3)
    if theta > np.pi - 1e-6:
        # Near-pi the (R - R^T) formula is 0/0; not reached by this project's tilt
        # range (<= 35 deg), included only for completeness.
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        if axis[0] > 1e-8:
            axis[1] *= np.sign(A[0, 1])
            axis[2] *= np.sign(A[0, 2])
        elif axis[1] > 1e-8:
            axis[2] *= np.sign(A[1, 2])
        return theta * axis / (np.linalg.norm(axis) + 1e-15)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(theta))
    return theta * axis


# --------------------------------------------------------------------- projection

def project_points(P_world, rvec, tvec, fx, fy, cx, cy, k1=0.0, k2=0.0, p1=0.0, p2=0.0):
    """Project 3D world points to 2D image pixels (README's model, radial + optional
    tangential distortion).

    Args:
        P_world: (n, 3) 3D points in world frame
        rvec: (3,) rotation vector (Rodrigues)
        tvec: (3,) translation vector
        fx, fy: focal lengths
        cx, cy: principal point
        k1, k2: radial distortion coefficients
        p1, p2: tangential distortion coefficients (default 0 -> radial-only model)

    Returns:
        pixels: (n, 2) projected pixel coordinates
    """
    P_world = np.asarray(P_world, dtype=float)
    R = rotation_matrix(rvec)
    P_cam = (R @ P_world.T).T + tvec  # (n, 3)
    x = P_cam[:, 0] / P_cam[:, 2]
    y = P_cam[:, 1] / P_cam[:, 2]

    r2 = x ** 2 + y ** 2
    radial = 1.0 + k1 * r2 + k2 * r2 ** 2
    # Tangential term is 0 when p1 == p2 == 0, so this is always safe to compute.
    x_d = x * radial + (2.0 * p1 * x * y + p2 * (r2 + 2.0 * x ** 2))
    y_d = y * radial + (p1 * (r2 + 2.0 * y ** 2) + 2.0 * p2 * x * y)

    u = fx * x_d + cx
    v = fy * y_d + cy
    return np.column_stack([u, v])


def generate_checkerboard(rows=BOARD_ROWS, cols=BOARD_COLS, square_size=SQUARE_SIZE):
    """3D corner positions of a checkerboard (mm, lying in the Z=0 plane)."""
    pts = []
    for r in range(rows):
        for c in range(cols):
            pts.append([c * square_size, r * square_size, 0.0])
    return np.array(pts)  # (rows*cols, 3)


# ------------------------------------------------------------- parameter vector

def pack_theta(intrinsics, extrinsics):
    """intrinsics: (6,) [fx,fy,cx,cy,k1,k2]. extrinsics: list of (rvec, tvec) pairs.

    Returns theta = [fx,fy,cx,cy,k1,k2, r1,t1, r2,t2, ...], shape (6 + 6*n_images,).
    """
    parts = [np.asarray(intrinsics, dtype=float).copy()]
    for rvec, tvec in extrinsics:
        parts.append(np.asarray(rvec, dtype=float))
        parts.append(np.asarray(tvec, dtype=float))
    return np.concatenate(parts)


def unpack_theta(theta, n_images):
    """Inverse of pack_theta. Returns (intrinsics (6,), [(rvec, tvec), ...])."""
    intrinsics = theta[:N_INTRINSICS]
    extrinsics = []
    off = N_INTRINSICS
    for _ in range(n_images):
        rvec = theta[off:off + 3]
        tvec = theta[off + 3:off + 6]
        extrinsics.append((rvec, tvec))
        off += N_EXTRINSICS
    return intrinsics, extrinsics


def extrinsics_offset(image_idx):
    """Index into theta where image `image_idx`'s [rvec, tvec] block starts."""
    return N_INTRINSICS + image_idx * N_EXTRINSICS


def theta_length(n_images):
    return N_INTRINSICS + N_EXTRINSICS * n_images
