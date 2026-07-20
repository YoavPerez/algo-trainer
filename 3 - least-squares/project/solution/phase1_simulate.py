"""Phase 1 -- synthetic calibration dataset.

Ten deterministic board poses (tilt 15-35 deg away from fronto-parallel, azimuth
spread evenly around the optical axis, depth 350-550 mm), rendered through the
*true* camera model, then corrupted with Gaussian pixel noise and a handful of
mismatched-corner outliers -- so every later phase can be checked against a known
ground truth.
"""

import numpy as np

from camera import (SQUARE_SIZE, IMAGE_WIDTH, IMAGE_HEIGHT,
                    INTRINSICS_TRUE, FX_TRUE, FY_TRUE, CX_TRUE, CY_TRUE,
                    generate_checkerboard, project_points, rotation_matrix)

BOARD_3D = generate_checkerboard()
BOARD_CENTER = BOARD_3D.mean(axis=0)  # (75.0, 62.5, 0.0) mm

FRAME_MARGIN = 30.0  # px -- keep every clean corner at least this far from an edge


def true_pose(image_idx, n_images=10):
    """Deterministic ground-truth (rvec, tvec) for image `image_idx`.

    The board's plane normal is tilted `tilt_deg` off the optical axis, with the
    tilt direction and a small out-of-plane wobble both swept by the azimuth `phi`
    so that no two images share an orientation (Zhang's method needs >= 3 distinct
    ones; here every image is distinct). `tvec` is then solved so the board's
    centroid lands at a chosen (u_c, v_c, depth) -- this is what keeps the whole
    board inside the frame without a rejection-sampling loop.
    """
    phi = 2.0 * np.pi * image_idx / n_images
    tilt_deg = 15.0 + (image_idx % 5) * 5.0  # cycles 15,20,25,30,35 deg

    axis = np.array([np.cos(phi), np.sin(phi), 0.2 * np.sin(3.0 * phi)])
    axis = axis / np.linalg.norm(axis)
    rvec = np.radians(tilt_deg) * axis
    R = rotation_matrix(rvec)

    depth = 350.0 + 200.0 * (image_idx / max(n_images - 1, 1))
    u_c = CX_TRUE + 90.0 * np.cos(phi)
    v_c = CY_TRUE + 70.0 * np.sin(phi)
    X_c = depth * (u_c - CX_TRUE) / FX_TRUE
    Y_c = depth * (v_c - CY_TRUE) / FY_TRUE
    tvec = np.array([X_c, Y_c, depth]) - R @ BOARD_CENTER
    return rvec, tvec


def simulate_calibration_dataset(n_images=10, noise_std=0.3, outlier_frac=0.05, seed=0,
                                 intrinsics=None):
    """Build a synthetic calibration dataset.

    Args:
        n_images: number of board views
        noise_std: Gaussian pixel-detection noise (std, isotropic in u and v)
        outlier_frac: fraction of the 42 corners per image replaced with a
            mismatched-corner outlier (see below)
        seed: RNG seed (noise + outlier placement only -- poses are deterministic)
        intrinsics: override the camera intrinsics used to render the corners
            (default: camera.INTRINSICS_TRUE). Poses are still framed using the
            nominal fx/cx/cy (true_pose's image-centering math), so e.g. passing
            k1=k2=0 still produces well-framed images -- this is what isolates
            distortion's effect on Zhang's method in Phase 2's evaluation.

    Returns:
        observations: list of dicts, one per image:
            {'corners_2d': (42,2), 'board_3d': (42,3), 'outlier_mask': (42,) bool}
        ground_truth: dict with 'intrinsics' (6,), 'poses' (list of (rvec,tvec)),
            'clean_corners' (list of noiseless, outlier-free (42,2) projections)

    Outliers are injected as *mismatched correspondences*, not random pixel jumps:
    a flagged corner's pixel position is the projection of a DIFFERENT board grid
    point 1-2 squares away, while its recorded 3D coordinate stays the original one.
    That is what a real corner-detector mismatch looks like (picking the wrong
    intersection in a repetitive grid), and it produces errors of ~1 square
    (~40-100 px at these depths) -- an order of magnitude above the 0.3 px sensor
    noise, which is exactly why it needs a dedicated outlier-robust step rather than
    just being averaged out.
    """
    intrinsics = INTRINSICS_TRUE if intrinsics is None else np.asarray(intrinsics, dtype=float)
    rng = np.random.default_rng(seed)
    n_pts = BOARD_3D.shape[0]

    observations = []
    true_poses = []
    clean_all = []

    for i in range(n_images):
        rvec, tvec = true_pose(i, n_images)
        true_poses.append((rvec, tvec))

        clean = project_points(BOARD_3D, rvec, tvec, *intrinsics)
        assert np.all(clean[:, 0] >= FRAME_MARGIN) and np.all(clean[:, 0] <= IMAGE_WIDTH - FRAME_MARGIN), \
            f'image {i}: corners out of x-range (min={clean[:,0].min():.1f}, max={clean[:,0].max():.1f})'
        assert np.all(clean[:, 1] >= FRAME_MARGIN) and np.all(clean[:, 1] <= IMAGE_HEIGHT - FRAME_MARGIN), \
            f'image {i}: corners out of y-range (min={clean[:,1].min():.1f}, max={clean[:,1].max():.1f})'
        clean_all.append(clean)

        noisy = clean + rng.normal(0.0, noise_std, size=clean.shape)

        # Poisson, not a fixed round() per image: real mismatch counts vary by view
        # (more tilt/foreshortening -> more corner-detector confusion), and a
        # uniform-everywhere count would make Phase 4's "which images have the most
        # outliers?" unanswerable by construction. Mean still equals outlier_frac.
        n_outliers = min(int(rng.poisson(outlier_frac * n_pts)), n_pts)
        outlier_mask = np.zeros(n_pts, dtype=bool)
        if n_outliers > 0:
            idx = rng.choice(n_pts, size=n_outliers, replace=False)
            outlier_mask[idx] = True
            shift_squares = rng.choice([-2, -1, 1, 2], size=n_outliers)
            shift_axis = rng.integers(0, 2, size=n_outliers)  # 0: board x, 1: board y
            for k, j in enumerate(idx):
                delta_board = np.zeros(3)
                delta_board[shift_axis[k]] = shift_squares[k] * SQUARE_SIZE
                mismatched_3d = (BOARD_3D[j] + delta_board).reshape(1, 3)
                mismatched_2d = project_points(mismatched_3d, rvec, tvec, *intrinsics)[0]
                noisy[j] = mismatched_2d + rng.normal(0.0, noise_std, size=2)

        observations.append({
            'corners_2d': noisy,
            'board_3d': BOARD_3D.copy(),
            'outlier_mask': outlier_mask,
        })

    ground_truth = {
        'intrinsics': intrinsics.copy(),
        'poses': true_poses,
        'clean_corners': clean_all,
    }
    return observations, ground_truth
