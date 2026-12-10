"""KITTI odometry sequence 00: I/O, pose conventions, and trajectory metrics.

**Data (not shipped with this repo — KITTI's license does not allow redistribution).**
Download two small archives from http://www.cvlibs.net/datasets/kitti/eval_odometry.php:
`data_odometry_poses.zip` (~1.3 MB) and `data_odometry_calib.zip` (~0.6 MB), and unzip both
into `solution/kitti_data/` (git-ignored) so that `kitti_data/dataset/poses/00.txt` and
`kitti_data/dataset/sequences/00/calib.txt` exist — or set `KITTI_ROOT` to your own
`.../dataset` folder. That gives the *genuine* sequence-00 camera intrinsics
(`load_calibration`), ground-truth trajectory (`load_ground_truth_poses`) and per-frame
timestamps (`load_timestamps`). The image archive (`data_odometry_gray.zip`) is ~22 GB for all
sequences, so `render.py` renders synthetic grayscale imagery along the real trajectory —
K, the motion, the frame rate and the file layout are real KITTI; only the pixels are
synthetic. `find_real_images()` switches to real images if `kitti_root` holds a real
download (i.e. `sequences/00/image_0/*.png` exists).

**Pose convention.** KITTI's `poses/00.txt` gives, for each frame, the camera's pose
*in the world frame* (world = the first camera frame) -- i.e. it is **camera-to-world**,
`T_wc`, so that a point in camera coordinates maps to world coordinates via
`P_world = T_wc @ P_cam_h`. This is `T_wc` in this solution's naming, and it is why the
README's trajectory-integration snippet can read the camera position directly out of
`T_global[:3, 3]`: `T_global` is accumulated as a `T_wc`. Every notebook in modules 4-5,
by contrast, works with **world-to-camera** `(R, t)` pairs (`X_cam = R @ X_world + t`,
i.e. `T_cw`). `geometry.py` and `vo.py` work in `T_cw` (matching the notebooks); this
module's `invert_pose` is the explicit, named conversion between the two -- getting this
backwards is "half of all projection bugs" per `HINTS.md` NB01 hint 2.
"""

import os
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
DEFAULT_KITTI_ROOT = (Path(os.environ['KITTI_ROOT']) if os.environ.get('KITTI_ROOT')
                      else _HERE / 'kitti_data' / 'dataset')
DOWNLOAD_HELP = ("KITTI odometry metadata not found. Download data_odometry_poses.zip and "
                 "data_odometry_calib.zip from http://www.cvlibs.net/datasets/kitti/eval_odometry.php, "
                 "unzip both into solution/kitti_data/ (giving kitti_data/dataset/poses/00.txt), "
                 "or set KITTI_ROOT to your .../dataset folder.")
SEQ = '00'

IMAGE_WIDTH = 1241
IMAGE_HEIGHT = 376


def _root(kitti_root):
    return Path(kitti_root) if kitti_root is not None else DEFAULT_KITTI_ROOT


def has_metadata(kitti_root=None, seq=SEQ):
    """True if the poses + calib + times files for `seq` are available."""
    r = _root(kitti_root)
    return all(p.is_file() for p in (r / 'poses' / f'{seq}.txt',
                                     r / 'sequences' / seq / 'calib.txt',
                                     r / 'sequences' / seq / 'times.txt'))


def _require(path):
    if not path.is_file():
        raise FileNotFoundError(f'{path} does not exist. {DOWNLOAD_HELP}')
    return path


def load_calibration(kitti_root=None, seq=SEQ):
    """Parse calib.txt, return the left grayscale camera's 3x3 intrinsic matrix K
    (P0's calibration; P0 has zero baseline offset, so K = P0[:3, :3])."""
    calib_path = _root(kitti_root) / 'sequences' / seq / 'calib.txt'
    calib = {}
    for line in _require(calib_path).read_text().splitlines():
        if not line.strip():
            continue
        key, *vals = line.split()
        calib[key.rstrip(':')] = np.array(vals, dtype=float)
    return calib['P0'].reshape(3, 4)[:3, :3]


def load_ground_truth_poses(kitti_root=None, seq=SEQ):
    """Return the list of ground-truth T_wc (camera-to-world, 4x4) poses."""
    poses_path = _root(kitti_root) / 'poses' / f'{seq}.txt'
    poses = []
    for line in _require(poses_path).read_text().splitlines():
        T = np.array(line.split(), dtype=float).reshape(3, 4)
        poses.append(np.vstack([T, [0.0, 0.0, 0.0, 1.0]]))
    return poses


def load_timestamps(kitti_root=None, seq=SEQ):
    """Real per-frame timestamps (seconds), used for the KITTI ~10 Hz frame rate."""
    times_path = _root(kitti_root) / 'sequences' / seq / 'times.txt'
    return np.array([float(x) for x in _require(times_path).read_text().split()])


def frame_count(kitti_root=None, seq=SEQ):
    return len(load_timestamps(kitti_root, seq))


def find_real_images(kitti_root, seq=SEQ):
    """Sorted list of real image_0/*.png paths if kitti_root holds an actual image
    download, else None (the caller should fall back to render.py)."""
    if kitti_root is None:
        return None
    img_dir = Path(kitti_root) / 'sequences' / seq / 'image_0'
    if not img_dir.is_dir():
        return None
    paths = sorted(img_dir.glob('*.png'))
    return paths if paths else None


# --------------------------------------------------------------------- SE(3) helpers

def invert_pose(T):
    """Analytic SE(3) inverse (R^T, -R^T t) -- exact and cheaper than np.linalg.inv,
    and the canonical T_wc <-> T_cw conversion used throughout this project."""
    R, t = T[:3, :3], T[:3, 3]
    Tinv = np.eye(4)
    Tinv[:3, :3] = R.T
    Tinv[:3, 3] = -R.T @ t
    return Tinv


def rotation_error_deg(R1, R2):
    """Angle (degrees) of the rotation R1^T @ R2 -- NB06's `rotation_error_deg`."""
    R_err = R1.T @ R2
    cos_theta = np.clip((np.trace(R_err) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_theta))


# --------------------------------------------------------------------------- metrics

def umeyama_alignment(src, dst, with_scale=True):
    """Closed-form Umeyama (1991): find (R, t, s) minimizing
    sum ||dst_i - (s * R @ src_i + t)||^2 over corresponding (N,3) point sets.

    Not taught anywhere in the course -- introduced here because monocular VO's global
    scale and world-frame choice are unobservable, so comparing an estimated trajectory
    to GT requires first aligning them with a similarity transform (README Phase 3:
    "report ATE after Sim(3)/scale alignment").

    Returns (R (3,3), t (3,), s (float)).
    """
    src = np.asarray(src, dtype=float)
    dst = np.asarray(dst, dtype=float)
    n = src.shape[0]

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)
    src_c = src - mu_src
    dst_c = dst - mu_dst

    sigma2_src = (src_c ** 2).sum() / n
    cov = (dst_c.T @ src_c) / n

    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt

    s = float(np.trace(np.diag(D) @ S) / sigma2_src) if with_scale else 1.0
    t = mu_dst - s * (R @ mu_src)
    return R, t, s


def align_trajectory_sim3(est_pos, gt_pos, with_scale=True):
    """Align est_pos (N,3) onto gt_pos (N,3) via Umeyama Sim(3). Returns
    (aligned_est_pos (N,3), (R, t, s))."""
    R, t, s = umeyama_alignment(est_pos, gt_pos, with_scale=with_scale)
    aligned = s * (R @ np.asarray(est_pos).T).T + t
    return aligned, (R, t, s)


def ate_rmse(aligned_est_pos, gt_pos):
    """Absolute Trajectory Error, RMSE of per-frame position error (meters)."""
    diff = np.asarray(aligned_est_pos) - np.asarray(gt_pos)
    return float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1))))


def path_length(positions):
    """Cumulative distance travelled (N,) for an (N,3) position array, [0]=0."""
    positions = np.asarray(positions, dtype=float)
    d = np.zeros(len(positions))
    if len(positions) > 1:
        d[1:] = np.cumsum(np.linalg.norm(np.diff(positions, axis=0), axis=1))
    return d


def translation_drift_percent(est_poses, gt_poses, segment_lengths=None):
    """KITTI-benchmark-style relative drift: for each candidate segment length L (meters)
    and each start frame i, find the end frame j where the GT path length first reaches
    `L`, compute the *relative* motion error between the estimated and GT trajectories
    over [i, j] (this cancels the accumulated absolute drift up to i), and normalize the
    translation part by L. Reported as a percentage, averaged over all (i, L).

    Unlike ATE this needs no Sim(3) alignment (relative motion is scale/frame
    invariant given consistent per-step scale), but it *does* assume monocular scale
    is locally consistent -- which is exactly the property Phase 3's "is scale stable"
    check verifies.

    `segment_lengths=None` uses the real KITTI benchmark increments (100-400m) when
    the trajectory is long enough for them to fit at all, and otherwise scales down
    to fractions of the trajectory's own total length -- a short test/`--quick` run
    covering, say, 60m would otherwise silently produce NaN (no (i, L) pair ever
    fits), not a small-but-real number.
    """
    gt_pos = np.array([T[:3, 3] for T in gt_poses])
    dist = path_length(gt_pos)
    n = len(gt_poses)

    if segment_lengths is None:
        total = dist[-1]
        segment_lengths = (100, 200, 300, 400) if total >= 500 else \
            tuple(max(3.0, total * f) for f in (0.15, 0.3, 0.5, 0.75))

    errors = []
    for L in segment_lengths:
        for i in range(n):
            target = dist[i] + L
            if target > dist[-1]:
                continue
            j = int(np.searchsorted(dist, target))
            if j <= i or j >= n:
                continue
            gt_rel = invert_pose(gt_poses[i]) @ gt_poses[j]
            est_rel = invert_pose(est_poses[i]) @ est_poses[j]
            err_T = invert_pose(gt_rel) @ est_rel
            errors.append(np.linalg.norm(err_T[:3, 3]) / L)

    return 100.0 * float(np.mean(errors)) if errors else float('nan')
