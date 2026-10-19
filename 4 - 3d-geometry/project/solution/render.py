"""Synthetic KITTI-style imagery, rendered along the *real* sequence-00 ground-truth
trajectory (see `kitti.py`'s module docstring for why: the real image archive is 23 GB
and doesn't fit on this machine, so only the real poses/calib/timestamps were fetched).

The world is a corridor of textured planar tiles -- a ground ribbon at the KITTI camera
height (1.65 m below the optical axis) plus two facade ribbons -- built by walking the
real camera path at a fixed arc-length step, so the geometry follows the car's actual
turns instead of assuming a straight road. Textures are procedural multi-octave noise
plus hard-edged rectangles: deliberately non-repetitive, because repetitive texture is
exactly what Lowe's ratio test is designed to reject (a repeated-pattern match has a
near-tied best/second-best distance), which would make the synthetic imagery *harder*
to track than real asphalt, not easier.

Per frame: cull tiles behind the camera or outside a path-distance window (this is what
keeps render cost from growing with sequence length -- see `_nearby_tiles`), project
each tile's corners, warp its texture into the tile's bounding-box ROI only (not the
full frame -- this is the ~26x speedup over full-frame warping measured during
planning), and composite back-to-front by mean depth (painter's algorithm; no z-buffer
needed since tiles don't self-intersect).

Frames are cached in memory (not on disk): this project's working directory sits on a
Windows-filesystem mount under WSL, where small-file I/O measured 60-125 ms/file --
several times slower than the ~15 ms it takes to just re-render a frame from tiles. A
disk cache would therefore be a pessimization, not a speedup, here.

Three frame ranges have a deliberately injected failure mode (`FAILURE_RANGES`), the
same way module 2's solution generates deliberately-broken datasets so its Phase-5-style
diagnostics have something real to catch: a textureless (low-contrast) stretch, a
motion-blur burst, and a near-stationary/pure-rotation segment (the classic
epipolar-degenerate case per `HINTS.md`: "no parallax -> E is degenerate"). The
near-stationary case requires actually perturbing the rendered poses (a real trajectory
has no reason to include one); see `_inject_near_stationary`. Whenever poses are
perturbed, the perturbed pose -- not the original GT -- becomes the trajectory the rest
of the pipeline is scored against, since that is what was actually rendered.
"""

import cv2
import numpy as np

import kitti

TEXTURE_SIZE = 256
N_TEXTURES = 300  # must comfortably exceed the tile count over any run's path length --
# see SOLUTION.md: with only 8 textures cycling across ~50+ tiles, many *different*
# tiles share an identical texture, so map-based re-localization (matching a new
# frame's descriptors against a growing multi-tile map, not just the previous frame)
# saw real, severe descriptor ambiguity -- ORB descriptors of two keypoints on the
# same texture are near-identical regardless of the tiles' different 3D positions.
# Consecutive-frame matching barely noticed (both frames usually see the same tile),
# which is why this wasn't caught until the map spanned enough tiles to collide.
ROAD_HALF_WIDTH = 6.0    # m, either side of the path centerline
FACADE_OFFSET = 8.0      # m, facade ribbon distance from centerline
FACADE_HEIGHT = 6.0      # m, facade ribbon height
TILE_LENGTH = 4.0        # m, ribbon segment length (also the along-path tile grid step)
VISIBILITY_WINDOW_M = 60.0  # m, how far ahead/behind of the camera tiles are considered
GROUND_Y = 1.65          # m, KITTI camera height above the road plane (+Y is down)

# Frame ranges (within a run of a few hundred frames) with an injected failure mode.
TEXTURELESS_RANGE = (60, 90)
MOTION_BLUR_RANGE = (150, 165)
NEAR_STATIONARY_RANGE = (220, 245)


# --------------------------------------------------------------------- procedural textures

def _make_texture(seed):
    rng = np.random.default_rng(seed)
    t = np.zeros((TEXTURE_SIZE, TEXTURE_SIZE), np.float32)
    for octave in (4, 8, 16, 32, 64):
        noise = rng.random((octave, octave)).astype(np.float32)
        t += cv2.resize(noise, (TEXTURE_SIZE, TEXTURE_SIZE), interpolation=cv2.INTER_CUBIC) / octave
    t = (t - t.min()) / (np.ptp(t) + 1e-9)
    for _ in range(40):
        x0, y0 = int(rng.integers(0, TEXTURE_SIZE)), int(rng.integers(0, TEXTURE_SIZE))
        w, h = int(rng.integers(6, 26)), int(rng.integers(6, 26))
        cv2.rectangle(t, (x0, y0), (x0 + w, y0 + h), float(rng.random()), -1)
    return np.clip(t * 255, 0, 255).astype(np.uint8)


_TEXTURES = [_make_texture(s) for s in range(N_TEXTURES)]
_TEX_CORNERS = np.array([[0, 0], [TEXTURE_SIZE - 1, 0],
                         [TEXTURE_SIZE - 1, TEXTURE_SIZE - 1], [0, TEXTURE_SIZE - 1]], np.float32)
_TEX_MASK = np.full((TEXTURE_SIZE, TEXTURE_SIZE), 255, np.uint8)


# --------------------------------------------------------------------------- scene building

def _tangent_normal(p0, p1):
    d = p1 - p0
    length = np.linalg.norm(d)
    if length < 1e-6:
        return np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])
    tangent = d / length
    normal = np.array([tangent[2], 0.0, -tangent[0]])  # rotate 90deg in the XZ (ground) plane
    return tangent, normal


def build_scene(positions, seed=0):
    """Ground + facade tile ribbons following `positions` (N,3), resampled at a fixed
    TILE_LENGTH arc-length step starting from distance 0 -- so tiles near the start of
    the path are identical regardless of how many frames the path continues for
    afterwards (this is what keeps the render cache valid across different --frames
    values).

    Returns (tiles, tile_dist): tiles is a list of (corners_world (4,3), texture_idx),
    tile_dist[i] is tile i's segment starting distance along the path (repeated 3x per
    segment: 1 ground + 2 facade tiles).
    """
    rng = np.random.default_rng(seed)
    positions = np.asarray(positions, dtype=float)
    dist = kitti.path_length(positions)
    sample_dists = np.arange(0.0, dist[-1], TILE_LENGTH)
    if len(sample_dists) < 2:
        return [], np.array([])
    sample_pts = np.stack([np.interp(sample_dists, dist, positions[:, i]) for i in range(3)], axis=1)

    tiles = []
    tile_dist = []
    for i in range(len(sample_pts) - 1):
        p0, p1 = sample_pts[i], sample_pts[i + 1]
        tangent, normal = _tangent_normal(p0, p1)
        d0 = sample_dists[i]

        left0, right0 = p0 + normal * ROAD_HALF_WIDTH, p0 - normal * ROAD_HALF_WIDTH
        left1, right1 = p1 + normal * ROAD_HALF_WIDTH, p1 - normal * ROAD_HALF_WIDTH
        ground_quad = np.array([[left0[0], GROUND_Y, left0[2]], [right0[0], GROUND_Y, right0[2]],
                                [right1[0], GROUND_Y, right1[2]], [left1[0], GROUND_Y, left1[2]]])
        tiles.append((ground_quad, int(rng.integers(0, N_TEXTURES))))
        tile_dist.append(d0)

        for side in (1.0, -1.0):
            b0 = p0 + side * normal * FACADE_OFFSET
            b1 = p1 + side * normal * FACADE_OFFSET
            facade_quad = np.array([[b0[0], GROUND_Y, b0[2]], [b1[0], GROUND_Y, b1[2]],
                                    [b1[0], GROUND_Y - FACADE_HEIGHT, b1[2]],
                                    [b0[0], GROUND_Y - FACADE_HEIGHT, b0[2]]])
            tiles.append((facade_quad, int(rng.integers(0, N_TEXTURES))))
            tile_dist.append(d0)

    return tiles, np.array(tile_dist)


def _render_tiles(T_wc, K, tiles, width=kitti.IMAGE_WIDTH, height=kitti.IMAGE_HEIGHT):
    T_cw = kitti.invert_pose(T_wc)
    img = np.zeros((height, width), np.uint8)
    items = []
    for corners, tex_idx in tiles:
        Pc = (T_cw[:3, :3] @ corners.T).T + T_cw[:3, 3]
        if np.any(Pc[:, 2] < 1.0):
            continue
        uv = (K @ Pc.T).T
        uv = uv[:, :2] / uv[:, 2:3]
        x0, y0 = np.floor(uv.min(0)).astype(int)
        x1, y1 = np.ceil(uv.max(0)).astype(int)
        if x1 < 0 or y1 < 0 or x0 > width or y0 > height:
            continue
        x0, y0 = max(x0, 0), max(y0, 0)
        x1, y1 = min(x1, width), min(y1, height)
        if x1 <= x0 or y1 <= y0:
            continue
        items.append((Pc[:, 2].mean(), uv, tex_idx, (x0, y0, x1, y1)))

    items.sort(key=lambda a: -a[0])  # far first (painter's algorithm)
    for _, uv, tex_idx, (x0, y0, x1, y1) in items:
        dst = (uv - np.array([x0, y0])).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(_TEX_CORNERS, dst)
        warp = cv2.warpPerspective(_TEXTURES[tex_idx], Hm, (x1 - x0, y1 - y0))
        mask = cv2.warpPerspective(_TEX_MASK, Hm, (x1 - x0, y1 - y0))
        roi = img[y0:y1, x0:x1]
        roi[mask > 0] = warp[mask > 0]
    return img


# ---------------------------------------------------------------------- failure injection

def _inject_near_stationary(poses, frame_range=NEAR_STATIONARY_RANGE, wobble_deg=0.4):
    """Replace poses[start:end] with a near-frozen segment (translation drift of only
    ~1 cm/frame, far below normal driving speed, plus a small rotational wobble) --
    the classic degenerate-motion case (HINTS.md: "no parallax -> E is degenerate").
    A real trajectory has no reason to include this, so it's injected. The perturbed
    poses become part of the returned sequence and are what the pipeline is scored
    against for these frames (they are what was actually rendered).
    """
    poses = [T.copy() for T in poses]
    start, end = frame_range
    end = min(end, len(poses))
    if end <= start:
        return poses
    anchor = poses[start].copy()
    for k, i in enumerate(range(start, end)):
        angle = np.radians(wobble_deg) * np.sin(k * 0.5)
        R_wobble, _ = cv2.Rodrigues(np.array([0.0, angle, 0.0]))
        T = anchor.copy()
        T[:3, :3] = anchor[:3, :3] @ R_wobble
        T[:3, 3] = anchor[:3, 3] + anchor[:3, :3] @ np.array([0.0, 0.0, 0.01 * k])
        poses[i] = T
    return poses


def _apply_textureless(img, contrast=0.12, seed=0):
    rng = np.random.default_rng(seed)
    blended = img.astype(np.float32) * contrast + 128.0 * (1 - contrast)
    blended += rng.normal(0.0, 2.0, img.shape)
    return np.clip(blended, 0, 255).astype(np.uint8)


def _apply_motion_blur(img, ksize=45):
    kernel = np.zeros((1, ksize), np.float32)
    kernel[0, :] = 1.0 / ksize
    return cv2.filter2D(img, -1, kernel)


def failure_annotations(n_frames):
    """{frame_idx: mode_name} for every frame with an injected failure mode."""
    ranges = {'textureless': TEXTURELESS_RANGE, 'motion_blur': MOTION_BLUR_RANGE,
             'near_stationary': NEAR_STATIONARY_RANGE}
    out = {}
    for mode, (start, end) in ranges.items():
        for i in range(start, min(end, n_frames)):
            out[i] = mode
    return out


# ------------------------------------------------------------------------- public sequence

class SyntheticSequence:
    """`.get_image(i)` (cached in memory for the life of this object), `.poses`
    (T_wc, possibly failure-perturbed -- the actual rendered trajectory), `.K`,
    `.failure_annotations`, `.n_frames`."""

    def __init__(self, kitti_root=None, seq=kitti.SEQ, n_frames=300, seed=0,
                inject_failures=True, scene_lookahead=40):
        self.K = kitti.load_calibration(kitti_root, seq)
        all_gt = kitti.load_ground_truth_poses(kitti_root, seq)
        gt = all_gt[:n_frames]
        self.n_frames = len(gt)
        self.failure_annotations = {}
        if inject_failures:
            gt = _inject_near_stationary(gt)
            self.failure_annotations = failure_annotations(self.n_frames)

        self.poses = gt
        self._positions = np.array([T[:3, 3] for T in gt])
        self._dist = kitti.path_length(self._positions)
        self._scene = None
        self.seed = seed
        self._image_cache = {}

        # Scene geometry is built a bit further down the road than the last
        # *requested* frame (real GT continuing past it, not extrapolated): without
        # this, frames near the end of a short run see less and less "road ahead" as
        # the tiled corridor runs out exactly where the requested range does, and the
        # near-plane cull (see `_render_tiles`) can leave the last several frames
        # completely blank. Purely a rendering concern -- `self.poses` (what the
        # pipeline is scored against) is unaffected.
        self._scene_positions = np.array(
            [T[:3, 3] for T in all_gt[:min(len(all_gt), n_frames + scene_lookahead)]])

    def _ensure_scene(self):
        if self._scene is None:
            self._scene = build_scene(self._scene_positions, seed=self.seed)

    def _nearby_tiles(self, i):
        self._ensure_scene()
        tiles, tile_dist = self._scene
        if len(tile_dist) == 0:
            return []
        d = self._dist[i]
        lo, hi = np.searchsorted(tile_dist, [d - VISIBILITY_WINDOW_M, d + VISIBILITY_WINDOW_M])
        return tiles[lo:hi]

    def get_image(self, i):
        if i in self._image_cache:
            return self._image_cache[i]

        img = _render_tiles(self.poses[i], self.K, self._nearby_tiles(i))
        mode = self.failure_annotations.get(i)
        if mode == 'textureless':
            img = _apply_textureless(img, seed=i)
        elif mode == 'motion_blur':
            img = _apply_motion_blur(img)
        self._image_cache[i] = img
        return img
