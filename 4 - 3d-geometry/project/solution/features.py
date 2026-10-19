"""Feature detection, matching, and KLT tracking -- README Phase 1's two strategies.

Nothing here is taught in the notebooks: NB03's only OpenCV code is a bare
`sift.detectAndCompute` demo on a synthetic noise image, with no matcher, no ratio
test, and no KLT at all (the project README says this explicitly). Everything below
is therefore new, built from the README's starter snippets plus the two numbers the
course *does* commit to even without code: Lowe's ratio = 0.75 (`HINTS.md`,
`SELF_TEST.md` Q6 -- NB03's own exercise says 0.8, noted as the alternative) and
Hamming distance for ORB.

`match_features` uses the ratio test via `knnMatch(k=2)`, not the README's
`crossCheck=True` + plain `.match()`: a ratio test rejects ambiguous matches (SELF_TEST
Q6: "a plain threshold can't be tuned globally... the ratio measures distinctiveness"),
which is a strictly more informative signal than cross-checking alone, and RANSAC on E
handles whatever still slips through either way.
"""

import cv2
import numpy as np

LOWE_RATIO = 0.75


def detect_features(img, method='orb', max_features=2000):
    """Returns (keypoints, descriptors)."""
    if method == 'orb':
        detector = cv2.ORB_create(nfeatures=max_features)
    elif method == 'sift':
        detector = cv2.SIFT_create(nfeatures=max_features)
    else:
        raise ValueError(f"unknown method '{method}' (use 'orb' or 'sift')")
    return detector.detectAndCompute(img, None)


def match_features_full(img1, img2, method='orb', max_features=2000, ratio=LOWE_RATIO):
    """Like `match_features`, but also returns the matched keypoint *indices* into
    each image's own keypoint/descriptor arrays -- needed to look up the descriptor
    of a newly-triangulated landmark (`vo.py` matches future frames against map
    descriptors, not against 2D pixel positions).

    Returns a dict: p1, p2 (N,2); idx1, idx2 (N,) int index into kp1/kp2; kp1, des1,
    kp2, des2 (the raw detections, for callers that need them too).
    """
    kp1, des1 = detect_features(img1, method, max_features)
    kp2, des2 = detect_features(img2, method, max_features)
    empty2 = np.zeros((0, 2), np.float32)
    emptyi = np.zeros((0,), dtype=int)
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
        return dict(p1=empty2, p2=empty2, idx1=emptyi, idx2=emptyi,
                   kp1=kp1, des1=des1, kp2=kp2, des2=des2)

    norm = cv2.NORM_HAMMING if method == 'orb' else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm)
    knn = matcher.knnMatch(des1, des2, k=2)

    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
    idx1 = np.array([m.queryIdx for m in good], dtype=int)
    idx2 = np.array([m.trainIdx for m in good], dtype=int)
    p1 = np.float32([kp1[i].pt for i in idx1]) if len(idx1) else empty2
    p2 = np.float32([kp2[i].pt for i in idx2]) if len(idx2) else empty2
    return dict(p1=p1, p2=p2, idx1=idx1, idx2=idx2, kp1=kp1, des1=des1, kp2=kp2, des2=des2)


def match_features(img1, img2, method='orb', max_features=2000, ratio=LOWE_RATIO):
    """Detect in both frames and match with Lowe's ratio test.

    Returns (p1, p2): (N,2) float32 pixel-coordinate arrays of matched keypoints
    (p1[i] in img1 corresponds to p2[i] in img2).
    """
    r = match_features_full(img1, img2, method, max_features, ratio)
    return r['p1'], r['p2']


def match_to_descriptors(des_query, des_reference, method='orb', ratio=LOWE_RATIO):
    """Match a frame's descriptors against an arbitrary reference descriptor array
    (e.g. a VO map's landmark descriptors, not another image's) -- the 2D-3D
    matching step `vo.py`'s PnP-against-map needs.

    Returns (query_idx, reference_idx): parallel (M,) int arrays such that
    descriptor `des_query[query_idx[i]]` matched `des_reference[reference_idx[i]]`.
    """
    empty = np.zeros((0,), dtype=int)
    if des_query is None or des_reference is None or len(des_query) < 1 or len(des_reference) < 2:
        return empty, empty
    norm = cv2.NORM_HAMMING if method == 'orb' else cv2.NORM_L2
    matcher = cv2.BFMatcher(norm)
    knn = matcher.knnMatch(des_query, des_reference, k=2)
    good = [m for pair in knn if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
    query_idx = np.array([m.queryIdx for m in good], dtype=int)
    ref_idx = np.array([m.trainIdx for m in good], dtype=int)
    return query_idx, ref_idx


def klt_track(img1, img2, prev_corners=None, max_corners=2000, quality_level=0.01,
             min_distance=7):
    """README Option B: cv2.goodFeaturesToTrack + calcOpticalFlowPyrLK, one pair of
    frames. Pass `prev_corners` (the previous call's 3rd return value) to track
    forward instead of re-detecting (HINTS.md: "don't re-detect on both frames").

    Returns (p1, p2, corners_for_next_call): p1, p2 are (N,2); corners_for_next_call
    is p2 reshaped to cv2's (N,1,2) input format, or None if tracking produced nothing.
    """
    if prev_corners is None:
        corners = cv2.goodFeaturesToTrack(img1, maxCorners=max_corners,
                                          qualityLevel=quality_level, minDistance=min_distance)
    else:
        corners = prev_corners
    if corners is None or len(corners) == 0:
        return np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), None

    pts2, status, _ = cv2.calcOpticalFlowPyrLK(img1, img2, corners, None)
    keep = status.ravel() == 1
    p1 = corners[keep].reshape(-1, 2)
    p2 = pts2[keep].reshape(-1, 2)
    next_corners = p2.reshape(-1, 1, 2).astype(np.float32) if len(p2) else None
    return p1, p2, next_corners


def median_flow(img1, img2, max_corners=500):
    """Median optical-flow magnitude (px) between two frames -- HINTS.md's
    recommended degenerate-motion detector ("detect near-zero median flow and skip
    pose estimation"): a stationary or pure-rotation-about-the-optical-center segment
    has near-zero flow even when ORB/KLT still finds plenty of "matches" (a match
    count alone does not distinguish "no motion" from "good motion" -- see
    phase5_failure.py's near_stationary analysis).
    """
    corners = cv2.goodFeaturesToTrack(img1, maxCorners=max_corners, qualityLevel=0.01,
                                      minDistance=7)
    if corners is None or len(corners) == 0:
        return 0.0
    pts2, status, _ = cv2.calcOpticalFlowPyrLK(img1, img2, corners, None)
    keep = status.ravel() == 1
    if keep.sum() == 0:
        return 0.0
    flow = np.linalg.norm((pts2[keep] - corners[keep]).reshape(-1, 2), axis=1)
    return float(np.median(flow))


class KLTTracker:
    """Persistent multi-frame feature tracks via KLT, re-detecting new corners only
    when the active count drops below `min_active` (HINTS.md: cap features, don't
    re-detect every frame; the project README's "how many frames does a typical
    feature survive?" needs exactly this kind of persistent track bookkeeping, which
    no notebook provides).
    """

    def __init__(self, max_corners=2000, quality_level=0.01, min_distance=7, min_active=800):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.min_active = min_active

        self._next_id = 0
        self._ids = np.zeros((0,), dtype=int)
        self._pts = np.zeros((0, 1, 2), dtype=np.float32)
        self._prev_img = None
        self.track_lengths = {}       # track_id -> frames survived so far (active)
        self.completed_lengths = []   # lengths of tracks that have since been lost

    def _detect_new(self, img, exclude_pts=None):
        mask = None
        if exclude_pts is not None and len(exclude_pts) > 0:
            mask = np.full(img.shape, 255, np.uint8)
            for x, y in exclude_pts.reshape(-1, 2):
                cv2.circle(mask, (int(x), int(y)), self.min_distance, 0, -1)
        corners = cv2.goodFeaturesToTrack(img, maxCorners=self.max_corners,
                                          qualityLevel=self.quality_level,
                                          minDistance=self.min_distance, mask=mask)
        return corners.astype(np.float32) if corners is not None else np.zeros((0, 1, 2), np.float32)

    def _add(self, new_pts):
        n = len(new_pts)
        if n == 0:
            return
        new_ids = np.arange(self._next_id, self._next_id + n)
        self._next_id += n
        self._pts = np.concatenate([self._pts, new_pts], axis=0) if len(self._pts) else new_pts
        self._ids = np.concatenate([self._ids, new_ids])
        for tid in new_ids:
            self.track_lengths[tid] = 1

    def step(self, img):
        """Advance by one frame. Returns (ids (N,), pts (N,2)) of active tracks."""
        if self._prev_img is None:
            self._add(self._detect_new(img))
        else:
            if len(self._pts) > 0:
                new_pts, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_img, img, self._pts, None)
                h, w = img.shape
                in_bounds = ((new_pts[:, 0, 0] >= 0) & (new_pts[:, 0, 0] < w) &
                            (new_pts[:, 0, 1] >= 0) & (new_pts[:, 0, 1] < h))
                keep = (status.ravel() == 1) & in_bounds

                for tid in self._ids[~keep]:
                    self.completed_lengths.append(self.track_lengths.pop(tid))
                self._ids = self._ids[keep]
                self._pts = new_pts[keep]
                for tid in self._ids:
                    self.track_lengths[tid] += 1

            if len(self._pts) < self.min_active:
                self._add(self._detect_new(img, exclude_pts=self._pts))

        self._prev_img = img
        return self._ids.copy(), self._pts.reshape(-1, 2).copy()

    def all_lengths(self):
        """Track lengths (frames survived) for the histogram: tracks lost so far,
        plus currently-active ones (right-censored at their current length)."""
        return self.completed_lengths + list(self.track_lengths.values())
