"""Phase 2 - Denoising a keypoint sequence with a truncated SVD.

Stack N frames into a matrix `X` of shape (N, n_joints*2). Real human motion is
extremely redundant: joints move together, so the *signal* lives in a handful of
directions while independent per-keypoint noise spreads its energy evenly over all
of them. The SVD sorts directions by energy, so keeping the top-k singular triplets
keeps the motion and discards most of the noise.

This is the Eckart-Young theorem in action: the rank-k truncated SVD is the *best*
rank-k approximation of X in both the Frobenius and spectral norms.
"""

import numpy as np


def denoise_keypoints(sequence, k):
    """Rank-k SVD reconstruction of a keypoint sequence.

    Parameters
    ----------
    sequence : (N_frames, N_keypoints*2) array.
    k : number of singular values to keep (of the mean-centred matrix).

    Returns
    -------
    (N_frames, N_keypoints*2) array, the smoothed sequence.

    The column mean is removed before truncating and added back afterwards. That
    matters: the mean is the average standing pose, a rank-1 term that would
    otherwise burn one of our k components on something we already know.
    """
    X = np.asarray(sequence, dtype=float)
    if not 0 <= k <= min(X.shape):
        raise ValueError(f'k={k} out of range for a {X.shape[0]}x{X.shape[1]} matrix')
    mean = X.mean(axis=0)
    U, s, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean + (U[:, :k] * s[:k]) @ Vt[:k]


def singular_values(sequence):
    """Singular value spectrum of the mean-centred sequence."""
    X = np.asarray(sequence, dtype=float)
    return np.linalg.svd(X - X.mean(axis=0), compute_uv=False)


def energy_ratio(sequence):
    """Cumulative fraction of squared-singular-value energy per rank."""
    s = singular_values(sequence)
    e = np.cumsum(s ** 2)
    return e / e[-1]


def choose_rank(sequence, max_rank=None):
    """Pick the rank at the elbow: the largest relative drop in the spectrum.

    This is the default because it is the only one of the three heuristics here
    that survives contact with the data. See `rank_by_energy` for why the obvious
    "keep 95% of the energy" rule fails badly on noisy keypoints.

    Signal singular values sit well above the noise floor; noise singular values
    form a flat plateau. So the boundary is the index with the biggest ratio
    s[i]/s[i+1]. For this walking sequence the gait is driven by a single sin(t)
    phase variable, so the centred signal is rank 1 and the drop is ~4x while
    every subsequent ratio is ~1.05.

    Numerically-zero singular values are dropped first. Centring costs a rank, so
    an (N, d) sequence with N <= d ends with exact zeros in its spectrum - and the
    cliff down to those zeros is a far bigger "elbow" than the real one, which
    would otherwise send this function to the maximum rank and denoise nothing.
    """
    s = singular_values(sequence)
    s = s[s > s[0] * 1e-8] if s[0] > 0 else s[:1]
    if len(s) < 2:
        return 1
    hi = len(s) - 1 if max_rank is None else int(np.clip(max_rank, 1, len(s) - 1))
    return int(np.argmax(s[:hi] / s[1:hi + 1]) + 1)


def rank_by_energy(sequence, energy_threshold=0.95):
    """Smallest rank capturing `energy_threshold` of the centred energy.

    Kept as a cautionary tale. Energy thresholding assumes the leftover is
    negligible, but here the noise is i.i.d. across all 32 coordinates while the
    signal lives in 1, so the noise contributes 31 comparable singular values whose
    *combined* energy rivals the signal's. Demanding 95% of the total energy then
    forces you to keep ~22 components - i.e. to keep almost all the noise. The rule
    of thumb only works when the noise floor is far below the signal.
    """
    return int(np.searchsorted(energy_ratio(sequence), energy_threshold) + 1)


def noise_floor_rank(sequence):
    """Rank estimate from the Marchenko-Pastur style noise-floor heuristic.

    For an (N, d) matrix of i.i.d. noise with std sigma, the largest noise
    singular value concentrates near sigma*(sqrt(N) + sqrt(d)). Components above
    that threshold are signal. Sigma is estimated robustly from the median of the
    spectrum's tail, which is dominated by noise.
    """
    X = np.asarray(sequence, dtype=float)
    n, d = X.shape
    s = singular_values(X)
    tail = s[len(s) // 2:]
    # For pure noise the median singular value is ~sigma*sqrt(n)+... ; calibrate
    # against the median of the Marchenko-Pastur bulk rather than its edge.
    sigma = np.median(tail) / (np.sqrt(max(n, d)) - np.sqrt(min(n, d)) / 2 + 1e-12)
    threshold = sigma * (np.sqrt(n) + np.sqrt(d))
    return int(max(1, np.sum(s > threshold)))


def rmse(a, b):
    """Root-mean-square per-coordinate error between two sequences."""
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def rank_sweep(noisy, clean, max_rank=12):
    """Reconstruction error against ground truth for k = 1..max_rank.

    Only usable when ground truth exists (i.e. on synthetic data) - it is how we
    check that the rank chosen from the spectrum alone is actually the right one.
    """
    ks = np.arange(1, min(max_rank, min(np.shape(noisy))) + 1)
    return ks, np.array([rmse(denoise_keypoints(noisy, int(k)), clean) for k in ks])
