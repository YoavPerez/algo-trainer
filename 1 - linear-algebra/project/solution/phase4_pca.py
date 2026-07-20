"""Phase 4 - The pose space: PCA over joint-angle vectors.

Stack every frame's joint angles into a matrix (N_frames x N_joints) and take the
eigendecomposition of its covariance. The eigenvectors are *basis poses* - whole-body
coordinated movements - and each eigenvalue is the variance the dataset spends on
that basis pose. Human motion is highly correlated, so a handful of basis poses
reconstruct any frame, which buys three things at once:

  * compression   - store k numbers per frame instead of N_joints
  * denoising     - directions the dataset never uses are noise by definition
  * anomaly score - a pose that needs unusual coefficients is an unusual pose

We use `eigh` on the covariance matrix (the route from notebook 05/08) rather than
an SVD of the data matrix; they agree to machine precision here, and the covariance
form makes the "variance per direction" reading explicit.
"""

import numpy as np


class PoseSpaceModel:
    """PCA model of a pose distribution.

    Attributes after `fit`:
        mean_          (D,)    average pose
        components_    (D, D)  eigenvectors as columns, descending eigenvalue
        variances_     (D,)    eigenvalues = variance along each component
        explained_variance_ratio_ (D,) fraction of total variance per component
    """

    def __init__(self, n_components=None):
        self.n_components = n_components
        self.mean_ = None
        self.components_ = None
        self.variances_ = None
        self.explained_variance_ratio_ = None

    def fit(self, poses):
        """Fit to an (N_frames, D) matrix of pose vectors (e.g. joint angles)."""
        X = np.asarray(poses, dtype=float)
        if X.ndim != 2:
            raise ValueError('poses must be a 2D (N_frames, D) matrix')
        if len(X) < 2:
            raise ValueError('need at least 2 frames to estimate a covariance')

        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        # Unbiased sample covariance, D x D.
        cov = (Xc.T @ Xc) / (len(X) - 1)

        # eigh: cov is symmetric positive semi-definite, so eigenvalues are real
        # and non-negative and eigenvectors are orthogonal. Returns ascending, so flip.
        w, V = np.linalg.eigh(cov)
        order = np.argsort(w)[::-1]
        w, V = w[order], V[:, order]
        w = np.clip(w, 0.0, None)          # kill -1e-18 round-off eigenvalues

        # Sign convention: make each component's largest-magnitude entry positive,
        # so a refit on the same data cannot silently flip a basis pose.
        signs = np.sign(V[np.argmax(np.abs(V), axis=0), np.arange(V.shape[1])])
        signs[signs == 0] = 1.0
        V = V * signs

        self.components_ = V
        self.variances_ = w
        total = w.sum()
        self.explained_variance_ratio_ = w / total if total > 0 else np.zeros_like(w)
        if self.n_components is None:
            self.n_components = V.shape[1]
        return self

    def _k(self, k):
        self._check_fitted()
        k = self.n_components if k is None else k
        return int(np.clip(k, 0, self.components_.shape[1]))

    def encode(self, pose, k=None):
        """Project pose(s) onto the top-k components. (D,) -> (k,), (N,D) -> (N,k)."""
        k = self._k(k)
        X = np.atleast_2d(np.asarray(pose, dtype=float))
        code = (X - self.mean_) @ self.components_[:, :k]
        return code[0] if np.ndim(pose) == 1 else code

    def decode(self, code, k=None):
        """Reconstruct pose(s) from top-k coefficients. Inverse of `encode`.

        `k` is taken from the width of `code`; the argument exists only so that
        `encode`/`decode` read symmetrically at the call site.
        """
        self._check_fitted()
        C = np.atleast_2d(np.asarray(code, dtype=float))
        k = C.shape[1]
        X = self.mean_ + C @ self.components_[:, :k].T
        return X[0] if np.ndim(code) == 1 else X

    def reconstruct(self, pose, k=None):
        """encode-then-decode: the best rank-k approximation of the pose."""
        return self.decode(self.encode(pose, k), k)

    def n_components_for(self, variance_fraction=0.90):
        """Smallest k whose components explain `variance_fraction` of the variance."""
        self._check_fitted()
        cum = np.cumsum(self.explained_variance_ratio_)
        return int(np.searchsorted(cum, variance_fraction) + 1)

    def cumulative_variance(self):
        """Cumulative explained-variance curve (the scree plot's running total)."""
        self._check_fitted()
        return np.cumsum(self.explained_variance_ratio_)

    def mahalanobis(self, pose, k=None, eps=1e-9):
        """Anomaly score: distance from the mean in units of per-component std.

        A pose 4 standard deviations out along a component the dataset barely uses
        is far more anomalous than one 4 units out along the dominant gait axis -
        which is precisely what dividing by sqrt(variance) encodes.
        """
        k = self._k(k)
        code = np.atleast_2d(self.encode(pose, k))
        scaled = code / np.sqrt(self.variances_[:k] + eps)
        d = np.sqrt(np.sum(scaled ** 2, axis=1))
        return float(d[0]) if np.ndim(pose) == 1 else d

    def anomaly_score(self, pose, k=None, eps=1e-12):
        """Combined anomaly score: in-subspace Mahalanobis + off-subspace residual.

        Mahalanobis distance alone has a blind spot. It only measures the pose
        *inside* the top-k subspace, so a pose whose weirdness is orthogonal to
        every retained component - the most interesting kind of anomaly, a movement
        the dataset has never seen - scores as perfectly normal.

        The fix is the classic pairing from process monitoring: Hotelling's T^2
        inside the subspace, plus the Q statistic (squared reconstruction residual)
        outside it, each normalised by how much variance the training data puts
        there. Both normalisers come straight from the eigenvalues, so nothing but
        the fitted model is needed.
        """
        k = self._k(k)
        full = np.atleast_2d(self.encode(pose, self.components_.shape[1]))
        t2 = np.sum(full[:, :k] ** 2 / (self.variances_[:k] + eps), axis=1)
        q_expected = self.variances_[k:].sum()
        q = np.sum(full[:, k:] ** 2, axis=1) / (q_expected + eps)
        score = np.sqrt(t2 + q)
        return float(score[0]) if np.ndim(pose) == 1 else score

    def reconstruction_error(self, poses, k=None):
        """RMS error of the rank-k reconstruction of `poses`."""
        X = np.atleast_2d(np.asarray(poses, dtype=float))
        return float(np.sqrt(np.mean((X - self.reconstruct(X, k)) ** 2)))

    def _check_fitted(self):
        if self.components_ is None:
            raise RuntimeError('PoseSpaceModel is not fitted yet - call fit(poses) first')
