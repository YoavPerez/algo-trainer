"""Generic nonlinear least-squares toolkit -- the module's own algorithms, not
reimplemented from scratch here but restated with the same names and signatures
taught in `zero-to-hero/03_gauss_newton.ipynb`, `04_levenberg_marquardt.ipynb`,
`05_robust_least_squares.ipynb`, and `07_ransac.ipynb`, so the solvers are
recognisable and reusable outside the calibration problem too.

`residual_fn` / `jacobian_fn` are always closures over the data -- they take
`theta` only, exactly as NB03's docstring specifies ("callable(theta) -> array").
"""

import numpy as np

# ---------------------------------------------------------------- Gauss-Newton
# Verbatim NB03 signature and body -- theta += delta, tol on ||delta||, and history
# is a list of (cost, theta) tuples recorded *before* the step.


def gauss_newton(residual_fn, jacobian_fn, theta0, max_iter=100, tol=1e-8, verbose=True):
    """
    General Gauss-Newton solver.

    Args:
        residual_fn: callable(theta) -> array of shape (n,)
        jacobian_fn: callable(theta) -> array of shape (n, p)
        theta0: initial parameter vector, shape (p,)

    Returns:
        theta: converged parameter vector
        history: list of (cost, theta) at each iteration
    """
    theta = np.asarray(theta0, dtype=float).copy()
    history = []

    for iteration in range(max_iter):
        r = residual_fn(theta)
        J = jacobian_fn(theta)
        cost = 0.5 * np.dot(r, r)
        history.append((cost, theta.copy()))

        if not np.isfinite(cost):
            # Undamped GN has no protection against a step that overshoots the
            # linearization's valid region (HINTS.md: "GN diverges or stalls").
            # Once theta is NaN every later cost/delta stays NaN too, and
            # ||delta|| < tol is silently always False for NaN -- so without this
            # check the loop would burn the rest of max_iter doing nothing.
            if verbose:
                print(f'  Iter {iteration + 1:3d}: cost is not finite -- diverged, stopping')
            break

        JtJ = J.T @ J
        Jtr = J.T @ r
        try:
            delta = np.linalg.solve(JtJ, -Jtr)
        except np.linalg.LinAlgError:
            # NB04's gauss_newton_safe guards the same way: an undamped step can
            # walk JtJ into an exactly-singular configuration (SELF_TEST.md Q8's
            # third cause), not just an eventually-NaN one.
            if verbose:
                print(f'  Iter {iteration + 1:3d}: JtJ is singular -- stopping')
            break
        theta = theta + delta

        if verbose:
            print(f'  Iter {iteration + 1:3d}: cost={cost:.6f}  ||delta||={np.linalg.norm(delta):.2e}')
        if np.linalg.norm(delta) < tol:
            if verbose:
                print(f'  Converged at iteration {iteration + 1}')
            break

    return theta, history


# ------------------------------------------------------------ Levenberg-Marquardt
# NB04 checkpoint stubs, filled in: lm_step (plain lambda*I) and lm_step_scaled
# (Marquardt diag(JtJ) damping -- HINTS.md project hint: "focal, principal point,
# and distortion coefficients live on wildly different scales", which is exactly
# this project, so levenberg_marquardt defaults to the scaled step).


def lm_step(J, r, lam):
    """Plain LM update: (J^T J + lam I) delta = -J^T r."""
    p = J.shape[1]
    JtJ = J.T @ J
    Jtr = J.T @ r
    return np.linalg.solve(JtJ + lam * np.eye(p), -Jtr)


def lm_step_scaled(J, r, lam):
    """Marquardt-scaled LM update: (J^T J + lam * diag(J^T J)) delta = -J^T r."""
    JtJ = J.T @ J
    Jtr = J.T @ r
    D = np.diag(np.diag(JtJ))
    return np.linalg.solve(JtJ + lam * D, -Jtr)


def levenberg_marquardt(residual_fn, jacobian_fn, theta0, lam0=1e-2, lam_up=10.0,
                        lam_down=0.1, max_iter=200, tol=1e-10, verbose=True,
                        scaled=True):
    """NB04's levenberg_marquardt: accept a step iff it strictly lowers the cost,
    otherwise discard it (never touch theta/r/cost) and grow lambda. `scaled=True`
    uses lm_step_scaled (recommended whenever parameters span different scales,
    which is the calibration project); `scaled=False` reproduces the plain-lambda*I
    notebook version.

    Returns:
        theta: converged parameter vector
        history: list of dicts {iter, cost, lam, delta_norm, accepted}
    """
    theta = np.asarray(theta0, dtype=float).copy()
    lam = lam0
    step_fn = lm_step_scaled if scaled else lm_step

    r = residual_fn(theta)
    cost = 0.5 * np.dot(r, r)
    history = []

    for iteration in range(max_iter):
        J = jacobian_fn(theta)
        delta = step_fn(J, r, lam)
        theta_new = theta + delta
        r_new = residual_fn(theta_new)
        cost_new = 0.5 * np.dot(r_new, r_new)

        accepted = cost_new < cost
        if accepted:
            theta, r, cost = theta_new, r_new, cost_new
            lam = max(lam * lam_down, 1e-12)
        else:
            lam = lam * lam_up

        history.append({'iter': iteration, 'cost': cost, 'lam': lam,
                        'delta_norm': float(np.linalg.norm(delta)), 'accepted': accepted})
        if verbose:
            print(f'  Iter {iteration:3d}: cost={cost:.6f}  lam={lam:.2e}  '
                  f'accepted={accepted}  ||delta||={np.linalg.norm(delta):.2e}')
        if np.linalg.norm(delta) < tol:
            if verbose:
                print(f'  Converged at iteration {iteration}')
            break

    return theta, history


# -------------------------------------------------------------------- finite diff
# NB02's checkpoint `numerical_jacobian` is central differences (its demo cell uses
# forward differences; the checkpoint test asserts atol=1e-5 against the analytic
# Jacobian, which forward differences at eps=1e-6 would not reliably meet). Central
# differences it is.


def jacobian_numerical(residual_fn, theta, eps=1e-6):
    """J[:, j] = (r(theta + h_j e_j) - r(theta - h_j e_j)) / (2*h_j), central
    differences (NB02's checkpoint is central; its demo cell is forward -- central is
    what the checkpoint's own atol=1e-5 test against the analytic Jacobian needs).

    `eps` may be a scalar, in which case the per-parameter step is
    `h_j = eps * max(1, |theta_j|)` -- so parameters on very different scales (e.g.
    this project's fx ~ 800 vs k1 ~ -0.28) all get comparable *relative* precision
    instead of one absolute step size that is too coarse for some and too fine
    (noise-dominated) for others. Pass an array of length len(theta) to fix the
    absolute step per parameter instead.
    """
    theta = np.asarray(theta, dtype=float)
    p = theta.shape[0]
    if np.isscalar(eps):
        h = eps * np.maximum(1.0, np.abs(theta))
    else:
        h = np.asarray(eps, dtype=float)

    r0 = residual_fn(theta)
    n = r0.shape[0]
    J = np.zeros((n, p))
    for j in range(p):
        step = np.zeros(p)
        step[j] = h[j]
        r_plus = residual_fn(theta + step)
        r_minus = residual_fn(theta - step)
        J[:, j] = (r_plus - r_minus) / (2 * h[j])
    return J


# ----------------------------------------------------------------------- robust
# NB05 / HINTS.md:29. Two thresholds appear in the module (NB05 exercise: 1.5*MAD;
# HINTS.md: 1.345*sigma, sigma = 1.4826*MAD). We use the HINTS.md form -- 1.345 is
# the standard constant giving 95% efficiency under Gaussian noise, and pairing it
# with 1.4826*MAD (the usual normal-consistent scale estimate) is the textbook
# combination; NB05's bare 1.5*MAD skips the 1.4826 normal-consistency correction.


def huber_weights(r, delta):
    """w_i = 1 if |r_i| <= delta else delta/|r_i| (IRLS weights for the Huber loss)."""
    r = np.asarray(r, dtype=float)
    eps = 1e-10
    return np.where(np.abs(r) <= delta, 1.0, delta / (np.abs(r) + eps))


def robust_scale(r):
    """sigma ~= 1.4826 * MAD(r) -- a normal-consistent, outlier-resistant scale estimate."""
    r = np.asarray(r, dtype=float)
    mad = np.median(np.abs(r - np.median(r)))
    return 1.4826 * mad


def huber_delta(r, k=1.345):
    """delta = k * robust_scale(r), with a fallback for (near-)zero residuals."""
    s = robust_scale(r)
    return k * s if s > 1e-12 else 1.345


def irls(residual_fn, jacobian_fn, theta0, delta=None, max_iter=50, tol=1e-8, verbose=False):
    """Iteratively Reweighted Least Squares for a nonlinear residual.

    HINTS.md: "You don't need a new solver. You need per-residual weights inside the
    old one." Each outer iteration recomputes Huber weights from the *current*
    residuals, scales J and r by sqrt(w) (NB01/NB05's sqrt-scaling trick), and takes
    one weighted Gauss-Newton step. `delta=None` recomputes the Huber threshold from
    robust_scale(r) every iteration (so it adapts as the fit improves); pass a fixed
    delta to hold the threshold constant across iterations instead.

    Returns:
        theta: converged parameter vector
        weights_history: list of weight arrays, one per iteration (NB05 convention)
    """
    theta = np.asarray(theta0, dtype=float).copy()
    weights_history = []

    for _ in range(max_iter):
        r = residual_fn(theta)
        J = jacobian_fn(theta)
        d = delta if delta is not None else huber_delta(r)
        w = huber_weights(r, d)
        weights_history.append(w)

        sw = np.sqrt(w)
        Jw = J * sw[:, None]
        rw = r * sw
        JtJ = Jw.T @ Jw
        step = np.linalg.solve(JtJ + 1e-10 * np.eye(JtJ.shape[0]), -(Jw.T @ rw))
        theta = theta + step

        if np.linalg.norm(step) < tol:
            break

    return theta, weights_history


# ----------------------------------------------------------------------- RANSAC

def ransac_n_iterations(epsilon, s, p=0.99):
    """N = log(1-p) / log(1-(1-epsilon)^s) with epsilon = outlier fraction, s = minimal
    sample size, p = target confidence. (NB07's signature: `ransac_n_iterations(epsilon,
    s, p=0.99)`.)
    """
    inlier_frac = 1.0 - epsilon
    denom = np.log(1.0 - inlier_frac ** s + 1e-15)
    return int(np.ceil(np.log(1.0 - p) / denom))


# ------------------------------------------------------------------- covariance
# Not taught in the module as code -- NB04 exercise 5 states only the notation
# Cov(theta) ~= sigma^2 (J^T J)^-1 in prose, with no sigma^2 estimator given. We use
# the standard unbiased sigma^2 = RSS/(m - n) (residual sum of squares over degrees
# of freedom), the same normalisation module 2 uses for regression standard errors.


def covariance(J, r, dof=None):
    """Cov(theta) ~= sigma^2 (J^T J)^-1, sigma^2 = RSS/dof (dof defaults to m - n,
    the residual degrees of freedom; override after masking out outliers).

    Returns (cov (p,p), sigma2).
    """
    m, n = J.shape
    rss = float(np.dot(r, r))
    denom = dof if dof is not None else (m - n)
    denom = max(denom, 1)
    sigma2 = rss / denom
    cov = sigma2 * np.linalg.inv(J.T @ J)
    return cov, sigma2
