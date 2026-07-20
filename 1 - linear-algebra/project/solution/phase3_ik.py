"""Phase 3 - Joint angles from 2D keypoints via Jacobian inverse kinematics.

We fit the angles of a planar articulated skeleton so that its forward kinematics
reproduce the observed 2D keypoints. Parameter vector:

    x = [root_x, root_y, theta_0, ..., theta_{B-1}]        (2 + B unknowns)

`theta_b` is bone b's angle relative to its parent bone; bones hanging off the root
measure their angle in world coordinates (which absorbs the root's orientation, so
there is no redundant global-rotation parameter to make the Jacobian rank-deficient).

Forward kinematics walks the tree from the root:

    phi_b       = theta_b + phi_{parent(b)}                (accumulated world angle)
    p_{child(b)} = p_{parent(b)} + L_b * [cos phi_b, sin phi_b]

The Jacobian has one beautifully simple entry. Rotating joint b sweeps every
downstream point around joint b's *pivot* (the position of bone b's parent joint),
so the derivative is that offset rotated 90 degrees:

    d p_j / d theta_b = perp(p_j - pivot_b)   if bone b lies on the root->j path
                      = 0                     otherwise
    d p_j / d root    = I

with perp([x, y]) = [-y, x]. Everything downstream of the classic 2-link arm
Jacobian in notebook 04 is just this rule applied over a tree.
"""

from typing import NamedTuple

import numpy as np

from skeleton import SkeletonModel


class IKResult(NamedTuple):
    """Result of one inverse-kinematics solve."""
    angles_deg: np.ndarray        # (n_bones,) joint angles in degrees
    residual_per_joint: np.ndarray  # (n_joints,) reprojection residual, distance units
    root: np.ndarray              # (2,) fitted root position
    theta: np.ndarray             # (n_bones,) joint angles in radians
    x: np.ndarray                 # (2 + n_bones,) full parameter vector
    converged: bool
    iterations: int
    cost_history: np.ndarray      # RMS residual per iteration


def forward_kinematics(x, model):
    """Joint positions from the parameter vector. Returns (n_joints, 2)."""
    x = np.asarray(x, dtype=float)
    theta = x[2:]
    P = np.empty((model.n_joints, 2))
    P[model.joint_index[model.root]] = x[:2]
    phi = np.empty(model.n_bones)
    for b, (parent, child, L) in enumerate(model.bones):
        pb = model.parent_bone[b]
        phi[b] = theta[b] + (phi[pb] if pb >= 0 else 0.0)
        P[model.joint_index[child]] = (P[model.joint_index[parent]]
                                       + L * np.array([np.cos(phi[b]), np.sin(phi[b])]))
    return P


def kinematic_jacobian(x, model):
    """Analytic Jacobian d(joint positions) / d(parameters). Returns (2*n_joints, 2+n_bones)."""
    P = forward_kinematics(x, model)
    J = np.zeros((2 * model.n_joints, model.n_dof))

    # Translating the root translates every joint one-for-one.
    J[0::2, 0] = 1.0
    J[1::2, 1] = 1.0

    # Rotating bone b sweeps every joint below it around bone b's pivot.
    pivots = np.array([P[model.joint_index[parent]] for parent, _, _ in model.bones])
    for jidx, joint in enumerate(model.joints):
        for b in model.bone_path[joint]:
            dx, dy = P[jidx] - pivots[b]
            J[2 * jidx,     2 + b] = -dy
            J[2 * jidx + 1, 2 + b] = dx
    return J


def numerical_jacobian(x, model, eps=1e-6):
    """Central-difference Jacobian, for verifying the analytic one (see notebook 04)."""
    x = np.asarray(x, dtype=float)
    J = np.zeros((2 * model.n_joints, len(x)))
    for j in range(len(x)):
        dx = np.zeros_like(x)
        dx[j] = eps
        J[:, j] = ((forward_kinematics(x + dx, model).ravel()
                    - forward_kinematics(x - dx, model).ravel()) / (2 * eps))
    return J


def dls_step(J, e, lam):
    """Damped least squares step: delta = J^T (J J^T + lam^2 I)^-1 e.

    For a tall J (more residuals than unknowns, which is our case) the algebraically
    identical normal-equation form (J^T J + lam^2 I)^-1 J^T e is both cheaper and
    better conditioned, so we pick the form by shape. The identity holds for *any*
    lam > 0, which is worth internalising - it is the same trick that turns ridge
    regression's primal into its dual.

    lam -> 0 recovers the plain pseudoinverse step of notebook 04. lam > 0 caps the
    step size near singular configurations (an outstretched limb, where J loses rank
    and J^+ would demand an enormous rotation to gain a millimetre of reach).
    """
    m, n = J.shape
    if m >= n:
        A = J.T @ J + lam ** 2 * np.eye(n)
        return np.linalg.solve(A, J.T @ e)
    A = J @ J.T + lam ** 2 * np.eye(m)
    return J.T @ np.linalg.solve(A, e)


def initial_guess(keypoints_2d, model):
    """Read a starting parameter vector straight off the observed keypoints.

    Bone directions are directly measurable from the keypoints, so the natural
    initialisation is 'whatever angles the observation suggests'. On clean data
    this is already the answer; on noisy data it puts the solver inside the basin
    of the true minimum, which matters because IK is non-convex.
    """
    P = model.pose_to_array(keypoints_2d)
    phi = np.empty(model.n_bones)
    theta = np.empty(model.n_bones)
    for b, (parent, child, _) in enumerate(model.bones):
        d = P[model.joint_index[child]] - P[model.joint_index[parent]]
        phi[b] = np.arctan2(d[1], d[0])
        pb = model.parent_bone[b]
        theta[b] = phi[b] - (phi[pb] if pb >= 0 else 0.0)
    return np.concatenate([P[model.joint_index[model.root]], theta])


def estimate_angles(keypoints_2d, skeleton_model=None, x0=None, max_iter=200,
                    tol=1e-12, lam0=1e-3, weights=None):
    """Fit joint angles so forward kinematics reproduces `keypoints_2d`.

    Levenberg-Marquardt: take a damped-least-squares step, accept it if the cost
    dropped (and relax the damping toward Gauss-Newton), otherwise reject it and
    damp harder. This is what makes near-singular poses safe without hand-tuning
    a learning rate.

    Returns an `IKResult`; the two deliverables from the project brief are
    `result.angles_deg` and `result.residual_per_joint`.
    """
    model = skeleton_model or SkeletonModel()
    P_obs = model.pose_to_array(keypoints_2d)
    w = np.ones(model.n_joints) if weights is None else np.asarray(weights, dtype=float)
    sqrt_w = np.repeat(np.sqrt(w), 2)

    x = initial_guess(P_obs, model) if x0 is None else np.array(x0, dtype=float)

    def residual(x):
        return ((P_obs - forward_kinematics(x, model)).ravel()) * sqrt_w

    e = residual(x)
    cost = float(e @ e)
    lam = lam0
    history = [rms(e, model.n_joints)]
    converged = False
    it = 0

    for it in range(1, max_iter + 1):
        J = kinematic_jacobian(x, model) * sqrt_w[:, None]
        try:
            dx = dls_step(J, e, lam)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        x_new = x + dx
        e_new = residual(x_new)
        cost_new = float(e_new @ e_new)

        if cost_new < cost:
            improvement = cost - cost_new
            x, e, cost = x_new, e_new, cost_new
            lam = max(lam / 3.0, 1e-12)
            history.append(rms(e, model.n_joints))
            if improvement < tol * max(cost, 1.0) or cost < tol:
                converged = True
                break
        else:
            lam *= 10.0
            if lam > 1e12:      # damping this hard means we are at a local minimum
                converged = True
                break

    per_joint = np.linalg.norm((P_obs - forward_kinematics(x, model)), axis=1)
    theta = wrap_angle(x[2:])
    return IKResult(
        angles_deg=np.degrees(theta),
        residual_per_joint=per_joint,
        root=x[:2].copy(),
        theta=theta,
        x=x.copy(),
        converged=converged,
        iterations=it,
        cost_history=np.array(history),
    )


def estimate_angles_sequence(sequence_matrix, model=None, warm_start=True, **kwargs):
    """Run `estimate_angles` over every frame of a sequence.

    Warm-starting each frame from the previous solution is the standard trick for
    tracking: consecutive frames are nearly identical, so the solver starts inside
    the right basin and stays on a temporally consistent branch of the solution
    (otherwise angles can jump by 2*pi or flip to a mirrored elbow between frames).
    """
    model = model or SkeletonModel()
    X = np.asarray(sequence_matrix, dtype=float)
    thetas = np.empty((len(X), model.n_bones))
    roots = np.empty((len(X), 2))
    residuals = np.empty((len(X), model.n_joints))
    x_prev = None
    for i in range(len(X)):
        P = model.frame(X, i)
        res = estimate_angles(P, model, x0=x_prev if warm_start else None, **kwargs)
        thetas[i] = res.theta
        roots[i] = res.root
        residuals[i] = res.residual_per_joint
        x_prev = res.x
    return unwrap_angles(thetas), roots, residuals


def unwrap_angles(thetas):
    """Remove 2*pi jumps along the time axis so PCA sees a continuous signal."""
    return np.unwrap(np.asarray(thetas), axis=0)


def wrap_angle(a):
    """Wrap angles into (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rms(e, n_joints):
    """Per-joint RMS reprojection residual from a flat residual vector."""
    return float(np.sqrt(np.sum(np.asarray(e) ** 2) / n_joints))


def compare_pinv_vs_dls(model, end_effector, x0, target, lam=0.05, steps=30):
    """Plain pseudoinverse vs DLS at a near-singular configuration.

    This reproduces the textbook IK setup that exposes the pathology: the root is
    *pinned* (only joint angles may move) and only the end-effector is tracked, so
    the Jacobian is square. With the limb nearly straight the arm can barely move
    radially, so J has a near-zero singular value; J^+ inverts it and demands an
    enormous joint rotation to buy a millimetre of reach, and the solver flails.
    DLS replaces 1/sigma with sigma/(sigma^2 + lam^2), which rolls off to zero
    instead of exploding - the step stays sane and the arm settles pointing at the
    unreachable target, which is the right answer.
    """
    j = model.joint_index[end_effector]
    p_target = np.asarray(target, dtype=float)
    out = {}
    for name in ('pinv', 'dls'):
        x = np.array(x0, dtype=float)
        max_step = 0.0
        errs = []
        for _ in range(steps):
            e = p_target - forward_kinematics(x, model)[j]
            errs.append(float(np.linalg.norm(e)))
            # Root columns dropped: the root is pinned, only angles are free.
            J = kinematic_jacobian(x, model)[2 * j:2 * j + 2, 2:]
            dtheta = np.linalg.pinv(J) @ e if name == 'pinv' else dls_step(J, e, lam)
            max_step = max(max_step, float(np.max(np.abs(dtheta))))
            x = np.concatenate([x[:2], x[2:] + dtheta])
        errs.append(float(np.linalg.norm(p_target - forward_kinematics(x, model)[j])))
        out[name] = {'max_joint_step_rad': max_step,
                     'final_error': errs[-1],
                     'smallest_singular_value': float(
                         np.linalg.svd(kinematic_jacobian(np.asarray(x0, dtype=float),
                                                          model)[2 * j:2 * j + 2, 2:],
                                       compute_uv=False)[-1]),
                     'error_history': np.array(errs)}
    return out
