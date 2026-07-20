"""Phase 1 - Coordinate frames: every joint as a 4x4 homogeneous transform.

A bone is a rigid transform. We attach a frame to each joint whose x-axis points
along the bone that *enters* that joint, so a bone reduces to

    T_local = Rz(theta) @ Translate(L, 0, 0)

"rotate by the joint angle, then walk L along the new x-axis". The global pose of
any joint is the product of those local transforms from the root down:

    T_global[joint] = T_global[root] @ T_local[b0] @ T_local[b1] @ ... @ T_local[bk]

which is exactly what makes the representation composable, and it is what the
Phase 3 forward kinematics differentiates.
"""

import numpy as np

from skeleton import SkeletonModel


def rot_z(theta):
    """4x4 homogeneous rotation about the z-axis (the out-of-image axis)."""
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, -s, 0.0, 0.0],
        [s,  c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def translation(x, y=0.0, z=0.0):
    """4x4 homogeneous translation."""
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


def bone_transform(theta, length):
    """Local parent->child transform for one bone: rotate by theta, advance by L."""
    return rot_z(theta) @ translation(length)


def transform_point(T, p):
    """Apply a 4x4 transform to a 2D point (z = 0), returning the 2D result."""
    q = T @ np.array([p[0], p[1], 0.0, 1.0])
    return q[:2]


def decompose(T):
    """Split a 4x4 transform into its 2D position and its in-plane angle."""
    return T[:2, 3].copy(), np.arctan2(T[1, 0], T[0, 0])


def build_skeleton_transforms(keypoints_2d, model=None):
    """Build one 4x4 global transform per joint from observed 2D keypoints.

    Parameters
    ----------
    keypoints_2d : dict {joint: (2,)} or (n_joints, 2) array in canonical order.
    model : SkeletonModel, optional.

    Returns
    -------
    dict {joint: (4,4) array} of *global* (root-to-joint) transforms.

    The rotations *and* the bone lengths are read off the data rather than
    assumed, so the composed chain reproduces the input keypoints exactly. Each
    joint's frame is oriented along its incoming bone; the root frame is oriented
    along the hip->spine bone, so the body frame rotates with the torso rather
    than being pinned to the image axes.
    """
    model = model or SkeletonModel()
    P = model.pose_to_array(keypoints_2d)
    frame_model = model.with_lengths(measure_lengths(P, model))
    theta, root_angle = extract_angles(P, frame_model)
    return forward_transforms(P[0], root_angle, theta, frame_model)


def measure_lengths(P, model):
    """Observed bone lengths for a single frame of keypoints."""
    P = model.pose_to_array(P)
    return np.array([
        np.linalg.norm(P[model.joint_index[child]] - P[model.joint_index[parent]])
        for parent, child, _ in model.bones
    ])


def extract_angles(P, model):
    """Recover (relative bone angles, root orientation) from joint positions.

    This is the exact inverse of the forward kinematics in Phase 3 - for keypoints
    that come from a rigid skeleton it recovers the generating angles exactly, and
    for noisy real keypoints it is the natural IK initialisation.
    """
    P = model.pose_to_array(P)

    # World-frame direction of each bone.
    phi = np.empty(model.n_bones)
    for b, (parent, child, _) in enumerate(model.bones):
        d = P[model.joint_index[child]] - P[model.joint_index[parent]]
        phi[b] = np.arctan2(d[1], d[0])

    # Root frame points along the first bone leaving the root.
    root_angle = phi[0]

    # theta_b is measured relative to the parent bone (or the root frame).
    theta = np.empty(model.n_bones)
    for b in range(model.n_bones):
        pb = model.parent_bone[b]
        theta[b] = phi[b] - (phi[pb] if pb >= 0 else root_angle)
    return wrap_angle(theta), root_angle


def forward_transforms(root_pos, root_angle, theta, model):
    """Compose local bone transforms into a global transform per joint."""
    T = {model.root: translation(root_pos[0], root_pos[1]) @ rot_z(root_angle)}
    for b, (parent, child, L) in enumerate(model.bones):
        T[child] = T[parent] @ bone_transform(theta[b], L)
    return T


def local_transforms(theta, model):
    """The per-bone local transforms, keyed by the child joint."""
    return {child: bone_transform(theta[b], L)
            for b, (_, child, L) in enumerate(model.bones)}


def chain_product(T_local, T_root, model, joint):
    """Multiply the local transforms along root->joint, the long way round.

    Used to verify that composing the chain reproduces the global transform
    (the Phase 1 evaluation criterion).
    """
    T = T_root.copy()
    for b in model.bone_path[joint]:
        T = T @ T_local[model.bones[b][1]]
    return T


def wrap_angle(a):
    """Wrap angles into (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def joint_positions_from_transforms(T_global, model):
    """Pull the (n_joints, 2) positions back out of a transform dict."""
    return np.array([T_global[j][:2, 3] for j in model.joints])
