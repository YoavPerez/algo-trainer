"""Skeleton definition, kinematic tree, and synthetic data generation.

The skeleton is a *tree* of bones rooted at the hip. Every other module in this
solution works off the `SkeletonModel` built here, so the joint ordering is fixed
once and shared everywhere (flattening to a vector, the IK Jacobian, PCA columns).
"""

import numpy as np

# Skeleton definition: list of (parent_joint, child_joint, nominal_bone_length)
# Listed in topological order: a bone's parent joint always appears as a child
# of an earlier bone (or is the root).
SKELETON = [
    ('hip',    'spine',   0.3),
    ('spine',  'neck',    0.3),
    ('neck',   'head',    0.15),
    ('neck',   'l_shoulder', 0.2),
    ('neck',   'r_shoulder', 0.2),
    ('l_shoulder', 'l_elbow', 0.25),
    ('l_elbow',    'l_wrist', 0.22),
    ('r_shoulder', 'r_elbow', 0.25),
    ('r_elbow',    'r_wrist', 0.22),
    ('hip',    'l_hip',   0.1),
    ('hip',    'r_hip',   0.1),
    ('l_hip',  'l_knee',  0.4),
    ('l_knee', 'l_ankle', 0.38),
    ('r_hip',  'r_knee',  0.4),
    ('r_knee', 'r_ankle', 0.38),
]

ROOT = 'hip'

# Canonical joint ordering: root first, then bone children in SKELETON order.
JOINTS = [ROOT] + [child for _, child, _ in SKELETON]

# The arm chain used for the Phase 3 convergence gate.
ARM_CHAIN = ['l_shoulder', 'l_elbow', 'l_wrist']


class SkeletonModel:
    """Kinematic tree with bone lengths.

    Parameterisation used by forward kinematics (Phase 3):
        x = [root_x, root_y, theta_0, ..., theta_{B-1}]
    where `theta_b` is the angle of bone `b` *relative to its parent bone's*
    direction. Bones hanging directly off the root measure their angle in world
    coordinates. This is the same convention as the 4x4 transforms in Phase 1:
    a bone is `Rz(theta_b)` followed by a translation of `L_b` along the local x-axis.
    """

    def __init__(self, bones=SKELETON, root=ROOT):
        self.bones = [(p, c, float(L)) for p, c, L in bones]
        self.root = root
        self._validate()   # before anything indexes into the tree

        self.joints = [root] + [c for _, c, _ in self.bones]
        self.joint_index = {j: i for i, j in enumerate(self.joints)}
        self.n_joints = len(self.joints)
        self.n_bones = len(self.bones)
        self.n_dof = 2 + self.n_bones
        self.lengths = np.array([L for _, _, L in self.bones])

        # bone_of_joint[j] = index of the bone that *ends* at joint j (-1 for root)
        self.bone_of_joint = {root: -1}
        for b, (_, child, _) in enumerate(self.bones):
            self.bone_of_joint[child] = b

        # parent_bone[b] = index of the bone ending at bone b's parent joint (-1 if root)
        self.parent_bone = [self.bone_of_joint[p] for p, _, _ in self.bones]

        # bone_path[j] = bone indices from the root down to joint j, root-first.
        self.bone_path = {root: []}
        for b, (parent, child, _) in enumerate(self.bones):
            self.bone_path[child] = self.bone_path[parent] + [b]

    def _validate(self):
        """Every bone's parent must already be reachable from the root."""
        seen = {self.root}
        for parent, child, L in self.bones:
            if parent not in seen:
                raise ValueError(f'bone ({parent}->{child}) precedes its parent in the list')
            if child in seen:
                raise ValueError(f'joint {child} has more than one parent bone')
            if L <= 0:
                raise ValueError(f'bone ({parent}->{child}) has non-positive length {L}')
            seen.add(child)

    def with_lengths(self, lengths):
        """Return a copy of this model with recalibrated bone lengths."""
        lengths = np.asarray(lengths, dtype=float)
        bones = [(p, c, lengths[b]) for b, (p, c, _) in enumerate(self.bones)]
        return SkeletonModel(bones, self.root)

    def subchain(self, joint_names):
        """Extract a serial chain (e.g. shoulder -> elbow -> wrist) as its own model.

        The first name becomes the root; the rest must be a parent->child path.
        """
        bones = []
        for parent, child in zip(joint_names[:-1], joint_names[1:]):
            b = self.bone_of_joint[child]
            if self.bones[b][0] != parent:
                raise ValueError(f'{parent} is not the parent of {child}')
            bones.append(self.bones[b])
        return SkeletonModel(bones, joint_names[0])

    # ---- conversions between the dict-of-arrays and flat-matrix layouts ----

    def pose_to_array(self, keypoints):
        """dict {joint: (2,)} -> (n_joints, 2) array in canonical joint order."""
        if isinstance(keypoints, np.ndarray):
            return np.asarray(keypoints, dtype=float).reshape(self.n_joints, 2)
        return np.array([keypoints[j] for j in self.joints], dtype=float)

    def sequence_to_matrix(self, poses):
        """dict {joint: (N,2)} -> (N, n_joints*2) matrix, joints in canonical order."""
        n_frames = len(next(iter(poses.values())))
        out = np.empty((n_frames, self.n_joints * 2))
        for i, j in enumerate(self.joints):
            out[:, 2 * i:2 * i + 2] = poses[j]
        return out

    def matrix_to_sequence(self, matrix):
        """(N, n_joints*2) matrix -> dict {joint: (N,2)}."""
        matrix = np.asarray(matrix, dtype=float)
        return {j: matrix[:, 2 * i:2 * i + 2].copy() for i, j in enumerate(self.joints)}

    def frame(self, matrix, i):
        """Row `i` of a sequence matrix as an (n_joints, 2) array."""
        return np.asarray(matrix)[i].reshape(self.n_joints, 2)

    def calibrate_lengths(self, sequence_matrix):
        """Estimate bone lengths from data as the median observed bone length.

        The synthetic generator does not produce perfectly rigid bones (some limb
        offsets breathe with the gait cycle), so fitting lengths to the data gives
        the IK a model it can actually match. Median, not mean, so a few bad frames
        cannot drag a bone length along with them.
        """
        P = np.asarray(sequence_matrix).reshape(-1, self.n_joints, 2)
        lengths = np.empty(self.n_bones)
        for b, (parent, child, _) in enumerate(self.bones):
            d = P[:, self.joint_index[child]] - P[:, self.joint_index[parent]]
            lengths[b] = np.median(np.linalg.norm(d, axis=1))
        return lengths


def synthesize_pose_sequence(n_frames=100, noise_scale=1.0, seed=42):
    """Generate synthetic 2D keypoints with noise, for testing.

    This is the generator from the project README, with two additions:
      * `noise_scale` scales both noise terms. `noise_scale=0.0` yields the
        noise-free ground truth, which is what lets us *measure* whether the
        Phase 2 denoiser actually helps.
      * `seed` is exposed. Random draws happen in the same order and with the
        same shapes regardless of `noise_scale`, so the clean signal underlying
        a noisy sequence is exactly the `noise_scale=0.0` sequence.
    """
    rng = np.random.RandomState(seed)
    t = np.linspace(0, 2 * np.pi, n_frames)
    poses = {}
    poses['hip']        = np.column_stack([np.zeros(n_frames), 0.9 * np.ones(n_frames)])
    poses['spine']      = poses['hip']   + np.column_stack([0.05 * np.sin(t), 0.3 * np.ones(n_frames)])
    poses['neck']       = poses['spine'] + np.column_stack([np.zeros(n_frames), 0.3 * np.ones(n_frames)]) \
                          + rng.randn(n_frames, 2) * 0.01 * noise_scale
    poses['head']       = poses['neck'] + np.array([0.0, 0.15])
    poses['l_shoulder'] = poses['neck'] + np.array([-0.2, 0.0])
    poses['r_shoulder'] = poses['neck'] + np.array([0.2, 0.0])
    poses['l_elbow']    = poses['l_shoulder'] + np.column_stack([-0.1 * np.ones(n_frames), -0.2 - 0.05 * np.sin(t)])
    poses['r_elbow']    = poses['r_shoulder'] + np.column_stack([0.1 * np.ones(n_frames), -0.2 + 0.05 * np.sin(t)])
    poses['l_wrist']    = poses['l_elbow'] + np.array([0.0, -0.22])
    poses['r_wrist']    = poses['r_elbow'] + np.array([0.0, -0.22])
    poses['l_hip']      = poses['hip'] + np.array([-0.1, 0.0])
    poses['r_hip']      = poses['hip'] + np.array([0.1, 0.0])
    poses['l_knee']     = poses['l_hip'] + np.column_stack([0.05 * np.sin(t), -0.4 * np.ones(n_frames)])
    poses['r_knee']     = poses['r_hip'] + np.column_stack([-0.05 * np.sin(t), -0.4 * np.ones(n_frames)])
    poses['l_ankle']    = poses['l_knee'] + np.array([0.0, -0.38])
    poses['r_ankle']    = poses['r_knee'] + np.array([0.0, -0.38])
    for k in poses:
        poses[k] = poses[k] + rng.randn(n_frames, 2) * 0.02 * noise_scale
    return poses
