"""SMPL body skeleton: joint layout, forward kinematics, and a numpy-only body-model loader.

We use the 22 body joints shared by SMPL, SMPL-H and SMPL-X (pelvis ... wrists). This is the same
skeleton as HumanML3D / T2M-GPT, i.e. the motion representation used in the VLA-extension papers.

Conventions:

* Poses are axis-angle per joint, **local** to the parent joint (SMPL / AMASS convention).
  Joint 0 (pelvis) carries the global orientation ("root_orient").
* Forward kinematics follows SMPL exactly: the root rotates about its rest position J_0, and the
  translation `trans` is added afterwards, so  pelvis_world = R_0 (J_0 - J_0) + J_0 + trans.
* Units are meters. The SMPL rest pose (T-pose) is y-up and faces +z. AMASS root orientations
  already contain the rotation into AMASS's z-up world, which matches ScanNet++ (z-up).

Body model files are licensed (https://smpl.is.tue.mpg.de, https://mano.is.tue.mpg.de) and are
never committed.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

NUM_BODY_JOINTS = 22

JOINT_NAMES = [
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist",
]  # fmt: skip
JOINT_INDEX = {name: i for i, name in enumerate(JOINT_NAMES)}

# Parent of each joint in the kinematic tree (-1 = root).
PARENTS = np.array([-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19])

# Bones as (parent, child) pairs, e.g. for drawing line segments.
BONES = [(int(PARENTS[j]), j) for j in range(1, NUM_BODY_JOINTS)]

# Left/right side per joint, used for coloring: -1 right, 0 center, +1 left.
SIDE = np.array([0 if "_" not in n else (1 if n.startswith("left") else -1) for n in JOINT_NAMES])

FOOT_JOINTS = [JOINT_INDEX[n] for n in ("left_ankle", "right_ankle", "left_foot", "right_foot")]


# --- rotations ----------------------------------------------------------------------
def axis_angle_to_matrix(aa: np.ndarray) -> np.ndarray:
    """Rodrigues' formula for (..., 3) axis-angle vectors -> (..., 3, 3) rotation matrices."""
    aa = np.asarray(aa, dtype=np.float64)
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.maximum(angle, 1e-12)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    Kx = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(aa.shape[:-1] + (3, 3))
    s, c = np.sin(angle)[..., None], np.cos(angle)[..., None]
    eye = np.broadcast_to(np.eye(3), Kx.shape)
    return eye + s * Kx + (1.0 - c) * (Kx @ Kx)


def rotation_x(angle: float | np.ndarray) -> np.ndarray:
    return axis_angle_to_matrix(np.stack(np.broadcast_arrays(angle, 0.0, 0.0), axis=-1))


def rotation_y(angle: float | np.ndarray) -> np.ndarray:
    return axis_angle_to_matrix(np.stack(np.broadcast_arrays(0.0, angle, 0.0), axis=-1))


def rotation_z(angle: float | np.ndarray) -> np.ndarray:
    return axis_angle_to_matrix(np.stack(np.broadcast_arrays(0.0, 0.0, angle), axis=-1))


# --- forward kinematics -----------------------------------------------------------
def forward_kinematics(
    rest_joints: np.ndarray, rotations: np.ndarray, trans: np.ndarray | None = None, parents: np.ndarray = PARENTS
) -> np.ndarray:
    """World joint positions for a sequence of local joint rotations.

    Args:
        rest_joints: (J, 3) rest-pose joint positions.
        rotations:   (T, J, 3, 3) local rotation matrices (or (T, J, 3) axis-angle).
        trans:       (T, 3) global translation, added after rotating about the root joint.
    Returns:
        (T, J, 3) joint positions.
    """
    rest_joints = np.asarray(rest_joints, dtype=np.float64)
    rotations = np.asarray(rotations, dtype=np.float64)
    if rotations.shape[-1] == 3 and rotations.shape[-2] != 3:
        rotations = axis_angle_to_matrix(rotations)
    T, J = rotations.shape[:2]
    offsets = rest_joints - np.where(parents[:, None] >= 0, rest_joints[np.maximum(parents, 0)], 0.0)

    glob_R = np.empty((T, J, 3, 3))
    glob_p = np.empty((T, J, 3))
    glob_R[:, 0] = rotations[:, 0]
    glob_p[:, 0] = rest_joints[0]
    for j in range(1, J):  # parents always precede children in PARENTS
        p = parents[j]
        glob_R[:, j] = glob_R[:, p] @ rotations[:, j]
        glob_p[:, j] = glob_p[:, p] + glob_R[:, p] @ offsets[j]
    if trans is not None:
        glob_p += np.asarray(trans, dtype=np.float64)[:, None, :]
    return glob_p


# --- body model -------------------------------------------------------------------------
class SMPLBodyModel:
    """Minimal numpy loader for SMPL / SMPL-H / SMPL-X model files (.npz or chumpy-free .pkl).

    Only what the skeleton needs: shape-dependent rest joints J = J_regressor @ (v_template + S @ betas).
    Works with e.g. `smplh/neutral/model.npz` (AMASS), `SMPLX_NEUTRAL.npz`, or
    `basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl` (needs scipy for the sparse regressor).
    """

    def __init__(self, path: str | Path):
        path = Path(path).expanduser()
        if path.suffix == ".npz":
            data = dict(np.load(path, allow_pickle=True))
        elif path.suffix == ".pkl":
            with open(path, "rb") as f:
                data = pickle.load(f, encoding="latin1")
        else:
            raise ValueError(f"Unsupported body model file: {path}")
        J_reg = data["J_regressor"]
        J_reg = J_reg.toarray() if hasattr(J_reg, "toarray") else np.asarray(J_reg)
        self.path = path
        self.J_regressor = J_reg[:NUM_BODY_JOINTS].astype(np.float64)
        self.v_template = np.asarray(data["v_template"], dtype=np.float64)
        self.shapedirs = np.asarray(data["shapedirs"], dtype=np.float64)
        parents = np.asarray(data["kintree_table"])[0, :NUM_BODY_JOINTS].astype(np.int64)
        parents[0] = -1
        if not np.array_equal(parents, PARENTS):
            raise ValueError(f"{path}: unexpected kinematic tree {parents}")

    def rest_joints(self, betas: np.ndarray | None = None) -> np.ndarray:
        v = self.v_template
        if betas is not None and len(betas):
            nb = min(len(betas), self.shapedirs.shape[-1])
            v = v + self.shapedirs[:, :, :nb] @ np.asarray(betas[:nb], dtype=np.float64)
        return self.J_regressor @ v
