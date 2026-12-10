"""Motion sequences as SMPL joint trajectories.

A `MotionSequence` is just joint positions over time (T, 22, 3) in a z-up world, in meters.
Source:

* `load_amass`: an AMASS .npz file (SMPL-H or SMPL-X fits of real mocap). This is what HUMANISE
  aligns into scenes. AMASS needs a free account (https://amass.is.tue.mpg.de), the matching body
  model a second one (SMPL-H: https://mano.is.tue.mpg.de, SMPL-X: https://smpl-x.is.tue.mpg.de).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .smpl import NUM_BODY_JOINTS, SMPLBodyModel, forward_kinematics


@dataclass
class MotionSequence:
    joints: np.ndarray  # (T, 22, 3) world positions, meters, z up
    fps: float
    name: str = "motion"
    meta: dict = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return len(self.joints)

    @property
    def duration(self) -> float:
        return self.num_frames / self.fps

    def subsample(self, target_fps: float) -> "MotionSequence":
        step = max(1, int(round(self.fps / target_fps)))
        return MotionSequence(self.joints[::step].copy(), self.fps / step, self.name, dict(self.meta))

    def crop(self, start_s: float = 0.0, end_s: float | None = None) -> "MotionSequence":
        a = int(round(start_s * self.fps))
        b = None if end_s is None else int(round(end_s * self.fps))
        return MotionSequence(self.joints[a:b].copy(), self.fps, self.name, dict(self.meta))

    def save(self, path: str | Path, **extra) -> None:
        np.savez_compressed(path, joints=self.joints.astype(np.float32), fps=self.fps, name=self.name, **extra)

    @classmethod
    def load(cls, path: str | Path) -> "MotionSequence":
        d = np.load(path, allow_pickle=False)
        meta = {k: d[k] for k in d.files if k not in ("joints", "fps", "name")}
        return cls(d["joints"].astype(np.float64), float(d["fps"]), str(d["name"]), meta)


def load_amass(
    path: str | Path, body_model: SMPLBodyModel | str | Path, target_fps: float | None = 30.0
) -> MotionSequence:
    """Joint trajectories of an AMASS sequence (SMPL-H `poses` (T, 156) or SMPL-X `root_orient`/`pose_body`).

    `body_model` can be a model file, or a folder with `<gender>/model.npz` (e.g. the extracted
    `smplh/` download), in which case the model matching the sequence's gender is used (AMASS
    SMPL+H G fits are gendered).
    """
    path = Path(path).expanduser()
    d = np.load(path, allow_pickle=True)
    if "root_orient" in d.files and "pose_body" in d.files:
        pose = np.concatenate([d["root_orient"], d["pose_body"][:, : 3 * (NUM_BODY_JOINTS - 1)]], axis=1)
    else:
        pose = d["poses"][:, : 3 * NUM_BODY_JOINTS]
    fps = float(d["mocap_framerate"] if "mocap_framerate" in d.files else d["mocap_frame_rate"])
    trans = d["trans"]
    betas = d["betas"] if "betas" in d.files else None
    gender = str(d["gender"]) if "gender" in d.files else "neutral"

    if not isinstance(body_model, SMPLBodyModel):
        body_model = Path(body_model).expanduser()
        if body_model.is_dir():
            body_model = body_model / (gender if (body_model / gender).is_dir() else "neutral") / "model.npz"
        body_model = SMPLBodyModel(body_model)
    rest = body_model.rest_joints(betas)

    joints = forward_kinematics(rest, pose.reshape(len(pose), NUM_BODY_JOINTS, 3), trans)
    meta = {"source": str(path), "gender": gender, "body_model": str(body_model.path)}
    seq = MotionSequence(joints, fps, path.stem, meta)
    return seq.subsample(target_fps) if target_fps else seq
