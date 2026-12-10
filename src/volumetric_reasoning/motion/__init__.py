"""Human motion (SMPL skeleton) inside reconstructed scenes, for the VLA extension.

smpl.py       joint layout, forward kinematics, body-model loader
sequences.py  motion sequences: AMASS loader
placement.py  place a motion into a scene using TSDF voxel states (HUMANISE-style), optionally ending at a target
goals.py      target objects from ScanNet++ annotations and their instructions ("walk to the door")
"""

from .sequences import MotionSequence, load_amass

__all__ = ["MotionSequence", "load_amass"]
