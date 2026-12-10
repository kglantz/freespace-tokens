"""Place a motion sequence into a reconstructed scene (simplified HUMANISE alignment).

HUMANISE (Wang et al., NeurIPS 2022, dataset/align_motion.py) aligns AMASS motions to ScanNet
scenes by (1) canonicalizing the motion, (2) sampling a position and rotation about the vertical
axis, and (3) keeping samples whose body does not collide with the scene and whose feet touch the
floor. We do the same, but test against our own TSDF voxel states instead of the scene mesh, so the
check uses exactly the occupied / free / unknown information the project is about:

* collision:  body samples inside OCCUPIED or BEHIND voxels  -> must be 0
* unknown:    body samples inside UNKNOWN voxels (or outside the grid) -> as few as possible
* support:    foot contacts with an OCCUPIED voxel just below them -> as many as possible

The body is approximated by points along each bone plus a ring of radius `body_radius` around
them (we only have the skeleton, not the SMPL surface).

World frame: ScanNet++ laser-scan frame, z up, meters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.tsdf import BEHIND, FREE, OCCUPIED, UNKNOWN
from .smpl import BONES, FOOT_JOINTS, JOINT_INDEX

UP = np.array([0.0, 0.0, 1.0])

# Height of the SMPL toe joint ("*_foot") above the sole, roughly. Used to put feet on the floor.
FOOT_JOINT_HEIGHT = 0.04


# --- canonical frame --------------------------------------------------------------------
def facing_direction(joints_frame: np.ndarray) -> np.ndarray:
    """Horizontal unit vector the body faces, from the hip axis (left - right) x up."""
    across = joints_frame[JOINT_INDEX["left_hip"]] - joints_frame[JOINT_INDEX["right_hip"]]
    fwd = np.cross(across, UP)
    fwd[2] = 0.0
    return fwd / np.linalg.norm(fwd)


def canonicalize(joints: np.ndarray) -> np.ndarray:
    """First-frame pelvis at the origin (x, y), first-frame facing direction +x, lowest foot at z = 0."""
    fwd = facing_direction(joints[0])
    angle = -np.arctan2(fwd[1], fwd[0])
    out = rotate_z(joints, angle)
    out[..., :2] -= out[0, JOINT_INDEX["pelvis"], :2]
    out[..., 2] -= out[:, FOOT_JOINTS, 2].min()
    return out


def rotate_z(points: np.ndarray, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return points @ R.T


def place(canonical: np.ndarray, xy: np.ndarray, heading: float, floor_z: float) -> np.ndarray:
    """Rotate a canonical motion by `heading` (radians, 0 = +x) and move its start to (x, y) on the floor."""
    out = rotate_z(canonical, heading)
    out[..., 0] += xy[0]
    out[..., 1] += xy[1]
    out[..., 2] += floor_z + FOOT_JOINT_HEIGHT
    return out


# --- voxel-state lookups ------------------------------------------------------------------
@dataclass
class VoxelStates:
    """Voxel states (UNKNOWN / FREE / OCCUPIED / BEHIND) on a regular grid."""

    state: np.ndarray  # (nx, ny, nz) uint8
    origin: np.ndarray  # (3,) minimum corner
    voxel_size: float

    def lookup(self, points: np.ndarray) -> np.ndarray:
        """State at each point; points outside the grid are UNKNOWN."""
        idx = np.floor((points - self.origin) / self.voxel_size).astype(np.int64)
        inside = np.all((idx >= 0) & (idx < np.array(self.state.shape)), axis=-1)
        out = np.full(points.shape[:-1], UNKNOWN, dtype=np.uint8)
        i = idx[inside]
        out[inside] = self.state[i[:, 0], i[:, 1], i[:, 2]]
        return out

    def z_centers(self) -> np.ndarray:
        return self.origin[2] + (np.arange(self.state.shape[2]) + 0.5) * self.voxel_size


def estimate_floor_height(states: VoxelStates, search_fraction: float = 0.4) -> float:
    """Floor height from the horizontal voxel layer with the most OCCUPIED voxels in the lower part of the grid.

    The floor surface usually falls between two layers, so the result is the count-weighted mean
    height of that layer and its two neighbors (sub-voxel estimate).
    """
    counts = (states.state == OCCUPIED).sum(axis=(0, 1)).astype(np.float64)
    k_max = max(1, int(len(counts) * search_fraction))
    k = int(np.argmax(counts[:k_max]))
    sl = slice(max(k - 1, 0), k + 2)
    return float((states.z_centers()[sl] * counts[sl]).sum() / counts[sl].sum())


def body_samples(joints: np.ndarray, per_bone: int = 4, body_radius: float = 0.08, ring: int = 6) -> np.ndarray:
    """(T, N, 3) points approximating the body volume: along each bone + a horizontal ring around each point.

    A point above the head joint is added for the top of the skull.
    """
    t = (np.arange(per_bone) + 0.5) / per_bone
    a = joints[:, [p for p, _ in BONES]]
    b = joints[:, [c for _, c in BONES]]
    pts = a[:, :, None] + (b - a)[:, :, None] * t[None, None, :, None]
    head_top = joints[:, JOINT_INDEX["head"]] + 2 * (joints[:, JOINT_INDEX["head"]] - joints[:, JOINT_INDEX["neck"]])
    pts = np.concatenate([pts.reshape(len(joints), -1, 3), joints, head_top[:, None]], axis=1)
    if body_radius > 0 and ring > 0:
        ang = 2 * np.pi * np.arange(ring) / ring
        offs = body_radius * np.stack([np.cos(ang), np.sin(ang), np.zeros(ring)], -1)
        pts = np.concatenate([pts, (pts[:, :, None] + offs).reshape(len(joints), -1, 3)], axis=1)
    return pts


# --- evaluation of one placement ---------------------------------------------------------------
@dataclass
class PlacementReport:
    collision: float  # fraction of body samples in OCCUPIED / BEHIND voxels
    unknown: float  # fraction of body samples in UNKNOWN voxels or outside the grid
    support: float  # fraction of foot contacts with an OCCUPIED voxel just below
    colliding_frames: int  # frames with at least one colliding sample

    @property
    def valid(self) -> bool:
        return self.collision == 0.0

    def __str__(self) -> str:
        return (f"collision {self.collision * 100:.2f} % ({self.colliding_frames} frames)  "
                f"unknown {self.unknown * 100:.1f} %  foot support {self.support * 100:.0f} %")


def evaluate_placement(
    joints: np.ndarray,
    states: VoxelStates,
    floor_z: float,
    body_radius: float = 0.08,
    floor_margin: float = 0.05,
    contact_height: float = 0.06,
    support_tolerance: float = 0.03,
) -> PlacementReport:
    pts = body_samples(joints, body_radius=body_radius)
    # Ignore samples within `floor_margin` of the floor: the soles touch the floor surface by design,
    # and a slightly uneven floor or rug would otherwise count as a collision.
    above_floor = pts[..., 2] > floor_z + floor_margin
    s = states.lookup(pts)
    hit = ((s == OCCUPIED) | (s == BEHIND)) & above_floor
    unk = (s == UNKNOWN) & above_floor
    n = max(int(above_floor.sum()), 1)

    # Foot contact: a foot joint near the floor should have an OCCUPIED voxel within `support_tolerance`
    # of the floor height under it (the reconstructed floor varies by about a voxel across a room).
    feet = joints[:, FOOT_JOINTS]
    contact = feet[..., 2] < floor_z + FOOT_JOINT_HEIGHT + contact_height
    if contact.any():
        p = feet[contact].copy()
        below = []
        for off in np.arange(-support_tolerance, support_tolerance + 1e-9, states.voxel_size / 2):
            p[:, 2] = floor_z + off
            below.append(states.lookup(p) == OCCUPIED)
        support = float(np.any(below, axis=0).mean())
    else:
        support = 0.0
    return PlacementReport(float(hit.sum() / n), float(unk.sum() / n), support, int(hit.any(axis=1).sum()))


# --- search ------------------------------------------------------------------------------------
@dataclass
class GoalReport:
    """How well a placed motion ends at its target object."""

    target_id: int
    label: str
    instruction: str
    distance: float  # last-frame pelvis to the nearest point of the target footprint (2D), m
    facing_error: float  # last-frame facing vs. direction to that nearest point, degrees

    def __str__(self) -> str:
        return (f'"{self.instruction}": ends {self.distance:.2f} m from the {self.label}, '
                f"facing it within {self.facing_error:.0f} deg")


@dataclass
class Placement:
    xy: np.ndarray
    heading: float
    floor_z: float
    joints: np.ndarray  # (T, 22, 3) placed motion
    report: PlacementReport
    accepted: bool = True  # False: no candidate met all criteria, this is the least bad one
    goal: GoalReport | None = None


def _best_placement(canonical, candidates, states, floor_z, body_radius, max_unknown, min_support,
                    frame_step, top_k, tie_break=None) -> Placement | None:
    """Score (xy, heading) candidates on every `frame_step`-th frame, re-score the `top_k` best on all frames.

    Ranking: accepted first (no collision, unknown <= max_unknown, support >= min_support), then least
    collision, least unknown, most support, then the smallest `tie_break(joints)` if given.
    """
    def score(joints):
        rep = evaluate_placement(joints, states, floor_z, body_radius)
        ok = rep.valid and rep.unknown <= max_unknown and rep.support >= min_support
        extra = tie_break(joints) if tie_break else 0.0
        return (not ok, rep.collision, rep.unknown, -rep.support, extra), rep

    sub = canonical[::frame_step]
    scored = [(score(place(sub, xy, heading, floor_z))[0], xy, heading) for xy, heading in candidates]
    if not scored:
        return None
    best = None
    for _, xy, heading in sorted(scored, key=lambda c: c[0])[:top_k]:
        joints = place(canonical, xy, heading, floor_z)
        key, rep = score(joints)
        if best is None or key < best[0]:
            best = (key, Placement(xy, heading, floor_z, joints, rep, accepted=not key[0]))
    return best[1]


def search_placement(
    canonical: np.ndarray,
    states: VoxelStates,
    floor_z: float | None = None,
    n_samples: int = 3000,
    body_radius: float = 0.08,
    max_unknown: float = 0.05,
    min_support: float = 0.8,
    frame_step: int = 3,
    top_k: int = 20,
    seed: int = 0,
) -> Placement | None:
    """Random search over start position and heading (as HUMANISE does).

    Accepted = no collision, unknown <= max_unknown, support >= min_support. Among accepted samples the
    one with the least unknown space, then the most support, wins. If none is accepted, the sample with
    the least collision is returned with `accepted=False` (useful for looking at what goes wrong).

    For speed, candidates are first scored on every `frame_step`-th frame; the `top_k` best are then
    re-scored on all frames (a collision can happen between subsampled frames) and the best is returned.
    Returns None only if no start position had free space at pelvis height.
    """
    rng = np.random.default_rng(seed)
    floor_z = estimate_floor_height(states) if floor_z is None else floor_z
    lo = states.origin[:2]
    hi = states.origin[:2] + np.array(states.state.shape[:2]) * states.voxel_size

    candidates = []
    for _ in range(n_samples):
        xy = rng.uniform(lo, hi)
        # Cheap pre-filter: only start where the voxel at pelvis height above the floor is FREE.
        if states.lookup(np.array([xy[0], xy[1], floor_z + 0.9]))[()] != FREE:
            continue
        candidates.append((xy, rng.uniform(-np.pi, np.pi)))
    return _best_placement(canonical, candidates, states, floor_z, body_radius, max_unknown, min_support,
                           frame_step, top_k)


def goal_report(joints: np.ndarray, footprint: np.ndarray, target_id: int = -1, label: str = "",
                instruction: str = "") -> GoalReport:
    """Distance and facing error of the last frame w.r.t. a target footprint (M, 2)."""
    pelvis = joints[-1, JOINT_INDEX["pelvis"], :2]
    d = np.linalg.norm(footprint - pelvis, axis=1)
    to = footprint[np.argmin(d)] - pelvis
    fwd = facing_direction(joints[-1])[:2]
    cos = float(np.clip(fwd @ to / max(np.linalg.norm(to), 1e-9), -1.0, 1.0))
    return GoalReport(target_id, label, instruction, float(d.min()), float(np.degrees(np.arccos(cos))))


def search_goal_placement(
    canonical: np.ndarray,
    states: VoxelStates,
    footprint: np.ndarray,
    floor_z: float | None = None,
    end_distance: tuple[float, float] = (0.15, 0.5),
    max_facing_error: float = np.deg2rad(30),
    n_samples: int = 3000,
    body_radius: float = 0.08,
    max_unknown: float = 0.05,
    min_support: float = 0.8,
    frame_step: int = 3,
    top_k: int = 20,
    seed: int = 0,
) -> Placement | None:
    """Place the motion so that it ENDS next to a target object, facing it (HUMANISE's walk alignment).

    `footprint` is the target's floor projection (M, 2), e.g. `SceneObject.footprint()`. We sample the
    last-frame pelvis position at `end_distance` (min, max) from the footprint, turn the motion so the
    last frame faces the nearest footprint point (plus a random error up to `max_facing_error`), and
    derive the start from that. HUMANISE uses 0.1-0.2 m and 30 deg on 2D scene points; our body check
    is 3D with an 8 cm body radius, so a slightly larger distance is needed to not touch the object.
    Scene checks and ranking are the same as in `search_placement`.
    """
    rng = np.random.default_rng(seed)
    floor_z = estimate_floor_height(states) if floor_z is None else floor_z
    footprint = np.asarray(footprint, dtype=np.float64)
    d_min, d_max = end_distance
    end_pelvis = canonical[-1, JOINT_INDEX["pelvis"], :2]
    end_fwd = facing_direction(canonical[-1])
    end_angle = np.arctan2(end_fwd[1], end_fwd[0])

    ends = rng.uniform(footprint.min(0) - d_max, footprint.max(0) + d_max, size=(n_samples, 2))
    jitter = rng.uniform(-max_facing_error, max_facing_error, size=n_samples)
    candidates = []
    for e, err in zip(ends, jitter):
        d = np.linalg.norm(footprint - e, axis=1)
        if not d_min <= d.min() <= d_max:
            continue
        if states.lookup(np.array([e[0], e[1], floor_z + 0.9]))[()] != FREE:
            continue
        to = footprint[np.argmin(d)] - e
        heading = np.arctan2(to[1], to[0]) + err - end_angle
        c, s = np.cos(heading), np.sin(heading)
        start = e - np.array([c * end_pelvis[0] - s * end_pelvis[1], s * end_pelvis[0] + c * end_pelvis[1]])
        candidates.append((start, heading))
    def goal_cost(joints):  # among equally good placements: end closer to the object, facing it more directly
        g = goal_report(joints, footprint)
        return (g.distance - d_min) / max(d_max - d_min, 1e-9) + np.deg2rad(g.facing_error) / max(max_facing_error, 1e-9)

    pl = _best_placement(canonical, candidates, states, floor_z, body_radius, max_unknown, min_support,
                         frame_step, top_k, goal_cost)
    if pl is not None:
        pl.goal = goal_report(pl.joints, footprint)
    return pl
