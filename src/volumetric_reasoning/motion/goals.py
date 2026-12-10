"""Target objects for goal-directed placement ("walk to the door"), from ScanNet++ instance annotations.

ScanNet++ annotates the laser-scan mesh: `scans/segments_anno.json` lists the objects (label, oriented
box, mesh segments) and `scans/segments.json` maps every mesh vertex to a segment. Like HUMANISE with
ScanNet's labels, we use them only to choose the target and to write the instruction. Collision,
unknown space and foot support are still checked against our own TSDF voxel states.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Labels that are no sensible walking goal: structure, annotation leftovers, things on walls/ceilings.
NOT_TARGETS = {
    "wall", "floor", "ceiling", "ceiling light", "ceiling lamp", "ceiling beam", "beam", "pipe", "electrical duct",
    "doorframe", "door frame", "window frame", "blinds", "curtain", "power socket", "power sockets", "light switch",
    "smoke detector", "object", "remove", "split", "unknown",
}


@dataclass
class SceneObject:
    id: int
    label: str
    points: np.ndarray  # (N, 3) annotated laser-mesh vertices, world frame (z up, meters)

    @property
    def center(self) -> np.ndarray:
        return self.points.mean(0)

    def footprint(self, cell: float = 0.02) -> np.ndarray:
        """(M, 2) centers of the occupied 2 cm cells of the object's floor projection."""
        cells = np.unique(np.floor(self.points[:, :2] / cell).astype(np.int64), axis=0)
        return (cells + 0.5) * cell

    @property
    def extent(self) -> np.ndarray:
        return self.points.max(0) - self.points.min(0)

    def __str__(self) -> str:
        c = self.center
        return f"{self.id:3d}  {self.label:20s} center ({c[0]:.2f}, {c[1]:.2f}, {c[2]:.2f}) m  size {np.round(self.extent, 2)} m"


def load_scene_objects(scene_dir: str | Path) -> list[SceneObject]:
    """All annotated objects of a ScanNet++ scene (`<scene_dir>/scans/...`), sorted by id."""
    import open3d as o3d

    scans = Path(scene_dir) / "scans"
    seg = np.asarray(json.loads((scans / "segments.json").read_text())["segIndices"])
    groups = json.loads((scans / "segments_anno.json").read_text())["segGroups"]
    verts = np.asarray(o3d.io.read_triangle_mesh(str(scans / "mesh_aligned_0.05.ply")).vertices)
    if len(verts) != len(seg):
        raise ValueError(f"{scans}: {len(verts)} mesh vertices but {len(seg)} segment indices")
    objects = []
    for g in groups:
        pts = verts[np.isin(seg, g["segments"])]
        if len(pts):
            objects.append(SceneObject(int(g["id"]), str(g["label"]).strip(), pts))
    return sorted(objects, key=lambda o: o.id)


def target_candidates(objects: list[SceneObject], floor_z: float, min_size: float = 0.2,
                      max_bottom: float = 1.5) -> list[SceneObject]:
    """Objects one can walk to: not structural, at least `min_size` wide, bottom below `max_bottom` above the floor."""
    return [o for o in objects
            if o.label.lower() not in NOT_TARGETS and o.extent[:2].max() >= min_size
            and o.points[:, 2].min() < floor_z + max_bottom]


def find_target(objects: list[SceneObject], query: str) -> SceneObject:
    """Object by id ("57") or label ("door"). An ambiguous label is an error that lists the ids."""
    if query.strip().isdigit():
        match = [o for o in objects if o.id == int(query)]
    else:
        match = [o for o in objects if o.label.lower() == query.strip().lower()]
    if not match:
        raise ValueError(f"no target {query!r}; candidates:\n" + "\n".join(map(str, objects)))
    if len(match) > 1:
        raise ValueError(f"{len(match)} objects are labeled {query!r}, pass an id instead:\n"
                         + "\n".join(map(str, match)))
    return match[0]


def instruction(target: SceneObject, objects: list[SceneObject], verb: str = "walk to") -> str:
    """Template instruction, e.g. "walk to the door".

    If the label is not unique in the scene, a landmark is added: an object with a unique label that is
    closer to the target than to any other object with the target's label ("walk to the desk closest to
    the heater"). The nearest such landmark is used. This is a simple version of HUMANISE's / SR3D's
    referring expressions. Without one, the instruction stays ambiguous ("walk to a desk").
    """
    labels = [o.label.lower() for o in objects]
    same = [o for o in objects if o.label.lower() == target.label.lower()]
    if len(same) <= 1:
        return f"{verb} the {target.label}"

    def dist(a, b):  # 2D gap between footprints; coarse cells are enough to rank
        return np.linalg.norm(a.footprint(0.1)[:, None] - b.footprint(0.1)[None], axis=-1).min()

    landmarks = [o for o in objects if labels.count(o.label.lower()) == 1 and o.label.lower() not in NOT_TARGETS]
    for lm in sorted(landmarks, key=lambda o: dist(target, o)):
        if min(same, key=lambda o: dist(o, lm)) is target:
            return f"{verb} the {target.label} closest to the {lm.label}"
    return f"{verb} {'an' if target.label[:1].lower() in 'aeiou' else 'a'} {target.label}"
