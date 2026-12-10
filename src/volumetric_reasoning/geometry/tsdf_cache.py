"""Fuse a scene into a `DenseTSDF` once and cache it on disk (fusing ~276 frames at 2 cm takes ~1-2 min).

Fusion settings mirror experiments/04_tsdf_free_space.ipynb: every `tsdf.frame_stride`-th frame,
grid bounds from robust percentiles of our own back-projected points (not from the laser mesh).
The cache file name encodes scene, voxel size, frame stride and truncation, so changing any of these
triggers a new fusion.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..config import resolve_path
from ..datasets import ScanNetPPIphoneScene
from .backprojection import frames_to_points
from .tsdf import DenseTSDF, bounds_from_points


def cache_path(cfg: dict, voxel_size: float) -> Path:
    tc = cfg["tsdf"]
    name = (f"tsdf_{cfg['dataset']['scene_id']}_{int(round(voxel_size * 1000))}mm"
            f"_stride{tc['frame_stride']}_trunc{tc['trunc_voxels']}.npz")
    return resolve_path(cfg["output"]["root"]) / "cache" / name


def save_tsdf(grid: DenseTSDF, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, origin=grid.origin, dims=np.array(grid.dims), voxel_size=grid.voxel_size,
                        trunc=grid.trunc, tsdf=grid.tsdf, weight=grid.weight, n_free=grid.n_free, n_surf=grid.n_surf)


def load_tsdf(path: str | Path) -> DenseTSDF:
    d = np.load(path)
    grid = DenseTSDF(d["origin"], tuple(d["dims"]), float(d["voxel_size"]), float(d["trunc"]))
    grid.tsdf, grid.weight, grid.n_free, grid.n_surf = d["tsdf"], d["weight"], d["n_free"], d["n_surf"]
    return grid


def fuse_scene_cached(cfg: dict, voxel_size: float | None = None, verbose: bool = True) -> DenseTSDF:
    """DenseTSDF of cfg's scene, loaded from outputs/cache/ if it was fused before."""
    tc, dc = cfg["tsdf"], cfg["depth"]
    voxel_size = float(voxel_size or tc["voxel_size"])
    path = cache_path(cfg, voxel_size)
    if path.exists():
        if verbose:
            print(f"TSDF from cache: {path}")
        return load_tsdf(path)

    scene = ScanNetPPIphoneScene(resolve_path(cfg["dataset"]["root"]), cfg["dataset"]["scene_id"])
    frames = scene.load_frames(scene.select_frames(stride=tc["frame_stride"]), with_rgb=False)
    pts, _, _ = frames_to_points(frames[:: max(1, len(frames) // 70)], dc["min_depth"], dc["max_depth"])
    lo, hi = bounds_from_points(pts, margin=0.1)
    grid = DenseTSDF.from_bounds(lo, hi, voxel_size, tc["trunc_voxels"])
    t0 = time.time()
    grid.integrate_frames(frames, dc["min_depth"], dc["max_depth"])
    if verbose:
        print(f"fused {len(frames)} frames into {grid.dims} voxels in {time.time() - t0:.0f} s -> {path}")
    save_tsdf(grid, path)
    return grid
