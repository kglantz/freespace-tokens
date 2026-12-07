"""The 32 RGB frames of each ViCA scene as 640 x 480 PNGs, for the 2D baselines (rungs B0-B3).

The frames are exactly those of the 3D pipeline: the indices stored in outputs/scenes/<scene>/block_map.npz
(= ScanNetPPIphoneScene.select_frames(32)), decoded sequentially from the iPhone video and resized to 640 x 480 with
cv2.INTER_AREA (as features.VisionEncoder; 640 x 480 is also the VSI-Bench video resolution).
Scenes: the train and val splits of data/qa without the excluded scenes.

Usage (from the repo root, on the machine with the ScanNet++ videos):
    venv/bin/python scripts/extract_frames_2d.py
Output: outputs/frames_2d/<scene>/<position 00..31>.png, outputs/frames_2d/<scene>/frame_indices.json
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning.datasets.scannetpp import ScanNetPPIphoneScene  # noqa: E402
from volumetric_reasoning.features import IMAGE_HEIGHT, IMAGE_WIDTH  # noqa: E402
from volumetric_reasoning.vica2d import N_FRAMES, scenes  # noqa: E402

OUT = ROOT / "outputs/frames_2d"


def extract(scene_id: str) -> str:
    indices = np.load(ROOT / "outputs/scenes" / scene_id / "block_map.npz")["frame_indices"].tolist()
    scene = ScanNetPPIphoneScene(ROOT / "data/scannetpp", scene_id)
    assert indices == scene.select_frames(N_FRAMES) and len(indices) == N_FRAMES, scene_id
    out = OUT / scene_id
    out.mkdir(parents=True, exist_ok=True)
    for pos, (i, rgb) in enumerate(scene.iter_rgb(indices)):
        assert i == indices[pos]
        image = cv2.resize(rgb, (IMAGE_WIDTH, IMAGE_HEIGHT), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / f"{pos:02d}.png"), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    (out / "frame_indices.json").write_text(json.dumps(indices))
    return scene_id


if __name__ == "__main__":
    todo = scenes("train") + scenes("val")
    with Pool(5) as pool:
        for s in pool.imap_unordered(extract, todo):
            print(s, flush=True)
    print(f"{len(todo)} scenes -> {OUT}")
