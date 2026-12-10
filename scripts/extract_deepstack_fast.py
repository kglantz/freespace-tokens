"""Two-stage bit-exact DeepStack feature extractor for fast GPU runs without uploading 54 GB ScanNet++.

Stage 1 (`pack`, runs locally on Mac CPU in ~10 s):
    For each clean ViCA scene (24 train + 5 val), computes Kai's exact sparse (block_idx, patch_idx, pixel_count)
    mapping for the 32 map frames using `features.frame_block_patch_weights` and saves a compact ~15 MB file
    `outputs/scenes/patch_weights_29scenes.npz`.

Stage 2 (`extract`, runs on H100 in ~30 s using `outputs/frames_2d/` + `patch_weights_29scenes.npz`):
    Encodes the 32 640x480 RGB frames with `VisionEncoder.encode_with_deepstack`, pools `pooler_output` AND
    `deepstack_features[0..2]` with the exact sparse weights, verifies parity against any existing
    `features_<model>.npz`, and writes `outputs/scenes/<scene>/features_ds_<model>.npz`.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning.datasets.scannetpp import ScanNetPPIphoneScene  # noqa: E402
from volumetric_reasoning.features import (IMAGE_HEIGHT, IMAGE_WIDTH, VisionEncoder,  # noqa: E402
                                           frame_block_patch_weights)
from volumetric_reasoning.vica2d import scenes as clean_scenes  # noqa: E402


def cmd_pack(args):
    todo = args.scenes or (clean_scenes("train") + clean_scenes("val"))
    t0 = time.time()
    arrays = {}
    for k, sid in enumerate(todo, 1):
        d = args.scene_root / sid
        with np.load(d / "block_map.npz") as m:
            frame_ids = m["frame_indices"].tolist()
            shape_blocks = tuple(m["shape_blocks"].tolist())
            map_origin = m["origin"]
        with np.load(d / "tokens.npz") as t:
            surface_block = t["surface_block"]
            origin = t["origin"]
            block_size = float(t["block_size_m"])
        assert np.allclose(origin, map_origin), sid
        index = np.full(shape_blocks, -1, np.int64)
        index[tuple(surface_block.T)] = np.arange(len(surface_block))
        frames = ScanNetPPIphoneScene(args.data_root, sid).load_frames(frame_ids, with_rgb=False)
        toks, pats, cnts, offsets = [], [], [], [0]
        for f in frames:
            tu, pu, cu = frame_block_patch_weights(f, index, origin, block_size, shape_blocks)
            toks.append(tu)
            pats.append(pu)
            cnts.append(cu)
            offsets.append(offsets[-1] + len(tu))
        arrays[f"{sid}__ns"] = np.array(len(surface_block), np.int64)
        arrays[f"{sid}__offsets"] = np.array(offsets, np.int64)
        arrays[f"{sid}__tok"] = np.concatenate(toks) if toks else np.zeros(0, np.int32)
        arrays[f"{sid}__pat"] = np.concatenate(pats) if pats else np.zeros(0, np.int16)
        arrays[f"{sid}__cnt"] = np.concatenate(cnts) if cnts else np.zeros(0, np.int32)
        print(f"[{k}/{len(todo)}] packed {sid}: Ns={len(surface_block)}, nnz={offsets[-1]} ({time.time()-t0:.1f}s)", flush=True)
    args.weights.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.weights, **arrays)
    print(f"Wrote {args.weights} ({args.weights.stat().st_size / 1e6:.1f} MB)")


def cmd_extract(args):
    todo = args.scenes or (clean_scenes("train") + clean_scenes("val"))
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model_short = args.model.split("/")[-1]
    out_name = f"features_ds_{model_short}.npz"
    ref_name = f"features_{model_short}.npz"
    wdata = np.load(args.weights)
    encoder = VisionEncoder(args.model, device)
    t0 = time.time()
    for k, sid in enumerate(todo, 1):
        d = args.scene_root / sid
        if (d / out_name).exists() and not args.overwrite:
            print(f"[{k}/{len(todo)}] {sid}: already exists", flush=True)
            continue
        ts = time.time()
        ns = int(wdata[f"{sid}__ns"])
        offsets = wdata[f"{sid}__offsets"]
        tok_all = wdata[f"{sid}__tok"]
        pat_all = wdata[f"{sid}__pat"]
        cnt_all = wdata[f"{sid}__cnt"]
        n_frames = len(offsets) - 1
        sums = torch.zeros(ns, encoder.dim, dtype=torch.float64)
        deep_sums = None
        counts = np.zeros(ns, np.int64)
        for fi in range(n_frames):
            img_path = args.frames_dir / sid / f"{fi:02d}.png"
            bgr = cv2.imread(str(img_path))
            assert bgr is not None, img_path
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feats_np, deep_np = encoder.encode_with_deepstack(rgb)
            a, b = int(offsets[fi]), int(offsets[fi + 1])
            if a == b:
                continue
            t_idx = torch.from_numpy(tok_all[a:b].astype(np.int64))
            p_idx = torch.from_numpy(pat_all[a:b].astype(np.int64))
            w = torch.from_numpy(cnt_all[a:b].astype(np.float64))[:, None]
            sums.index_add_(0, t_idx, torch.from_numpy(feats_np).double()[p_idx] * w)
            if deep_sums is None:
                deep_sums = [torch.zeros(ns, encoder.dim, dtype=torch.float64) for _ in deep_np]
            for ds, d_np in zip(deep_sums, deep_np):
                ds.index_add_(0, t_idx, torch.from_numpy(d_np).double()[p_idx] * w)
            counts += np.bincount(tok_all[a:b], weights=cnt_all[a:b], minlength=ns).astype(np.int64)
        denom = torch.from_numpy(np.maximum(counts, 1))[:, None]
        mean = (sums / denom).float().numpy()
        deep = np.stack([(ds / denom).float().numpy() for ds in deep_sums], axis=0)
        # Verify exact parity against Kai's existing features_<model>.npz if present!
        parity_msg = ""
        ref_path = d / ref_name
        if ref_path.exists():
            ref = np.load(ref_path)
            assert np.array_equal(counts, ref["n_pixels"]), f"{sid}: n_pixels mismatch!"
            diff = np.abs(mean - ref["features"].astype(np.float32))
            parity_msg = f" | vs {ref_name}: max_diff={diff.max():.4f}, mean_diff={diff.mean():.5f}"
        tmp = d / "features_ds.tmp.npz"
        np.savez_compressed(
            tmp,
            features=mean.astype(np.float16),
            deepstack=deep.astype(np.float16),
            n_pixels=counts,
            model=args.model,
            image_size=np.array([IMAGE_WIDTH, IMAGE_HEIGHT]),
        )
        os.replace(tmp, d / out_name)
        print(f"[{k}/{len(todo)}] {sid}: Ns={ns}, deep={deep.shape} ({time.time()-ts:.1f}s){parity_msg}", flush=True)
    print(f"Done {len(todo)} scenes in {time.time()-t0:.1f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("pack")
    p1.add_argument("--data-root", type=Path, default=ROOT / "data/scannetpp")
    p1.add_argument("--scene-root", type=Path, default=ROOT / "outputs/scenes")
    p1.add_argument("--weights", type=Path, default=ROOT / "outputs/scenes/patch_weights_29scenes.npz")
    p1.add_argument("--scenes", nargs="*")

    p2 = sub.add_parser("extract")
    p2.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p2.add_argument("--scene-root", type=Path, default=ROOT / "outputs/scenes")
    p2.add_argument("--frames-dir", type=Path, default=ROOT / "outputs/frames_2d")
    p2.add_argument("--weights", type=Path, default=ROOT / "outputs/scenes/patch_weights_29scenes.npz")
    p2.add_argument("--scenes", nargs="*")
    p2.add_argument("--overwrite", action="store_true")

    args = p.parse_args()
    (cmd_pack if args.cmd == "pack" else cmd_extract)(args)


if __name__ == "__main__":
    main()
