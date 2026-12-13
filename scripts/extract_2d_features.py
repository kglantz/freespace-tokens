"""Precompute frozen Qwen3-VL 2D visual + DeepStack features once per ScanNet++ scene.

Extracts exact `get_image_features(pixel_values, image_grid_thw)` outputs (main `pooler_output`,
all 3 `deepstack_features`, and `image_grid_thw`) for the 24 train + 5 val ScanNet++ scenes using
the exact 32 frames and preprocessing of `vica2d.py`.

Usage:
    venv/bin/python scripts/extract_2d_features.py --device cuda [--verify]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning import vica2d as V2  # noqa: E402
from volumetric_reasoning import vica2d_cached as V2C  # noqa: E402
from volumetric_reasoning.vsibench import MAX_PIXELS, MIN_PIXELS, messages  # noqa: E402


def extract_one_scene(model, processor, frames_store: V2.Frames, scene_id: str, k: int) -> dict:
    """Run Qwen3-VL's exact frozen get_image_features on the k frames of one scene."""
    from qwen_vl_utils import process_vision_info

    imgs_pil = frames_store(scene_id, k)
    msgs = [messages("placeholder", imgs_pil)]
    imgs, videos, video_kwargs = process_vision_info(
        msgs, return_video_kwargs=True, image_patch_size=16, return_video_metadata=True
    )
    assert videos is None
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)[0]
    inp = processor(text=[text], images=imgs, **video_kwargs, do_resize=False, return_tensors="pt")
    pixel_values = inp["pixel_values"].to(model.device)
    grid_thw = inp["image_grid_thw"].to(model.device)

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.inference_mode():
        vis = base.model.get_image_features(pixel_values, grid_thw, return_dict=True)
    feats = torch.cat(vis.pooler_output, dim=0).cpu().contiguous()
    deep = torch.stack([torch.cat(d, dim=0) for d in vis.deepstack_features], dim=0).cpu().contiguous()
    grid_cpu = grid_thw.cpu().long().contiguous()
    expected_n = int((grid_cpu.prod(-1) // 4).sum().item())
    assert feats.shape[0] == expected_n, (feats.shape, expected_n)
    assert deep.shape[1] == expected_n and deep.shape[2] == feats.shape[1], (deep.shape, feats.shape)
    return {
        "features": feats,
        "deepstack": deep,
        "image_grid_thw": grid_cpu,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=V2C.DEFAULT_2D_CACHE_DIR)
    p.add_argument("--frames", type=int, default=32)
    p.add_argument("--scenes", nargs="*", help="optional list of scene_ids (default: all 24 train + 5 val)")
    p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--device", default="cuda", choices=["cuda", "mps"])
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--verify", action="store_true", help="verify cached vs live forward parity on 1 question")
    args = p.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no usable CUDA GPU")

    scene_ids = args.scenes if args.scenes else sorted(set(V2.scenes("train") + V2.scenes("val")))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    todo = [s for s in scene_ids if args.overwrite or not (args.output_dir / f"{s}.pt").exists()]
    print(f"[extract_2d_features] {len(scene_ids)} total scenes, {len(todo)} to extract -> {args.output_dir}", flush=True)
    if not todo and not args.verify:
        print("All scenes already cached.")
        return

    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16).to(args.device)
    model.eval()
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS)
    frames_store = V2.Frames()

    t0 = time.time()
    for idx, sid in enumerate(todo, 1):
        ts = time.time()
        payload = extract_one_scene(model, processor, frames_store, sid, args.frames)
        payload["model"] = args.model
        payload["frames"] = args.frames
        out_path = args.output_dir / f"{sid}.pt"
        tmp_path = out_path.with_suffix(".pt.tmp")
        torch.save(payload, tmp_path)
        tmp_path.replace(out_path)
        mb = out_path.stat().st_size / 1e6
        print(f"  [{idx:2d}/{len(todo)}] {sid}: feats={tuple(payload['features'].shape)} "
              f"deep={tuple(payload['deepstack'].shape)} {payload['features'].dtype} "
              f"({mb:.1f} MB, {time.time() - ts:.1f}s)", flush=True)
    print(f"Extraction finished in {time.time() - t0:.1f}s.", flush=True)

    if args.verify:
        docs = V2.load_docs("val")
        d0 = next((d for d in docs if d["scene_id"] in scene_ids), None) or V2.load_docs("train")[0]
        sid = d0["scene_id"]
        store = V2C.Scene2DStore(args.output_dir)
        feats, deep, grid_thw = store.get(sid)
        live_inp, live_n = V2.example(processor, d0, frames_store(sid, args.frames))
        cached_inp, cached_n = V2C.example_2d_cached(processor, d0, feats, deep, grid_thw)
        assert live_n == cached_n
        assert torch.equal(live_inp["input_ids"], cached_inp["input_ids"])
        assert torch.equal(live_inp["mm_token_type_ids"], cached_inp["mm_token_type_ids"])
        assert torch.equal(live_inp["image_grid_thw"], cached_inp["image_grid_thw"])
        with torch.no_grad():
            live_loss, _, _ = V2.answer_loss_parts(model, {k: v.to(model.device) for k, v in live_inp.items()}, live_n)
            cached_loss, _, _ = V2C.answer_loss_parts_2d_cached(model, cached_inp, cached_n)
            kv_val = V2C.eval_loss_detail_2d_cached(model, processor, [d0], store)["val_loss"]
        diff_fwd = abs(live_loss.item() - cached_loss.item())
        diff_kv = abs(live_loss.item() - kv_val)
        print(f"[verify {sid} / {d0['id']}] live={live_loss.item():.6f} cached={cached_loss.item():.6f} "
              f"kv={kv_val:.6f} | diff_fwd={diff_fwd:.2e} diff_kv={diff_kv:.2e}", flush=True)
        assert diff_fwd < 1e-4, f"cached forward mismatch: {diff_fwd}"
        assert diff_kv < 1e-2, f"KV eval mismatch: {diff_kv}"
        print("VERIFICATION PASSED.", flush=True)


if __name__ == "__main__":
    main()
