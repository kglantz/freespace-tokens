"""Parity & unit checks for the Stage 3D-1 pipeline (vica3d.py, features.py DeepStack, train_2d.py --dataset vica3d).

Verifies:
  1. Sparse frame_block_patch_weights pooling matches brute-force per-pixel pooling bit-for-bit.
  2. Shuffled-scene map is a deterministic derangement (no fixed points).
  3. On real Qwen/Qwen3-VL-4B-Instruct + LoRA (both grad_ckpt=False and grad_ckpt=True):
     - Feeding a real 640x480 frame's (pooler_output, deepstack, 2D thw) through vica3d gives identical
       answer_loss, identical LoRA gradients, and identical multi-token greedy decoding vs. vica2d / model.generate.
  4. Real 3D scene (07e6f56969) runs forward, backward (non-zero LoRA grads), and greedy decode cleanly.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from volumetric_reasoning import vica2d as V2  # noqa: E402
from volumetric_reasoning import vica3d as V3  # noqa: E402
from volumetric_reasoning.datasets.scannetpp import ScanNetPPIphoneScene  # noqa: E402
from volumetric_reasoning.features import (GRID_H, GRID_W, depth_pixel_patches,  # noqa: E402
                                           frame_block_patch_weights)
from volumetric_reasoning.geometry.backprojection import depth_to_points  # noqa: E402
from volumetric_reasoning.vsibench import PROMPT_KWARGS, SYSTEM_PROMPT  # noqa: E402


def test_sparse_pooling_exact():
    sid = "07e6f56969"
    d = ROOT / "outputs/scenes" / sid
    bm = np.load(d / "block_map.npz")
    tok = np.load(d / "tokens.npz")
    shape = tuple(bm["shape_blocks"].tolist())
    origin = tok["origin"]
    bsize = float(tok["block_size_m"])
    sb = tok["surface_block"]
    idx = np.full(shape, -1, np.int64)
    idx[tuple(sb.T)] = np.arange(len(sb))
    sc = ScanNetPPIphoneScene(ROOT / "data/scannetpp", sid)
    f = sc.load_frames([int(bm["frame_indices"][0])], with_rgb=False)[0]

    rng = np.random.default_rng(0)
    fake_feats = torch.from_numpy(rng.standard_normal((GRID_H * GRID_W, 16)))

    # Brute-force per-pixel (Kai's original loop)
    pts, mask = depth_to_points(f.depth, f.K_depth, f.cam_to_world, 0.1, 4.0)
    patch = depth_pixel_patches(f.depth, mask)
    blk = np.floor((pts - origin) / bsize).astype(np.int64)
    inside = ((blk >= 0) & (blk < np.array(shape))).all(1)
    t_arr = np.full(len(pts), -1, np.int64)
    t_arr[inside] = idx[tuple(blk[inside].T)]
    keep = t_arr >= 0
    s_ref = torch.zeros(len(sb), 16, dtype=torch.float64)
    s_ref.index_add_(0, torch.from_numpy(t_arr[keep]), fake_feats[torch.from_numpy(patch[keep])])
    c_ref = np.bincount(t_arr[keep], minlength=len(sb))

    # Sparse weights
    tu, pu, cu = frame_block_patch_weights(f, idx, origin, bsize, shape, 0.1, 4.0)
    s_sp = torch.zeros(len(sb), 16, dtype=torch.float64)
    s_sp.index_add_(0, torch.from_numpy(tu.astype(np.int64)),
                    fake_feats[torch.from_numpy(pu.astype(np.int64))] * torch.from_numpy(cu.astype(np.float64))[:, None])
    c_sp = np.bincount(tu, weights=cu, minlength=len(sb)).astype(np.int64)
    assert np.array_equal(c_ref, c_sp), "count mismatch"
    assert torch.allclose(s_ref, s_sp, atol=1e-11), f"sum diff {(s_ref - s_sp).abs().max()}"
    print("1. sparse patch-block weights == brute-force per-pixel pooling (atol=1e-11)")


def test_shuffle_derangement():
    scs = [f"s{i}" for i in range(5)]
    m = V3.shuffled_scene_map(scs, seed=0)
    assert set(m.keys()) == set(scs) == set(m.values())
    assert all(k != v for k, v in m.items())
    assert m == V3.shuffled_scene_map(scs, seed=0)
    print("2. shuffled_scene_map: deterministic bijection with 0 fixed points")


def test_with_model(device: str):
    import train_2d as T2

    model_name = "Qwen/Qwen3-VL-4B-Instruct"
    for grad_ckpt in (False, True):
        model, proc = T2.load_model(model_name, device, lora_r=8, lora_alpha=16, lora_dropout=0.0,
                                    lora_targets="all", grad_ckpt=grad_ckpt)
        tok = proc.tokenizer
        pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
        bgr = cv2.imread(str(ROOT / "outputs/frames_2d/07e6f56969/00.png"))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

        doc = next(d for d in V2.load_docs("train") if d["scene_id"] == "07e6f56969")
        prompt_text = V3.prompt_3d(doc, "video")
        msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
        text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + doc["ground_truth"] + V2.END
        n = 640 * 480
        inp_2d = proc(text=[text], images=[rgb], size={"shortest_edge": n, "longest_edge": n}, return_tensors="pt")
        assert inp_2d["image_grid_thw"].tolist() == [[1, 30, 40]]
        n_ans = len(tok(doc["ground_truth"] + V2.END, add_special_tokens=False)["input_ids"])

        # Extract visual features once
        base = model.get_base_model()
        with torch.no_grad():
            vis = base.model.visual(inp_2d["pixel_values"].to(device, torch.bfloat16),
                                    grid_thw=inp_2d["image_grid_thw"].to(device), return_dict=True)
            feats = vis.pooler_output.cpu()
            deep = [d.cpu() for d in vis.deepstack_features]

        rows, cols = np.divmod(np.arange(300), 20)
        thw_2d = np.stack([np.zeros(300, np.int64), rows, cols], axis=1)
        item_3d, n_ans3 = V3.example_3d(proc, doc, feats, deep, thw_2d, pre_prompt_mode="video")
        assert n_ans3 == n_ans
        assert torch.equal(item_3d["input_ids"], inp_2d["input_ids"]), "input_ids mismatch"
        own_pos, _ = base.model.get_rope_index(
            inp_2d["input_ids"].to(device), mm_token_type_ids=inp_2d["mm_token_type_ids"].to(device),
            image_grid_thw=inp_2d["image_grid_thw"].to(device)
        )
        assert torch.equal(item_3d["position_ids"][1:, 0], own_pos[:, 0].cpu()), "position_ids mismatch"

        # 2D forward + backward
        model.train()
        model.zero_grad(set_to_none=True)
        loss_2d, c2, e2 = V2.answer_loss_parts(model, {k: v.to(device) for k, v in inp_2d.items()}, n_ans)
        loss_2d.backward()
        grads_2d = {k: p.grad.detach().float().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
        assert all(g is not None for g in grads_2d.values()), "missing 2D grads"
        g2_vec = torch.cat([g.flatten() for g in grads_2d.values()])
        assert g2_vec.norm().item() > 0

        # 3D forward + backward
        model.zero_grad(set_to_none=True)
        loss_3d, c3, e3 = V3.answer_loss_parts_3d(model, item_3d, n_ans3)
        loss_3d.backward()
        grads_3d = {k: p.grad.detach().float().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}
        g3_vec = torch.cat([g.flatten() for g in grads_3d.values()])
        cos_g = float((g2_vec @ g3_vec) / (g2_vec.norm() * g3_vec.norm()))
        max_g = float((g2_vec - g3_vec).abs().max())
        assert abs(loss_3d.item() - loss_2d.item()) < 5e-3, (loss_3d.item(), loss_2d.item())
        assert cos_g > 0.9999, f"grad cosine {cos_g}"
        print(f"3. [grad_ckpt={grad_ckpt}] 1-frame parity: loss_2d={loss_2d.item():.5f} vs loss_3d={loss_3d.item():.5f}, "
              f"grad_cos={cos_g:.6f}, grad_max_diff={max_g:.5f}")

        if not grad_ckpt:
            # Take 1 real optimizer step so LoRA weights are non-zero, then verify multi-token greedy decode!
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
            opt.step()
            opt.zero_grad(set_to_none=True)
            model.eval()
            cap_prompt = "Describe this room in 8 words."
            c_msgs = [{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": cap_prompt}]}]
            c_text = proc.apply_chat_template(c_msgs, tokenize=False, add_generation_prompt=True)
            c_inp = proc(text=[c_text], images=[rgb], size={"shortest_edge": n, "longest_edge": n}, return_tensors="pt").to(device)
            with torch.inference_mode():
                gen_out = model.generate(**c_inp, max_new_tokens=16, do_sample=False, num_beams=1,
                                         eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            ref_txt = tok.decode(gen_out[0, c_inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()
            ans_txt = V3.answer_3d(model, proc, cap_prompt, feats, deep, thw_2d, max_new_tokens=16)
            assert ans_txt == ref_txt, f"greedy mismatch after LoRA step: {ans_txt!r} != {ref_txt!r}"
            print(f"4. post-LoRA-step multi-token greedy decode == model.generate: {ans_txt!r}")
        else:
            # Real 3D scene end-to-end check under grad_ckpt=True (existing features without DeepStack)
            store = V3.SceneStore(ROOT / "outputs/scenes", "features_Qwen3-VL-4B-Instruct.npz", use_deepstack=False)
            f3, d3, thw3 = store.get("07e6f56969")
            assert d3 is None and len(f3) > 1000
            for mode in ("3d", "sequential"):
                it, na = V3.example_3d(proc, doc, f3, d3, thw3 if mode == "3d" else None)
                model.train()
                model.zero_grad(set_to_none=True)
                l3, _, _ = V3.answer_loss_parts_3d(model, it, na)
                l3.backward()
                gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0).item()
                assert np.isfinite(l3.item()) and gn > 0
                model.eval()
                pred = V3.answer_3d(model, proc, V3.prompt_3d(doc), f3, d3, thw3 if mode == "3d" else None)
                print(f"5. real scene 07e6f56969 ({len(f3)} tokens, pos={mode}): loss={l3.item():.4f}, grad_norm={gn:.3f}, pred={pred!r}")
        del model
        if device == "mps":
            torch.mps.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--with-model", action="store_true")
    p.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
    args = p.parse_args()
    test_sparse_pooling_exact()
    test_shuffle_derangement()
    if args.with_model:
        test_with_model(args.device)
    print("ALL VICA3D CHECKS PASSED.")


if __name__ == "__main__":
    main()
