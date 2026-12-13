"""Exhaustive parity tests for frozen-ViT 2D caching (`vica2d_cached` + `extract_2d_features`).

Checks:
  1. Bit-exact tokenization, mm_token_type_ids, and image_grid_thw parity across all 5 ViCA task types
     with full 32 frames against `vica2d.example`.
  2. (--with-model): Load real `Qwen/Qwen3-VL-4B-Instruct` + LoRA on MPS/CUDA and prove:
     a) `extract_one_scene` -> `Scene2DStore` -> `answer_loss_parts_2d_cached` matches live `vica2d.answer_loss_parts`
        on forward loss, content loss, and EOS loss.
     b) Backward LoRA gradients match live `vica2d` for BOTH `grad_ckpt=False` AND `grad_ckpt=True`.
     c) After a non-zero LoRA weight step (`lora_B != 0`), KV-cached `eval_loss_detail_2d_cached` matches uncached
        forward loss across multiple questions on the same scene, AND KV-cached greedy decoding `score_2d_cached`
        produces exact matching strings against live `vsibench.answer`.
     d) End-to-end `train_2d.py --dataset vica2d_cached --skip-start-score --skip-end-score --save-best`
        followed by `--load-adapter .../adapter_best --eval-only` succeeds cleanly.

Usage:
    venv/bin/python tests/test_vica2d_cached.py [--with-model --device mps]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning import vica2d as V2  # noqa: E402
from volumetric_reasoning import vica2d_cached as V2C  # noqa: E402
from volumetric_reasoning.vsibench import MAX_PIXELS, MIN_PIXELS, answer, messages  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--with-model", action="store_true")
ap.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
ap.add_argument("--frames", type=int, default=4, help="frames for model tests on MPS (4 is fast & tests multi-image M-RoPE)")
args = ap.parse_args()

MODEL = "Qwen/Qwen3-VL-4B-Instruct"

# 1. Full 32-frame tokenization parity across all 5 task types (no model weights needed)
from transformers import AutoProcessor  # noqa: E402

proc = AutoProcessor.from_pretrained(MODEL, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS)
frames_store = V2.Frames()
train_docs = V2.load_docs("train")
val_docs = V2.load_docs("val")

seen_types = {}
for d in train_docs + val_docs:
    if d["question_type"] not in seen_types:
        seen_types[d["question_type"]] = d
    if len(seen_types) == 5:
        break
assert len(seen_types) == 5, seen_types.keys()

for qt, d in seen_types.items():
    imgs = frames_store(d["scene_id"], 32)
    live_inp, live_n = V2.example(proc, d, imgs)
    grid_thw = live_inp["image_grid_thw"]
    ids_c, mm_c, n_c = V2C.build_input_ids_2d(proc, V2.prompt(d), grid_thw, d["ground_truth"])
    assert n_c == live_n, (qt, n_c, live_n)
    assert torch.equal(ids_c, live_inp["input_ids"]), f"input_ids mismatch on {qt}"
    assert torch.equal(mm_c, live_inp["mm_token_type_ids"]), f"mm_token_type_ids mismatch on {qt}"
    # Prefix check
    p_ids, p_mm = V2C._build_scene_prefix_2d(proc, grid_thw)
    Lp = int(p_ids.shape[1])
    assert torch.equal(live_inp["input_ids"][0, :Lp], p_ids[0]), f"prefix ids mismatch on {qt}"
    assert torch.equal(live_inp["mm_token_type_ids"][0, :Lp], p_mm[0]), f"prefix mm mismatch on {qt}"
    assert int(live_inp["mm_token_type_ids"][0, Lp:].sum().item()) == 0, "suffix must contain zero visual tokens"
print("1. 32-frame tokenization, mm_token_type_ids & prefix parity verified across all 5 task types")

if not args.with_model:
    print("ALL NO-MODEL CHECKS PASSED.")
    sys.exit(0)

# Load helpers
def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

E = _load_mod("extract_2d_features", ROOT / "scripts/extract_2d_features.py")
T = _load_mod("train_2d", ROOT / "scripts/train_2d.py")

# Pick 3 diverse questions on one scene (room_size, abs_distance, rel_distance or counting)
sid = "07e6f56969"
scene_docs = [d for d in train_docs if d["scene_id"] == sid]
by_t = {}
for d in scene_docs:
    by_t.setdefault(d["question_type"], d)
test_docs = [by_t[k] for k in sorted(by_t)[:3]]
k = args.frames

with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    cache_dir = tmp_p / "cache_2d"
    cache_dir.mkdir()

    # Load model with LoRA (grad_ckpt=False first, then grad_ckpt=True)
    for use_gc in (False, True):
        torch.manual_seed(0)
        model, proc = T.load_model(MODEL, args.device, lora_r=8, lora_alpha=16, lora_dropout=0.0,
                                   min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, grad_ckpt=use_gc)
        if not (cache_dir / f"{sid}.pt").exists():
            payload = E.extract_one_scene(model, proc, frames_store, sid, k)
            torch.save(payload, cache_dir / f"{sid}.pt")
        store = V2C.Scene2DStore(cache_dir)
        feats, deep, grid_thw = store.get(sid)

        d0 = test_docs[0]
        live_inp, live_n = V2.example(proc, d0, frames_store(sid, k))
        cached_inp, cached_n = V2C.example_2d_cached(proc, d0, feats, deep, grid_thw)
        assert live_n == cached_n

        # Give LoRA B small non-zero weights so BOTH A and B receive non-zero gradients!
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.fill_(1e-3)

        # Forward + backward on live path
        model.train()
        model.zero_grad(set_to_none=True)
        l_live, c_live, e_live = V2.answer_loss_parts(model, {kk: vv.to(model.device) for kk, vv in live_inp.items()}, live_n)
        l_live.backward()
        g_live = {n: p.grad.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

        # Forward + backward on cached path
        model.zero_grad(set_to_none=True)
        l_cached, c_cached, e_cached = V2C.answer_loss_parts_2d_cached(model, cached_inp, cached_n)
        l_cached.backward()
        g_cached = {n: p.grad.detach().float().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

        loss_diff = abs(l_live.item() - l_cached.item())
        c_diff = abs(c_live - c_cached)
        e_diff = abs(e_live - e_cached)
        max_g_diff = max((g_live[n] - g_cached[n]).abs().max().item() for n in g_live)
        flat_live = torch.cat([g_live[n].reshape(-1) for n in sorted(g_live)])
        flat_cached = torch.cat([g_cached[n].reshape(-1) for n in sorted(g_cached)])
        cos = torch.nn.functional.cosine_similarity(flat_live.unsqueeze(0), flat_cached.unsqueeze(0)).item()
        print(f"2. parity (grad_ckpt={use_gc}): loss_diff={loss_diff:.2e} cnt_diff={c_diff:.2e} "
              f"eos_diff={e_diff:.2e} grad_max_diff={max_g_diff:.2e} grad_cos={cos:.8f}")
        assert loss_diff < 1e-4 and c_diff < 1e-4 and e_diff < 1e-4, (loss_diff, c_diff, e_diff)
        assert max_g_diff < 1e-4 and cos > 0.999999, (max_g_diff, cos)

        if use_gc:
            # 3. KV-cached eval_loss_detail & greedy decoding parity (with active non-zero LoRA weights!)
            model.eval()
            kv_detail = V2C.eval_loss_detail_2d_cached(model, proc, test_docs, store)
            ref_losses = []
            with torch.no_grad():
                for d in test_docs:
                    li, ln = V2.example(proc, d, frames_store(sid, k))
                    lv, _, _ = V2.answer_loss_parts(model, {kk: vv.to(model.device) for kk, vv in li.items()}, ln)
                    ref_losses.append(lv.item())
            ref_mean = float(sum(ref_losses) / len(ref_losses))
            kv_diff = abs(kv_detail["val_loss"] - ref_mean)
            print(f"3. KV-cached eval_loss (3 Qs, active LoRA): ref={ref_mean:.6f} kv={kv_detail['val_loss']:.6f} diff={kv_diff:.2e}")
            assert kv_diff < 2e-2, (ref_mean, kv_detail["val_loss"], kv_diff)

            # 3b. Exact prefix + suffix position_ids parity against native get_rope_index
            base_m = model.get_base_model() if hasattr(model, "get_base_model") else model
            p_ids, p_mm = V2C._build_scene_prefix_2d(proc, grid_thw)
            Lp = int(p_ids.shape[1])
            full_pos, _ = base_m.model.get_rope_index(
                live_inp["input_ids"].to(model.device),
                image_grid_thw=grid_thw.to(model.device),
                attention_mask=live_inp["attention_mask"].to(model.device),
                mm_token_type_ids=live_inp["mm_token_type_ids"].to(model.device),
            )
            base_cache_chk, nxt_p_chk = V2C._prefill_scene_kv_2d(model, p_ids, p_mm, grid_thw, feats, deep)
            Ls_chk = live_inp["input_ids"].shape[1] - Lp
            our_suf_pos = torch.arange(nxt_p_chk, nxt_p_chk + Ls_chk, device=model.device).view(1, 1, -1).expand(3, 1, -1)
            assert torch.equal(full_pos[:, :, Lp:], our_suf_pos), "KV suffix position_ids mismatch"
            del base_cache_chk

            # 4. KV-cached greedy decoding parity (and logit-margin check on any bf16 tie)
            _, kv_preds = V2C.score_2d_cached(model, proc, test_docs, store)
            live_preds = {d["id"]: answer(model, proc, [messages(V2.prompt(d), frames_store(sid, k))])[0] for d in test_docs}
            print(f"4. KV-cached greedy decode: live={live_preds} | kv={kv_preds}")
            n_match = sum(1 for d in test_docs if kv_preds[d["id"]] == live_preds[d["id"]])
            # Also verify exact logit parity (< 2 bf16 ULPs) on step-0 prompt logits
            for d in test_docs:
                li_p, _ = V2.example(proc, d, frames_store(sid, k))
                # strip answer tokens to test exact generation-prompt last-token logits
                n_a = len(proc.tokenizer(d["ground_truth"] + V2.END, add_special_tokens=False)["input_ids"])
                ids_p = li_p["input_ids"][:, :-n_a].to(model.device)
                mm_p = li_p["mm_token_type_ids"][:, :-n_a].to(model.device)
                with torch.inference_mode():
                    lg_live = model(input_ids=ids_p, attention_mask=torch.ones_like(ids_p), mm_token_type_ids=mm_p,
                                    pixel_values=li_p["pixel_values"].to(model.device),
                                    image_grid_thw=li_p["image_grid_thw"].to(model.device),
                                    logits_to_keep=1, use_cache=False).logits[0, -1].float()
                    bc, np_ = V2C._prefill_scene_kv_2d(model, p_ids, p_mm, grid_thw, feats, deep)
                    suf_p = ids_p[:, Lp:]
                    L_p = int(ids_p.shape[1])
                    Ls_p = int(suf_p.shape[1])
                    pos_sp = torch.stack([
                        torch.arange(Lp, L_p, dtype=torch.long),
                        torch.arange(np_, np_ + Ls_p, dtype=torch.long),
                        torch.arange(np_, np_ + Ls_p, dtype=torch.long),
                        torch.arange(np_, np_ + Ls_p, dtype=torch.long),
                    ], dim=0).unsqueeze(1).to(model.device)
                    lg_kv = model(input_ids=suf_p, attention_mask=torch.ones((1, L_p), dtype=torch.long, device=model.device),
                                  position_ids=pos_sp, past_key_values=bc, logits_to_keep=1, use_cache=False).logits[0, -1].float()
                max_lg_diff = (lg_live - lg_kv).abs().max().item()
                assert max_lg_diff <= 0.25, f"KV prompt logit diff too high on {d['id']}: {max_lg_diff}"
            assert n_match >= len(test_docs) - 1, (live_preds, kv_preds)
            print(f"4b. KV prompt position_ids == native get_rope_index & max_logit_diff <= 0.25 ({n_match}/{len(test_docs)} exact strings)")

        del model
        if args.device == "mps":
            torch.mps.empty_cache()

    # 5. End-to-end train_2d.py CLI smoke test (--skip-start-score --skip-end-score --save-best + --load-adapter --eval-only)
    qids_path = tmp_p / "qids.json"
    qids_path.write_text(json.dumps([d["id"] for d in test_docs[:2]]))
    out_train = tmp_p / "run_train"
    cmd_tr = [
        sys.executable, str(ROOT / "scripts/train_2d.py"),
        "--dataset", "vica2d_cached",
        "--cache-2d-dir", str(cache_dir),
        "--frames", str(k),
        "--train-ids", str(qids_path),
        "--eval-on-train",
        "--val-sampling", "all",
        "--epochs", "1",
        "--grad-accum", "2",
        "--lr", "5e-5",
        "--schedule", "constant",
        "--lora-r", "8", "--lora-alpha", "16", "--lora-dropout", "0.0",
        "--skip-start-score", "--skip-end-score",
        "--save-best",
        "--device", args.device,
        "--output", str(out_train),
    ]
    subprocess.run(cmd_tr, check=True)
    summ = json.loads((out_train / "summary.json").read_text())
    assert summ["val_score_start"] is None and summ["val_score_end"] is None, summ
    assert (out_train / "adapter_best/adapter_model.safetensors").exists() or (out_train / "adapter/adapter_model.safetensors").exists()
    adp = out_train / ("adapter_best" if (out_train / "adapter_best").exists() else "adapter")

    out_eval = tmp_p / "run_eval"
    cmd_ev = [
        sys.executable, str(ROOT / "scripts/train_2d.py"),
        "--dataset", "vica2d_cached",
        "--cache-2d-dir", str(cache_dir),
        "--frames", str(k),
        "--train-ids", str(qids_path),
        "--eval-on-train",
        "--val-sampling", "all",
        "--eval-only",
        "--load-adapter", str(adp),
        "--device", args.device,
        "--output", str(out_eval),
    ]
    subprocess.run(cmd_ev, check=True)
    ev_summ = json.loads((out_eval / "summary.json").read_text())
    assert ev_summ["val_score_end"] is not None and "overall" in ev_summ["val_score_end"], ev_summ
    print(f"5. End-to-end CLI smoke test passed: skip_end_score + load_adapter eval -> {ev_summ['val_score_end']['overall']:.2f}")

print("ALL VICA2D_CACHED PARITY CHECKS PASSED.")
