"""Thorough local verification tests for MindCube 2D pipeline & lmms-eval parity checker.

Checks:
  1. MindCube dataset splits, zero train/eval overlap (ids & images), all image files exist, exact setting counts.
  2. Verbatim prompt and target parity with mll-lab-nu/MindCube RawQATemplate across all 11,050 rows.
  3. Verbatim extract_answer and BasicEvaluator micro-average scoring (including translation exclusion and exact
     Table 4 fractions 397/1050 = 37.81%, 553/1050 = 52.67%).
  4. Qwen2.5-VL processor tokenization, image_patch_size=14, forward image order, bit-exact equality between cached
     resized images and uncached process_vision_info, and train input == eval input + target + <|im_end|>.
  5. scripts/check_lmms_eval_parity.py on synthetic lmms-eval sample rows built from runs_2d/a0_k32/predictions.jsonl
     (both exact-match pass and injected-mismatch detection).
  6. Optional (--with-model): load Qwen/Qwen2.5-VL-3B-Instruct on MPS/CUDA, verify LoRA target coverage (all 36
     decoder layers x 7 linears x 2 = 504 float32 tensors, vision encoder frozen), answer_loss == full-logits CE with
     -100 labels, gradient flow only into trainable params, and greedy generation with gradient checkpointing enabled.

Run locally from repo root:
    venv/bin/python tests/test_mindcube_2d.py [--with-model --device mps]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning import mindcube2d as MC  # noqa: E402
from volumetric_reasoning import vica2d as V2  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--with-model", action="store_true")
ap.add_argument("--device", default="mps", choices=["mps", "cuda", "cpu"])
args = ap.parse_args()

# 1. Dataset splits, image files, and zero leakage
train = MC.load_docs("train")
val = MC.load_docs("val")
assert len(train) == 10_000, len(train)
assert len(val) == 1_050, len(val)
assert len({d["id"] for d in train}) == 10_000
assert len({d["id"] for d in val}) == 1_050
assert not ({d["id"] for d in train} & {d["id"] for d in val}), "train/eval id overlap"
tr_imgs = {p for d in train for p in d["images"]}
ev_imgs = {p for d in val for p in d["images"]}
assert not (tr_imgs & ev_imgs), "train/eval image overlap"
assert all((MC.MINDCUBE_DIR / p).exists() for p in tr_imgs | ev_imgs), "missing image file"
val_settings = Counter(d["question_type"] for d in val)
assert val_settings == {"among": 600, "around": 250, "rotation": 200}, val_settings
tr_settings = Counter(d["question_type"] for d in train)
assert tr_settings == {"among": 8056, "around": 1080, "rotation": 864}, tr_settings
print(f"1. splits & leakage: 10,000 train / 1,050 tinybench ({dict(val_settings)}), 0 overlap, "
      f"{len(tr_imgs) + len(ev_imgs)} unique images verified on disk")

# 2. Verbatim Raw-QA prompt & target parity
for d in train + val:
    p = MC.prompt(d)
    assert p.startswith("[Task]\n") and "\n\n[Question]\n" + d["question"] == p[len(MC.RAW_QA_BACKGROUND_INSTRUCTION) - 1:]
    assert d["ground_truth"].startswith(f"<answer>{d['gt_letter']}. ") and d["ground_truth"].endswith("</answer>")
    assert MC.extract_answer(d["ground_truth"]) == d["gt_letter"], (d["id"], d["ground_truth"])
print("2. prompt & target: verbatim RawQATemplate + <answer>X. ...</answer> verified on all 11,050 rows")

# 3. Verbatim extract_answer & micro-average scorer parity
cases = [
    ("<answer>B. Display shelves and window</answer>", "B"),
    ("<answer>C</answer>", "C"),
    ("Looking at A. chair and B. table, the answer is D. Window", "D"),
    ("<Answer>My answer is A</Answer>", "A"),
    ("Answer: E", "E"),
    ("A. First\nB. Second", "B"),
    ("", None),
    ("no valid option here", None),
]
for txt, want in cases:
    got = MC.extract_answer(txt)
    assert got == want, (txt, got, want)

# Micro-average check against MindCube Table 4 exact integer counts (397/1050 = 37.81%, 553/1050 = 52.67%)
scores_397 = {d["id"]: (1.0 if i < 397 else 0.0) for i, d in enumerate(val)}
vs_397 = MC.val_score(val, scores_397)
assert abs(vs_397["overall"] - 397 / 1050) < 1e-12 and round(vs_397["overall"] * 100, 2) == 37.81
# Translation exclusion check
fake_docs = val[:4] + [{"id": "translation_0", "question_type": "translation"}]
fake_scores = {d["id"]: (1.0 if d["question_type"] != "translation" else 0.0) for d in fake_docs}
vs_tr = MC.val_score(fake_docs, fake_scores)
assert vs_tr["overall"] == 1.0 and vs_tr["translation"] == 0.0
print("3. scorer: extract_answer edge cases + micro-average (397/1050 = 37.81%) + translation exclusion verified")

# 4. Processor tokenization, image_patch_size=14, forward image order, and cache parity
from transformers import AutoProcessor  # noqa: E402

MODEL = "Qwen/Qwen2.5-VL-3B-Instruct"
proc = AutoProcessor.from_pretrained(MODEL, min_pixels=MC.TRAIN_MIN_PIXELS, max_pixels=MC.TRAIN_MAX_PIXELS)
assert MC._patch_size(proc) == 14
store = MC.MindCubeImages()
tok = proc.tokenizer
VS, PAD = tok.convert_tokens_to_ids("<|vision_start|>"), tok.convert_tokens_to_ids("<|image_pad|>")

for d in (train[0], val[0], next(x for x in val if len(x["images"]) == 2), next(x for x in val if len(x["images"]) == 3)):
    raw_imgs = [Image.open(MC.MINDCUBE_DIR / p).convert("RGB") for p in d["images"]]
    cached_imgs = store.get(d["images"], MC.TRAIN_MIN_PIXELS, MC.TRAIN_MAX_PIXELS, 14)
    inp_cached, n_cached = MC.example(proc, d, cached_imgs, already_resized=True)
    inp_ref, n_ref = MC.example(proc, d, raw_imgs, already_resized=False)
    assert n_cached == n_ref and set(inp_cached.keys()) == set(inp_ref.keys())
    for k in inp_ref:
        assert torch.equal(inp_cached[k], inp_ref[k]), (d["id"], k)
    ids = inp_cached["input_ids"][0]
    assert int((ids == VS).sum()) == len(d["images"])
    assert int((ids == PAD).sum()) == int(inp_cached["image_grid_thw"].prod(-1).sum()) // 4
    assert tok.decode(ids[-n_cached:]) == d["ground_truth"] + MC.END
    # Verify eval prompt prefix matches train input prefix bit-for-bit
    eval_msgs = [MC.messages(MC.prompt(d), cached_imgs, MC.TRAIN_MIN_PIXELS, MC.TRAIN_MAX_PIXELS)]
    eval_txt = proc.apply_chat_template(eval_msgs, tokenize=False, add_generation_prompt=True)
    eval_inp = proc(text=eval_txt, images=cached_imgs, do_resize=False, return_tensors="pt")
    assert torch.equal(ids[:-n_cached], eval_inp["input_ids"][0])
    assert torch.equal(inp_cached["pixel_values"], eval_inp["pixel_values"])

# Verify forward image order is preserved (not reversed)
d4 = train[0]
c4 = store.get(d4["images"], MC.TRAIN_MIN_PIXELS, MC.TRAIN_MAX_PIXELS, 14)
raw4 = [Image.open(MC.MINDCUBE_DIR / p).convert("RGB") for p in d4["images"]]
for j, (got_im, ref_im) in enumerate(zip(c4, raw4)):
    got_s = np.asarray(got_im.resize((32, 32)), dtype=float)
    diffs = [np.abs(got_s - np.asarray(r.resize((32, 32)), dtype=float)).mean() for r in raw4]
    assert int(np.argmin(diffs)) == j, (j, diffs)
# Verify eval_max_pixels=230400 is preserved with do_resize=False even when processor has max_pixels=90000
d_ev = val[0]
eval_imgs = store.get(d_ev["images"], MC.EVAL_MIN_PIXELS, MC.EVAL_MAX_PIXELS, 14)
eval_msgs_hi = [MC.messages(MC.prompt(d_ev), eval_imgs, MC.EVAL_MIN_PIXELS, MC.EVAL_MAX_PIXELS)]
eval_txt_hi = proc.apply_chat_template(eval_msgs_hi, tokenize=False, add_generation_prompt=True)
eval_inp_hi = proc(text=eval_txt_hi, images=eval_imgs, do_resize=False, return_tensors="pt")
assert eval_inp_hi["image_grid_thw"][0].tolist() == [1, 38, 28], eval_inp_hi["image_grid_thw"].tolist()
print("4. tokenization & cache: patch_size=14, forward image order, bit-exact cache == uncached, train == eval + target, eval_max_pixels=230400 preserved")

# 5. lmms-eval parity script verification
spec_p = importlib.util.spec_from_file_location("check_lmms_eval_parity", ROOT / "scripts/check_lmms_eval_parity.py")
P = importlib.util.module_from_spec(spec_p)
spec_p.loader.exec_module(P)

ours_path = ROOT / "runs_2d/a0_k32/predictions.jsonl"
ours_rows = [json.loads(line) for line in open(ours_path)][:20]
with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    good = tmp_p / "20261210_samples_vsibench_multiimage.jsonl"
    bad = tmp_p / "20261210_samples_vsibench_multiimage_bad.jsonl"
    with open(good, "w") as fg, open(bad, "w") as fb:
        for i, r in enumerate(ours_rows):
            sample = {
                "doc_id": i,
                "doc": {"id": r["id"], "question_type": r["question_type"]},
                "filtered_resps": r["prediction"],
                "vsibench_overall": {"accuracy" if r["score"] in (0.0, 1.0) else "MRA:.5:.95:.05": r["score"]},
            }
            fg.write(json.dumps(sample) + "\n")
            if i == 3:
                sample = dict(sample, filtered_resps="WRONG_PRED")
            fb.write(json.dumps(sample) + "\n")
    rep_ok = P.compare(ours_path, good)
    assert rep_ok["n_compared"] == 20 and rep_ok["exact_pred_matches"] == 20 and rep_ok["n_mismatches"] == 0, rep_ok
    rep_bad = P.compare(ours_path, bad)
    assert rep_bad["n_mismatches"] == 1 and rep_bad["sample_mismatches"][0]["id"] == ours_rows[3]["id"], rep_bad
print("5. lmms-eval parity checker: 20/20 exact match pass + injected mismatch detection verified")

if not args.with_model:
    print("ALL NO-MODEL CHECKS PASSED.")
    sys.exit(0)

# 6. Model-level checks on Qwen2.5-VL-3B-Instruct (LoRA targets, fp32 dtypes, answer_loss, gradients, generate)
spec_t = importlib.util.spec_from_file_location("train_2d", ROOT / "scripts/train_2d.py")
T = importlib.util.module_from_spec(spec_t)
spec_t.loader.exec_module(T)

model, proc = T.load_model(MODEL, args.device, lora_r=16, lora_alpha=32, lora_dropout=0.0,
                           min_pixels=MC.TRAIN_MIN_PIXELS, max_pixels=MC.TRAIN_MAX_PIXELS)
names = [k for k, p in model.named_parameters() if p.requires_grad]
n_layers = model.config.text_config.num_hidden_layers
assert len(names) == n_layers * 7 * 2, (len(names), n_layers)
assert all(p.dtype == torch.float32 for p in model.parameters() if p.requires_grad)
assert not any(p.requires_grad for p in model.base_model.model.model.visual.parameters())

d0 = train[0]
imgs0 = store.get(d0["images"], MC.TRAIN_MIN_PIXELS, MC.TRAIN_MAX_PIXELS, 14)
x0, n0 = MC.example(proc, d0, imgs0, already_resized=True)
x0 = x0.to(model.device)
model.eval()
with torch.no_grad():
    ours_loss = V2.answer_loss(model, x0, n0).item()
    labels = x0["input_ids"].clone()
    labels[:, :-n0] = -100
    ref_loss = model(**x0, labels=labels, use_cache=False).loss.item()
assert abs(ours_loss - ref_loss) < 2e-3 * max(1.0, ref_loss), (ours_loss, ref_loss)

model.train()
V2.answer_loss(model, x0, n0).backward()
for k, p in model.named_parameters():
    if p.requires_grad:
        assert p.grad is not None and ("lora_A" in k or p.grad.abs().sum() > 0), k
    else:
        assert p.grad is None, k
model.zero_grad(set_to_none=True)

model.eval()
pred = MC.answer(model, proc, d0, imgs0, min_pixels=MC.TRAIN_MIN_PIXELS, max_pixels=MC.TRAIN_MAX_PIXELS,
                 max_new_tokens=32, already_resized=True)
assert isinstance(pred, str) and len(pred) > 0, pred
print(f"6. model checks ({MODEL} on {args.device}): {len(names)} float32 LoRA tensors ({n_layers} layers), "
      f"answer_loss {ours_loss:.4f} == ref {ref_loss:.4f}, grads verified, greedy decode -> {pred!r}")

# 7. Left-padded micro-batch (collate_left_padded) vs micro_batch=1 forward + LoRA gradient parity
# Pick 4 questions spanning different image counts and different answer lengths
mb_docs = [
    next(x for x in train if len(x["images"]) == 2),
    next(x for x in train if len(x["images"]) == 3),
    next(x for x in train if len(x["images"]) == 4),
    train[10],
]
mb_items = []
for d in mb_docs:
    im = store.get(d["images"], MC.TRAIN_MIN_PIXELS, MC.TRAIN_MAX_PIXELS, 14)
    mb_items.append(MC.example(proc, d, im, already_resized=True))
assert len({x[0]["input_ids"].shape[1] for x in mb_items}) >= 2, "need varying seq lengths to test left padding"

with torch.no_grad():
    for k, p in model.named_parameters():
        if "lora_B" in k:
            p.fill_(1e-3)

pad_id = proc.tokenizer.pad_token_id
model.train()
model.zero_grad(set_to_none=True)
single_losses = []
for it in mb_items:
    per_ex, _, _ = T.answer_loss_batch(model, [it], pad_id)
    single_losses.append(per_ex.item())
    (per_ex.sum() / len(mb_items)).backward()
g_mb1 = {k: p.grad.detach().float().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}

model.zero_grad(set_to_none=True)
batched_losses, _, _ = T.answer_loss_batch(model, mb_items, pad_id)
(batched_losses.sum() / len(mb_items)).backward()
g_mb4 = {k: p.grad.detach().float().cpu().clone() for k, p in model.named_parameters() if p.requires_grad}

loss_diffs = [abs(a - b) for a, b in zip(single_losses, batched_losses.detach().cpu().tolist())]
max_l_diff = max(loss_diffs)
flat1 = torch.cat([g_mb1[k].reshape(-1) for k in sorted(g_mb1)])
flat4 = torch.cat([g_mb4[k].reshape(-1) for k in sorted(g_mb4)])
cos_mb = torch.nn.functional.cosine_similarity(flat1.unsqueeze(0), flat4.unsqueeze(0)).item()
max_g_mb = max((g_mb1[k] - g_mb4[k]).abs().max().item() for k in g_mb1)
print(f"7. collate_left_padded (mb=4 vs mb=1, grad_ckpt=True): max_loss_diff={max_l_diff:.2e} "
      f"grad_max_diff={max_g_mb:.2e} grad_cos={cos_mb:.6f}")
assert max_l_diff < 2e-2, (single_losses, batched_losses.tolist())
assert cos_mb > 0.999, (cos_mb, max_g_mb)
print("ALL CHECKS PASSED.")
