"""Checks of the 2D fine-tuning (src/volumetric_reasoning/vica2d.py, scripts/train_2d.py).

  1. questions: 2682 train / 728 val questions, 24 / 5 scenes, none excluded, ids unique; relative distance: stem =
     first line, options = the A-D lines, ground truth = letter of the ViCA answer; numbers unchanged; prompts have
     the VSI-Bench layout (pre-prompt, question, [Options], post-prompt)
  2. frames: 32 PNGs of 640 x 480 per scene with the 3D pipeline's frame indices; two frames re-decoded from the video
     by an independent loop and compared pixel by pixel (skipped with --no-video)
  3. epochs: each epoch is a new permutation of all questions, cut into ceil(n / accum) steps; same seed same order
  4. val score and stratified subsets against independent computations
  5. training input = the evaluation input (same tokens, same pixels) + answer + <|im_end|>; target = those tokens
  6. LoRA: trainable weights exactly in the 7 linear layers of every decoder layer; vision encoder, merger,
     embeddings, output layer frozen; no dropout in the vision encoder
  7. loss: answer_loss = the standard cross-entropy with labels -100 outside the answer (full logits)
  8. gradients: one backward gives every lora_B a non-zero gradient and no frozen weight a gradient
  9. overfit: 30 steps on one question -> loss < 0.05 and the greedy answer is the target (was not before)
 10. adapter: saved and loaded as vsibench_2d.py --adapter does -> same answer and loss
Run from the repo root: python tests/test_train_2d.py [--device mps|cuda] [--frames 2] [--no-video] [--no-model]
"""
import argparse
import importlib.util
import json
import math
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning import vica2d as B  # noqa: E402
from volumetric_reasoning import vsibench as V  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="mps")
ap.add_argument("--frames", type=int, default=2)
ap.add_argument("--no-video", action="store_true")
ap.add_argument("--no-model", action="store_true")
ap.add_argument("--stop-after", type=int, default=10, help="last check to run (for quick mutation tests)")
args = ap.parse_args()

# 1 questions
train, val = B.load_docs("train"), B.load_docs("val")
assert len(train) == 2682 and len(val) == 728
assert len(B.scenes("train")) == 24 and len(B.scenes("val")) == 5
assert not (set(B.scenes("train")) | set(B.scenes("val"))) & B.excluded()
assert len({d["id"] for d in train + val}) == len(train) + len(val)
raw = {}
for split in ("train", "val"):
    for line in open(ROOT / f"data/qa/{split}.jsonl"):
        r = json.loads(line)
        raw[r["id"]] = r
for d in train + val:
    r = raw[d["id"]]
    if d["question_type"] == "object_rel_distance":
        lines = r["question"].split("\n")
        assert d["question"] == lines[0] and d["options"] == lines[1:-1] and len(d["options"]) == 4
        assert d["ground_truth"] in "ABCD" and d["options"]["ABCD".index(d["ground_truth"])] == r["answer"]
    else:
        assert d["options"] is None and d["question"] == r["question"] and d["ground_truth"] == r["answer"]
per_type = Counter(d["question_type"] for d in train)
for qt in sorted(per_type):
    d = next(x for x in train if x["question_type"] == qt)
    lines = B.prompt(d).split("\n")
    assert lines[0] == V.PROMPT_KWARGS["pre_prompt"] and lines[1] == d["question"]
    if d["options"]:
        assert lines[2] == "Options:" and lines[3:7] == d["options"] and lines[7] == V.PROMPT_KWARGS["mca_post_prompt"]
    else:
        assert len(lines) == 3 and lines[2] == V.PROMPT_KWARGS["na_post_prompt"]
print(f"1. questions: {len(train)} train / {len(val)} val, 24 / 5 scenes, none excluded, ids unique; conversion = "
      f"ViCA rows; VSI-Bench prompt layout ({dict(per_type)})")

# 2 frames
from PIL import Image  # noqa: E402

for s in B.scenes("train") + B.scenes("val"):
    idx = json.loads((B.FRAMES_DIR / s / "frame_indices.json").read_text())
    assert idx == json.loads((ROOT / "outputs/scenes" / s / "summary.json").read_text())["frame_indices"]  # 3D frames
    assert len(idx) == 32
    for pos in range(32):
        assert Image.open(B.FRAMES_DIR / s / f"{pos:02d}.png").size == (640, 480)
if not args.no_video:
    import cv2
    s = B.scenes("val")[0]
    idx = json.loads((B.FRAMES_DIR / s / "frame_indices.json").read_text())
    cap, i, want = cv2.VideoCapture(str(ROOT / "data/scannetpp/data" / s / "iphone/rgb.mkv")), -1, {0: 0, 17: idx[17]}
    for pos, target in want.items():
        while i < target:
            ok, bgr = cap.read()
            assert ok
            i += 1
        ours = np.asarray(Image.open(B.FRAMES_DIR / s / f"{pos:02d}.png"))
        ref = cv2.cvtColor(cv2.resize(bgr, (640, 480), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        assert np.array_equal(ours, ref), pos
fr = B.Frames()
s0 = B.scenes("train")[0]
for k in (0, 2, 4, 32):
    got = fr(s0, k)
    assert len(got) == k and all(np.array_equal(np.asarray(g), np.asarray(Image.open(B.FRAMES_DIR / s0 / f"{p:02d}.png")))
                                 for g, p in zip(got, V.positions(k) if k else []))
print("2. frames: 29 scenes x 32 PNGs 640 x 480, indices = 3D pipeline; k frames = positions(k)" +
      ("" if args.no_video else f"; positions 0 and 17 of {s} identical to an independent decode"))

# 3 epochs
steps = B.epoch_steps(37, 8, 3, 0)
assert len(steps) == 3 * math.ceil(37 / 8) and [len(i) for _, i in steps[:5]] == [8, 8, 8, 8, 5]
orders = [[i for e, ids in steps if e == ep for i in ids] for ep in range(3)]
assert all(sorted(o) == list(range(37)) for o in orders) and orders[0] != orders[1] != orders[2]
assert [e for e, _ in steps] == [0] * 5 + [1] * 5 + [2] * 5
assert B.epoch_steps(37, 8, 3, 0) == steps and B.epoch_steps(37, 8, 3, 1) != steps
print("3. epochs: each epoch a new permutation of all questions, ceil(n / accum) steps, seeded")

# 4 val score, stratified
rng = np.random.default_rng(0)
sc = {d["id"]: float(rng.random()) for d in val}
by = defaultdict(list)
for d in val:
    by[d["question_type"]].append(sc[d["id"]])
vs = B.val_score(val, sc)
assert all(abs(vs[t] - np.mean(v)) < 1e-12 for t, v in by.items()) and len(vs) == len(by) + 1
assert abs(vs["overall"] - np.mean([np.mean(v) for v in by.values()])) < 1e-12
sub = B.stratified(val, 100, 1)
cnt = Counter(d["question_type"] for d in sub)
assert len(sub) == 100 and len({d["id"] for d in sub}) == 100 and cnt["room_size_estimation"] == 5
assert max(cnt.values()) - min(v for t, v in cnt.items() if t != "room_size_estimation") <= 1
assert [d["id"] for d in B.stratified(val, 100, 1)] == [d["id"] for d in sub]
assert B.stratified(train[:3], 100, 0) and len(B.stratified(train[:3], 100, 0)) == 3
print(f"4. val score = independent per-type and overall means; stratified subset {dict(cnt)}")

if args.no_model:
    sys.exit(0)

# 5 training input
import torch  # noqa: E402

spec = importlib.util.spec_from_file_location("train_2d", ROOT / "scripts/train_2d.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
model, proc = T.load_model(MODEL, args.device)
frames = B.Frames()
for qt in sorted(per_type):
    d = next(x for x in train if x["question_type"] == qt)
    imgs = frames(d["scene_id"], args.frames)
    x, n = B.example(proc, d, imgs)
    e = V.model_inputs(proc, [V.messages(B.prompt(d), imgs)])
    assert torch.equal(x["input_ids"][0, :-n], e["input_ids"][0]) and x["input_ids"].shape[1] == e["input_ids"].shape[1] + n
    if args.frames:
        assert torch.equal(x["pixel_values"], e["pixel_values"]) and torch.equal(x["image_grid_thw"], e["image_grid_thw"])
    assert proc.tokenizer.decode(x["input_ids"][0, -n:]) == d["ground_truth"] + "<|im_end|>"
print(f"5. training input = evaluation input + answer + <|im_end|> for all 5 types ({args.frames} frames)")

# 6 LoRA
names = [k for k, p in model.named_parameters() if p.requires_grad]
n_layers = model.config.text_config.num_hidden_layers
kinds = Counter(k.split(".")[-4] + "." + k.split(".")[-3] for k in names)
assert all("lora_" in k and ".language_model.layers." in k for k in names) and len(names) == n_layers * 7 * 2
assert set(kinds) == {f"{a}.lora_{b}" for a in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
                                               "down_proj") for b in "AB"} and set(kinds.values()) == {n_layers}
visual = model.base_model.model.model.visual
assert not any(p.requires_grad for p in visual.parameters())
assert not any(isinstance(m, torch.nn.Dropout) and m.p > 0 for m in visual.modules())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"6. LoRA: {len(names)} trainable tensors = 7 linear layers x {n_layers} decoder layers x (A, B), "
      f"{n_train / 1e6:.1f} M parameters; vision encoder frozen, no dropout in it")

# 7 loss
d = next(x for x in train if x["question_type"] == "object_abs_distance")
imgs = frames(d["scene_id"], args.frames)
x, n = B.example(proc, d, imgs)
x = x.to(model.device)
model.eval()
with torch.no_grad():
    ours = B.answer_loss(model, x, n).item()
    labels = x["input_ids"].clone()
    labels[:, :-n] = -100
    ref = model(**x, labels=labels, use_cache=False).loss.item()
assert abs(ours - ref) < 2e-3 * max(1.0, ref), (ours, ref)
print(f"7. loss: answer_loss {ours:.4f} = masked cross-entropy over full logits {ref:.4f}")

# 8 gradients
model.train()
B.answer_loss(model, x, n).backward()
for k, p in model.named_parameters():
    if p.requires_grad:
        assert p.grad is not None and ("lora_A" in k or p.grad.abs().sum() > 0), k
    else:
        assert p.grad is None, k
model.zero_grad(set_to_none=True)
print("8. gradients: every lora_B non-zero (lora_A zero at start, B = 0), no frozen weight has a gradient")
if args.stop_after <= 8:
    sys.exit(0)

# 9 overfit one question
model.eval()
before = V.answer(model, proc, [V.messages(B.prompt(d), imgs)])[0]
assert before != d["ground_truth"], "pick a question the untrained model gets wrong"
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=2e-4, weight_decay=0.0)
losses = []
for _ in range(30):
    model.train()
    loss = B.answer_loss(model, x, n)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    opt.zero_grad(set_to_none=True)
    losses.append(loss.item())
model.eval()
with torch.no_grad():
    final = B.answer_loss(model, x, n).item()
after = V.answer(model, proc, [V.messages(B.prompt(d), imgs)])[0]
assert final < 0.05 and after == d["ground_truth"], (final, after)
print(f"9. overfit: loss {losses[0]:.3f} -> {final:.4f} in 30 steps; answer {before!r} -> {after!r} "
      f"(target {d['ground_truth']!r})")

# 10 adapter round trip
from peft import PeftModel  # noqa: E402
from transformers import Qwen3VLForConditionalGeneration  # noqa: E402

d2 = next(x for x in val if x["question_type"] == "object_size_estimation")   # a question it was not trained on
x2, n2 = B.example(proc, d2, frames(d2["scene_id"], args.frames))
x2 = x2.to(x["input_ids"].device)
with torch.no_grad():
    other = B.answer_loss(model, x2, n2).item()
with tempfile.TemporaryDirectory() as tmp:
    model.save_pretrained(tmp)
    del model, opt, params
    base = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype=torch.bfloat16).to(args.device)
    reloaded = PeftModel.from_pretrained(base, tmp).eval()
    with torch.no_grad():
        final2, other2 = B.answer_loss(reloaded, x, n).item(), B.answer_loss(reloaded, x2, n2).item()
    after2 = V.answer(reloaded, proc, [V.messages(B.prompt(d), imgs)])[0]
assert after2 == after and abs(final2 - final) < 1e-3 and abs(other2 - other) < 1e-3, (after2, final2, other, other2)
print(f"10. adapter: saved + loaded like vsibench_2d.py --adapter -> answer {after2!r}, loss on another question "
      f"{other2:.4f} (before saving {other:.4f})")
