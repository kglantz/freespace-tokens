"""Checks of the VSI-Bench 2D pipeline (src/volumetric_reasoning/vsibench.py, scripts/vsibench_2d.py).

  1. questions: the 5130 loaded questions equal test.jsonl field by field; types known; multiple-choice answers are
     one of the option letters; numeric answers positive; every video exists
  2. frames: identical pixels to lmms-eval's vsibench_multiimage loader; frame subsets nested and evenly spaced;
     contact sheets written for a visual check; frame sizes per dataset
  3. settings: prompts, pixel limits, system prompt, max new tokens equal lmms-eval's own config / defaults
  4. scoring: hand cases through the official scorer; per-task / overall and average / best over frames against an
     independent computation; missing or duplicate answers rejected
  5. model input: k frames -> k images and k vision blocks in the prompt, in frame order; blind -> no image;
     a --single batch has 32 rows of equal length, one image each
  6. determinism: the same question twice gives the same answer
  7. batching: a --single batch gives the same answers as the 32 frames one by one
Checks 1-4 need no model; 5 needs the processor; 6-7 the GPU.
Run on the GPU machine from the repo root (HF_HOME as for the runs):  python tests/test_vsibench.py [--no-gpu]
"""
import inspect
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning import vsibench as V  # noqa: E402

from lmms_eval.tasks.vsibench import utils as U  # noqa: E402
from lmms_eval.tasks.vsibench.multi_image_input import utils as MU  # noqa: E402

OUT = ROOT / "outputs/vsibench_check"
OUT.mkdir(parents=True, exist_ok=True)
VSI_DIR = Path(os.path.expanduser(os.getenv("HF_HOME", "~/.cache/huggingface/"))) / "vsibench"
TYPES = U.MCA_QUESTION_TYPES + U.NA_QUESTION_TYPES

# 1 questions
docs = V.load_questions()
ref = {r["id"]: r for r in map(json.loads, open(VSI_DIR / "test.jsonl"))}
assert set(ref) == {d["id"] for d in docs}
for d in docs:
    r = ref[d["id"]]
    for k in ("dataset", "scene_name", "question_type", "question", "ground_truth", "options"):
        assert (list(d[k]) if k == "options" and d[k] is not None else d[k]) == r[k], (d["id"], k)
    assert d["question_type"] in TYPES
    if d["question_type"] in U.MCA_QUESTION_TYPES:
        letters = [o.split(".")[0] for o in d["options"]]
        assert d["ground_truth"] in letters and letters == list("ABCD")[:len(letters)], d["id"]
    else:
        assert d["options"] is None and float(d["ground_truth"]) > 0, d["id"]
videos = sorted({U._vsibench_video_path(d) for d in docs})
assert all(os.path.exists(v) for v in videos)
types = Counter(d["question_type"] for d in docs)
print(f"1. questions: 5130 = test.jsonl field by field, {len(videos)} videos all present, {len(types)} types "
      f"({', '.join(f'{t} {n}' for t, n in sorted(types.items()))})")

# 2 frames
from PIL import Image  # noqa: E402

firsts = {}
for d in docs:
    firsts.setdefault(d["dataset"], d)
for ds, d in sorted(firsts.items()):
    ours = V.load_frames(U._vsibench_video_path(d))
    theirs = MU.vsibench_doc_to_visual_as_images(d, {"num_frames": 32})
    assert len(ours) == len(theirs) == 32
    assert all(np.array_equal(np.asarray(a), np.asarray(b)) for a, b in zip(ours, theirs)), ds
    w, h = ours[0].size
    sheet = Image.new("RGB", (8 * w // 4, 4 * h // 4))
    for i, im in enumerate(ours):
        sheet.paste(im.resize((w // 4, h // 4)), ((i % 8) * w // 4, (i // 8) * h // 4))
    sheet.save(OUT / f"frames_{ds}_{d['scene_name']}.jpg")
for k in (2, 4, 8, 16, 32):
    pos = V.positions(k)
    assert len(pos) == k and pos[0] == 0 and len(set(np.diff(pos))) <= 1 and max(pos) < 32
    if k < 32:
        assert set(pos) <= set(V.positions(2 * k))
assert V.positions(32) == list(range(32))
assert list(V.frame_indices(320)) == [int(x) for x in np.linspace(0, 319, 32)]
from lmms_eval.models.model_utils.load_video import import_decord  # noqa: E402

decord = import_decord()
sizes = defaultdict(Counter)
for v in videos:
    vr = decord.VideoReader(v)
    sizes[Path(v).parent.name][(vr[0].shape[1], vr[0].shape[0])] += 1
    assert len(vr) >= 32, v
print(f"2. frames: identical pixels to lmms-eval for {sorted(firsts)}; subsets nested; contact sheets in {OUT}; "
      f"frame sizes (w, h): {dict((k, dict(c)) for k, c in sizes.items())}")

# 3 settings
lines = [x for x in open(Path(U.__file__).parent / "multi_image_input/vsibench_multiimage.yaml") if "!function" not in x]
cfg = yaml.safe_load("".join(lines))["lmms_eval_specific_kwargs"]["default"]
assert {k: v for k, v in cfg.items() if k != "num_frames"} == V.PROMPT_KWARGS and cfg["num_frames"] == V.N_FRAMES
tmpl = yaml.safe_load("".join(x for x in open(Path(U.__file__).parent / "_default_template_yaml")
                              if "!function" not in x))
assert tmpl["generation_kwargs"]["max_new_tokens"] == V.MAX_NEW_TOKENS
assert tmpl["generation_kwargs"]["do_sample"] is False and tmpl["generation_kwargs"]["temperature"] == 0
from lmms_eval.models.simple.qwen3_vl import Qwen3_VL  # noqa: E402

sig = inspect.signature(Qwen3_VL.__init__).parameters
assert sig["min_pixels"].default == V.MIN_PIXELS and sig["max_pixels"].default == V.MAX_PIXELS
assert sig["system_prompt"].default == V.SYSTEM_PROMPT and sig["batch_size"].default == 1
examples = {}
for d in docs:
    examples.setdefault(d["question_type"], U.vsibench_doc_to_text(d, V.PROMPT_KWARGS))
(OUT / "prompts.txt").write_text("\n\n".join(f"### {t}\n{p}" for t, p in sorted(examples.items())))
print(f"3. settings: prompts, pixel limits ({V.MIN_PIXELS}..{V.MAX_PIXELS}), system prompt, max new tokens "
      f"{V.MAX_NEW_TOKENS}, greedy = lmms-eval; one prompt per type in {OUT / 'prompts.txt'}")

# 4 scoring
mca = next(d for d in docs if d["question_type"] == "object_rel_distance")
gt, other = mca["ground_truth"], next(x for x in "ABCD" if x != mca["ground_truth"])
opt = next(o for o in mca["options"] if o.startswith(gt + "."))
assert V.score_answer(mca, gt) == 1 and V.score_answer(mca, opt) == 1 and V.score_answer(mca, gt + ".") == 1
assert V.score_answer(mca, other) == 0 and V.score_answer(mca, "") == 0
na = next(d for d in docs if d["question_type"] == "object_abs_distance")
g = float(na["ground_truth"])


def mra(pred, target):   # independent: share of thresholds 0.50, 0.55, ..., 0.95 with relative error <= 1 - threshold
    return np.mean([abs(pred - target) / target <= 1 - t for t in np.arange(50, 100, 5) / 100])


assert V.score_answer(na, na["ground_truth"]) == 1 and V.score_answer(na, f"{g} meters") == 1
assert V.score_answer(na, "") == 0 and V.score_answer(na, "no idea") == 0
for f in (0.3, 0.83, 1.04, 1.27, 1.62, 2.5):   # MRA 0, .7, 1, .5, 0, 0 (no error exactly on a threshold)
    assert abs(V.score_answer(na, f"{g * f:.4f}") - mra(float(f"{g * f:.4f}"), g)) < 1e-9, f
cnt = next(d for d in docs if d["question_type"] == "object_counting")
assert V.score_answer(cnt, "two") == (1.0 if cnt["ground_truth"] == "2" else mra(2, float(cnt["ground_truth"])))

rng = np.random.default_rng(0)
frame_scores = {d["id"]: rng.random(32) for d in docs}
rows_single = [{"id": i, "score": float(s[f])} for i, s in frame_scores.items() for f in rng.permutation(32)]


def reference(per_q):     # independent per-task means, 3 relative-direction types averaged, overall = mean of 8 tasks
    by = defaultdict(list)
    for d in docs:
        by[d["question_type"]].append(per_q[d["id"]])
    m = {t: np.mean(v) for t, v in by.items()}
    tasks = {t: m[t] for t in m if not t.startswith("object_rel_direction")}
    tasks["dir"] = np.mean([m[f"object_rel_direction_{x}"] for x in ("easy", "medium", "hard")])
    assert len(tasks) == 8
    return tasks, np.mean(list(tasks.values()))


s = V.summarize(docs, rows_single, single=True)
for key, fn in (("average_frame", np.mean), ("best_frame", np.max)):
    tasks, overall = reference({i: fn(v) for i, v in frame_scores.items()})
    assert abs(s[key]["overall"] - overall) < 1e-9
    assert abs(s[key]["object_rel_direction_accuracy"] - tasks["dir"]) < 1e-9
    assert abs(s[key]["object_size_estimation_MRA:.5:.95:.05"] - tasks["object_size_estimation"]) < 1e-9
assert s["best_frame"]["overall"] > s["average_frame"]["overall"]
one = {d["id"]: float(frame_scores[d["id"]][0]) for d in docs}
s1 = V.summarize(docs, [{"id": i, "score": x} for i, x in one.items()], single=False)
assert abs(s1["score"]["overall"] - reference(one)[1]) < 1e-9 and len(s1["score"]) == 9
for bad in (rows_single[:-1], rows_single + rows_single[:1]):
    try:
        V.summarize(docs, bad, single=True)
        raise AssertionError("missing / duplicate answer not caught")
    except AssertionError as e:
        assert "missing or duplicate" in str(e)
print("4. scoring: hand cases (letters, 'B. x', numbers with units, words, empty) and MRA = independent formula; "
      "per-task, overall, average / best over frames = independent computation; missing / duplicate rows rejected")

if "--no-gpu" in sys.argv:
    sys.exit(0)

# 5 model input
import torch  # noqa: E402
from qwen_vl_utils import process_vision_info  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
proc = AutoProcessor.from_pretrained(MODEL, max_pixels=V.MAX_PIXELS, min_pixels=V.MIN_PIXELS)
tok = proc.tokenizer
VS, PAD = tok.convert_tokens_to_ids("<|vision_start|>"), tok.convert_tokens_to_ids("<|image_pad|>")
d = firsts["scannet"]
frames = V.load_frames(U._vsibench_video_path(d))
prompt = U.vsibench_doc_to_text(d, V.PROMPT_KWARGS)
for k in (2, 32):
    x = V.model_inputs(proc, [V.messages(prompt, [frames[i] for i in V.positions(k)])])
    ids = x["input_ids"][0]
    assert x["image_grid_thw"].shape[0] == k and int((ids == VS).sum()) == k
    assert int((ids == PAD).sum()) == int(x["image_grid_thw"].prod(-1).sum()) // 4
    text = tok.decode(ids)
    assert text.count(V.SYSTEM_PROMPT) == 1 and text.endswith(prompt + "<|im_end|>\n<|im_start|>assistant\n")
    assert text.index("<|vision_start|>") < text.index(V.PROMPT_KWARGS["pre_prompt"])
tokens_per_frame = int(x["image_grid_thw"][0].prod()) // 4
x = V.model_inputs(proc, [V.messages(prompt, [])])
assert x.get("pixel_values") is None and int((x["input_ids"][0] == VS).sum()) == 0
x = V.model_inputs(proc, [V.messages(prompt, [im]) for im in frames])
assert x["input_ids"].shape[0] == 32 and bool(x["attention_mask"].all()) and x["image_grid_thw"].shape[0] == 32
assert all(int((r == VS).sum()) == 1 for r in x["input_ids"])
got, _, _ = process_vision_info([V.messages(prompt, [frames[i] for i in V.positions(4)])], return_video_kwargs=True,
                                image_patch_size=16, return_video_metadata=True)
small = [np.asarray(im.resize((64, 48)), dtype=float) for im in frames]
for j, im in enumerate(got):     # each returned image is closest to the frame at its position
    diffs = [np.abs(np.asarray(im.resize((64, 48)), dtype=float) - s_).mean() for s_ in small]
    assert int(np.argmin(diffs)) == V.positions(4)[j]
print(f"5. model input: k = 2, 32 -> k images / vision blocks, image tokens = grid / 4 ({tokens_per_frame} per "
      f"{frames[0].size} frame), system prompt, images before text, frame order kept; blind no image; "
      f"single batch 32 x 1 image, no padding")

# 6, 7 model
assert torch.cuda.is_available()
model = Qwen3VLForConditionalGeneration.from_pretrained(MODEL, dtype="bfloat16", device_map="auto").eval()
torch.cuda.reset_peak_memory_stats()
a1 = V.answer(model, proc, [V.messages(prompt, frames)])
a2 = V.answer(model, proc, [V.messages(prompt, frames)])
assert a1 == a2, (a1, a2)
peak32 = torch.cuda.max_memory_allocated() / 1e9
print(f"6. determinism: 32-frame answer {a1[0]!r} twice (gt {d['ground_truth']!r}); peak GPU {peak32:.1f} GB")
same, total = 0, 0
for d in [x for x in docs if x["dataset"] == "scannet"][:3]:
    fr = V.load_frames(U._vsibench_video_path(d))
    pr = U.vsibench_doc_to_text(d, V.PROMPT_KWARGS)
    batched = V.answer(model, proc, [V.messages(pr, [im]) for im in fr])
    alone = [V.answer(model, proc, [V.messages(pr, [im])])[0] for im in fr]
    same += sum(a == b for a, b in zip(batched, alone))
    total += 32
    if batched != alone:
        print("   differences:", [(i, a, b) for i, (a, b) in enumerate(zip(batched, alone)) if a != b])
print(f"7. batching: {same}/{total} single-frame answers identical batched vs one by one; peak GPU "
      f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
