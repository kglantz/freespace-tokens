"""2D fine-tuning data (rungs B0-B3): ViCA questions on our ScanNet++ scenes, asked exactly like VSI-Bench.

Questions: data/qa/{train,val}.jsonl (ViCA-322K), the 5 scorable tasks, scenes in data/qa/excluded_scenes.json left
out (24 train / 5 val scenes). Each question becomes a VSI-Bench document (question_type, question, options,
ground_truth) so that prompt, model input and scoring are those of the VSI-Bench evaluation (vsibench.py):
  * numeric tasks: question and answer unchanged
  * relative distance: ViCA's inline options "A. x" ... become the options list, ViCA's own instruction line
    ("Please provide your answer by stating the letter followed by the full option.") is dropped, the answer is the
    letter only, as the VSI-Bench prompt asks ("Answer with the option's letter from the given choices directly.")
Frames: the 32 frames of the 3D pipeline, 640 x 480 (scripts/extract_frames_2d.py); k frames = vsibench.positions(k).
Training target: the answer followed by <|im_end|>; the loss covers only these tokens.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .vsibench import N_FRAMES, PROMPT_KWARGS, messages, positions

ROOT = Path(__file__).resolve().parents[2]
QA_DIR = ROOT / "data/qa"
FRAMES_DIR = ROOT / "outputs/frames_2d"
TYPE_MAP = {"object_count": "object_counting", "object_abs_distance": "object_abs_distance",
            "object_size_estimation": "object_size_estimation", "object_relative_distance": "object_rel_distance",
            "room_size": "room_size_estimation"}
VICA_MCA_LINE = "Please provide your answer by stating the letter followed by the full option."
END = "<|im_end|>"


def excluded() -> set[str]:
    return set(json.loads((QA_DIR / "excluded_scenes.json").read_text())["scenes"])


def to_doc(row: dict) -> dict:
    """A ViCA row as a VSI-Bench document."""
    qt = TYPE_MAP[row["task"]]
    doc = {"id": row["id"], "scene_id": row["scene_id"], "question_type": qt}
    if qt == "object_rel_distance":
        stem, *options, last = row["question"].split("\n")
        assert last == VICA_MCA_LINE and row["answer"] in options, row["id"]
        assert [o[:3] for o in options] == [f"{c}. " for c in "ABCD"[:len(options)]], row["id"]
        return doc | {"question": stem, "options": options, "ground_truth": row["answer"][0]}
    assert float(row["answer"]) > 0, row["id"]
    return doc | {"question": row["question"], "options": None, "ground_truth": row["answer"]}


def load_docs(split: str) -> list[dict]:
    rows = [json.loads(line) for line in open(QA_DIR / f"{split}.jsonl")]
    ex = excluded()
    return [to_doc(r) for r in rows if r["task"] in TYPE_MAP and r["scene_id"] not in ex]


def scenes(split: str) -> list[str]:
    return sorted({d["scene_id"] for d in load_docs(split)})


class Frames:
    """The 32 frames of a scene as PIL images, loaded once."""

    def __init__(self, frames_dir: Path = FRAMES_DIR):
        self.dir, self.cache = Path(frames_dir), {}

    def __call__(self, scene_id: str, k: int) -> list:
        from PIL import Image
        if scene_id not in self.cache:
            self.cache[scene_id] = [Image.open(self.dir / scene_id / f"{p:02d}.png").convert("RGB")
                                    for p in range(N_FRAMES)]
        return [self.cache[scene_id][p] for p in positions(k)] if k else []


def prompt(doc: dict) -> str:
    from lmms_eval.tasks.vsibench.utils import vsibench_doc_to_text
    return vsibench_doc_to_text(doc, PROMPT_KWARGS)


def example(processor, doc: dict, images: list):
    """Training input: the evaluation prompt (vsibench.model_inputs) followed by the answer and <|im_end|>.
    Returns (inputs, n_answer): the last n_answer tokens are the target."""
    from qwen_vl_utils import process_vision_info
    msgs = [messages(prompt(doc), images)]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)[0] + doc["ground_truth"] + END
    imgs, videos, video_kwargs = process_vision_info(msgs, return_video_kwargs=True, image_patch_size=16,
                                                     return_video_metadata=True)
    assert videos is None
    inputs = processor(text=[text], images=imgs, **video_kwargs, do_resize=False, return_tensors="pt")
    target = processor.tokenizer(doc["ground_truth"] + END, add_special_tokens=False)["input_ids"]
    assert inputs["input_ids"][0, -len(target):].tolist() == target, doc["id"]
    return inputs, len(target)


def answer_loss_parts(model, inputs, n_answer: int):
    """Mean cross-entropy over the last n_answer tokens, plus (content_loss, eos_loss) scalars.
    Logits only for the positions that predict them (logits_to_keep), so image tokens skip lm_head."""
    import torch.nn.functional as F
    out = model(**inputs, logits_to_keep=n_answer + 1, use_cache=False)
    logits = out.logits[:, :-1].float()          # position t predicts token t + 1
    target = inputs["input_ids"][:, -n_answer:]
    per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    total = per_tok.mean()
    content = per_tok[:-1].mean().item() if n_answer > 1 else total.item()
    eos = per_tok[-1].item()
    return total, content, eos


def answer_loss(model, inputs, n_answer: int):
    """Mean cross-entropy over the last n_answer tokens."""
    return answer_loss_parts(model, inputs, n_answer)[0]


def unstratified(docs: list[dict], n: int, seed: int) -> list[dict]:
    """n documents sampled uniformly without replacement (same task mix as docs; fixed by seed)."""
    if n <= 0 or n >= len(docs):
        return list(docs)
    idx = np.random.default_rng(seed).choice(len(docs), size=n, replace=False)
    return [docs[i] for i in sorted(idx.tolist())]


def epoch_steps(n: int, accum: int, epochs: int, seed: int) -> list[tuple[int, list[int]]]:
    """(epoch, example indices) per optimizer step: each epoch is a new random permutation of all n examples,
    cut into steps of `accum` examples (the last step of an epoch may be smaller)."""
    rng = np.random.default_rng(seed)
    steps = []
    for e in range(epochs):
        perm = rng.permutation(n).tolist()
        steps += [(e, perm[i:i + accum]) for i in range(0, n, accum)]
    return steps


def stratified(docs: list[dict], n: int, seed: int) -> list[dict]:
    """n documents, as evenly spread over the question types as their counts allow (fixed by seed)."""
    rng = np.random.default_rng(seed)
    by = defaultdict(list)
    for d in docs:
        by[d["question_type"]].append(d)
    pools = [list(rng.permutation(len(v))) for v in by.values()]
    groups, out = list(by.values()), []
    while len(out) < min(n, len(docs)):
        for g, pool in zip(groups, pools):
            if pool and len(out) < n:
                out.append(g[pool.pop()])
    return out


def val_score(docs: list[dict], scores: dict) -> dict[str, float]:
    """Mean score per question type and overall = mean over types (as VSI-Bench's overall)."""
    by = defaultdict(list)
    for d in docs:
        by[d["question_type"]].append(scores[d["id"]])
    out = {t: float(np.mean(v)) for t, v in sorted(by.items())}
    out["overall"] = float(np.mean(list(out.values())))
    return out
