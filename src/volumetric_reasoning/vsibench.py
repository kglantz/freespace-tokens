"""2D baseline on VSI-Bench: Qwen3-VL answers each question from video frames given as images.

Everything except the choice of frames follows lmms-eval (commit 9134731) and is imported from it where possible:
  questions   datasets.load_dataset("nyu-visionx/VSI-Bench", "full", split="test")  (5130)
  frames      decord, indices np.linspace(0, n - 1, 32, dtype=int)  (task vsibench_multiimage)
  prompt      lmms_eval.tasks.vsibench.utils.vsibench_doc_to_text with the vsibench_multiimage prompts
  input       system prompt, then the images, then the text; qwen_vl_utils.process_vision_info resizes each image
              (min / max pixels 256 / 2048 x 32 x 32, patch 16); processor(do_resize=False)  (models/simple/qwen3_vl.py)
  decoding    greedy, at most 16 new tokens, eos = tokenizer.eos_token_id
  scoring     lmms_eval vsibench_process_results (one answer) and _compute_all_subscores (per task, overall)
Our only additions: subsets of the 32 frames (positions), one frame alone, or no frame (blind).
"""
from __future__ import annotations

import numpy as np

N_FRAMES = 32
MIN_PIXELS, MAX_PIXELS = 256 * 32 * 32, 2048 * 32 * 32     # lmms-eval qwen3_vl defaults
SYSTEM_PROMPT = "You are a helpful assistant."              # lmms-eval qwen3_vl default
PROMPT_KWARGS = {                                           # vsibench_multiimage.yaml, lmms_eval_specific_kwargs.default
    "pre_prompt": "These are frames of a video.",
    "mca_post_prompt": "Answer with the option's letter from the given choices directly.",
    "na_post_prompt": "Please answer the question using a single word or phrase.",
}
MAX_NEW_TOKENS = 16                                         # vsibench _default_template_yaml
MCA_METRIC, NA_METRIC = "accuracy", "MRA:.5:.95:.05"


def load_questions() -> list[dict]:
    import datasets
    docs = list(datasets.load_dataset("nyu-visionx/VSI-Bench", "full", split="test"))
    assert len(docs) == 5130 and len({d["id"] for d in docs}) == 5130, len(docs)
    return docs


def frame_indices(n_video_frames: int) -> np.ndarray:
    """Indices of the 32 frames of a video with n_video_frames frames (as lmms-eval vsibench_multiimage)."""
    assert n_video_frames >= N_FRAMES, n_video_frames
    return np.linspace(0, n_video_frames - 1, N_FRAMES, dtype=int)


def positions(k: int) -> list[int]:
    """Which of the 32 frames (0..31) are used with k frames: every (32/k)-th, so smaller sets lie in larger ones."""
    assert k in (2, 4, 8, 16, 32), k
    return list(range(0, N_FRAMES, N_FRAMES // k))


def load_frames(video_path) -> list:
    """The 32 frames of a video as PIL images (RGB, original size)."""
    from PIL import Image

    from lmms_eval.models.model_utils.load_video import import_decord   # decord imported late, as lmms-eval does
    decord = import_decord()
    vr = decord.VideoReader(str(video_path), ctx=decord.cpu(0))
    return [Image.fromarray(f) for f in vr.get_batch(frame_indices(len(vr))).asnumpy()]


def messages(prompt: str, images: list) -> list[dict]:
    """Chat messages as lmms-eval qwen3_vl builds them: system prompt, user turn with the images then the text."""
    content = [{"type": "image", "image": im, "max_pixels": MAX_PIXELS, "min_pixels": MIN_PIXELS} for im in images]
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content + [{"type": "text", "text": prompt}]}]


def model_inputs(processor, batch: list[list[dict]]):
    """Tokenized inputs for a batch of message lists (lmms-eval qwen3_vl._preprocess_chunk, images only)."""
    from qwen_vl_utils import process_vision_info
    texts = processor.apply_chat_template(batch, tokenize=False, add_generation_prompt=True)
    images, videos, video_kwargs = process_vision_info(batch, return_video_kwargs=True, image_patch_size=16,
                                                       return_video_metadata=True)
    assert videos is None
    return processor(text=texts, images=images, **video_kwargs, do_resize=False, padding=True, padding_side="left",
                     return_tensors="pt")


def answer(model, processor, batch: list[list[dict]]) -> list[str]:
    """Greedy answers for a batch of message lists. All prompts in a batch must have the same length (no padding)."""
    import torch
    inputs = model_inputs(processor, batch).to(model.device)
    assert bool(inputs["attention_mask"].all()), "prompts of different length in one batch"
    tok = processor.tokenizer
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False, num_beams=1,
                             eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True)
    texts = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                                   clean_up_tokenization_spaces=False)
    eot = tok.decode(tok.eos_token_id)
    return [t.split(eot)[0] for t in texts]


def score_answer(doc: dict, prediction: str) -> float:
    """Official score of one answer: accuracy (multiple choice) or MRA (numbers)."""
    from lmms_eval.tasks.vsibench.utils import MCA_QUESTION_TYPES, vsibench_process_results
    d = dict(doc)
    vsibench_process_results(d, [prediction])
    return float(d[MCA_METRIC if doc["question_type"] in MCA_QUESTION_TYPES else NA_METRIC])


def task_scores(docs: list[dict], scores: dict) -> dict[str, float]:
    """Official per-task scores and overall (the 3 relative-direction types averaged into one task) from one score
    per question id."""
    from lmms_eval.tasks.vsibench.utils import MCA_QUESTION_TYPES, _compute_all_subscores
    records = [{"question_type": d["question_type"],
                MCA_METRIC if d["question_type"] in MCA_QUESTION_TYPES else NA_METRIC: scores[d["id"]]} for d in docs]
    return {k: float(v) for k, v in _compute_all_subscores(records).items()}


def summarize(docs: list[dict], rows: list[dict], single: bool) -> dict:
    """Per-task scores from prediction rows (id, score). single: 32 rows per question -> the average over frames and
    the best frame; otherwise exactly one row per question."""
    ids = {d["id"] for d in docs}
    per_q = {}
    for r in rows:
        if r["id"] in ids:
            per_q.setdefault(r["id"], []).append(r["score"])
    n = N_FRAMES if single else 1
    assert set(per_q) == ids and all(len(s) == n for s in per_q.values()), "missing or duplicate answers"
    if single:
        return {"average_frame": task_scores(docs, {i: float(np.mean(s)) for i, s in per_q.items()}),
                "best_frame": task_scores(docs, {i: max(s) for i, s in per_q.items()})}
    return {"score": task_scores(docs, {i: s[0] for i, s in per_q.items()})}
