"""MindCube Direct Raw-QA dataset, prompt, and official scorer for 2D pipeline verification.

Matches mll-lab-nu/MindCube (arXiv:2506.21458, ICLR 2026) verbatim:
  * Splits: data/mindcube/data/raw/MindCube_train.jsonl (10,000 train) and MindCube_tinybench.jsonl (1,050 eval)
  * Prompt: RawQATemplate from src/prompt_generation/templates.py
  * Target: "<answer>{option_text}</answer>" + "<|im_end|>" (answer-only cross-entropy loss)
  * Pixel budgets: train min_pixels=784, max_pixels=90000 (experiments/sft/config_raw_qa.sh);
                   eval  min_pixels=784, max_pixels=480*480=230400 (src/inference/utils.py ConfigManager)
  * Scorer: extract_answer from src/evaluation/core/extractors.py and micro-average accuracy excluding
            'translation' from src/evaluation/core/base_metrics.py (BasicEvaluator).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from .vsibench import SYSTEM_PROMPT

ROOT = Path(__file__).resolve().parents[2]
MINDCUBE_DIR = ROOT / "data/mindcube/data"
END = "<|im_end|>"

TRAIN_MIN_PIXELS, TRAIN_MAX_PIXELS = 784, 90_000
EVAL_MIN_PIXELS, EVAL_MAX_PIXELS = 784, 480 * 480
EVAL_MAX_NEW_TOKENS = 64

# Verbatim from mll-lab-nu/MindCube src/prompt_generation/templates.py
QUESTION_HEADER = "[Question]\n"
RAW_QA_BACKGROUND_INSTRUCTION = """[Task]
Your task is to analyze the spatial arrangement of objects in the scene by examining the provided images, which show the scene from different viewpoints.
[Answer Instruction]
You only need to provide *ONE* correct answer selecting from the options listed below. For example, if you think the correct answer is 'A. Above' from 'A. Above B. Under C. Front D. Behind', your response should **only** be '<answer>A. Above</answer>'.
"""

INCLUDED_SETTINGS = {"around", "rotation", "among", "other"}  # translation excluded in base_metrics.py


def get_setting(item_id: str) -> str:
    """Setting extracted from item id (verbatim get_setting_from_id in MindCube extractors.py)."""
    if not item_id:
        return "other"
    low = item_id.lower()
    for setting in ("around", "rotation", "translation", "among"):
        if setting in low:
            return setting
    return "other"


def extract_option_text(question: str, answer_key: str) -> str:
    """Verbatim PromptTemplate._extract_answer_text from MindCube templates.py."""
    matches = re.findall(r"([A-Z]\.\s+.*?)(?=[A-Z]\.|$)", question)
    for match in matches:
        if match.strip().startswith(answer_key + "."):
            return match.strip()
    raise ValueError(f"Answer key {answer_key!r} not found in question: {question!r}")


def format_raw_qa_prompt(question: str) -> str:
    """Verbatim RawQATemplate.generate_prompt from MindCube templates.py."""
    return "\n".join([RAW_QA_BACKGROUND_INSTRUCTION, QUESTION_HEADER + question])


def format_raw_qa_target(question: str, gt_answer: str) -> str:
    """Verbatim RawQATemplate.generate_output from MindCube templates.py."""
    return f"<answer>{extract_option_text(question, gt_answer)}</answer>"


def to_doc(row: dict) -> dict:
    gt_letter = row["gt_answer"].strip()
    assert gt_letter in "ABCDE" and len(gt_letter) == 1, (row["id"], gt_letter)
    return {
        "id": row["id"],
        "scene_id": str(tuple(row["images"])),
        "images": list(row["images"]),
        "question_type": get_setting(row["id"]),
        "question": row["question"],
        "gt_letter": gt_letter,
        "ground_truth": format_raw_qa_target(row["question"], gt_letter),
    }


def load_docs(split: str, data_dir: Path = MINDCUBE_DIR) -> list[dict]:
    """Load MindCube split: 'train' -> MindCube_train.jsonl (10,000), 'val' -> MindCube_tinybench.jsonl (1,050)."""
    fname = {"train": "MindCube_train.jsonl", "val": "MindCube_tinybench.jsonl"}[split]
    rows = [json.loads(line) for line in open(Path(data_dir) / "raw" / fname)]
    return [to_doc(r) for r in rows]


def prompt(doc: dict) -> str:
    return format_raw_qa_prompt(doc["question"])


class MindCubeImages:
    """Loads MindCube images and caches resized PIL images per (rel_path, min_pixels, max_pixels, patch_size).

    Caching resized RGB uint8 images keeps RAM tiny (~700 MB for all 3,213 unique MindCube images) while avoiding
    repeated JPEG decoding and bicubic resampling across 3 epochs.
    """

    def __init__(self, data_dir: Path = MINDCUBE_DIR):
        self.dir = Path(data_dir)
        self.cache: dict[tuple[str, int, int, int], object] = {}

    def get(self, rel_paths: list[str], min_pixels: int, max_pixels: int, patch_size: int) -> list:
        from PIL import Image
        from qwen_vl_utils import fetch_image

        out = []
        for p in rel_paths:
            key = (p, min_pixels, max_pixels, patch_size)
            if key not in self.cache:
                im = Image.open(self.dir / p).convert("RGB")
                self.cache[key] = fetch_image(
                    {"image": im, "min_pixels": min_pixels, "max_pixels": max_pixels},
                    image_patch_size=patch_size,
                )
            out.append(self.cache[key])
        return out


def messages(prompt_text: str, images: list, min_pixels: int, max_pixels: int) -> list[dict]:
    """Chat messages matching MindCube's Qwen2.5-VL template: default system prompt, images in order, then text."""
    content = [{"type": "image", "image": im, "min_pixels": min_pixels, "max_pixels": max_pixels} for im in images]
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content + [{"type": "text", "text": prompt_text}]}]


def _patch_size(processor) -> int:
    return int(getattr(getattr(processor, "image_processor", None), "patch_size", 14))


def example(processor, doc: dict, images: list, min_pixels: int = TRAIN_MIN_PIXELS,
            max_pixels: int = TRAIN_MAX_PIXELS, already_resized: bool = False):
    """Training input: chat prompt + '<answer>...</answer><|im_end|>'; returns (inputs, n_answer)."""
    from qwen_vl_utils import process_vision_info

    msgs = [messages(prompt(doc), images, min_pixels, max_pixels)]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)[0] + doc["ground_truth"] + END
    if already_resized:
        imgs = images if images else None
        inputs = processor(text=[text], images=imgs, do_resize=False, return_tensors="pt")
    else:
        imgs, videos, video_kwargs = process_vision_info(
            msgs, return_video_kwargs=True, image_patch_size=_patch_size(processor), return_video_metadata=True
        )
        assert videos is None
        inputs = processor(text=[text], images=imgs, **video_kwargs, do_resize=False, return_tensors="pt")
    target = processor.tokenizer(doc["ground_truth"] + END, add_special_tokens=False)["input_ids"]
    assert inputs["input_ids"][0, -len(target):].tolist() == target, doc["id"]
    return inputs, len(target)


def answer(model, processor, doc: dict, images: list, min_pixels: int = EVAL_MIN_PIXELS,
           max_pixels: int = EVAL_MAX_PIXELS, max_new_tokens: int = EVAL_MAX_NEW_TOKENS,
           already_resized: bool = False) -> str:
    """Greedy answer for one MindCube example (matches MindCube qwen_engine.py do_sample=False)."""
    import torch
    from qwen_vl_utils import process_vision_info

    msgs = [messages(prompt(doc), images, min_pixels, max_pixels)]
    texts = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    if already_resized:
        imgs = images if images else None
        inputs = processor(text=texts, images=imgs, do_resize=False, return_tensors="pt").to(model.device)
    else:
        imgs, videos, video_kwargs = process_vision_info(
            msgs, return_video_kwargs=True, image_patch_size=_patch_size(processor), return_video_metadata=True
        )
        assert videos is None
        inputs = processor(text=texts, images=imgs, **video_kwargs, do_resize=False, return_tensors="pt").to(model.device)
    tok = processor.tokenizer
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
    text = processor.batch_decode(
        out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]
    eot = tok.decode(tok.eos_token_id)
    return re.sub(r"\s+", " ", text.split(eot)[0].strip())


def extract_answer(text: str) -> str | None:
    """Verbatim extract_answer from mll-lab-nu/MindCube src/evaluation/core/extractors.py."""
    if not text:
        return None

    simple_pattern_matches = list(re.finditer(r"([A-E])\.", text))
    if simple_pattern_matches:
        return simple_pattern_matches[-1].group(1)

    answer_section_match = re.search(r"<Answer>(.*?)(?:<|$)", text, re.DOTALL)
    if answer_section_match:
        answer_section = answer_section_match.group(1)
        for pattern in [
            r"[Mm]y answer is ([A-E])",
            r"[Mm]y answer is ([A-E])\.",
            r"[Tt]he answer is ([A-E])",
            r"(?:Answer: )?([A-E])\.",
            r"\b([A-E])\b",
        ]:
            matches = list(re.finditer(pattern, answer_section))
            if matches:
                return matches[-1].group(1)

    patterns = [
        r'(?:Answer: )?([A-E])\. [A-Za-z0-9 \-\(\)\'",]+(?=(?:\n|$|\.|"))',
        r'(?:Answer: )?([A-E])\. [A-Za-z0-9 \-\(\)\'"]+',
        r"(?:^|\n)(?:Answer: )?([A-E])(?:\.|$|\s)",
        r'[\*\"]([A-E])[\*\"]',
        r"\bAnswer:?\s*([A-E])\b",
        r"[Mm]y answer is ([A-E])",
        r"[Mm]y answer is ([A-E])\.",
        r"answer is ([A-E])",
    ]
    for pattern in patterns:
        matches = list(re.finditer(pattern, text))
        if matches:
            return matches[-1].group(1)

    lines = text.split("\n")
    line_matches = []
    for i, line in enumerate(lines):
        match = re.search(r'([A-E])\. [A-Za-z0-9 \-\(\)\'",]+', line)
        if match:
            line_matches.append((i, match.group(1)))
    if line_matches:
        return line_matches[-1][1]

    for i in reversed(range(len(lines))):
        match = re.search(r"\b([A-E])\b", lines[i])
        if match:
            return match.group(1)

    return None


def score_answer(doc: dict, prediction: str) -> float:
    extracted = extract_answer(prediction)
    return 1.0 if (extracted is not None and extracted == doc["gt_letter"]) else 0.0


def val_score(docs: list[dict], scores: dict[str, float]) -> dict[str, float]:
    """Per-setting accuracy and overall micro-average (excluding 'translation', matching MindCube BasicEvaluator)."""
    by = defaultdict(list)
    included = []
    for d in docs:
        s = float(scores[d["id"]])
        by[d["question_type"]].append(s)
        if d["question_type"] in INCLUDED_SETTINGS:
            included.append(s)
    out = {t: float(np.mean(v)) for t, v in sorted(by.items())}
    out["overall"] = float(np.mean(included)) if included else 0.0
    return out
