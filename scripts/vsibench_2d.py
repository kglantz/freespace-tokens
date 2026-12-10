"""2D baseline on VSI-Bench (rungs A0-A2): Qwen3-VL-4B answers each question from video frames given as images.

  A0  --frames 32   standard setting (same as lmms-eval task vsibench_multiimage with model qwen3_vl)
      --frames 0    blind floor: the same prompt, no image
  A1  --single      each of the 32 frames alone (32 answers per question): average over frames and best frame
  A2  --frames K    K = 2, 4, 8, 16: every (32/K)-th of the 32 frames (nested sets)
Pipeline and scoring: src/volumetric_reasoning/vsibench.py (lmms-eval's code, imported where possible).
Batching: --frames: one question per forward pass (lmms-eval default batch size 1). --single: the 32 frames of one
question in one batch; same video and prompt, so all have the same length and nothing is padded (asserted).

Usage (GPU; HF_HOME holds vsibench/<dataset>/<scene>.mp4 as lmms-eval expects):
    python scripts/vsibench_2d.py --frames 32 --output runs_2d/a0_k32
Outputs: predictions.jsonl (one row per answer, written per question; a rerun skips questions already there),
summary.json (per-task scores + overall; for --single the average over frames and the best frame).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volumetric_reasoning.vsibench import (MAX_PIXELS, MIN_PIXELS, PROMPT_KWARGS, answer, load_frames,  # noqa: E402
                                           load_questions, messages, positions, score_answer, summarize)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--frames", type=int, choices=[0, 2, 4, 8, 16, 32], help="frames per question (0 = blind)")
    mode.add_argument("--single", action="store_true", help="each of the 32 frames alone")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ids", type=Path, help="JSON list of question ids (for checks); default: all 5130")
    p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--adapter", type=Path, help="LoRA weights of a train_2d.py run (default: the untrained model)")
    p.add_argument("--shard", help="optional video shard i/n (e.g. 0/2) for parallel multi-GPU evaluation")
    args = p.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from lmms_eval.tasks.vsibench.utils import _vsibench_video_path, vsibench_doc_to_text
    if not torch.cuda.is_available():
        raise SystemExit("no usable CUDA GPU; refusing to run on CPU")

    docs = load_questions()
    if args.ids:
        keep = set(json.loads(args.ids.read_text()))
        docs = [d for d in docs if d["id"] in keep]
        assert len(docs) == len(keep), "unknown ids"
    args.output.mkdir(parents=True, exist_ok=True)
    pred_path = args.output / "predictions.jsonl"
    done = {json.loads(line)["id"] for line in open(pred_path)} if pred_path.exists() else set()

    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype="bfloat16", device_map="auto").eval()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).eval()
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS)  # as lmms-eval
    by_video = defaultdict(list)
    for d in docs:
        by_video[_vsibench_video_path(d)].append(d)
    video_items = sorted(by_video.items())
    if args.shard:
        si, sn = (int(x) for x in args.shard.split("/"))
        assert 0 <= si < sn, args.shard
        video_items = video_items[si::sn]
        docs = [d for _, vdocs in video_items for d in vdocs]

    t0, n_new = time.time(), 0
    with open(pred_path, "a") as f:
        for v, (video, vdocs) in enumerate(video_items):
            todo = [d for d in vdocs if d["id"] not in done]
            if not todo:
                continue
            frames = load_frames(video) if args.frames != 0 else []
            for d in todo:
                prompt = vsibench_doc_to_text(d, PROMPT_KWARGS)
                if args.single:
                    preds = answer(model, processor, [messages(prompt, [im]) for im in frames])
                    rows = [{"id": d["id"], "frame": i, "prediction": a} for i, a in enumerate(preds)]
                else:
                    images = [frames[i] for i in positions(args.frames)] if args.frames else []
                    rows = [{"id": d["id"], "frame": None,
                             "prediction": answer(model, processor, [messages(prompt, images)])[0]}]
                for r in rows:
                    r.update(question_type=d["question_type"], score=score_answer(d, r["prediction"]))
                    f.write(json.dumps(r) + "\n")
                f.flush()
                n_new += 1
            print(f"video {v + 1}/{len(video_items)}: {n_new} questions answered, {time.time() - t0:.0f} s", flush=True)

    summary = summarize(docs, [json.loads(line) for line in open(pred_path)], args.single)
    summary.update(mode="single" if args.single else f"frames={args.frames}", n_questions=len(docs),
                   adapter=str(args.adapter) if args.adapter else None,
                   model=args.model, model_revision=Path(snapshot_download(args.model, local_files_only=True)).name,
                   seconds_this_run=round(time.time() - t0),
                   peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
