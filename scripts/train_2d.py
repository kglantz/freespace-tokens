"""2D fine-tuning (rungs B0, B1, B3 and the blind control): Qwen3-VL-4B + LoRA on ViCA questions with video frames.

  B0     one question, trained on itself:   --train-ids ids.json --eval-on-train --grad-accum 1
  B1     one scene, trained on itself:      --train-scene <id> --max-questions 40 --eval-on-train --grad-accum 4
  B3     24 train scenes -> 5 val scenes:   (defaults)
  blind  the same without images:           --frames 0
Input, prompt and target: src/volumetric_reasoning/vica2d.py (the VSI-Bench evaluation prompt + the answer).
Model: LoRA (rank 16, alpha 32, dropout 0.05) on every linear layer of the language model (q, k, v, o, gate, up,
down); vision encoder, merger, embeddings and output layer frozen; bf16 weights, gradient checkpointing.
Optimisation: one question per forward pass, --grad-accum questions per optimizer step (each epoch a new permutation
of all questions), AdamW lr 2e-4, warmup 3 % + cosine, gradient norm clipped at 1.
Logged (log.jsonl): every step the train loss (mean over the step's questions), lr, grad norm, question ids;
val loss on a fixed stratified subset (--val-loss-n) at step 0, every --val-every steps and at the end of each epoch;
val score (greedy answers, official VSI-Bench scorer, mean over question types) at step 0 and at the end.
Outputs: log.jsonl, summary.json, predictions.json (start / end answers), adapter/ (final LoRA weights;
adapter_epoch<k>/ after each epoch with --epoch-adapters), curves via scripts/plot_2d.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volumetric_reasoning.vica2d import (END, Frames, answer_loss_parts, epoch_steps, example, load_docs, prompt,  # noqa: E402
                                         stratified, unstratified, val_score)
from volumetric_reasoning.vsibench import MAX_PIXELS, MIN_PIXELS, answer, messages, score_answer  # noqa: E402

LORA_TARGETS_MAP = {
    "all": r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
    "attn": r"model\.language_model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj",
}
LORA_TARGETS = LORA_TARGETS_MAP["all"]


def load_model(name: str, device: str, lora_r: int = 16, lora_alpha: int = 32,
               lora_dropout: float = 0.05, lora_targets: str = "all"):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    model = Qwen3VLForConditionalGeneration.from_pretrained(name, dtype=torch.bfloat16).to(device)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                             target_modules=LORA_TARGETS_MAP[lora_targets]))
    processor = AutoProcessor.from_pretrained(name, max_pixels=MAX_PIXELS, min_pixels=MIN_PIXELS)
    return model, processor


def eval_loss_detail(model, get_example, docs):
    model.eval()
    totals, contents, eoses = [], [], []
    by_task = defaultdict(list)
    with torch.no_grad():
        for d in docs:
            inputs, n = get_example(d)
            loss, content, eos = answer_loss_parts(model, {k: v.to(model.device) for k, v in inputs.items()}, n)
            v = loss.item()
            totals.append(v)
            contents.append(content)
            eoses.append(eos)
            by_task[d["question_type"]].append(v)
    return {
        "val_loss": float(np.mean(totals)),
        "val_loss_content": float(np.mean(contents)),
        "val_loss_eos": float(np.mean(eoses)),
        "val_loss_by_task": {t: float(np.mean(vs)) for t, vs in sorted(by_task.items())},
    }


def mean_loss(model, processor, docs, frames, k):
    return eval_loss_detail(model, lambda d: example(processor, d, frames(d["scene_id"], k)), docs)["val_loss"]


def score(model, processor, docs, frames, k):
    model.eval()
    preds, scores = {}, {}
    for d in docs:
        preds[d["id"]] = answer(model, processor, [messages(prompt(d), frames(d["scene_id"], k))])[0]
        scores[d["id"]] = score_answer(d, preds[d["id"]])
    return val_score(docs, scores), preds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--frames", type=int, default=32, choices=[0, 2, 4, 8, 16, 32], help="frames per question (0 = blind)")
    p.add_argument("--train-ids", type=Path, help="JSON list of training question ids (B0)")
    p.add_argument("--train-scene", help="train only on this scene's questions (B1b)")
    p.add_argument("--task", help="train only on this question_type (e.g. room_size_estimation for B1a)")
    p.add_argument("--max-questions", type=int, default=0, help="stratified subset of the training questions (B1b)")
    p.add_argument("--eval-on-train", action="store_true", help="val loss / score on the training questions (B0, B1)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup", type=float, default=0.03, help="fraction of the optimizer steps (0 = no warmup)")
    p.add_argument("--schedule", default="cosine", choices=["cosine", "constant"])
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default="all", choices=["all", "attn"])
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--val-loss-n", type=int, default=100)
    p.add_argument("--val-sampling", default="unstratified", choices=["unstratified", "stratified", "all"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epoch-adapters", action="store_true", help="also save the LoRA weights after every epoch")
    p.add_argument("--save-best", action="store_true", help="save adapter_best/ whenever val_loss improves")
    p.add_argument("--save-every", type=int, default=0, help="also save adapter_step<k>/ every k steps")
    p.add_argument("--skip-start-score", action="store_true", help="skip greedy val_score at step 0")
    p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--device", default="cuda", choices=["cuda", "mps"])
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no usable CUDA GPU; refusing to fall back")
    torch.manual_seed(args.seed)

    train = load_docs("train")
    if args.train_ids:
        keep = set(json.loads(args.train_ids.read_text()))
        train = [d for d in train if d["id"] in keep]
        assert len(train) == len(keep), "unknown ids"
    if args.train_scene:
        train = [d for d in train if d["scene_id"] == args.train_scene]
    if args.task:
        train = [d for d in train if d["question_type"] == args.task]
    if args.max_questions:
        train = stratified(train, args.max_questions, args.seed)
    assert train, "no training questions"
    evals = train if args.eval_on_train else load_docs("val")
    if args.val_sampling == "all" or args.eval_on_train:
        loss_docs = list(evals) if args.val_sampling == "all" else unstratified(evals, args.val_loss_n, args.seed + 1)
    elif args.val_sampling == "stratified":
        loss_docs = stratified(evals, args.val_loss_n, args.seed + 1)
    else:
        loss_docs = unstratified(evals, args.val_loss_n, args.seed + 1)
    steps = epoch_steps(len(train), args.grad_accum, args.epochs, args.seed)

    frames = Frames()
    model, processor = load_model(args.model, args.device, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                                  lora_dropout=args.lora_dropout, lora_targets=args.lora_targets)
    params = [q for q in model.parameters() if q.requires_grad]
    n_params = sum(q.numel() for q in params)
    n_target_tokens = sum(len(processor.tokenizer(d["ground_truth"] + END, add_special_tokens=False)["input_ids"])
                          for d in train)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(1, round(args.warmup * len(steps))) if args.warmup > 0 else 0

    def lr_factor(s: int) -> float:
        if warmup > 0 and s < warmup:
            return (s + 1) / warmup
        if args.schedule == "constant":
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, len(steps) - warmup)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    args.output.mkdir(parents=True, exist_ok=True)
    log = open(args.output / "log.jsonl", "w")

    def write(row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in row.items() if k != "ids"}), flush=True)

    print(f"{len(train)} training questions ({n_target_tokens} target tokens), {len(evals)} eval ({len(loss_docs)} for "
          f"loss, {args.val_sampling}), {len(steps)} steps, frames {args.frames}, "
          f"LoRA {args.lora_targets} r={args.lora_r} alpha={args.lora_alpha} drop={args.lora_dropout} "
          f"({n_params / 1e6:.2f}M params), lr={args.lr} ({args.schedule})", flush=True)
    ex_cache, scene_img_cache = {}, {}
    cache_verified = [False]

    def get_example(d):
        key = d["id"]
        if key not in ex_cache:
            sc = d["scene_id"]
            if args.frames > 0 and hasattr(processor, "_process_images"):
                from transformers.feature_extraction_utils import BatchFeature
                if sc not in scene_img_cache:
                    from qwen_vl_utils import process_vision_info
                    msgs0 = [messages(prompt(d), frames(sc, args.frames))]
                    imgs, videos, video_kwargs = process_vision_info(
                        msgs0, return_video_kwargs=True, image_patch_size=16, return_video_metadata=True
                    )
                    assert videos is None
                    p_imgs, reps = processor._process_images(imgs, do_resize=False)
                    p_imgs = {k: torch.as_tensor(v) for k, v in p_imgs.items()}
                    scene_img_cache[sc] = (p_imgs, reps)
                p_imgs, reps = scene_img_cache[sc]
                msgs = [messages(prompt(d), [None] * args.frames)]
                text = (processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)[0]
                        + d["ground_truth"] + END)
                t_exp, _ = processor.get_text_with_replacements([text], reps, [], [])
                text_inp = processor.tokenizer(t_exp, return_tensors="pt")
                if hasattr(processor, "create_mm_token_type_ids"):
                    text_inp["mm_token_type_ids"] = torch.tensor(
                        processor.create_mm_token_type_ids(text_inp["input_ids"].tolist())
                    )
                inp = BatchFeature({**text_inp, **p_imgs})
                target = processor.tokenizer(d["ground_truth"] + END, add_special_tokens=False)["input_ids"]
                assert inp["input_ids"][0, -len(target):].tolist() == target, d["id"]
                if not cache_verified[0]:
                    ref_inp, ref_n = example(processor, d, frames(sc, args.frames))
                    assert len(target) == ref_n and set(inp.keys()) == set(ref_inp.keys()), (
                        set(inp.keys()), set(ref_inp.keys())
                    )
                    for k in ref_inp:
                        assert torch.equal(inp[k], ref_inp[k]), f"scene cache mismatch on {k}"
                    cache_verified[0] = True
                ex_cache[key] = (inp, len(target))
            else:
                ex_cache[key] = example(processor, d, frames(sc, args.frames))
        return ex_cache[key]

    t0 = time.time()
    score0, preds0 = (None, None) if args.skip_start_score else score(model, processor, evals, frames, args.frames)
    val0 = eval_loss_detail(model, get_example, loss_docs)
    best_val, best_step = val0["val_loss"], 0
    row0 = {"step": 0, **val0}
    if score0 is not None:
        row0["val_score"] = score0
    write(row0)
    for s, (epoch, idx) in enumerate(steps, 1):
        model.train()
        losses, contents, eoses = [], [], []
        for i in idx:
            inputs, n = get_example(train[i])
            loss, content, eos = answer_loss_parts(model, {k: v.to(model.device) for k, v in inputs.items()}, n)
            (loss / len(idx)).backward()
            losses.append(loss.item())
            contents.append(content)
            eoses.append(eos)
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        lr = opt.param_groups[0]["lr"]           # the learning rate of this step
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        row = {"step": s, "epoch": epoch, "train_loss": float(np.mean(losses)),
               "train_loss_content": float(np.mean(contents)), "train_loss_eos": float(np.mean(eoses)),
               "lr": lr, "grad_norm": grad_norm, "seconds": round(time.time() - t0),
               "ids": [train[i]["id"] for i in idx]}
        epoch_end = s == len(steps) or steps[s][0] != epoch
        full_batch_overfit = args.eval_on_train and args.grad_accum >= len(train) and args.lora_dropout == 0.0
        do_val = (s % args.val_every == 0) or (s == len(steps)) or (epoch_end and not full_batch_overfit)
        if do_val:
            vd = eval_loss_detail(model, get_example, loss_docs)
            row.update(vd)
            if vd["val_loss"] < best_val:
                best_val, best_step = vd["val_loss"], s
                if args.save_best:
                    model.save_pretrained(args.output / "adapter_best")
        write(row)
        if args.save_every and s % args.save_every == 0:
            model.save_pretrained(args.output / f"adapter_step{s}")
        if epoch_end and args.epoch_adapters:
            model.save_pretrained(args.output / f"adapter_epoch{epoch + 1}")
    model.save_pretrained(args.output / "adapter")
    score1, preds1 = score(model, processor, evals, frames, args.frames)
    write({"step": len(steps), "val_score": score1})
    (args.output / "predictions.json").write_text(json.dumps({"start": preds0, "end": preds1}))
    summary = {"val_score_start": score0, "val_score_end": score1, "best_val_loss": best_val, "best_step": best_step,
               "n_train": len(train), "n_target_tokens": n_target_tokens, "n_params": n_params,
               "n_eval": len(evals), "steps": len(steps), "frames": args.frames, "seconds": round(time.time() - t0),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if args.device == "cuda" else None,
               "args": {k: str(v) for k, v in vars(args).items()}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
