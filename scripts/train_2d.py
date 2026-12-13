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
import contextlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volumetric_reasoning import mindcube2d as MC  # noqa: E402
from volumetric_reasoning import vica2d_cached as V2C  # noqa: E402
from volumetric_reasoning import vica3d as V3  # noqa: E402
from volumetric_reasoning.vica2d import (END, Frames, answer_loss_parts, epoch_steps, example, load_docs, prompt,  # noqa: E402
                                         stratified, unstratified, val_score)
from volumetric_reasoning.vsibench import MAX_PIXELS, MIN_PIXELS, answer, messages, score_answer  # noqa: E402

LORA_TARGETS_MAP = {
    "all": r"model\.language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)",
    "attn": r"model\.language_model\.layers\.\d+\.self_attn\.(q|k|v|o)_proj",
}
LORA_TARGETS = LORA_TARGETS_MAP["all"]


def load_model(name: str, device: str, lora_r: int = 16, lora_alpha: int = 32,
               lora_dropout: float = 0.05, lora_targets: str = "all", full_ft: bool = False,
               min_pixels: int = MIN_PIXELS, max_pixels: int = MAX_PIXELS, grad_ckpt: bool = True):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    dtype = torch.float32 if full_ft else torch.bfloat16
    model = AutoModelForImageTextToText.from_pretrained(name, dtype=dtype).to(device)
    if grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if not full_ft:
        model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                                                 target_modules=LORA_TARGETS_MAP[lora_targets]))
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert trainable, "no trainable parameters"
    assert all(p.dtype == torch.float32 for p in trainable), "trainable weights must be float32 to avoid bf16 underflow"
    processor = AutoProcessor.from_pretrained(name, max_pixels=max_pixels, min_pixels=min_pixels)
    return model, processor


def _amp_context(device: str, full_ft: bool):
    if full_ft:
        return torch.amp.autocast(device_type=device, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def collate_left_padded(items: list[tuple[dict, int]], pad_token_id: int):
    """Left-pad a micro-batch of (inputs, n_answer) so all answer tokens sit at the right end (enabling logits_to_keep)."""
    max_len = max(inp["input_ids"].shape[1] for inp, _ in items)
    max_n = max(n for _, n in items)
    bs = len(items)
    input_ids = torch.full((bs, max_len), pad_token_id, dtype=torch.long)
    attn = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_n), -100, dtype=torch.long)
    has_mm = "mm_token_type_ids" in items[0][0]
    mm_types = torch.zeros((bs, max_len), dtype=items[0][0]["mm_token_type_ids"].dtype) if has_mm else None
    pvs, grids = [], []
    for i, (inp, n) in enumerate(items):
        L = inp["input_ids"].shape[1]
        input_ids[i, max_len - L:] = inp["input_ids"][0]
        attn[i, max_len - L:] = inp["attention_mask"][0]
        labels[i, max_n - n:] = inp["input_ids"][0, L - n:L]
        if has_mm:
            mm_types[i, max_len - L:] = inp["mm_token_type_ids"][0]
        if "pixel_values" in inp:
            pvs.append(inp["pixel_values"])
            grids.append(inp["image_grid_thw"])
    batch = {"input_ids": input_ids, "attention_mask": attn}
    if has_mm:
        batch["mm_token_type_ids"] = mm_types
    if pvs:
        batch["pixel_values"] = torch.cat(pvs, dim=0)
        batch["image_grid_thw"] = torch.cat(grids, dim=0)
    return batch, labels, max_n


def answer_loss_batch(model, items: list[tuple[dict, int]], pad_token_id: int):
    """Per-example answer-only CE tensor (B,), plus Python lists of (content_losses, eos_losses)."""
    import torch.nn.functional as F

    if len(items) == 1:
        inp, n = items[0]
        if "feats" in inp:
            if "image_grid_thw" in inp:
                loss, content, eos = V2C.answer_loss_parts_2d_cached(model, inp, n)
            else:
                loss, content, eos = V3.answer_loss_parts_3d(model, inp, n)
        else:
            loss, content, eos = answer_loss_parts(model, {k: v.to(model.device) for k, v in inp.items()}, n)
        return loss.unsqueeze(0), [content], [eos]
    batch, labels, max_n = collate_left_padded(items, pad_token_id)
    out = model(**{k: v.to(model.device) for k, v in batch.items()}, logits_to_keep=max_n + 1, use_cache=False)
    logits = out.logits[:, :-1].float()
    tgt = labels.to(model.device)
    per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1),
                              ignore_index=-100, reduction="none").view_as(tgt)
    mask = tgt != -100
    per_ex = per_tok.sum(dim=1) / mask.sum(dim=1)
    eos_vals = per_tok[:, -1].detach().cpu().tolist()
    c_mask = mask[:, :-1]
    c_counts = c_mask.sum(dim=1)
    c_vals = torch.where(c_counts > 0, per_tok[:, :-1].sum(dim=1) / c_counts.clamp_min(1), per_ex).detach().cpu().tolist()
    return per_ex, c_vals, eos_vals


def eval_loss_detail(model, get_example, docs, full_ft: bool = False, micro_batch: int = 1, pad_token_id: int = 0):
    model.eval()
    totals, contents, eoses = [], [], []
    by_task = defaultdict(list)
    with torch.no_grad():
        for start in range(0, len(docs), micro_batch):
            chunk_docs = docs[start:start + micro_batch]
            items = [get_example(d) for d in chunk_docs]
            with _amp_context(model.device.type, full_ft):
                per_ex, c_vals, e_vals = answer_loss_batch(model, items, pad_token_id)
            for d, v, c, e in zip(chunk_docs, per_ex.detach().cpu().tolist(), c_vals, e_vals):
                totals.append(v)
                contents.append(c)
                eoses.append(e)
                by_task[d["question_type"]].append(v)
    return {
        "val_loss": float(np.mean(totals)),
        "val_loss_content": float(np.mean(contents)),
        "val_loss_eos": float(np.mean(eoses)),
        "val_loss_by_task": {t: float(np.mean(vs)) for t, vs in sorted(by_task.items())},
    }


def mean_loss(model, processor, docs, frames, k):
    return eval_loss_detail(model, lambda d: example(processor, d, frames(d["scene_id"], k)), docs)["val_loss"]


def score(model, processor, docs, frames, k, full_ft: bool = False):
    model.eval()
    preds, scores = {}, {}
    for d in docs:
        with _amp_context(model.device.type, full_ft):
            preds[d["id"]] = answer(model, processor, [messages(prompt(d), frames(d["scene_id"], k))])[0]
        scores[d["id"]] = score_answer(d, preds[d["id"]])
    return val_score(docs, scores), preds


def score_mindcube(model, processor, docs, image_store: MC.MindCubeImages, blind: bool,
                   min_pixels: int, eval_max_pixels: int, max_new_tokens: int, full_ft: bool):
    model.eval()
    patch_size = MC._patch_size(processor)
    preds, scores = {}, {}
    for d in docs:
        imgs = [] if blind else image_store.get(d["images"], min_pixels, eval_max_pixels, patch_size)
        with _amp_context(model.device.type, full_ft):
            pred = MC.answer(model, processor, d, imgs, min_pixels=min_pixels, max_pixels=eval_max_pixels,
                             max_new_tokens=max_new_tokens, already_resized=True)
        preds[d["id"]] = pred
        scores[d["id"]] = MC.score_answer(d, pred)
    return MC.val_score(docs, scores), preds


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--dataset", default="vica", choices=["vica", "mindcube", "vica3d", "vica2d_cached"])
    p.add_argument("--mindcube-dir", type=Path, default=MC.MINDCUBE_DIR)
    p.add_argument("--cache-2d-dir", type=Path, default=V2C.DEFAULT_2D_CACHE_DIR)
    p.add_argument("--scene-root", type=Path, default=Path("outputs/scenes"))
    p.add_argument("--feature-file", default=V3.DEFAULT_FEATURE_FILE)
    p.add_argument("--positions", default="3d", choices=["3d", "sequential"])
    p.add_argument("--no-deepstack", action="store_true", help="disable DeepStack visual injections in vica3d")
    p.add_argument("--pre-prompt", default="3d", choices=["3d", "video"])
    p.add_argument("--shuffle-scenes", action="store_true", help="derange 3D scene->question mapping (control)")
    p.add_argument("--frames", type=int, default=32, choices=[0, 2, 4, 8, 16, 32], help="frames per question (0 = blind)")
    p.add_argument("--min-pixels", type=int, default=0, help="override min_pixels (0 = dataset default)")
    p.add_argument("--max-pixels", type=int, default=0, help="override train max_pixels (0 = dataset default)")
    p.add_argument("--eval-max-pixels", type=int, default=0, help="override MindCube eval max_pixels (0 = 230400)")
    p.add_argument("--eval-max-new-tokens", type=int, default=MC.EVAL_MAX_NEW_TOKENS)
    p.add_argument("--train-ids", type=Path, help="JSON list of training question ids (B0)")
    p.add_argument("--train-scene", help="train only on this scene's questions (B1b)")
    p.add_argument("--task", help="train only on this question_type (e.g. room_size_estimation for B1a)")
    p.add_argument("--max-questions", type=int, default=0, help="stratified subset of the training questions (B1b)")
    p.add_argument("--eval-on-train", action="store_true", help="val loss / score on the training questions (B0, B1)")
    p.add_argument("--eval-only", action="store_true", help="evaluate step-0 val loss & score, then exit")
    p.add_argument("--load-adapter", type=Path, help="load a saved LoRA adapter directory (e.g. for --eval-only)")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--micro-batch", type=int, default=1, help="examples per forward pass (left-padded when > 1)")
    p.add_argument("--no-grad-ckpt", action="store_true", help="disable gradient checkpointing (faster for short seqs)")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--warmup", type=float, default=0.03, help="fraction of the optimizer steps (0 = no warmup)")
    p.add_argument("--schedule", default="cosine", choices=["cosine", "constant"])
    p.add_argument("--full-ft", action="store_true", help="full-parameter SFT (fp32 master weights + bf16 autocast)")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--lora-targets", default="all", choices=["all", "attn"])
    p.add_argument("--val-every", type=int, default=50)
    p.add_argument("--val-loss-n", type=int, default=100)
    p.add_argument("--val-sampling", default="unstratified", choices=["unstratified", "stratified", "all"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epoch-adapters", action="store_true", help="also save weights after every epoch")
    p.add_argument("--score-every-epoch", action="store_true", help="also compute greedy val_score after each epoch")
    p.add_argument("--save-best", action="store_true", help="save adapter_best/ (or model_best/) whenever val_loss improves")
    p.add_argument("--save-every", type=int, default=0, help="also save adapter_step<k>/ every k steps")
    p.add_argument("--no-save-weights", action="store_true", help="skip saving model/adapter checkpoints")
    p.add_argument("--skip-start-score", action="store_true", help="skip greedy val_score at step 0")
    p.add_argument("--skip-end-score", action="store_true", help="skip greedy val_score at the end of training")
    p.add_argument("--model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--device", default="cuda", choices=["cuda", "mps"])
    args = p.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no usable CUDA GPU; refusing to fall back")
    torch.manual_seed(args.seed)

    is_mc = args.dataset == "mindcube"
    is_3d = args.dataset == "vica3d"
    is_2dc = args.dataset == "vica2d_cached"
    if (is_3d or is_2dc) and args.micro_batch != 1:
        raise SystemExit(f"{args.dataset} requires --micro-batch 1")
    if is_2dc and args.frames == 0:
        raise SystemExit("vica2d_cached requires --frames > 0 (use --dataset vica --frames 0 for blind)")
    min_pixels = args.min_pixels or (MC.TRAIN_MIN_PIXELS if is_mc else MIN_PIXELS)
    max_pixels = args.max_pixels or (MC.TRAIN_MAX_PIXELS if is_mc else MAX_PIXELS)
    eval_max_pixels = args.eval_max_pixels or (MC.EVAL_MAX_PIXELS if is_mc else MAX_PIXELS)

    train = MC.load_docs("train", args.mindcube_dir) if is_mc else load_docs("train")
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
    evals = train if args.eval_on_train else (MC.load_docs("val", args.mindcube_dir) if is_mc else load_docs("val"))
    if args.val_sampling == "all" or args.eval_on_train:
        loss_docs = list(evals) if args.val_sampling == "all" else unstratified(evals, args.val_loss_n, args.seed + 1)
    elif args.val_sampling == "stratified":
        loss_docs = stratified(evals, args.val_loss_n, args.seed + 1)
    else:
        loss_docs = unstratified(evals, args.val_loss_n, args.seed + 1)
    steps = epoch_steps(len(train), args.grad_accum, args.epochs, args.seed)

    frames = None if (is_mc or is_3d or is_2dc) else Frames()
    mc_images = MC.MindCubeImages(args.mindcube_dir) if is_mc else None
    store_3d = None
    store_2dc = V2C.Scene2DStore(args.cache_2d_dir) if is_2dc else None
    if is_3d:
        shuffle_map = None
        if args.shuffle_scenes:
            tr_shuf = V3.shuffled_scene_map([d["scene_id"] for d in train], args.seed)
            ev_shuf = tr_shuf if args.eval_on_train else V3.shuffled_scene_map([d["scene_id"] for d in evals], args.seed + 100)
            shuffle_map = {**tr_shuf, **ev_shuf}
        store_3d = V3.SceneStore(args.scene_root, args.feature_file, use_deepstack=not args.no_deepstack,
                                 shuffle_map=shuffle_map)
    model, processor = load_model(args.model, args.device, lora_r=args.lora_r, lora_alpha=args.lora_alpha,
                                  lora_dropout=args.lora_dropout, lora_targets=args.lora_targets,
                                  full_ft=args.full_ft, min_pixels=min_pixels, max_pixels=max_pixels,
                                  grad_ckpt=not args.no_grad_ckpt)
    if args.load_adapter:
        from peft import PeftModel
        base = model.unload() if hasattr(model, "unload") else model
        model = PeftModel.from_pretrained(base, str(args.load_adapter), is_trainable=False).to(args.device)
        assert args.eval_only, "--load-adapter is currently supported with --eval-only"
    patch_size = MC._patch_size(processor)
    pad_token_id = processor.tokenizer.pad_token_id
    params = [q for q in model.parameters() if q.requires_grad]
    n_params = sum(q.numel() for q in params)
    n_target_tokens = sum(len(processor.tokenizer(d["ground_truth"] + END, add_special_tokens=False)["input_ids"])
                          for d in train)
    opt = None if args.eval_only else torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    warmup = max(1, round(args.warmup * len(steps))) if args.warmup > 0 else 0

    def lr_factor(s: int) -> float:
        if warmup > 0 and s < warmup:
            return (s + 1) / warmup
        if args.schedule == "constant":
            return 1.0
        return 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, len(steps) - warmup)))

    sched = None if args.eval_only else torch.optim.lr_scheduler.LambdaLR(opt, lr_factor)
    args.output.mkdir(parents=True, exist_ok=True)
    log = open(args.output / "log.jsonl", "w")

    def write(row):
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps({k: v for k, v in row.items() if k != "ids"}), flush=True)

    mode_str = "FULL-FT (fp32+bf16 amp)" if args.full_ft else (
        f"LoRA {args.lora_targets} r={args.lora_r} alpha={args.lora_alpha} drop={args.lora_dropout}"
    )
    print(f"[{args.dataset}] {len(train)} training questions ({n_target_tokens} target tokens), {len(evals)} eval "
          f"({len(loss_docs)} for loss, {args.val_sampling}), {len(steps)} steps (micro_batch={args.micro_batch}, "
          f"grad_ckpt={not args.no_grad_ckpt}), frames {args.frames}, "
          f"pixels {min_pixels}..{max_pixels} (eval {eval_max_pixels}), {mode_str} ({n_params / 1e6:.2f}M params), "
          f"lr={args.lr} ({args.schedule})", flush=True)
    ex_cache, scene_img_cache, mc_feat_cache = {}, {}, {}
    cache_verified = [False]

    def get_example(d):
        if is_mc:
            if args.frames > 0 and hasattr(processor, "_process_images"):
                from transformers.feature_extraction_utils import BatchFeature
                pvs, grids, reps = [], [], []
                for rel_p in d["images"]:
                    if rel_p not in mc_feat_cache:
                        im = mc_images.get([rel_p], min_pixels, max_pixels, patch_size)[0]
                        pi, r_list = processor._process_images([im], do_resize=False)
                        mc_feat_cache[rel_p] = (
                            torch.as_tensor(pi["pixel_values"]),
                            torch.as_tensor(pi["image_grid_thw"]),
                            r_list[0],
                        )
                    pv, gr, rep = mc_feat_cache[rel_p]
                    pvs.append(pv)
                    grids.append(gr)
                    reps.append(rep)
                msgs = [MC.messages(MC.prompt(d), [None] * len(d["images"]), min_pixels, max_pixels)]
                text = (processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)[0]
                        + d["ground_truth"] + END)
                t_exp, _ = processor.get_text_with_replacements([text], reps, [], [])
                text_inp = processor.tokenizer(t_exp, return_tensors="pt")
                if hasattr(processor, "create_mm_token_type_ids"):
                    text_inp["mm_token_type_ids"] = torch.tensor(
                        processor.create_mm_token_type_ids(text_inp["input_ids"].tolist())
                    )
                inp = BatchFeature({**text_inp, "pixel_values": torch.cat(pvs, dim=0),
                                    "image_grid_thw": torch.cat(grids, dim=0)})
                target = processor.tokenizer(d["ground_truth"] + END, add_special_tokens=False)["input_ids"]
                assert inp["input_ids"][0, -len(target):].tolist() == target, d["id"]
                n = len(target)
            else:
                imgs = [] if args.frames == 0 else mc_images.get(d["images"], min_pixels, max_pixels, patch_size)
                inp, n = MC.example(processor, d, imgs, min_pixels=min_pixels, max_pixels=max_pixels, already_resized=True)
            if not cache_verified[0] and args.frames > 0:
                from PIL import Image
                raw_imgs = [Image.open(mc_images.dir / p).convert("RGB") for p in d["images"]]
                ref_inp, ref_n = MC.example(processor, d, raw_imgs, min_pixels=min_pixels, max_pixels=max_pixels,
                                            already_resized=False)
                assert n == ref_n and set(inp.keys()) == set(ref_inp.keys()), (set(inp.keys()), set(ref_inp.keys()))
                for k in ref_inp:
                    assert torch.equal(inp[k], ref_inp[k]), f"mindcube image cache mismatch on {k}"
                cache_verified[0] = True
            return inp, n
        key = d["id"]
        if key not in ex_cache:
            sc = d["scene_id"]
            if is_3d:
                feats, deep, thw = store_3d.get(sc)
                ex_cache[key] = V3.example_3d(
                    processor, d, feats, deep, thw if args.positions == "3d" else None, pre_prompt_mode=args.pre_prompt
                )
            elif is_2dc:
                feats, deep, grid_thw = store_2dc.get(sc)
                ex_cache[key] = V2C.example_2d_cached(processor, d, feats, deep, grid_thw)
            elif args.frames > 0 and hasattr(processor, "_process_images"):
                from transformers.feature_extraction_utils import BatchFeature
                if sc not in scene_img_cache:
                    from qwen_vl_utils import process_vision_info
                    msgs0 = [messages(prompt(d), frames(sc, args.frames))]
                    imgs, videos, video_kwargs = process_vision_info(
                        msgs0, return_video_kwargs=True, image_patch_size=patch_size, return_video_metadata=True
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

    def run_score():
        if is_mc:
            return score_mindcube(model, processor, evals, mc_images, args.frames == 0,
                                  min_pixels, eval_max_pixels, args.eval_max_new_tokens, args.full_ft)
        if is_3d:
            return V3.score_3d(model, processor, evals, store_3d, positions_mode=args.positions,
                               pre_prompt_mode=args.pre_prompt)
        if is_2dc:
            return V2C.score_2d_cached(model, processor, evals, store_2dc)
        return score(model, processor, evals, frames, args.frames, full_ft=args.full_ft)

    def save_weights(tag: str):
        if args.no_save_weights:
            return
        prefix = "model" if args.full_ft else "adapter"
        name = prefix if not tag else f"{prefix}_{tag}"
        model.save_pretrained(args.output / name)

    def run_val_loss():
        if is_3d:
            return V3.eval_loss_detail_3d(model, processor, loss_docs, store_3d,
                                          positions_mode=args.positions, pre_prompt_mode=args.pre_prompt)
        if is_2dc:
            return V2C.eval_loss_detail_2d_cached(model, processor, loss_docs, store_2dc)
        return eval_loss_detail(model, get_example, loss_docs, full_ft=args.full_ft,
                                micro_batch=args.micro_batch, pad_token_id=pad_token_id)

    t0 = time.time()
    score0, preds0 = (None, None) if args.skip_start_score else run_score()
    val0 = run_val_loss()
    best_val, best_step = val0["val_loss"], 0
    row0 = {"step": 0, **val0}
    if score0 is not None:
        row0["val_score"] = score0
    write(row0)
    if args.eval_only:
        (args.output / "predictions.json").write_text(json.dumps({"start": preds0, "end": preds0}))
        summary = {"val_score_start": score0, "val_score_end": score0, "best_val_loss": best_val, "best_step": 0,
                   "n_train": len(train), "n_target_tokens": n_target_tokens, "n_params": n_params,
                   "n_eval": len(evals), "steps": 0, "frames": args.frames, "min_pixels": min_pixels,
                   "max_pixels": max_pixels, "eval_max_pixels": eval_max_pixels, "seconds": round(time.time() - t0),
                   "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if args.device == "cuda" else None,
                   "args": {k: str(v) for k, v in vars(args).items()}}
        (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps(summary, indent=1))
        return
    for s, (epoch, idx) in enumerate(steps, 1):
        model.train()
        losses, contents, eoses = [], [], []
        for start in range(0, len(idx), args.micro_batch):
            chunk = idx[start:start + args.micro_batch]
            items = [get_example(train[i]) for i in chunk]
            with _amp_context(args.device, args.full_ft):
                per_ex, c_vals, e_vals = answer_loss_batch(model, items, pad_token_id)
            (per_ex.sum() / len(idx)).backward()
            losses.extend(per_ex.detach().cpu().tolist())
            contents.extend(c_vals)
            eoses.extend(e_vals)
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
            vd = run_val_loss()
            row.update(vd)
            if vd["val_loss"] < best_val:
                best_val, best_step = vd["val_loss"], s
                if args.save_best:
                    save_weights("best")
        write(row)
        if args.save_every and s % args.save_every == 0:
            save_weights(f"step{s}")
        if epoch_end and args.epoch_adapters:
            save_weights(f"epoch{epoch + 1}")
        if epoch_end and args.score_every_epoch and s < len(steps):
            sc_ep, _ = run_score()
            write({"step": s, "epoch": epoch, "val_score": sc_ep})
    save_weights("")
    score1, preds1 = (None, None) if args.skip_end_score else run_score()
    if score1 is not None:
        write({"step": len(steps), "val_score": score1})
    (args.output / "predictions.json").write_text(json.dumps({"start": preds0, "end": preds1}))
    summary = {"val_score_start": score0, "val_score_end": score1, "best_val_loss": best_val, "best_step": best_step,
               "n_train": len(train), "n_target_tokens": n_target_tokens, "n_params": n_params,
               "n_eval": len(evals), "steps": len(steps), "frames": args.frames, "min_pixels": min_pixels,
               "max_pixels": max_pixels, "eval_max_pixels": eval_max_pixels, "seconds": round(time.time() - t0),
               "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1) if args.device == "cuda" else None,
               "args": {k: str(v) for k, v in vars(args).items()}}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
