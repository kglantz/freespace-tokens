"""VSI-Bench with 3D scene tokens instead of frames (experiment 1, no training): Qwen3-VL answers each question from
the surface tokens of the scene, i.e. the mean-pooled Qwen3-VL image features of every 16 cm surface block.

Everything except the visual input follows Peter's protocol (scripts/vsibench_2d.py, src/volumetric_reasoning/
vsibench.py): same system prompt, chat template, question text and post prompts, greedy decoding with at most 16 new
tokens and eos = tokenizer.eos_token_id, official lmms-eval scoring. The differences:

  input      the prompt is built for ONE image, then its <|image_pad|> is expanded to N copies (N = surface blocks
             with a feature) and their input embeddings are overwritten with the block features
             (outputs/scenes/<scene>/features_<model>.npz from scripts/extract_features.py, Peter's depth-pixel
             mean pooling of the final merger tokens). No DeepStack (the blocks only have merger features).
  pre prompt "These are frames of a video." -> PRE_PROMPT_3D (the rest of the prompt is unchanged)
  order      tokens sorted like video frames: by y (slowest), then height from the top, then x
  positions  --positions sequential: the N tokens get consecutive positions like text (t = h = w);
             --positions 3d: M-RoPE (t, h, w) = (y, top - z, x) block index (1 position = 16 cm), offset like an
             image in Qwen3-VL's get_rope_index; the text after the tokens continues at max + 1.
  decoding   our own greedy loop on the language model (model.generate cannot take custom 3-D position ids); it
             calls model.model.language_model with position_ids of shape (4, 1, L): row 0 = token index (for the
             causal mask), rows 1-3 = (t, h, w).

Usage (GPU; scenes built with build_scenes.py + extract_features.py --model Qwen/Qwen3-VL-2B-Instruct):
    python scripts/vsibench_3d.py --ids outputs/subset_baseline_6scenes/question_ids.json --positions 3d \\
        --output runs_3d/surface_mean_3d
Outputs as vsibench_2d.py: predictions.jsonl (resumable), summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from volumetric_reasoning.vsibench import (MAX_NEW_TOKENS, PROMPT_KWARGS, SYSTEM_PROMPT, load_questions,  # noqa: E402
                                           score_answer, summarize)

PRE_PROMPT_3D = "These are features of the surfaces of a room, from a 3D reconstruction."


def scene_tokens(scene_dir: Path, feature_file: str):
    """Block features (N, dim) float32 and block indices (N, 3) of the surface blocks with a feature, in token
    order: y, then top - z, then x (like video frames: t slowest, then rows, then columns)."""
    f = np.load(scene_dir / feature_file)
    t = np.load(scene_dir / "tokens.npz")
    keep = f["n_pixels"] > 0
    feats, blocks = f["features"][keep].astype(np.float32), t["surface_block"][keep].astype(np.int64)
    blocks = blocks - blocks.min(0)
    thw = np.stack([blocks[:, 1], blocks[:, 2].max() - blocks[:, 2], blocks[:, 0]], 1)   # (t, h, w) = (y, top-z, x)
    order = np.lexsort((thw[:, 2], thw[:, 1], thw[:, 0]))
    return feats[order], thw[order]


def build_inputs(processor, prompt: str, n_tokens: int):
    """input_ids (L,) of the chat prompt with one image whose <|image_pad|> is expanded to n_tokens copies."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pad = "<|image_pad|>"
    assert text.count(pad) == 1, text
    ids = processor.tokenizer(text.replace(pad, pad * n_tokens), return_tensors="pt")["input_ids"][0]
    return ids


def position_ids(ids, pad_id: int, thw: np.ndarray | None):
    """(3, L) M-RoPE positions: text before the tokens 0..s-1, then the tokens (sequential if thw is None, else
    s + (t, h, w)), then the text after at max + 1, max + 2, ..."""
    import torch
    is_pad = (ids == pad_id).numpy()
    where = np.flatnonzero(is_pad)
    s, n = int(where[0]), len(where)
    assert np.array_equal(where, np.arange(s, s + n)), "placeholders must be contiguous"
    L = len(ids)
    pos = np.zeros((3, L), np.int64)
    pos[:, :s] = np.arange(s)
    pos[:, s:s + n] = (s + np.arange(n))[None] if thw is None else s + thw.T
    nxt = pos[:, :s + n].max() + 1
    pos[:, s + n:] = nxt + np.arange(L - s - n)
    return torch.from_numpy(pos), slice(s, s + n)


def greedy(model, embeds, pos3, eos_id: int, max_new_tokens: int = MAX_NEW_TOKENS) -> list[int]:
    """Greedy decoding on the language model with explicit (t, h, w) positions; new tokens continue at
    max(position) + 1 in all three, like text after an image."""
    import torch
    lm = model.model.language_model
    L = embeds.shape[1]
    pos = torch.cat([torch.arange(L)[None], pos3]).unsqueeze(1).to(embeds.device)      # (4, 1, L)
    nxt = int(pos3.max()) + 1
    past, out_ids = None, []
    for step in range(max_new_tokens):
        o = lm(inputs_embeds=embeds, position_ids=pos, past_key_values=past, use_cache=True)
        past = o.past_key_values
        tok = int(model.lm_head(o.last_hidden_state[:, -1]).argmax(-1))
        if tok == eos_id:
            break
        out_ids.append(tok)
        embeds = lm.embed_tokens(torch.tensor([[tok]], device=embeds.device))
        pos = torch.tensor([L + step, nxt + step, nxt + step, nxt + step], device=embeds.device).view(4, 1, 1)
    return out_ids


def answer_3d(model, processor, prompt: str, feats: np.ndarray, thw: np.ndarray | None) -> tuple[str, int]:
    import torch
    tok = processor.tokenizer
    pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    ids = build_inputs(processor, prompt, len(feats))
    pos3, sl = position_ids(ids, pad_id, thw)
    with torch.inference_mode():
        lm = model.model.language_model
        embeds = lm.embed_tokens(ids[None].to(model.device))
        embeds[0, sl] = torch.from_numpy(feats).to(embeds.device, embeds.dtype)
        out = greedy(model, embeds, pos3, tok.eos_token_id)
    text = tok.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return text.split(tok.decode(tok.eos_token_id))[0], len(ids)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", type=Path, required=True, help="JSON list of question ids (scenes must be built)")
    p.add_argument("--positions", choices=["sequential", "3d"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--model", default="Qwen/Qwen3-VL-2B-Instruct")
    p.add_argument("--scene-root", type=Path, default=Path("outputs/scenes"))
    p.add_argument("--limit", type=int, help="only the first N questions (for a quick check)")
    p.add_argument("--allow-cpu", action="store_true", help="run on CPU if there is no GPU (slow)")
    args = p.parse_args()

    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    from lmms_eval.tasks.vsibench.utils import vsibench_doc_to_text
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise SystemExit("no usable CUDA GPU; pass --allow-cpu to run on CPU anyway")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    keep = set(json.loads(args.ids.read_text()))
    docs = [d for d in load_questions() if d["id"] in keep]
    assert len(docs) == len(keep), "unknown ids"
    docs.sort(key=lambda d: (d["scene_name"], d["id"]))
    if args.limit:
        docs = docs[:args.limit]
    feature_file = f"features_{args.model.split('/')[-1]}.npz"
    missing = sorted({d["scene_name"] for d in docs if not (args.scene_root / d["scene_name"] / feature_file).exists()})
    assert not missing, f"scenes not built: {missing}"

    args.output.mkdir(parents=True, exist_ok=True)
    pred_path = args.output / "predictions.jsonl"
    done = {json.loads(line)["id"] for line in open(pred_path)} if pred_path.exists() else set()
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    kwargs = dict(PROMPT_KWARGS, pre_prompt=PRE_PROMPT_3D)

    t0, n_new, cache = time.time(), 0, {}
    with open(pred_path, "a") as f:
        for d in docs:
            if d["id"] in done:
                continue
            s = d["scene_name"]
            if s not in cache:
                cache = {s: scene_tokens(args.scene_root / s, feature_file)}
            feats, thw = cache[s]
            pred, L = answer_3d(model, processor, vsibench_doc_to_text(d, kwargs), feats,
                                thw if args.positions == "3d" else None)
            f.write(json.dumps({"id": d["id"], "frame": None, "prediction": pred, "question_type": d["question_type"],
                                "score": score_answer(d, pred), "scene": s, "n_scene_tokens": len(feats),
                                "sequence_length": L}) + "\n")
            f.flush()
            n_new += 1
            if n_new % 10 == 0:
                print(f"{n_new} questions answered, {time.time() - t0:.0f} s", flush=True)

    rows = [json.loads(line) for line in open(pred_path)]
    summary = summarize(docs, rows, single=False)
    summary.update(mode=f"3d tokens, positions={args.positions}", pre_prompt=PRE_PROMPT_3D, n_questions=len(docs),
                   feature_file=feature_file, model=args.model,
                   model_revision=Path(snapshot_download(args.model, local_files_only=True)).name,
                   seconds_this_run=round(time.time() - t0),
                   peak_gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1) if device == "cuda" else None)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
