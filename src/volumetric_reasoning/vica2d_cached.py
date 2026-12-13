"""Bit-exact cached 2D visual features + scene-prefix KV caching for Qwen3-VL LoRA fine-tuning.

Because the Qwen3-VL vision encoder and merger are completely frozen during LoRA training, each of the
29 ScanNet++ scenes (24 train + 5 val) produces the exact same `pooler_output`, `deepstack_features`,
and `image_grid_thw` across every question and epoch. Caching those frozen tensors once per scene
(via `scripts/extract_2d_features.py`) and passing them through Qwen3-VL's native `mm_encoder_outputs`
interface skips redundant frozen ViT forward passes with zero mathematical difference, while enabling
scene-prefix KV caching for fast exact `val_loss` and greedy `val_score`.
"""
from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path

import torch

from .vica2d import END, prompt, val_score
from .vica3d import _clone_cache, _embed_dtype, make_mm_encoder_outputs
from .vsibench import MAX_NEW_TOKENS, messages, score_answer

DEFAULT_2D_CACHE_DIR = Path("outputs/features_2d_k32")


def load_scene_2d(path: Path) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Load cached frozen 2D ViT tensors for one scene.

    Returns:
        feats:     (N, dim) tensor (same dtype as frozen ViT, typically bf16)
        deep:      list of L tensors each (N, dim)
        grid_thw:  (K, 3) int64 image_grid_thw tensor
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    feats = data["features"].contiguous()
    deep_stack = data["deepstack"]
    deep = [deep_stack[i].contiguous() for i in range(deep_stack.shape[0])]
    grid_thw = data["image_grid_thw"].long().contiguous()
    return feats, deep, grid_thw


class Scene2DStore:
    """In-memory cache of precomputed frozen 2D scene features."""

    def __init__(self, cache_dir: Path = DEFAULT_2D_CACHE_DIR):
        self.cache_dir = Path(cache_dir)
        self.cache: dict[str, tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]] = {}

    def get(self, scene_id: str) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        if scene_id not in self.cache:
            path = self.cache_dir / f"{scene_id}.pt"
            if not path.exists():
                raise FileNotFoundError(
                    f"missing cached 2D features: {path} (run scripts/extract_2d_features.py first)"
                )
            self.cache[scene_id] = load_scene_2d(path)
        return self.cache[scene_id]


def _expand_image_pads(text: str, grid_thw: torch.Tensor) -> str:
    """Replace each <|image_pad|> placeholder with its exact merged visual token count."""
    pad = "<|image_pad|>"
    counts = (grid_thw.prod(-1) // 4).tolist()
    parts = text.split(pad)
    assert len(parts) == len(counts) + 1, f"expected {len(counts)} {pad} placeholders, got {len(parts) - 1}"
    out = [parts[0]]
    for c, tail in zip(counts, parts[1:]):
        out.append(pad * int(c))
        out.append(tail)
    return "".join(out)


def build_input_ids_2d(
    processor,
    prompt_text: str,
    grid_thw: torch.Tensor,
    answer_text: str | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Tokenize 2D multi-image chat prompt identically to vica2d.example, returning (input_ids, mm_token_type_ids, n_answer)."""
    k = int(grid_thw.shape[0])
    msgs = [messages(prompt_text, [None] * k)]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)[0]
    if answer_text is not None:
        text = text + answer_text + END
    text = _expand_image_pads(text, grid_thw)
    ids = processor.tokenizer(text, return_tensors="pt")["input_ids"]
    mm_types = torch.tensor(processor.create_mm_token_type_ids(ids.tolist()))
    n_answer = 0
    if answer_text is not None:
        target = processor.tokenizer(answer_text + END, add_special_tokens=False)["input_ids"]
        assert ids[0, -len(target):].tolist() == target, f"target mismatch for {answer_text!r}"
        n_answer = len(target)
    return ids, mm_types, n_answer


def example_2d_cached(
    processor,
    doc: dict,
    feats: torch.Tensor,
    deep: list[torch.Tensor],
    grid_thw: torch.Tensor,
) -> tuple[dict, int]:
    """One training/val-loss cached-2D example dict (CPU tensors, ready for answer_loss_parts_2d_cached)."""
    ids, mm_types, n_answer = build_input_ids_2d(processor, prompt(doc), grid_thw, doc["ground_truth"])
    attn = torch.ones_like(ids)
    item = {
        "input_ids": ids,
        "attention_mask": attn,
        "mm_token_type_ids": mm_types,
        "image_grid_thw": grid_thw,
        "feats": feats,
        "deep": deep,
    }
    return item, n_answer


def answer_loss_parts_2d_cached(model, item: dict, n_answer: int):
    """Exact same answer-only CE loss as vica2d.answer_loss_parts, using cached frozen mm_encoder_outputs."""
    import torch.nn.functional as F

    device = model.device
    dtype = _embed_dtype(model)
    mm = make_mm_encoder_outputs(item["feats"], item["deep"], device, dtype)
    out = model(
        input_ids=item["input_ids"].to(device),
        attention_mask=item["attention_mask"].to(device),
        mm_token_type_ids=item["mm_token_type_ids"].to(device),
        image_grid_thw=item["image_grid_thw"].to(device),
        mm_encoder_outputs=mm,
        logits_to_keep=n_answer + 1,
        use_cache=False,
    )
    logits = out.logits[:, :-1].float()
    target = item["input_ids"][:, -n_answer:].to(device)
    per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
    total = per_tok.mean()
    content = per_tok[:-1].mean().item() if n_answer > 1 else total.item()
    eos = per_tok[-1].item()
    return total, content, eos


def _build_scene_prefix_2d(processor, grid_thw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize the shared 32-frame scene prefix ending right after the last <|vision_end|>."""
    k = int(grid_thw.shape[0])
    sentinel = "__VICA2D_CACHED_SENTINEL__"
    msgs = [messages(sentinel, [None] * k)]
    t0 = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)[0]
    prefix_text = _expand_image_pads(t0.split(sentinel)[0], grid_thw)
    prefix_ids = processor.tokenizer(prefix_text, return_tensors="pt")["input_ids"]
    prefix_mm = torch.tensor(processor.create_mm_token_type_ids(prefix_ids.tolist()))
    return prefix_ids, prefix_mm


def _prefill_scene_kv_2d(
    model,
    prefix_ids: torch.Tensor,
    prefix_mm: torch.Tensor,
    grid_thw: torch.Tensor,
    feats: torch.Tensor,
    deep: list[torch.Tensor],
):
    """Run one causal prefill over the shared 32-frame prefix and return (base_cache, nxt_p)."""
    device = model.device
    dtype = _embed_dtype(model)
    Lp = int(prefix_ids.shape[1])
    mm = make_mm_encoder_outputs(feats, deep, device, dtype)
    with torch.inference_mode():
        out = model(
            input_ids=prefix_ids.to(device),
            attention_mask=torch.ones((1, Lp), dtype=torch.long, device=device),
            mm_token_type_ids=prefix_mm.to(device),
            image_grid_thw=grid_thw.to(device),
            mm_encoder_outputs=mm,
            logits_to_keep=1,
            use_cache=True,
        )
    nxt_p = Lp + int(out.rope_deltas.item())
    return out.past_key_values, nxt_p


def eval_loss_detail_2d_cached(model, processor, docs: list[dict], store: Scene2DStore) -> dict:
    """Bit-exact validation loss over 2D docs, prefilling each unique scene KV cache once."""
    import torch.nn.functional as F

    model.eval()
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_scene[d["scene_id"]].append(d)

    totals, contents, eoses = [], [], []
    by_task: dict[str, list[float]] = defaultdict(list)
    device = model.device
    for sid, sdocs in by_scene.items():
        feats, deep, grid_thw = store.get(sid)
        prefix_ids, prefix_mm = _build_scene_prefix_2d(processor, grid_thw)
        Lp = int(prefix_ids.shape[1])
        base_cache, nxt_p = _prefill_scene_kv_2d(model, prefix_ids, prefix_mm, grid_thw, feats, deep)
        for d in sdocs:
            full_ids, _, n_answer = build_input_ids_2d(processor, prompt(d), grid_thw, d["ground_truth"])
            assert torch.equal(full_ids[0, :Lp], prefix_ids[0]), f"prefix mismatch on {d['id']}"
            suffix_ids = full_ids[:, Lp:]
            Ls = int(suffix_ids.shape[1])
            assert Ls > n_answer, (Ls, n_answer)
            L = Lp + Ls
            cache = _clone_cache(base_cache)
            pos_s = torch.stack([
                torch.arange(Lp, L, dtype=torch.long),
                torch.arange(nxt_p, nxt_p + Ls, dtype=torch.long),
                torch.arange(nxt_p, nxt_p + Ls, dtype=torch.long),
                torch.arange(nxt_p, nxt_p + Ls, dtype=torch.long),
            ], dim=0).unsqueeze(1).to(device)
            with torch.inference_mode():
                out = model(
                    input_ids=suffix_ids.to(device),
                    attention_mask=torch.ones((1, L), dtype=torch.long, device=device),
                    position_ids=pos_s,
                    past_key_values=cache,
                    logits_to_keep=n_answer + 1,
                    use_cache=False,
                )
            logits = out.logits[:, :-1].float()
            target = suffix_ids[:, -n_answer:].to(device)
            per_tok = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1), reduction="none")
            v = float(per_tok.mean().item())
            c = float(per_tok[:-1].mean().item()) if n_answer > 1 else v
            e = float(per_tok[-1].item())
            totals.append(v)
            contents.append(c)
            eoses.append(e)
            by_task[d["question_type"]].append(v)
        del base_cache
    return {
        "val_loss": float(torch.tensor(totals).mean().item()),
        "val_loss_content": float(torch.tensor(contents).mean().item()),
        "val_loss_eos": float(torch.tensor(eoses).mean().item()),
        "val_loss_by_task": {t: float(torch.tensor(vs).mean().item()) for t, vs in sorted(by_task.items())},
    }


def _answer_2d_from_cache(
    model,
    processor,
    prompt_text: str,
    grid_thw: torch.Tensor,
    prefix_ids: torch.Tensor,
    nxt_p: int,
    base_cache,
    max_new_tokens: int = MAX_NEW_TOKENS,
) -> str:
    """Bit-exact greedy decoding reusing a prefilled 32-frame scene KV cache."""
    tok = processor.tokenizer
    Lp = int(prefix_ids.shape[1])
    full_ids, _, _ = build_input_ids_2d(processor, prompt_text, grid_thw, answer_text=None)
    assert torch.equal(full_ids[0, :Lp], prefix_ids[0]), "scene prefix mismatch"
    suffix_ids = full_ids[:, Lp:]
    Ls = int(suffix_ids.shape[1])
    L = Lp + Ls
    device = model.device
    cache = _clone_cache(base_cache)
    pos_s = torch.stack([
        torch.arange(Lp, L, dtype=torch.long),
        torch.arange(nxt_p, nxt_p + Ls, dtype=torch.long),
        torch.arange(nxt_p, nxt_p + Ls, dtype=torch.long),
        torch.arange(nxt_p, nxt_p + Ls, dtype=torch.long),
    ], dim=0).unsqueeze(1).to(device)
    nxt = nxt_p + Ls
    out_ids = []
    with torch.inference_mode():
        out = model(
            input_ids=suffix_ids.to(device),
            attention_mask=torch.ones((1, L), dtype=torch.long, device=device),
            position_ids=pos_s,
            past_key_values=cache,
            logits_to_keep=1,
            use_cache=True,
        )
        next_tok = int(out.logits[0, -1].argmax(-1))
        for step in range(max_new_tokens):
            if next_tok == tok.eos_token_id:
                break
            out_ids.append(next_tok)
            if len(out_ids) >= max_new_tokens:
                break
            pos_step = torch.tensor([L + step, nxt + step, nxt + step, nxt + step],
                                    dtype=torch.long, device=device).view(4, 1, 1)
            out = model(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long, device=device),
                attention_mask=torch.ones((1, L + step + 1), dtype=torch.long, device=device),
                position_ids=pos_step,
                past_key_values=cache,
                logits_to_keep=1,
                use_cache=True,
            )
            next_tok = int(out.logits[0, -1].argmax(-1))
    text = tok.decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    eot = tok.decode(tok.eos_token_id)
    return re.sub(r"\s+", " ", text.split(eot)[0].strip())


def score_2d_cached(
    model,
    processor,
    docs: list[dict],
    store: Scene2DStore,
    max_new_tokens: int = MAX_NEW_TOKENS,
):
    """Evaluate greedy 2D answers across docs using scene-prefix KV caching."""
    model.eval()
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_scene[d["scene_id"]].append(d)

    preds, scores = {}, {}
    for sid, sdocs in by_scene.items():
        feats, deep, grid_thw = store.get(sid)
        prefix_ids, prefix_mm = _build_scene_prefix_2d(processor, grid_thw)
        base_cache, nxt_p = _prefill_scene_kv_2d(model, prefix_ids, prefix_mm, grid_thw, feats, deep)
        for d in sdocs:
            pred = _answer_2d_from_cache(
                model, processor, prompt(d), grid_thw, prefix_ids, nxt_p, base_cache, max_new_tokens=max_new_tokens
            )
            preds[d["id"]] = pred
            scores[d["id"]] = score_answer(d, pred)
        del base_cache
    return val_score(docs, scores), preds
