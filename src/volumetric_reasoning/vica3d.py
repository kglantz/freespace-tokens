"""3D surface-token inputs, M-RoPE positions, and greedy decoding for Qwen3-VL (Stage 3D-1).

Reuses the exact ViCA splits, prompts, targets, and VSI-Bench scorer of `vica2d.py` / `vsibench.py`,
replacing 2D video frames with precomputed 16 cm surface-block features (optionally with DeepStack
features pooled with the exact same depth-pixel weights) via Qwen3-VL's native `mm_encoder_outputs`
and 4-row `position_ids` interface.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import torch

from .vsibench import MAX_NEW_TOKENS, PROMPT_KWARGS, SYSTEM_PROMPT, score_answer
from .vica2d import END, val_score

PRE_PROMPT_3D = "These are features of the surfaces of a room, from a 3D reconstruction."
DEFAULT_FEATURE_FILE = "features_ds_Qwen3-VL-4B-Instruct.npz"


def prompt_3d(doc: dict, pre_prompt_mode: str = "3d") -> str:
    """VSI-Bench prompt for one ViCA document; '3d' swaps only the pre-prompt line."""
    from lmms_eval.tasks.vsibench.utils import vsibench_doc_to_text

    kwargs = dict(PROMPT_KWARGS, pre_prompt=PRE_PROMPT_3D) if pre_prompt_mode == "3d" else PROMPT_KWARGS
    return vsibench_doc_to_text(doc, kwargs)


def shuffled_scene_map(scene_ids: list[str], seed: int = 0) -> dict[str, str]:
    """Deterministic derangement: every scene maps to a distinct other scene in the same list."""
    uniq = sorted(set(scene_ids))
    assert len(uniq) >= 2, f"need >=2 scenes to shuffle, got {uniq}"
    rng = np.random.default_rng(seed)
    while True:
        perm = rng.permutation(len(uniq))
        if not any(int(perm[i]) == i for i in range(len(uniq))):
            return {uniq[i]: uniq[int(perm[i])] for i in range(len(uniq))}


def load_scene_tokens(scene_dir: Path, feature_file: str = DEFAULT_FEATURE_FILE,
                      use_deepstack: bool = True) -> tuple[torch.Tensor, list[torch.Tensor] | None, np.ndarray]:
    """Load surface blocks with n_pixels > 0 sorted in (y, top-z, x) scan order.

    Returns:
        feats: (N, dim) float16/float32 CPU tensor
        deep:  list of L tensors each (N, dim), or None if disabled / absent
        thw:   (N, 3) int64 grid coordinates (t=y, h=z_max-z, w=x) in 16 cm block units
    """
    with np.load(scene_dir / feature_file) as f:
        keep = f["n_pixels"] > 0
        feats_np = f["features"][keep]
        has_ds = "deepstack" in f
        if use_deepstack and not has_ds:
            raise KeyError(f"{scene_dir / feature_file} has no 'deepstack' array (pass --no-deepstack or extract it)")
        deep_np = f["deepstack"][:, keep] if (use_deepstack and has_ds) else None
    with np.load(scene_dir / "tokens.npz") as t:
        blocks = t["surface_block"][keep].astype(np.int64)
    blocks = blocks - blocks.min(axis=0)
    thw = np.stack([blocks[:, 1], blocks[:, 2].max() - blocks[:, 2], blocks[:, 0]], axis=1)
    order = np.lexsort((thw[:, 2], thw[:, 1], thw[:, 0]))
    feats = torch.from_numpy(np.ascontiguousarray(feats_np[order]))
    deep = [torch.from_numpy(np.ascontiguousarray(deep_np[i, order])) for i in range(len(deep_np))] if deep_np is not None else None
    return feats, deep, np.ascontiguousarray(thw[order])


class SceneStore:
    """In-memory cache of precomputed 3D surface tokens per scene."""

    def __init__(self, scene_root: Path, feature_file: str = DEFAULT_FEATURE_FILE,
                 use_deepstack: bool = True, shuffle_map: dict[str, str] | None = None):
        self.scene_root = Path(scene_root)
        self.feature_file = feature_file
        self.use_deepstack = use_deepstack
        self.shuffle_map = shuffle_map or {}
        self.cache: dict[str, tuple[torch.Tensor, list[torch.Tensor] | None, np.ndarray]] = {}

    def get(self, scene_id: str) -> tuple[torch.Tensor, list[torch.Tensor] | None, np.ndarray]:
        actual = self.shuffle_map.get(scene_id, scene_id)
        if actual not in self.cache:
            self.cache[actual] = load_scene_tokens(self.scene_root / actual, self.feature_file, self.use_deepstack)
        return self.cache[actual]


def build_input_ids(processor, prompt_text: str, n_tokens: int, answer_text: str | None = None) -> tuple[torch.Tensor, int]:
    """Tokenize chat prompt with one <|image_pad|> expanded to n_tokens copies (+ optional target answer)."""
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt_text}]}]
    text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    pad = "<|image_pad|>"
    assert text.count(pad) == 1, f"expected 1 {pad} placeholder, got {text.count(pad)}"
    text = text.replace(pad, pad * n_tokens)
    n_answer = 0
    if answer_text is not None:
        text = text + answer_text + END
    ids = processor.tokenizer(text, return_tensors="pt")["input_ids"]
    if answer_text is not None:
        target = processor.tokenizer(answer_text + END, add_special_tokens=False)["input_ids"]
        assert ids[0, -len(target):].tolist() == target, f"target mismatch for {answer_text!r}"
        n_answer = len(target)
    return ids, n_answer


def build_position_ids(ids_1d: torch.Tensor, pad_id: int, thw: np.ndarray | None) -> torch.Tensor:
    """(4, 1, L) position_ids for Qwen3-VL: row 0 = text causal index, rows 1..3 = (t, h, w) M-RoPE."""
    where = np.flatnonzero((ids_1d == pad_id).cpu().numpy())
    s, n = int(where[0]), len(where)
    assert np.array_equal(where, np.arange(s, s + n)), "image placeholders must be contiguous"
    L = int(ids_1d.shape[0])
    pos3 = np.zeros((3, L), np.int64)
    pos3[:, :s] = np.arange(s)
    if thw is None:
        pos3[:, s:s + n] = (s + np.arange(n))[None]
    else:
        assert len(thw) == n, (len(thw), n)
        pos3[:, s:s + n] = s + thw.T
    nxt = int(pos3[:, :s + n].max()) + 1
    pos3[:, s + n:] = nxt + np.arange(L - s - n)
    text_pos = np.arange(L, dtype=np.int64)[None]
    return torch.from_numpy(np.concatenate([text_pos, pos3], axis=0)).unsqueeze(1)


def make_mm_encoder_outputs(feats: torch.Tensor, deep: list[torch.Tensor] | None,
                            device: torch.device, dtype: torch.dtype) -> dict:
    """Wrap precomputed 3D features in Qwen3-VL's native BaseModelOutputWithDeepstackFeatures."""
    from transformers.models.qwen3_vl.modeling_qwen3_vl import BaseModelOutputWithDeepstackFeatures

    pooler = (feats.to(device=device, dtype=dtype),)
    ds = [(d.to(device=device, dtype=dtype),) for d in deep] if deep else []
    return {"image": BaseModelOutputWithDeepstackFeatures(pooler_output=pooler, deepstack_features=ds)}


def example_3d(processor, doc: dict, feats: torch.Tensor, deep: list[torch.Tensor] | None,
               thw: np.ndarray | None, pre_prompt_mode: str = "3d") -> tuple[dict, int]:
    """One training/val-loss 3D example dict (CPU tensors, ready for answer_loss_parts_3d)."""
    pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    ids, n_answer = build_input_ids(processor, prompt_3d(doc, pre_prompt_mode), len(feats), doc["ground_truth"])
    pos = build_position_ids(ids[0], pad_id, thw)
    attn = torch.ones_like(ids)
    item = {"input_ids": ids, "attention_mask": attn, "position_ids": pos, "feats": feats, "deep": deep}
    return item, n_answer


def _embed_dtype(model) -> torch.dtype:
    return model.get_input_embeddings().weight.dtype


def answer_loss_parts_3d(model, item: dict, n_answer: int):
    """Exact same answer-only CE loss as vica2d.answer_loss_parts, using native mm_encoder_outputs."""
    import torch.nn.functional as F

    device = model.device
    dtype = _embed_dtype(model)
    mm = make_mm_encoder_outputs(item["feats"], item["deep"], device, dtype)
    out = model(
        input_ids=item["input_ids"].to(device),
        attention_mask=item["attention_mask"].to(device),
        position_ids=item["position_ids"].to(device),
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


def answer_3d(model, processor, prompt_text: str, feats: torch.Tensor, deep: list[torch.Tensor] | None,
              thw: np.ndarray | None, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    """Greedy decoding via the full model (works identically on base Qwen3-VL and PeftModel)."""
    tok = processor.tokenizer
    pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    ids, _ = build_input_ids(processor, prompt_text, len(feats), answer_text=None)
    pos = build_position_ids(ids[0], pad_id, thw)
    L = int(ids.shape[1])
    nxt = int(pos[1:].max()) + 1
    device = model.device
    dtype = _embed_dtype(model)
    mm = make_mm_encoder_outputs(feats, deep, device, dtype)

    past, out_ids = None, []
    with torch.inference_mode():
        out = model(
            input_ids=ids.to(device),
            attention_mask=torch.ones((1, L), dtype=torch.long, device=device),
            position_ids=pos.to(device),
            mm_encoder_outputs=mm,
            logits_to_keep=1,
            use_cache=True,
        )
        past = out.past_key_values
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
                past_key_values=past,
                logits_to_keep=1,
                use_cache=True,
            )
            past = out.past_key_values
            next_tok = int(out.logits[0, -1].argmax(-1))

    text = tok.decode(out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    eot = tok.decode(tok.eos_token_id)
    return re.sub(r"\s+", " ", text.split(eot)[0].strip())


def _build_scene_prefix(processor, n_tokens: int, thw: np.ndarray | None):
    """Tokenize and position the shared scene prefix ending right after <|vision_end|>."""
    tok = processor.tokenizer
    pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
    sentinel = "__VICA3D_SENTINEL__"
    msgs = [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": sentinel}]}]
    t0 = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    prefix_text = t0.split(sentinel)[0].replace("<|image_pad|>", "<|image_pad|>" * n_tokens)
    prefix_ids = tok(prefix_text, return_tensors="pt")["input_ids"]
    pos_p = build_position_ids(prefix_ids[0], pad_id, thw)
    return prefix_ids, pos_p


def _prefill_scene_kv(model, prefix_ids: torch.Tensor, pos_p: torch.Tensor,
                      feats: torch.Tensor, deep: list[torch.Tensor] | None):
    """Run one causal prefill over the shared scene prefix and return its base DynamicCache."""
    device = model.device
    dtype = _embed_dtype(model)
    Lp = int(prefix_ids.shape[1])
    mm = make_mm_encoder_outputs(feats, deep, device, dtype)
    with torch.inference_mode():
        out = model(
            input_ids=prefix_ids.to(device),
            attention_mask=torch.ones((1, Lp), dtype=torch.long, device=device),
            position_ids=pos_p.to(device),
            mm_encoder_outputs=mm,
            logits_to_keep=1,
            use_cache=True,
        )
    return out.past_key_values


def _clone_cache(base_cache):
    from transformers.cache_utils import DynamicCache

    cache = DynamicCache()
    for li, layer in enumerate(base_cache.layers):
        cache.update(layer.keys, layer.values, li)
    return cache


def _answer_3d_from_cache(model, processor, prompt_text: str, prefix_ids: torch.Tensor,
                          nxt_p: int, base_cache, max_new_tokens: int = MAX_NEW_TOKENS) -> str:
    """Bit-exact greedy decoding reusing a prefilled scene KV cache."""
    tok = processor.tokenizer
    Lp = int(prefix_ids.shape[1])
    full_ids, _ = build_input_ids(processor, prompt_text,
                                  int((prefix_ids[0] == tok.convert_tokens_to_ids("<|image_pad|>")).sum()),
                                  answer_text=None)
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


def eval_loss_detail_3d(model, processor, docs: list[dict], store: SceneStore,
                        positions_mode: str = "3d", pre_prompt_mode: str = "3d") -> dict:
    """Bit-exact validation loss over 3D docs, prefilling each unique scene KV cache only once."""
    from collections import defaultdict
    import torch.nn.functional as F

    model.eval()
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_scene[d["scene_id"]].append(d)

    totals, contents, eoses = [], [], []
    by_task: dict[str, list[float]] = defaultdict(list)
    device = model.device
    for sid, sdocs in by_scene.items():
        feats, deep, thw = store.get(sid)
        thw_use = thw if positions_mode == "3d" else None
        prefix_ids, pos_p = _build_scene_prefix(processor, len(feats), thw_use)
        Lp = int(prefix_ids.shape[1])
        nxt_p = int(pos_p[1:].max()) + 1
        base_cache = _prefill_scene_kv(model, prefix_ids, pos_p, feats, deep)
        for d in sdocs:
            full_ids, n_answer = build_input_ids(processor, prompt_3d(d, pre_prompt_mode), len(feats), d["ground_truth"])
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
        "val_loss": float(np.mean(totals)),
        "val_loss_content": float(np.mean(contents)),
        "val_loss_eos": float(np.mean(eoses)),
        "val_loss_by_task": {t: float(np.mean(vs)) for t, vs in sorted(by_task.items())},
    }


def score_3d(model, processor, docs: list[dict], store: SceneStore, positions_mode: str = "3d",
             pre_prompt_mode: str = "3d", max_new_tokens: int = MAX_NEW_TOKENS):
    """Evaluate greedy 3D answers across docs using scene-prefix KV caching (bit-exact, ~20-40x faster)."""
    from collections import defaultdict

    model.eval()
    by_scene: dict[str, list[dict]] = defaultdict(list)
    for d in docs:
        by_scene[d["scene_id"]].append(d)

    preds, scores = {}, {}
    for sid, sdocs in by_scene.items():
        feats, deep, thw = store.get(sid)
        thw_use = thw if positions_mode == "3d" else None
        prefix_ids, pos_p = _build_scene_prefix(processor, len(feats), thw_use)
        nxt_p = int(pos_p[1:].max()) + 1
        base_cache = _prefill_scene_kv(model, prefix_ids, pos_p, feats, deep)
        for d in sdocs:
            pred = _answer_3d_from_cache(model, processor, prompt_3d(d, pre_prompt_mode), prefix_ids,
                                         nxt_p, base_cache, max_new_tokens=max_new_tokens)
            preds[d["id"]] = pred
            scores[d["id"]] = score_answer(d, pred)
        del base_cache
    return val_score(docs, scores), preds
