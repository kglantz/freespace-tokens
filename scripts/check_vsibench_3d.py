"""Checks of scripts/vsibench_3d.py's manual path against the model's own code (CPU, Qwen3-VL-2B).

1. One real frame (300 visual tokens): full model forward (input_ids + pixel_values, its own M-RoPE + DeepStack)
   vs. our path (placeholders overwritten with the merger tokens, our image-grid positions, DeepStack passed in).
   Same logits -> placeholder expansion, embedding overwrite and position convention are right.
2. Text only (blind prompt): our greedy loop vs. model.generate(do_sample=False) -> same answer tokens.
3. The 3D path on a real scene runs end to end and gives an answer (skipped with --quick; slow on CPU).

Usage (repo root; needs outputs/scenes/1ada7a0617 incl. frame0_640x480.png, written on the first run from the raw data):
    python scripts/check_vsibench_3d.py [--quick]
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import vsibench_3d as v3  # noqa: E402
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration  # noqa: E402
from lmms_eval.tasks.vsibench.utils import vsibench_doc_to_text  # noqa: E402
from volumetric_reasoning.vsibench import PROMPT_KWARGS, SYSTEM_PROMPT, load_questions  # noqa: E402

M = "Qwen/Qwen3-VL-2B-Instruct"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
model = Qwen3VLForConditionalGeneration.from_pretrained(M, dtype=torch.bfloat16).to(DEV).eval()
proc = AutoProcessor.from_pretrained(M)
tok = proc.tokenizer
pad_id = tok.convert_tokens_to_ids("<|image_pad|>")
docs = [d for d in load_questions() if d["scene_name"] == "1ada7a0617"]
d = next(x for x in docs if x["question_type"] == "object_counting")
prompt = vsibench_doc_to_text(d, PROMPT_KWARGS)

# ---- 1. one frame: full model vs our path ----
FRAME = ROOT / "outputs/scenes/1ada7a0617/frame0_640x480.png"     # cached so the check also runs without the raw data
if FRAME.exists():
    from PIL import Image
    img = np.asarray(Image.open(FRAME).convert("RGB"))
else:
    import cv2
    from volumetric_reasoning.datasets.scannetpp import ScanNetPPIphoneScene
    _, rgb = next(ScanNetPPIphoneScene(ROOT / "data/scannetpp", "1ada7a0617").iter_rgb([0]))
    img = cv2.resize(rgb, (640, 480), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(FRAME), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
msgs = [{"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
text = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
n = 640 * 480
inp = proc(text=[text], images=[img], size={"shortest_edge": n, "longest_edge": n}, return_tensors="pt").to(DEV)
assert inp["image_grid_thw"].tolist() == [[1, 30, 40]]
with torch.inference_mode():
    ref = model(**inp).logits[0, -1].float()
    vis = model.model.visual(inp["pixel_values"].to(torch.bfloat16), grid_thw=inp["image_grid_thw"], return_dict=True)
    merger = vis.pooler_output                                   # (300, 2048)
    deep = vis.deepstack_features                                # list of 3 x (300, 2048)
    ids = v3.build_inputs(proc, prompt, 300)
    assert torch.equal(ids, inp["input_ids"][0].cpu()), "placeholder expansion differs from the processor's"
    rows, cols = np.divmod(np.arange(300), 20)
    thw = np.stack([np.zeros(300, int), rows, cols], 1)        # image grid: t = 0, h = row, w = col
    pos3, sl = v3.position_ids(ids, pad_id, thw)
    own_pos, _ = model.model.get_rope_index(inp["input_ids"], mm_token_type_ids=inp["mm_token_type_ids"],
                                            image_grid_thw=inp["image_grid_thw"])
    print("positions equal to get_rope_index:", torch.equal(pos3, own_pos[:, 0].cpu()))
    lm = model.model.language_model
    emb = lm.embed_tokens(ids[None].to(DEV))
    emb[0, sl] = merger.to(emb.dtype)
    pos = torch.cat([torch.arange(len(ids))[None], pos3]).unsqueeze(1).to(DEV)
    mask = (ids == pad_id)[None].to(DEV)
    h = lm(inputs_embeds=emb, position_ids=pos, visual_pos_masks=mask, deepstack_visual_embeds=list(deep)).last_hidden_state
    ours = model.lm_head(h[0, -1]).float()
    h0 = lm(inputs_embeds=emb, position_ids=pos).last_hidden_state
    ours_nodeep = model.lm_head(h0[0, -1]).float()
cos = lambda a, b: float(a @ b / a.norm() / b.norm())
print(f"logits ours vs model: max abs diff {float((ours - ref).abs().max()):.4f}, cosine {cos(ours, ref):.6f}, "
      f"argmax {int(ours.argmax())} vs {int(ref.argmax())}")
print(f"without DeepStack:    cosine {cos(ours_nodeep, ref):.4f}, argmax {int(ours_nodeep.argmax())}")

# ---- 2. text only: our greedy loop vs generate ----
blind = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": [{"type": "text", "text": prompt}]}]
bids = tok(proc.apply_chat_template(blind, tokenize=False, add_generation_prompt=True), return_tensors="pt")["input_ids"].to(DEV)
with torch.inference_mode():
    gen = model.generate(input_ids=bids, attention_mask=torch.ones_like(bids), max_new_tokens=16, do_sample=False,
                         num_beams=1, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)[0, bids.shape[1]:]
    gen = [t for t in gen.tolist() if t != tok.eos_token_id]
    p3 = torch.arange(bids.shape[1])[None].repeat(3, 1)
    loop = v3.greedy(model, model.model.language_model.embed_tokens(bids), p3, tok.eos_token_id)
print("greedy loop == generate (text only):", loop == gen, repr(tok.decode(loop)))

if "--quick" in sys.argv:
    sys.exit(0)

# ---- 3. 3D path end to end ----
feats, thw3 = v3.scene_tokens(ROOT / "outputs/scenes/1ada7a0617", "features_Qwen3-VL-2B-Instruct.npz")
print("scene tokens:", feats.shape, "thw max", thw3.max(0))
for mode in ("sequential", "3d"):
    ans, L = v3.answer_3d(model, proc, vsibench_doc_to_text(d, dict(PROMPT_KWARGS, pre_prompt=v3.PRE_PROMPT_3D)),
                          feats, thw3 if mode == "3d" else None)
    print(f"{mode}: answer {ans!r} (truth {d['ground_truth']}), sequence {L}")
