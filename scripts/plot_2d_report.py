"""Generate the 5 clean comparison figures for the 2D baseline ladder (Part A, B0, B1a, B1b, B2).

Reads existing logs from runs_2d/ (Part A + old runs) and runs_2d_v2/ (new fixed runs) and writes
PNGs to runs_2d_v2/report_figs/. Skips any figure whose runs have not finished yet.

Usage: python scripts/plot_2d_report.py
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning.vica2d import load_docs  # noqa: E402

OUT = ROOT / "runs_2d_v2" / "report_figs"


def load_log(path: Path):
    rows = [json.loads(line) for line in open(path)]
    tr = [r for r in rows if "train_loss" in r]
    va = [r for r in rows if "val_loss" in r]
    return rows, tr, va


def ema(xs, beta):
    out, m = [], None
    for x in xs:
        m = x if m is None else beta * m + (1 - beta) * x
        out.append(m)
    return out


def fig1_part_a():
    runs = [
        (0, "0\n(blind)", ROOT / "runs_2d/a0_blind/summary.json", "score"),
        (1, "1\n(avg)", ROOT / "runs_2d/a1_single/summary.json", "average_frame"),
        (2, "2", ROOT / "runs_2d/a2_k2/summary.json", "score"),
        (4, "4", ROOT / "runs_2d/a2_k4/summary.json", "score"),
        (8, "8", ROOT / "runs_2d/a2_k8/summary.json", "score"),
        (16, "16", ROOT / "runs_2d/a2_k16/summary.json", "score"),
        (32, "32", ROOT / "runs_2d/a0_k32/summary.json", "score"),
    ]
    if not all(p.exists() for _, _, p, _ in runs):
        return
    data = [(k, lbl, json.loads(p.read_text())[key]) for k, lbl, p, key in runs]
    best1 = json.loads((ROOT / "runs_2d/a1_single/summary.json").read_text())["best_frame"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.05, 1.35]})
    xs = np.arange(len(data))
    ys = [d["overall"] * 100 for _, _, d in data]
    ax1.plot(xs, ys, "o-", color="#1f77b4", lw=2.3, ms=7, label="Untrained Qwen3-VL-4B")
    for x, y in zip(xs, ys):
        ax1.annotate(f"{y:.1f}%", (x, y), textcoords="offset points", xytext=(0, 8),
                     ha="center", fontsize=8.5, fontweight="bold")
    ax1.scatter([1], [best1["overall"] * 100], marker="x", s=70, color="tab:red", lw=2, zorder=5,
                label=f"1-frame best-of-32 ({best1['overall']*100:.1f}%)\n[multiple-testing bias, not real]")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _ in data])
    ax1.set_xlabel("Input frames (640×480, 300 tokens/frame)")
    ax1.set_ylabel("VSI-Bench overall score (%)")
    ax1.set_ylim(20, 86)
    ax1.set_title("Part A: Untrained Frame Scaling (5,130 questions)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8)

    task_map = [
        ("object_size_estimation_MRA:.5:.95:.05", "Obj. Size"),
        ("object_counting_MRA:.5:.95:.05", "Counting"),
        ("obj_appearance_order_accuracy", "App. Order"),
        ("object_rel_distance_accuracy", "Rel. Dist."),
        ("room_size_estimation_MRA:.5:.95:.05", "Room Size"),
        ("object_abs_distance_MRA:.5:.95:.05", "Abs. Dist."),
        ("object_rel_direction_accuracy", "Rel. Dir."),
        ("route_planning_accuracy", "Route Plan"),
    ]
    show_idx = [0, 1, 3, 5, 6]
    colors = ["#7f7f7f", "#bcbd22", "#ff7f0e", "#2ca02c", "#1f77b4"]
    w = 0.16
    tx = np.arange(len(task_map))
    for j, idx in enumerate(show_idx):
        _, lbl, d = data[idx]
        vals = [d[k] * 100 for k, _ in task_map]
        ax2.bar(tx + (j - 2) * w, vals, width=w, color=colors[j], label=f"{lbl.replace(chr(10), ' ')} frames")
    ax2.set_xticks(tx)
    ax2.set_xticklabels([t for _, t in task_map], rotation=22, ha="right", fontsize=8.5)
    ax2.set_ylabel("Task score (%)")
    ax2.set_ylim(0, 85)
    ax2.set_title("Per-Task Scaling (Strong multi-view gain except Route Planning)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=8, ncol=3, loc="upper right")

    fig.tight_layout()
    fig.savefig(OUT / "fig1_partA_frame_scaling.png", dpi=180)
    plt.close(fig)
    print("wrote fig1_partA_frame_scaling.png")


def fig2_b0():
    lrs = [("1e-5", "#7f7f7f"), ("3e-5", "#2ca02c"), ("1e-4", "#ff7f0e"), ("2e-4", "#d62728")]
    paths = [(lr, col, ROOT / f"runs_2d_v2/b0_lr{lr}/log.jsonl") for lr, col in lrs]
    if not all(p.exists() for _, _, p in paths):
        return

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for lr, col, p in paths:
        _, tr, va = load_log(p)
        xs = [r["step"] - 1 for r in tr] + [va[-1]["step"]]
        ys = [r["train_loss"] for r in tr] + [va[-1]["val_loss"]]
        gxs = [r["step"] for r in tr]
        gys = [r["grad_norm"] for r in tr]
        lw = 2.4 if lr == "3e-5" else 1.6
        tag = f"lr={lr} (sweet spot)" if lr == "3e-5" else f"lr={lr}"
        axes[0].plot(xs, ys, "o-", color=col, lw=lw, ms=3, label=tag)
        ys_log = [max(y, 1e-9) for y in ys]
        axes[1].semilogy(xs, ys_log, "o-", color=col, lw=lw, ms=3, label=tag)
        axes[2].plot(gxs, gys, "o-", color=col, lw=lw, ms=3, label=tag)

    axes[0].set_title("B0 (1 question, C=4 tok): Linear Loss")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_ylim(bottom=-0.02)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Log-Scale Loss (Exposes Overshoot Rebound)")
    axes[1].set_xlabel("Optimizer step")
    axes[1].set_ylabel("Loss (log scale, exact 0 clipped at 1e-9)")
    axes[1].annotate("2e-4: 3,100× rebound\n(3.0e-8 → 9.3e-5)", xy=(8, 9.34e-5), xytext=(12, 2e-3),
                     arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8, color="#d62728")
    axes[1].annotate("3e-5: exact 0.0\nat step 26", xy=(26, 1e-9), xytext=(15, 2e-8),
                     arrowprops=dict(arrowstyle="->", color="#2ca02c"), fontsize=8, color="#2ca02c")
    axes[1].grid(alpha=0.25, which="both")

    axes[2].axhline(1.0, color="black", ls="--", lw=1, alpha=0.6, label="clip = 1.0")
    axes[2].set_title("Pre-Clip Gradient Norm")
    axes[2].set_xlabel("Optimizer step")
    axes[2].set_ylabel("L2 gradient norm")
    axes[2].set_ylim(bottom=-0.05)
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.suptitle("B0: Single-Example Learning-Rate Calibration (P = 16.5M, r=8 all-linear, dropout=0, constant LR)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_b0_lr_probe.png", dpi=180)
    plt.close(fig)
    print("wrote fig2_b0_lr_probe.png")


def fig3_b1a():
    needed = [
        ROOT / "runs_2d_v2/b1a_blind_0f/log.jsonl",
        ROOT / "runs_2d_v2/b1a_visual_32f/log.jsonl",
        ROOT / "runs_2d_v2/b1a_mb_blind_0f/log.jsonl",
        ROOT / "runs_2d_v2/b1a_mb_visual_32f/log.jsonl",
        ROOT / "runs_2d_v2/b1a_mb_blind_0f/predictions.json",
        ROOT / "runs_2d_v2/b1a_mb_visual_32f/predictions.json",
    ]
    if not all(p.exists() for p in needed):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1.15, 1.15]})

    for name, lbl, col, ls in [
        ("b1a_blind_0f", "Blind 0f — Full-Batch (MRA 0.13→0.40)", "#d62728", "--"),
        ("b1a_visual_32f", "Visual 32f — Full-Batch (MRA 0.60→0.992)", "#1f77b4", "--"),
        ("b1a_mb_blind_0f", "Blind 0f — Mini-Batch (MRA 0.13→0.47)", "#ff7f0e", "-"),
        ("b1a_mb_visual_32f", "Visual 32f — Mini-Batch (MRA 0.60→0.988)", "#2ca02c", "-"),
    ]:
        _, tr, va = load_log(ROOT / "runs_2d_v2" / name / "log.jsonl")
        if "mb_" in name:
            xs = [r["step"] for r in va]
            ys = [r["val_loss"] for r in va]
        else:
            xs = [r["step"] - 1 for r in tr] + [va[-1]["step"]]
            ys = [r["train_loss"] for r in tr] + [va[-1]["val_loss"]]
        ax1.plot(xs, ys, "o" + ls, color=col, lw=2, ms=3.5, label=lbl)

    ax1.axhline(0.1918, color="black", ls=":", lw=1.4, label="Exact blind Bayes floor (0.192 nats/tok)")
    ax1.set_title("B1a: All 24 Room-Size Questions (23/24 share identical prompts)")
    ax1.set_xlabel("Optimizer step (lr=5e-5 constant, r=8, dropout=0)")
    ax1.set_ylabel("Full-set cross-entropy loss")
    ax1.set_ylim(0, 4.0)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, loc="upper right")

    # Right panel: Template 1 (5 rooms with byte-for-byte identical prompt)
    docs = [d for d in load_docs("train") if d["question_type"] == "room_size_estimation"]
    by_p = defaultdict(list)
    for d in docs:
        by_p[d["question"]].append(d)
    t1_docs = sorted(by_p.values(), key=lambda ds: -len(ds))[0]
    t1_docs = sorted(t1_docs, key=lambda d: float(d["ground_truth"]))
    pb = json.loads((ROOT / "runs_2d_v2/b1a_mb_blind_0f/predictions.json").read_text())["end"]
    pv = json.loads((ROOT / "runs_2d_v2/b1a_mb_visual_32f/predictions.json").read_text())["end"]

    y_pos = np.arange(len(t1_docs))
    gts = [float(d["ground_truth"]) for d in t1_docs]
    b_vals = [float(pb[d["id"]]) for d in t1_docs]
    v_vals = [float(pv[d["id"]]) for d in t1_docs]

    ax2.scatter(gts, y_pos, s=110, facecolors="none", edgecolors="black", lw=2, zorder=4, label="Ground Truth (m²)")
    ax2.scatter(b_vals, y_pos, s=65, marker="x", color="#d62728", lw=2.2, zorder=5, label="Blind 0f (collapses to 14.02)")
    ax2.scatter(v_vals, y_pos, s=65, marker="o", color="#2ca02c", zorder=6, label="Visual 32f (reads 32 images)")
    for y, gt, bv, vv in zip(y_pos, gts, b_vals, v_vals):
        ax2.plot([gt, bv], [y, y], color="#d62728", alpha=0.35, lw=1.2)
        dy = -0.26 if y == len(t1_docs) - 1 else 0.16
        ax2.text(vv + 0.45, y + dy, f"{vv:.2f}", fontsize=8.5, color="#1a7f1a", fontweight="bold")
    ax2.axvline(14.02, color="#d62728", ls=":", lw=1, alpha=0.6)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"Scene {d['scene_id'][:6]}\n(GT={d['ground_truth']} m²)" for d in t1_docs], fontsize=8.5)
    ax2.set_xlabel("Predicted room area (m²)")
    ax2.set_xlim(4, 22.8)
    ax2.set_ylim(-0.55, 4.55)
    ax2.set_title("Template 1: 5 Rooms with Byte-Identical Text Prompt")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.suptitle("B1a: Proof of Visual Grounding (Same Text, Different Rooms → Only 32-Frame Model Separates Them)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_b1a_visual_grounding.png", dpi=180)
    plt.close(fig)
    print("wrote fig3_b1a_visual_grounding.png")


def fig4_b1b():
    p_old = ROOT / "runs_2d/b1_overfit/log.jsonl"
    p_clean = ROOT / "runs_2d_v2/b1b_clean/log.jsonl"
    p_fixed = ROOT / "runs_2d_v2/b1b_fixed/log.jsonl"
    if not (p_old.exists() and p_clean.exists() and p_fixed.exists()):
        print("skipping fig4 (waiting for b1b_fixed)")
        return

    _, tr_old, va_old = load_log(p_old)
    _, tr_cln, va_cln = load_log(p_clean)
    _, tr_fix, va_fix = load_log(p_fixed)
    s_old = json.loads((ROOT / "runs_2d/b1_overfit/summary.json").read_text())
    s_fix = json.loads((ROOT / "runs_2d_v2/b1b_fixed/summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
    ax1, ax2, ax3, ax4 = axes.flat

    # (1) Full train-set loss comparison
    ax1.plot([r["step"] for r in va_old], [r["val_loss"] for r in va_old], "s--", color="#d62728", lw=1.8, ms=4,
             label=f"Old b1_overfit (lr=2e-4, r=16, drop=0.05) → {va_old[-1]['val_loss']:.3f}, score={s_old['val_score_end']['overall']:.3f}")
    ax1.plot([r["step"] for r in va_cln], [r["val_loss"] for r in va_cln], "^:", color="#ff7f0e", lw=1.8, ms=4,
             label=f"Diagnostic b1b_clean (const lr=5e-5, r=8) → noise floor ~{va_cln[-1]['val_loss']:.3f}")
    ax1.plot([r["step"] for r in va_fix], [r["val_loss"] for r in va_fix], "o-", color="#2ca02c", lw=2.3, ms=4,
             label=f"Fixed b1b_fixed (cosine lr=8e-5, r=8, drop=0) → {va_fix[-1]['val_loss']:.4f}, score={s_fix['val_score_end']['overall']:.3f}")
    ax1.set_title("Full-Set Loss on All 40 Questions (Scene 07e6f56969)")
    ax1.set_xlabel("Optimizer step (grad_accum=4, 10 steps/epoch)")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_ylim(bottom=-0.03)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.8)

    # (2) Log-scale loss comparison
    ax2.semilogy([r["step"] for r in va_old], [max(r["val_loss"], 1e-6) for r in va_old], "s--", color="#d62728", lw=1.8, ms=4, label="Old b1_overfit (stalls at 0.078)")
    ax2.semilogy([r["step"] for r in va_cln], [max(r["val_loss"], 1e-6) for r in va_cln], "^:", color="#ff7f0e", lw=1.8, ms=4, label="Constant lr=5e-5 (mini-batch floor ~0.16)")
    ax2.semilogy([r["step"] for r in va_fix], [max(r["val_loss"], 1e-6) for r in va_fix], "o-", color="#2ca02c", lw=2.3, ms=4, label=f"Fixed cosine lr=8e-5 (converges to {va_fix[-1]['val_loss']:.4f})")
    ax2.set_title("Log-Scale Full-Set Loss")
    ax2.set_xlabel("Optimizer step")
    ax2.set_ylabel("Loss (log scale)")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=8)

    # (3) Pre-clip gradient norm
    ax3.plot([r["step"] for r in tr_old], [r["grad_norm"] for r in tr_old], color="#d62728", alpha=0.65, lw=1.1, label="Old b1_overfit (85% clipped)")
    ax3.plot([r["step"] for r in tr_cln], [r["grad_norm"] for r in tr_cln], color="#ff7f0e", alpha=0.65, lw=1.1, label="Constant lr=5e-5 (spiking to 32)")
    ax3.plot([r["step"] for r in tr_fix], [r["grad_norm"] for r in tr_fix], color="#2ca02c", lw=1.5, label="Fixed b1b_fixed (decays cleanly to ~0)")
    ax3.axhline(1.0, color="black", ls="--", lw=1, alpha=0.6, label="clip = 1.0")
    ax3.set_title("Pre-Clip Gradient Norm")
    ax3.set_xlabel("Optimizer step")
    ax3.set_ylabel("L2 gradient norm")
    ax3.set_ylim(0, 35)
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8)

    # (4) Per-task + EOS breakdown of b1b_fixed
    task_cols = {
        "object_abs_distance": ("#1f77b4", "Abs. distance (15)"),
        "object_size_estimation": ("#2ca02c", "Obj. size (14)"),
        "object_rel_distance": ("#9467bd", "Rel. distance (6)"),
        "object_counting": ("#ff7f0e", "Counting (4)"),
        "room_size_estimation": ("#d62728", "Room size (1)"),
    }
    vsteps = [r["step"] for r in va_fix]
    for t, (col, lbl) in task_cols.items():
        ax4.plot(vsteps, [r["val_loss_by_task"][t] for r in va_fix], "o-", color=col, lw=1.6, ms=3, label=lbl)
    ax4.plot(vsteps, [r["val_loss_eos"] for r in va_fix], "x--", color="black", lw=1.3, ms=4, label="<|im_end|> (format)")
    ax4.set_title("b1b_fixed: Per-Task & Format (<|im_end|>) Decomposition")
    ax4.set_xlabel("Optimizer step")
    ax4.set_ylabel("Cross-entropy loss")
    ax4.set_ylim(bottom=-0.05)
    ax4.grid(alpha=0.25)
    ax4.legend(fontsize=7.8)

    fig.suptitle("B1b: Single-Scene 40-Question Overfit — Old Broken vs. Constant-LR Floor vs. Cosine-Fixed",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_b1b_single_scene_overfit.png", dpi=180)
    plt.close(fig)
    print("wrote fig4_b1b_single_scene_overfit.png")


def fig5_b2():
    p_old = ROOT / "runs_2d/b3_k32/log.jsonl"
    p_new = ROOT / "runs_2d_v2/b2_k32/log.jsonl"
    p_bld = ROOT / "runs_2d_v2/b2_blind/log.jsonl"
    if not (p_old.exists() and p_new.exists()):
        print("skipping fig5 (waiting for b2_k32)")
        return

    _, tr_old, _ = load_log(p_old)
    _, tr_new, va_new = load_log(p_new)
    has_bld = p_bld.exists()
    if has_bld:
        _, _, va_bld = load_log(p_bld)

    s_old = json.loads((ROOT / "runs_2d/b3_k32/summary.json").read_text())
    s_new = json.loads((ROOT / "runs_2d_v2/b2_k32/summary.json").read_text())
    s_bld = json.loads((ROOT / "runs_2d_v2/b2_blind/summary.json").read_text()) if has_bld else None

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2))
    ax1, ax2, ax3, ax4 = axes.flat

    def to_ep(step, total_steps):
        return 2.0 * step / total_steps

    # (1) Zoomed Train vs Val Loss (same unstratified task mix — no apples-to-oranges old stratified line!)
    ax1.plot([to_ep(r["step"], 336) for r in tr_new], [r["train_loss"] for r in tr_new],
             color="#ff7f0e", alpha=0.22, lw=0.7, label="b2_k32 train (raw, every step)")
    ax1.plot([to_ep(r["step"], 336) for r in tr_new], ema([r["train_loss"] for r in tr_new], 0.90),
             color="#ff7f0e", lw=2.0, label="b2_k32 train (EMA 0.90)")
    ax1.plot([to_ep(r["step"], 336) for r in va_new], [r["val_loss"] for r in va_new], "o-", color="#1f77b4",
             lw=2.3, ms=5, label="b2_k32 val (120 Qs, unstratified)")
    if has_bld:
        ax1.plot([to_ep(r["step"], 336) for r in va_bld], [r["val_loss"] for r in va_bld], "^--", color="#666666",
                 lw=1.8, ms=4.5, label="b2_blind val (0 frames, matched)")
    ax1.axhline(0.92, color="black", ls=":", lw=1.2, alpha=0.7, label="Est. trailing-digit Bayes floor (~0.92)")
    ax1.axvline(1.0, color="grey", ls=":", lw=1)
    ax1.set_title("B2 Loss vs. Epoch (Matched Unstratified Task Mix)")
    ax1.set_xlabel("Epoch (epoch 1 = first pass over 2,682 Qs)")
    ax1.set_ylabel("Cross-entropy loss (lower = better)")
    ax1.set_ylim(0.65, 1.95)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper right")

    # (2) Per-Task Val Loss AFTER format adaptation (Epoch 0.25 -> 2.00)
    va_post = [r for r in va_new if r["step"] >= 42]
    veps = [to_ep(r["step"], 336) for r in va_post]
    task_cols = {
        "room_size_estimation": ("#d62728", "Room size [n=1] (1.43 → 1.24)"),
        "object_size_estimation": ("#2ca02c", "Obj. size [n=22] (1.44 → 1.35)"),
        "object_counting": ("#ff7f0e", "Counting [n=16] (0.97 → 1.03)"),
        "object_abs_distance": ("#1f77b4", "Abs. dist. [n=75] (0.97 → 0.95)"),
        "object_rel_distance": ("#9467bd", "Rel. dist. [n=6, A/B/C/D] (0.69 → 0.51)"),
    }
    for t, (col, lbl) in task_cols.items():
        ax2.plot(veps, [r["val_loss_by_task"][t] for r in va_post], "o-", color=col, lw=2.0, ms=4.5, label=lbl)
    ax2.axvline(1.0, color="grey", ls=":", lw=1)
    ax2.set_title("Per-Task Held-Out Val Loss AFTER Epoch 0.25")
    ax2.set_xlabel("Epoch (zoomed past initial format drop)")
    ax2.set_ylabel("Cross-entropy loss")
    ax2.set_ylim(0.42, 1.56)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=7.6, loc="center right", bbox_to_anchor=(0.99, 0.42))

    # (3) Pre-clip gradient norm comparison
    c_old = 100 * sum(r["grad_norm"] > 1.0 for r in tr_old) / len(tr_old)
    c_new = 100 * sum(r["grad_norm"] > 1.0 for r in tr_new) / len(tr_new)
    ax3.plot([to_ep(r["step"], 672) for r in tr_old], [r["grad_norm"] for r in tr_old],
             color="#d62728", alpha=0.45, lw=0.9, label=f"Old b3_k32 (lr=2e-4, r=16: {c_old:.1f}% clipped)")
    ax3.plot([to_ep(r["step"], 336) for r in tr_new], [r["grad_norm"] for r in tr_new],
             color="#1f77b4", alpha=0.85, lw=1.2, label=f"New b2_k32 (lr=5e-5, r=8: {c_new:.1f}% clipped)")
    ax3.axhline(1.0, color="black", ls="--", lw=1, alpha=0.7, label="clip = 1.0")
    ax3.axvline(1.0, color="grey", ls=":", lw=1)
    ax3.set_title("Pre-Clip Gradient Norm (Old vs. Fixed B2)")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("L2 gradient norm")
    ax3.set_ylim(0, 12)
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8)

    # (4) Held-out 728-Q Val Score by Task
    tasks = [
        ("object_abs_distance", "Abs. Dist"),
        ("object_counting", "Counting"),
        ("object_rel_distance", "Rel. Dist"),
        ("object_size_estimation", "Obj. Size"),
        ("room_size_estimation", "Room Size"),
        ("overall", "OVERALL"),
    ]
    tx = np.arange(len(tasks))
    w = 0.20
    series = [
        ("b2_blind (0f)", s_bld["val_score_end"] if s_bld else None, "#7f7f7f"),
        ("Untrained (32f)", s_old["val_score_start"], "#ff7f0e"),
        ("Old b3_k32 (32f)", s_old["val_score_end"], "#d62728"),
        ("New b2_k32 (32f)", s_new["val_score_end"], "#2ca02c"),
    ]
    for j, (lbl, sc, col) in enumerate(series):
        if sc is None:
            continue
        vals = [sc[k] * 100 for k, _ in tasks]
        bars = ax4.bar(tx + (j - 1.5) * w, vals, width=w, color=col, label=lbl)
        if lbl.startswith("New"):
            for b, v in zip(bars, vals):
                ax4.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom",
                         fontsize=7.5, fontweight="bold", color="#1a7f1a")
    ax4.set_xticks(tx)
    ax4.set_xticklabels([t for _, t in tasks], fontsize=8.5)
    ax4.set_ylabel("Held-out val score (%)")
    ax4.set_ylim(0, 98)
    ax4.set_title("Held-Out Val Performance (728 Qs, 5 Unseen Scenes)")
    ax4.grid(axis="y", alpha=0.25)
    ax4.legend(fontsize=7.8, loc="upper left", ncol=2)

    fig.suptitle("B2: Full 2D Fine-Tuning (24 Train → 5 Unseen Val Scenes) — Loss, Per-Task Learning & Val Score",
                 fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_b2_full_finetuning.png", dpi=180)
    plt.close(fig)
    print("wrote fig5_b2_full_finetuning.png")


def fig6_raw_every_step():
    paths = [
        ROOT / "runs_2d_v2/b0_lr3e-5/log.jsonl",
        ROOT / "runs_2d_v2/b1a_mb_visual_32f/log.jsonl",
        ROOT / "runs_2d_v2/b1a_mb_blind_0f/log.jsonl",
        ROOT / "runs_2d_v2/b1b_fixed/log.jsonl",
        ROOT / "runs_2d_v2/b2_k32/log.jsonl",
        ROOT / "runs_2d_v2/b2_blind/log.jsonl",
    ]
    if not all(p.exists() for p in paths):
        return

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8))
    ax0, ax1, ax2, ax3 = axes.flat

    # (0) B0 raw every step
    _, tr, va = load_log(paths[0])
    xs = [r["step"] - 1 for r in tr] + [va[-1]["step"]]
    ys = [r["train_loss"] for r in tr] + [va[-1]["val_loss"]]
    ax0.plot(xs, ys, "o-", color="#2ca02c", lw=1.8, ms=4, label="Exact loss every step (lr=3e-5)")
    ax0.set_title("B0 (1 Q, C=4 tok): Raw Every Step (Zero Smoothing)")
    ax0.set_xlabel("Optimizer step")
    ax0.set_ylabel("Cross-entropy loss")
    ax0.set_ylim(bottom=-0.02)
    ax0.grid(alpha=0.25)
    ax0.legend(fontsize=8)

    # (1) B1a mini-batch raw every step
    _, tr_v, va_v = load_log(paths[1])
    _, tr_b, va_b = load_log(paths[2])
    ax1.plot([r["step"] - 1 for r in tr_b], [r["train_loss"] for r in tr_b], color="#d62728", alpha=0.45, lw=1.0,
             label="Blind 0f mini-batch (raw, pre-step)")
    ax1.plot([r["step"] for r in va_b], [r["val_loss"] for r in va_b], "s-", color="#d62728", lw=1.8, ms=3.5,
             label="Blind 0f full-set (post-step)")
    ax1.plot([r["step"] - 1 for r in tr_v], [r["train_loss"] for r in tr_v], color="#2ca02c", alpha=0.45, lw=1.0,
             label="Visual 32f mini-batch (raw, pre-step)")
    ax1.plot([r["step"] for r in va_v], [r["val_loss"] for r in va_v], "o-", color="#2ca02c", lw=1.8, ms=3.5,
             label="Visual 32f full-set (post-step)")
    ax1.axhline(0.1918, color="black", ls=":", lw=1.2, label="Blind Bayes floor (0.192)")
    ax1.set_title("B1a (24 Rooms, grad_accum=4): Raw Mini-Batch + Full-Set")
    ax1.set_xlabel("Optimizer step")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_ylim(0, 4.1)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.5)

    # (2) B1b fixed raw every step
    _, tr_f, va_f = load_log(paths[3])
    ax2.plot([r["step"] - 1 for r in tr_f], [r["train_loss"] for r in tr_f], color="#ff7f0e", alpha=0.55, lw=1.0,
             label="Mini-batch loss (raw, pre-step, every step)")
    ax2.plot([r["step"] for r in va_f], [r["val_loss"] for r in va_f], "o-", color="#1f77b4", lw=2.0, ms=4,
             label="Full 40-Q set loss (post-step, every epoch)")
    ax2.set_title("B1b (40 Qs, 1 Scene): Raw Every Step → 0.0053, 40/40 Exact")
    ax2.set_xlabel("Optimizer step")
    ax2.set_ylabel("Cross-entropy loss")
    ax2.set_ylim(bottom=-0.03)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    # (3) B2 raw every step (zero EMA!)
    _, tr_k, va_k = load_log(paths[4])
    _, tr_0, va_0 = load_log(paths[5])
    ax3.plot([r["step"] for r in tr_0], [r["train_loss"] for r in tr_0], color="#7f7f7f", alpha=0.45, lw=0.8,
             label="b2_blind train (raw, every step)")
    ax3.plot([r["step"] for r in va_0], [r["val_loss"] for r in va_0], "^--", color="#4d4d4d", lw=1.8, ms=4.5,
             label="b2_blind val (120 Qs, unstratified)")
    ax3.plot([r["step"] for r in tr_k], [r["train_loss"] for r in tr_k], color="#ff7f0e", alpha=0.65, lw=0.9,
             label="b2_k32 train (raw, every step, zero EMA)")
    ax3.plot([r["step"] for r in va_k], [r["val_loss"] for r in va_k], "o-", color="#1f77b4", lw=2.2, ms=5,
             label="b2_k32 val (120 Qs, unstratified)")
    ax3.axvline(168.5, color="grey", ls=":", lw=1)
    ax3.set_title("B2 (2,682 Train → 5 Val Scenes): Raw Every Step (Zero EMA)")
    ax3.set_xlabel("Optimizer step (epoch 1 ends at 168)")
    ax3.set_ylabel("Cross-entropy loss")
    ax3.set_ylim(0.5, 3.4)
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=7.5)

    fig.suptitle("Complete 2D Ladder — Unsmoothed Raw Every-Step Curves (Zero EMA)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_raw_every_step.png", dpi=180)
    plt.close(fig)
    print("wrote fig6_raw_every_step.png")


def fig7_vsibench_summary():
    paths = [
        ROOT / "runs_2d/a0_blind/summary.json",
        ROOT / "runs_2d_v2/vsi_b2_blind/summary.json",
        ROOT / "runs_2d/a0_k32/summary.json",
        ROOT / "runs_2d/vsi_b3_k32/summary.json",
        ROOT / "runs_2d_v2/vsi_b2_k32/summary.json",
    ]
    if not all(p.exists() for p in paths):
        print("skipping fig7 (waiting for vsi_b2_k32)")
        return

    s_a0b, s_b2b, s_a032, s_old, s_new = [json.loads(p.read_text())["score"] for p in paths]
    tasks = [
        ("object_abs_distance_MRA:.5:.95:.05", "Abs. Dist\n(seen)"),
        ("object_counting_MRA:.5:.95:.05", "Counting\n(seen)"),
        ("object_rel_distance_accuracy", "Rel. Dist\n(seen)"),
        ("object_size_estimation_MRA:.5:.95:.05", "Obj. Size\n(seen)"),
        ("room_size_estimation_MRA:.5:.95:.05", "Room Size\n(seen)"),
        ("obj_appearance_order_accuracy", "App. Order\n(unseen)"),
        ("object_rel_direction_accuracy", "Rel. Dir\n(unseen)"),
        ("route_planning_accuracy", "Route Plan\n(unseen)"),
        ("overall", "OVERALL"),
    ]
    fig, ax = plt.subplots(figsize=(13.5, 4.8))
    tx = np.arange(len(tasks))
    w = 0.19
    series = [
        ("b2_blind FT (0f, 38.4%)", s_b2b, "#7f7f7f"),
        ("Untrained Qwen3-VL (32f, 55.6%)", s_a032, "#ff7f0e"),
        ("Old overfit b3_k32 (32f, 55.6%)", s_old, "#d62728"),
        ("New clean b2_k32 best (32f, 56.5%)", s_new, "#2ca02c"),
    ]
    for j, (lbl, sc, col) in enumerate(series):
        vals = [sc[k] * 100 for k, _ in tasks]
        bars = ax.bar(tx + (j - 1.5) * w, vals, width=w, color=col, label=lbl)
        if lbl.startswith("New"):
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom",
                        fontsize=7.8, fontweight="bold", color="#1a7f1a")
    ax.axvline(4.5, color="black", ls=":", lw=1.1, alpha=0.6)
    ax.axvline(7.5, color="black", ls="-", lw=1.0, alpha=0.35)
    ax.text(2.0, 84.5, "5 Tasks in ViCA Training", ha="center", fontsize=8.5, color="#333333", style="italic")
    ax.text(6.0, 84.5, "3 Unseen VSI-Bench Tasks", ha="center", fontsize=8.5, color="#333333", style="italic")
    ax.set_xticks(tx)
    ax.set_xticklabels([t for _, t in tasks], fontsize=8.5)
    ax.set_ylabel("VSI-Bench score (%)")
    ax.set_ylim(0, 91)
    ax.set_title("External Benchmark: VSI-Bench (5,130 Questions, 288 Unseen Videos)", pad=28, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT / "fig7_vsibench_summary.png", dpi=180)
    plt.close(fig)
    print("wrote fig7_vsibench_summary.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_part_a()
    fig2_b0()
    fig3_b1a()
    fig4_b1b()
    fig5_b2()
    fig6_raw_every_step()
    fig7_vsibench_summary()


if __name__ == "__main__":
    main()
