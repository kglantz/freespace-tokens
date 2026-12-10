"""Generate the 5 clean comparison figures for the Stage 3D-1 ladder (Part A, B0, B1a, B1b, B2)
side-by-side against our verified 2D baseline runs (runs_2d_v2/).

Writes PNGs to runs_3d/report_figs/. Skips any figure whose runs have not finished yet.

Usage: venv/bin/python scripts/plot_3d_report.py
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

OUT = ROOT / "runs_3d" / "report_figs"
TASKS = [
    ("object_abs_distance", "Abs. Dist.\n(472)"),
    ("object_counting", "Counting\n(84)"),
    ("object_rel_distance", "Rel. Dist.\n(30)"),
    ("object_size_estimation", "Obj. Size\n(137)"),
    ("room_size_estimation", "Room Size\n(5)"),
]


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
    specs = [
        ("a0_2d_blind", "2D Blind\n(0f)", "#7f7f7f"),
        ("a0_3d_seq_nods", "3D Seq\n(DS OFF)", "#ff9896"),
        ("a0_3d_3d_nods", "3D M-RoPE\n(DS OFF)", "#ffbb78"),
        ("a0_3d_seq_ds", "3D Seq\n(DS ON)", "#98df8a"),
        ("a0_3d_3d_ds", "3D M-RoPE\n(DS ON)", "#2ca02c"),
        ("a0_2d_k32", "2D Visual\n(32f)", "#1f77b4"),
    ]
    paths = [(n, lbl, col, ROOT / "runs_3d" / n / "summary.json") for n, lbl, col in specs]
    if not all(p.exists() for _, _, _, p in paths):
        return
    data = [(n, lbl, col, json.loads(p.read_text())) for n, lbl, col, p in paths]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), gridspec_kw={"width_ratios": [1.0, 1.35]})
    xs = np.arange(len(data))
    ovs = [d["val_score_start"]["overall"] * 100 for _, _, _, d in data]
    vls = [d["best_val_loss"] for _, _, _, d in data]
    bars = ax1.bar(xs, ovs, color=[c for _, _, c, _ in data], edgecolor="black", lw=0.7)
    for b, ov, vl in zip(bars, ovs, vls):
        ax1.text(b.get_x() + b.get_width() / 2, ov + 1.0, f"{ov:.1f}%\n({vl:.2f})",
                 ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([lbl for _, lbl, _, _ in data], fontsize=8.3)
    ax1.set_ylabel("ViCA Val Overall Score (%)  [val_loss in parens]")
    ax1.set_ylim(0, 63)
    ax1.set_title("3D-Part A: Zero-Shot Score & Loss (728 Val Qs, No Training)")
    ax1.grid(axis="y", alpha=0.25)

    show = [0, 2, 3, 4, 5]
    w = 0.16
    tx = np.arange(len(TASKS))
    for j, idx in enumerate(show):
        _, lbl, col, d = data[idx]
        vals = [d["val_score_start"][k] * 100 for k, _ in TASKS]
        ax2.bar(tx + (j - 2) * w, vals, width=w, color=col, edgecolor="black", lw=0.5,
                label=lbl.replace("\n", " "))
    ax2.set_xticks(tx)
    ax2.set_xticklabels([t for _, t in TASKS], fontsize=8.5)
    ax2.set_ylabel("Task score (%)")
    ax2.set_ylim(0, 78)
    ax2.set_title("Per-Task Zero-Shot Breakdown (3D+DS Beats 2D on Counting!)")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(fontsize=7.8, ncol=2, loc="upper left")

    fig.suptitle("Stage 3D-1 Part A: Zero-Shot Surface Tokens (DeepStack Ablation & 3D M-RoPE vs. 2D)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig1_partA_3d_zeroshot.png", dpi=180)
    plt.close(fig)
    print("wrote fig1_partA_3d_zeroshot.png")


def fig2_b0():
    lrs = [("1e-5", "#7f7f7f"), ("3e-5", "#2ca02c"), ("1e-4", "#ff7f0e"), ("2e-4", "#d62728")]
    paths = [(lr, col, ROOT / f"runs_3d/b0_lr{lr}/log.jsonl") for lr, col in lrs]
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
        tag = f"lr={lr} (smooth)" if lr == "3e-5" else f"lr={lr}"
        axes[0].plot(xs, ys, "o-", color=col, lw=lw, ms=3, label=tag)
        axes[1].semilogy(xs, [max(y, 1e-9) for y in ys], "o-", color=col, lw=lw, ms=3, label=tag)
        axes[2].plot(gxs, gys, "o-", color=col, lw=lw, ms=3, label=tag)

    axes[0].set_title("3D-B0 (1 Q, C=4 tok): Linear Loss")
    axes[0].set_xlabel("Optimizer step")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_ylim(bottom=-0.02)
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].set_title("Log-Scale Loss")
    axes[1].set_xlabel("Optimizer step")
    axes[1].set_ylabel("Loss (log scale)")
    axes[1].grid(alpha=0.25, which="both")
    axes[1].legend(fontsize=8)

    axes[2].axhline(1.0, color="black", ls="--", lw=1, alpha=0.6, label="clip = 1.0")
    axes[2].set_title("Pre-Clip Gradient Norm")
    axes[2].set_xlabel("Optimizer step")
    axes[2].set_ylabel("L2 gradient norm")
    axes[2].set_ylim(bottom=-0.05)
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.suptitle("3D-B0: Single-Example LR Calibration (3D M-RoPE + DeepStack, LoRA r=8, P=16.5M)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig2_b0_3d_lr_probe.png", dpi=180)
    plt.close(fig)
    print("wrote fig2_b0_3d_lr_probe.png")


def fig3_b1a():
    needed = [
        ROOT / "runs_3d/b1a_3d/log.jsonl",
        ROOT / "runs_3d/b1a_sequential/log.jsonl",
        ROOT / "runs_3d/b1a_3d/predictions.json",
        ROOT / "runs_2d_v2/b1a_mb_blind_0f/log.jsonl",
        ROOT / "runs_2d_v2/b1a_mb_visual_32f/log.jsonl",
        ROOT / "runs_2d_v2/b1a_mb_blind_0f/predictions.json",
        ROOT / "runs_2d_v2/b1a_mb_visual_32f/predictions.json",
    ]
    if not all(p.exists() for p in needed):
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8))
    curves = [
        (ROOT / "runs_2d_v2/b1a_mb_blind_0f/log.jsonl", "2D Blind 0f (MRA 13.3% → 47.1%)", "#d62728", "--"),
        (ROOT / "runs_3d/b1a_sequential/log.jsonl", "3D Sequential + DS (MRA 46.2% → 87.5%)", "#ff7f0e", "-."),
        (ROOT / "runs_3d/b1a_3d/log.jsonl", "3D M-RoPE + DS (MRA 45.8% → 91.7%)", "#2ca02c", "-"),
        (ROOT / "runs_2d_v2/b1a_mb_visual_32f/log.jsonl", "2D Visual 32f (MRA 59.6% → 98.8%)", "#1f77b4", "--"),
    ]
    for path, lbl, col, ls in curves:
        _, _, va = load_log(path)
        ax1.plot([r["step"] for r in va], [r["val_loss"] for r in va], "o" + ls, color=col, lw=2.1, ms=3.8, label=lbl)
    ax1.axhline(0.1918, color="black", ls=":", lw=1.4, label="Exact blind Bayes floor (0.192)")
    ax1.set_title("3D-B1a: All 24 Room-Size Questions (3D M-RoPE Beats Seq & Blind)")
    ax1.set_xlabel("Optimizer step (lr=5e-5 constant, grad_accum=4, r=8)")
    ax1.set_ylabel("Full-set cross-entropy loss")
    ax1.set_ylim(0, 3.6)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8, loc="upper right")

    docs = [d for d in load_docs("train") if d["question_type"] == "room_size_estimation"]
    by_p = defaultdict(list)
    for d in docs:
        by_p[d["question"]].append(d)
    t1_docs = sorted(sorted(by_p.values(), key=lambda ds: -len(ds))[0], key=lambda d: float(d["ground_truth"]))
    pb = json.loads((ROOT / "runs_2d_v2/b1a_mb_blind_0f/predictions.json").read_text())["end"]
    pv = json.loads((ROOT / "runs_2d_v2/b1a_mb_visual_32f/predictions.json").read_text())["end"]
    p3 = json.loads((ROOT / "runs_3d/b1a_3d/predictions.json").read_text())["end"]

    y_pos = np.arange(len(t1_docs))
    gts = [float(d["ground_truth"]) for d in t1_docs]
    b_vals = [float(pb[d["id"]]) for d in t1_docs]
    v_vals = [float(pv[d["id"]]) for d in t1_docs]
    t3_vals = [float(p3[d["id"]]) for d in t1_docs]

    ax2.scatter(gts, y_pos, s=115, facecolors="none", edgecolors="black", lw=2, zorder=4, label="Ground Truth (m²)")
    ax2.scatter(b_vals, y_pos, s=60, marker="x", color="#d62728", lw=2, zorder=5, label="2D Blind 0f")
    ax2.scatter(v_vals, y_pos, s=55, marker="s", color="#1f77b4", alpha=0.8, zorder=5, label="2D Visual 32f")
    ax2.scatter(t3_vals, y_pos, s=70, marker="o", color="#2ca02c", zorder=6, label="3D M-RoPE + DS")
    for y, gt, bv, v3 in zip(y_pos, gts, b_vals, t3_vals):
        ax2.plot([gt, bv], [y, y], color="#d62728", alpha=0.3, lw=1.1)
        ax2.text(v3 + 0.35, y + 0.16, f"{v3:.2f}", fontsize=8.2, color="#1a7f1a", fontweight="bold")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([f"Scene {d['scene_id'][:6]}\n(GT={d['ground_truth']} m²)" for d in t1_docs], fontsize=8.5)
    ax2.set_xlabel("Predicted room area (m²)")
    ax2.set_xlim(5.0, 24.5)
    ax2.set_ylim(-0.55, 4.65)
    ax2.set_title("Template 1: 5 Rooms with Byte-Identical Prompt")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8, loc="lower right")

    fig.suptitle("3D-B1a: Proof of 3D Spatial Grounding (Zero Projector — LoRA Reads 3D M-RoPE Scale)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig3_b1a_3d_room_size.png", dpi=180)
    plt.close(fig)
    print("wrote fig3_b1a_3d_room_size.png")


def fig4_b1b():
    p3 = ROOT / "runs_3d/b1b_3d/log.jsonl"
    p2 = ROOT / "runs_2d_v2/b1b_fixed/log.jsonl"
    if not (p3.exists() and p2.exists()):
        return
    _, tr3, va3 = load_log(p3)
    _, tr2, va2 = load_log(p2)
    s3 = json.loads((ROOT / "runs_3d/b1b_3d/summary.json").read_text())
    s2 = json.loads((ROOT / "runs_2d_v2/b1b_fixed/summary.json").read_text())

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
    ax1, ax2, ax3, ax4 = axes.flat

    ax1.plot([r["step"] for r in va2], [r["val_loss"] for r in va2], "s--", color="#1f77b4", lw=1.9, ms=4,
             label=f"2D b1b_fixed → {va2[-1]['val_loss']:.4f}, score={s2['val_score_end']['overall']*100:.1f}%")
    ax1.plot([r["step"] for r in va3], [r["val_loss"] for r in va3], "o-", color="#2ca02c", lw=2.3, ms=4,
             label=f"3D b1b_3d → {va3[-1]['val_loss']:.4f}, score={s3['val_score_end']['overall']*100:.1f}%")
    ax1.set_title("Full-Set Loss on All 40 Questions (Scene 07e6f56969)")
    ax1.set_xlabel("Optimizer step (cosine lr=8e-5, grad_accum=4)")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_ylim(bottom=-0.03)
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8.2)

    ax2.semilogy([r["step"] for r in va2], [max(r["val_loss"], 1e-6) for r in va2], "s--", color="#1f77b4", lw=1.9, ms=4, label="2D b1b_fixed")
    ax2.semilogy([r["step"] for r in va3], [max(r["val_loss"], 1e-6) for r in va3], "o-", color="#2ca02c", lw=2.3, ms=4, label="3D b1b_3d")
    ax2.set_title("Log-Scale Full-Set Loss")
    ax2.set_xlabel("Optimizer step")
    ax2.set_ylabel("Loss (log scale)")
    ax2.grid(alpha=0.25, which="both")
    ax2.legend(fontsize=8.5)

    ax3.plot([r["step"] for r in tr2], [r["grad_norm"] for r in tr2], color="#1f77b4", alpha=0.6, lw=1.2, label="2D b1b_fixed")
    ax3.plot([r["step"] for r in tr3], [r["grad_norm"] for r in tr3], color="#2ca02c", lw=1.5, label="3D b1b_3d")
    ax3.axhline(1.0, color="black", ls="--", lw=1, alpha=0.6, label="clip = 1.0")
    ax3.set_title("Pre-Clip Gradient Norm")
    ax3.set_xlabel("Optimizer step")
    ax3.set_ylabel("L2 gradient norm")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8.5)

    task_cols = {
        "object_abs_distance": ("#1f77b4", "Abs. distance (15)"),
        "object_size_estimation": ("#2ca02c", "Obj. size (14)"),
        "object_rel_distance": ("#9467bd", "Rel. distance (6)"),
        "object_counting": ("#ff7f0e", "Counting (4)"),
        "room_size_estimation": ("#d62728", "Room size (1)"),
    }
    vsteps = [r["step"] for r in va3]
    for t, (col, lbl) in task_cols.items():
        ax4.plot(vsteps, [r["val_loss_by_task"][t] for r in va3], "o-", color=col, lw=1.6, ms=3, label=lbl)
    ax4.plot(vsteps, [r["val_loss_eos"] for r in va3], "x--", color="black", lw=1.3, ms=4, label="<|im_end|> (format)")
    ax4.set_title("3D b1b_3d: Per-Task & Format (<|im_end|>) Decomposition")
    ax4.set_xlabel("Optimizer step")
    ax4.set_ylabel("Cross-entropy loss")
    ax4.set_ylim(bottom=-0.05)
    ax4.grid(alpha=0.25)
    ax4.legend(fontsize=7.8)

    fig.suptitle("3D-B1b: Single-Scene 40-Question Overfit (3D Surface + DeepStack vs. Verified 2D)",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_b1b_3d_overfit.png", dpi=180)
    plt.close(fig)
    print("wrote fig4_b1b_3d_overfit.png")


def fig5_b2():
    p_s = ROOT / "runs_3d/b2_3d_surface/log.jsonl"
    p_sh = ROOT / "runs_3d/b2_3d_eval_shuffled/summary.json"
    p_2d = ROOT / "runs_2d_v2/b2_k32/log.jsonl"
    p_bl = ROOT / "runs_2d_v2/b2_blind/log.jsonl"
    if not (p_s.exists() and p_sh.exists() and (ROOT / "runs_3d/b2_3d_surface/summary.json").exists()):
        print("skipping fig5 (waiting for b2_3d_surface and b2_3d_eval_shuffled)")
        return

    _, tr_s, va_s = load_log(p_s)
    _, tr_2d, va_2d = load_log(p_2d)
    _, _, va_bl = load_log(p_bl)

    ss = json.loads((ROOT / "runs_3d/b2_3d_surface/summary.json").read_text())
    ssh = json.loads(p_sh.read_text())
    s2 = json.loads((ROOT / "runs_2d_v2/b2_k32/summary.json").read_text())
    sbl = json.loads((ROOT / "runs_2d_v2/b2_blind/summary.json").read_text())

    def to_ep(step, total=336):
        return 2.0 * step / total

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 8.2))
    ax1, ax2, ax3, ax4 = axes.flat

    ax1.plot([to_ep(r["step"]) for r in tr_s], ema([r["train_loss"] for r in tr_s], 0.90),
             color="#98df8a", lw=1.8, ls="--", label="3D Surface train (EMA 0.90)")
    ax1.plot([to_ep(r["step"]) for r in va_s], [r["val_loss"] for r in va_s], "o-", color="#2ca02c", lw=2.3, ms=5,
             label=f"3D Surface val (best {ss['best_val_loss']:.3f})")
    ax1.plot([to_ep(r["step"]) for r in va_2d], [r["val_loss"] for r in va_2d], "s:", color="#1f77b4", lw=1.9, ms=4.5,
             label=f"2D 32f val (best {s2['best_val_loss']:.3f})")
    ax1.plot([to_ep(r["step"]) for r in va_bl], [r["val_loss"] for r in va_bl], "^:", color="#666666", lw=1.7, ms=4.5,
             label=f"2D Blind val (best {sbl['best_val_loss']:.3f})")
    ax1.axhline(ssh["best_val_loss"], color="#d62728", ls="-.", lw=1.7,
                label=f"3D Eval-Shuffled control ({ssh['best_val_loss']:.3f})")
    ax1.axvline(1.0, color="grey", ls=":", lw=1)
    ax1.set_title("B2 Loss vs. Epoch (24 Train → 5 Unseen Val Scenes)")
    ax1.set_xlabel("Epoch (2 epochs = 336 steps, grad_accum=16)")
    ax1.set_ylabel("Cross-entropy loss (120 unstratified val Qs)")
    ax1.set_ylim(0.78, max(1.85, ssh["best_val_loss"] + 0.12))
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=7.6, loc="upper right")

    # (2) Per-task val loss on 3D Surface
    tcols = {
        "object_abs_distance": ("#1f77b4", "Abs. dist."),
        "object_size_estimation": ("#2ca02c", "Obj. size"),
        "object_counting": ("#ff7f0e", "Counting"),
        "object_rel_distance": ("#9467bd", "Rel. dist."),
        "room_size_estimation": ("#d62728", "Room size"),
    }
    va_post = [r for r in va_s if r["step"] > 0]
    for t, (col, lbl) in tcols.items():
        if t in va_post[0]["val_loss_by_task"]:
            ax2.plot([to_ep(r["step"]) for r in va_post], [r["val_loss_by_task"][t] for r in va_post],
                     "o-", color=col, lw=1.8, ms=4, label=lbl)
    ax2.set_title("3D Surface: Per-Task Val Loss (Epoch 0.25 → 2.0)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Cross-entropy loss")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    # (3) Grad norm vs 2D b2_k32
    ax3.plot([to_ep(r["step"]) for r in tr_s], [r["grad_norm"] for r in tr_s], color="#2ca02c", alpha=0.28, lw=0.8)
    ax3.plot([to_ep(r["step"]) for r in tr_s], ema([r["grad_norm"] for r in tr_s], 0.90), color="#2ca02c", lw=2.1, label="3D Surface (EMA)")
    ax3.plot([to_ep(r["step"]) for r in tr_2d], ema([r["grad_norm"] for r in tr_2d], 0.90), color="#1f77b4", lw=1.8, ls="--", label="2D 32f (EMA)")
    ax3.axhline(1.0, color="black", ls="--", lw=1, alpha=0.6, label="clip = 1.0")
    ax3.set_title("Pre-Clip Gradient Norm (3D Surface vs. 2D 32f)")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("L2 gradient norm")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8)

    # (4) Final 728-Q unseen val score bar comparison
    models = [
        ("2D Blind", sbl["val_score_end"], "#7f7f7f"),
        ("3D Eval-Shuf", ssh["val_score_end"], "#d62728"),
        ("3D Surface", ss["val_score_end"], "#2ca02c"),
        ("2D 32f", s2["val_score_end"], "#1f77b4"),
    ]
    bars_tasks = TASKS + [("overall", "OVERALL")]
    tx = np.arange(len(bars_tasks))
    w = 0.20
    for j, (lbl, sc, col) in enumerate(models):
        vals = [sc[k] * 100 for k, _ in bars_tasks]
        b = ax4.bar(tx + (j - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.5,
                    label=f"{lbl} ({sc['overall']*100:.1f}%)")
        ax4.text(b[-1].get_x() + b[-1].get_width() / 2, vals[-1] + 1.0, f"{vals[-1]:.1f}",
                 ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax4.set_xticks(tx)
    ax4.set_xticklabels([t for _, t in bars_tasks], fontsize=8.2)
    ax4.set_ylabel("Unseen Val Score (%)")
    ax4.set_ylim(0, 92)
    ax4.set_title("Final Unseen-Room Generalization (728 Val Qs, 5 Scenes)")
    ax4.grid(axis="y", alpha=0.25)
    ax4.legend(fontsize=7.8, loc="upper left", ncol=2)

    fig.suptitle("3D-B2: Unseen-Room Generalization — 3D Surface vs. Shuffled Control vs. Verified 2D",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT / "fig5_b2_3d_generalization.png", dpi=180)
    plt.close(fig)
    print("wrote fig5_b2_3d_generalization.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fig1_part_a()
    fig2_b0()
    fig3_b1a()
    fig4_b1b()
    fig5_b2()


if __name__ == "__main__":
    main()
