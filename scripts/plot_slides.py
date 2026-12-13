"""Generate clean, uncluttered presentation figures for Prof. Nießner's 11.12.2026 slide deck.

Writes 5 minimal, high-DPI PNGs sized for the 5.65 x 3.5 in TUM slide content box into runs_3d/slide_figs/:
  1. slide2_mindcube_loss.png        - MindCube Train (EMA) + Val CE loss only (no content/eos/grad_norm)
  2. slide4_3d_partA_zeroshot.png    - 3D-Part A per-task bar chart ONLY (no left panel, no 3D Seq)
  3. slide5a_3d_b0_lr.png            - 3D-B0 1-Q LR calibration (normal linear + log scale side-by-side)
  4. slide5_3d_b1a_grounding.png     - 3D-B1a 5 identical-prompt rooms ONLY (no loss panel)
  5. slide5c_3d_b1b_overfit.png      - 3D-B1b 1-scene 40-Q overfit (log scale, vs 2D B1b)
  6. slide6a_3d_b2_curve.png         - 3D-B2 Train (EMA) + Val CE loss ONLY
  7. slide6b_3d_b2_bars.png          - 3D-B2 unseen-room task & overall score bar chart ONLY

Usage: venv/bin/python scripts/plot_slides.py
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

OUT = ROOT / "runs_3d" / "slide_figs"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.size": 11.5,
    "axes.titlesize": 13,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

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


def slide2_mindcube():
    _, tr, va = load_log(ROOT / "runs_2d_v2/mindcube_lora_r16/log.jsonl")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    tx = [3.0 * r["step"] / 471.0 for r in tr]
    vx = [3.0 * r["step"] / 471.0 for r in va]
    ty = [r["train_loss"] for r in tr]
    vy = [r["val_loss"] for r in va]

    ax.plot(tx, ty, color="#ff7f0e", alpha=0.18, lw=0.9)
    ax.plot(tx, ema(ty, 0.94), color="#ff7f0e", lw=2.6, label="Train loss (EMA)")
    ax.plot(vx, vy, "o-", color="#1f77b4", lw=2.6, ms=5.5, label="Val loss (unseen)")
    for ep in (1.0, 2.0):
        ax.axvline(ep, color="grey", ls=":", lw=1.0, alpha=0.7)

    ax.annotate("Step 0: 37.9%\n(pub. 37.8%)", xy=(0.0, vy[0]), xytext=(0.25, 0.40),
                arrowprops=dict(arrowstyle="->", color="#333333", lw=1.2), fontsize=10.5, fontweight="bold")
    ax.annotate("Epoch 3: 53.1%\n(pub. 52.7%)", xy=(3.0, vy[-1]), xytext=(2.05, 0.21),
                arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
                fontsize=10.5, fontweight="bold", color="#1f77b4")

    ax.set_xlabel("Epoch (3 epochs = 471 steps)")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("MindCube Raw-QA SFT (Qwen2.5-VL-3B, LoRA)")
    ax.set_xlim(-0.08, 3.12)
    ax.set_ylim(0.0, 0.52)
    ax.grid(alpha=0.22)
    ax.legend(frameon=True, fontsize=10.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "slide2_mindcube_loss.png", dpi=220)
    plt.close(fig)
    print("wrote slide2_mindcube_loss.png")


def slide4_part_a():
    specs = [
        ("a0_2d_blind", "Blind (text only)", "#8c8c8c"),
        ("a0_3d_3d_nods", "3D Surface (no DeepStack)", "#ff9f43"),
        ("a0_3d_3d_ds", "3D Surface (+ DeepStack)", "#2ca02c"),
        ("a0_2d_k32", "2D Visual (32 frames)", "#1f77b4"),
    ]
    data = [(lbl, col, json.loads((ROOT / "runs_3d" / n / "summary.json").read_text())) for n, lbl, col in specs]

    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    tx = np.arange(len(TASKS))
    w = 0.20
    for j, (lbl, col, d) in enumerate(data):
        vals = [d["val_score_start"][k] * 100 for k, _ in TASKS]
        bars = ax.bar(tx + (j - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.6, label=lbl)
        if "+ DeepStack" in lbl:
            for rect, v in zip(bars, vals):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=9.0, fontweight="bold", color="#1a7f1a")

    ax.set_xticks(tx)
    ax.set_xticklabels([t for _, t in TASKS], fontsize=10.5)
    ax.set_ylabel("Zero-Shot Score (%)")
    ax.set_ylim(0, 82)
    ax.set_title("3D-Part A: Per-Task Zero-Shot Breakdown (728 Val Qs)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=True, fontsize=9.3, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "slide4_3d_partA_zeroshot.png", dpi=220)
    plt.close(fig)
    print("wrote slide4_3d_partA_zeroshot.png")


def slide5a_b0_lr():
    specs = [
        ("1e-5", "lr=1e-5", "#8c8c8c", 2.0),
        ("3e-5", "lr=3e-5 (sweet spot)", "#005293", 2.6),
        ("1e-4", "lr=1e-4", "#ff7f0e", 2.2),
        ("2e-4", "lr=2e-4 (rebounds)", "#c02626", 2.2),
    ]
    fig, (ax_lin, ax_log) = plt.subplots(1, 2, figsize=(8.2, 4.4))
    for lr, lbl, col, lw in specs:
        rows = [json.loads(line) for line in open(ROOT / f"runs_3d/b0_lr{lr}/log.jsonl")]
        v0 = [r["val_loss"] for r in rows if r["step"] == 0 and "val_loss" in r][0]
        xs = [0] + [r["step"] for r in rows if "train_loss" in r]
        ys = [v0] + [max(r["train_loss"], 1e-9) for r in rows if "train_loss" in r]
        ax_lin.plot(xs, ys, color=col, lw=lw, label=lbl)
        ax_log.plot(xs, ys, color=col, lw=lw, label=lbl)

    ax_lin.set_xlabel("Optimizer step")
    ax_lin.set_ylabel("Loss (linear)")
    ax_lin.set_title("Linear Scale")
    ax_lin.set_xlim(0, 30)
    ax_lin.set_ylim(-0.02, 1.04)
    ax_lin.grid(axis="y", alpha=0.25)

    ax_log.set_yscale("log")
    ax_log.set_xlabel("Optimizer step")
    ax_log.set_ylabel("Loss (log scale)")
    ax_log.set_title("Log Scale")
    ax_log.set_xlim(0, 30)
    ax_log.set_ylim(2e-8, 2.5)
    ax_log.grid(axis="y", alpha=0.25)

    # Annotate 2e-4 rebound & 3e-5 smooth decay on log scale
    ax_log.annotate(
        "104× rebound\n(lr=2e-4)",
        xy=(20.5, 6.2e-6), xytext=(15.0, 1.8e-4),
        arrowprops=dict(arrowstyle="->", color="#c02626", lw=1.3),
        fontsize=8.8, fontweight="bold", color="#c02626", ha="center",
    )
    ax_log.annotate(
        "smooth decay\n(1.9e-5)",
        xy=(29, 2.2e-5), xytext=(24.5, 2.5e-2),
        arrowprops=dict(arrowstyle="->", color="#005293", lw=1.3),
        fontsize=8.8, fontweight="bold", color="#005293", ha="center",
    )

    handles, labels = ax_lin.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=10.2, bbox_to_anchor=(0.52, -0.01))
    fig.tight_layout(rect=[0, 0.12, 1, 1])
    fig.savefig(OUT / "slide5a_3d_b0_lr.png", dpi=220)
    plt.close(fig)
    print("wrote slide5a_3d_b0_lr.png")


def slide5_b1a():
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

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.scatter(gts, y_pos, s=160, facecolors="none", edgecolors="black", lw=2.2, zorder=4, label="Ground Truth (m²)")
    ax.scatter(b_vals, y_pos, s=90, marker="x", color="#d62728", lw=2.5, zorder=5, label="Blind / text only (47.1%)")
    ax.scatter(v_vals, y_pos, s=75, marker="s", color="#1f77b4", alpha=0.85, zorder=5, label="2D Visual 32f (98.8%)")
    ax.scatter(t3_vals, y_pos, s=105, marker="o", color="#2ca02c", zorder=6, label="3D Surface + M-RoPE (91.7%)")

    for y, gt, bv, v3 in zip(y_pos, gts, b_vals, t3_vals):
        ax.plot([gt, bv], [y, y], color="#d62728", alpha=0.28, lw=1.4)
        ax.text(v3 + 0.45, y + 0.17, f"{v3:.2f} m²", fontsize=9.8, color="#1a7f1a", fontweight="bold")

    ax.axvline(14.02, color="#d62728", ls=":", lw=1.2, alpha=0.55)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"Room {d['scene_id'][:6]}\n(GT = {d['ground_truth']} m²)" for d in t1_docs], fontsize=9.8)
    ax.set_xlabel("Predicted Room Area (m²)")
    ax.set_xlim(4.8, 25.4)
    ax.set_ylim(-0.55, 4.65)
    ax.set_title("5 Different Rooms with Byte-Identical Text Prompt")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(frameon=True, fontsize=9.2, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "slide5_3d_b1a_grounding.png", dpi=220)
    plt.close(fig)
    print("wrote slide5_3d_b1a_grounding.png")


def slide5c_b1b_overfit():
    _, _, va_3d = load_log(ROOT / "runs_3d/b1b_3d/log.jsonl")
    _, _, va_2d = load_log(ROOT / "runs_2d_v2/b1b_fixed/log.jsonl")

    x3 = [r["step"] for r in va_3d]
    y3 = [r["val_loss"] for r in va_3d]
    x2 = [r["step"] for r in va_2d]
    y2 = [r["val_loss"] for r in va_2d]

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(x2, y2, "s--", color="#1f77b4", lw=2.2, ms=5.0, alpha=0.85, label="2D Visual 32f (0.0051, 40/40)")
    ax.plot(x3, y3, "o-", color="#2ca02c", lw=2.6, ms=5.8, label="3D Surface +DS (0.0068, 40/40)")

    ax.annotate(
        "3D: 0.0068\n(40/40 exact)",
        xy=(150, 0.0072), xytext=(126, 0.14),
        arrowprops=dict(arrowstyle="->", color="#1a7f1a", lw=1.4),
        fontsize=10.2, fontweight="bold", color="#1a7f1a", ha="center",
    )

    ax.set_yscale("log")
    ax.set_xlabel("Optimizer step (4 questions each; 16 epochs = 160 steps)")
    ax.set_ylabel("Full 40-question loss (log scale)")
    ax.set_title("3D-B1b: 1-Scene 40-Question Overfit (Scene 07e6f56969)")
    ax.set_xlim(-4, 165)
    ax.set_ylim(0.003, 3.2)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=True, fontsize=10.0, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "slide5c_3d_b1b_overfit.png", dpi=220)
    plt.close(fig)
    print("wrote slide5c_3d_b1b_overfit.png")


def slide6a_b2_curve():
    _, tr_s, va_s = load_log(ROOT / "runs_3d/b2_3d_surface/log.jsonl")
    fig, ax = plt.subplots(figsize=(7.2, 4.4))

    tx = [2.0 * r["step"] / 336.0 for r in tr_s]
    vx = [2.0 * r["step"] / 336.0 for r in va_s]
    ty = [r["train_loss"] for r in tr_s]
    vy = [r["val_loss"] for r in va_s]

    ax.plot(tx, ty, color="#ff7f0e", alpha=0.18, lw=0.9)
    ax.plot(tx, ema(ty, 0.90), color="#ff7f0e", lw=2.6, label="3D Surface train (EMA)")
    ax.plot(vx, vy, "o-", color="#2ca02c", lw=2.6, ms=6, label="3D Surface val (5 unseen rooms)")
    ax.axvline(1.0, color="grey", ls=":", lw=1.1, alpha=0.7)

    ax.annotate("Best val loss: 1.004\n(2D 32f best: 1.014)", xy=(2.0 * 294 / 336, 1.0038), xytext=(1.08, 1.38),
                arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.4),
                fontsize=10.5, fontweight="bold", color="#1a7f1a")

    ax.set_xlabel("Epoch (2 epochs = 336 steps, 24 train rooms)")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("3D-B2: Train & Unseen Val Loss (Zero Overfitting)")
    ax.set_xlim(-0.05, 2.08)
    ax.set_ylim(0.70, 1.98)
    ax.grid(alpha=0.22)
    ax.legend(frameon=True, fontsize=10.5, loc="upper right")
    fig.tight_layout()
    fig.savefig(OUT / "slide6a_3d_b2_curve.png", dpi=220)
    plt.close(fig)
    print("wrote slide6a_3d_b2_curve.png")


def slide6b_b2_bars():
    ss = json.loads((ROOT / "runs_3d/b2_3d_surface/summary.json").read_text())["val_score_end"]
    ssh = json.loads((ROOT / "runs_3d/b2_3d_eval_shuffled/summary.json").read_text())["val_score_end"]
    s2 = json.loads((ROOT / "runs_2d_v2/b2_k32/summary.json").read_text())["val_score_end"]
    sbl = json.loads((ROOT / "runs_2d_v2/b2_blind/summary.json").read_text())["val_score_end"]

    models = [
        ("Blind (text only)", sbl, "#8c8c8c"),
        ("3D Shuffled Control", ssh, "#d62728"),
        ("3D Surface (2.2× fewer tok)", ss, "#2ca02c"),
        ("2D Visual (32 frames)", s2, "#1f77b4"),
    ]
    bars_tasks = TASKS + [("overall", "OVERALL")]
    tx = np.arange(len(bars_tasks))
    w = 0.20

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for j, (lbl, sc, col) in enumerate(models):
        vals = [sc[k] * 100 for k, _ in bars_tasks]
        b = ax.bar(tx + (j - 1.5) * w, vals, width=w, color=col, edgecolor="black", lw=0.6,
                   label=f"{lbl}: {sc['overall']*100:.1f}%")
        ov_y = vals[-1] + (3.0 if j == 0 else 1.4)
        ov_x = b[-1].get_x() + b[-1].get_width() / 2 + (-0.015 if j == 2 else 0.0)
        ax.text(ov_x, ov_y, f"{vals[-1]:.1f}",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        if lbl.startswith("3D Surface"):
            for rect, v in zip(b[:-1], vals[:-1]):
                ax.text(rect.get_x() + rect.get_width() / 2, v + 1.1, f"{v:.0f}",
                        ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1a7f1a")
        elif "Shuffled" in lbl:
            # Show explicit 0% collapse on Room Size
            r_room = b[4]
            ax.text(r_room.get_x() + r_room.get_width() / 2, 1.4, "0",
                    ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#b31b1b")

    ax.axvline(len(TASKS) - 0.5, color="grey", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(tx)
    ax.set_xticklabels([t for _, t in bars_tasks], fontsize=9.8)
    ax.set_ylabel("Unseen Val Score (%)")
    ax.set_ylim(0, 98)
    ax.set_title("3D-B2: Unseen-Room Accuracy (728 Qs, 5 Unseen Rooms)")
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=True, fontsize=9.0, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "slide6b_3d_b2_bars.png", dpi=220)
    plt.close(fig)
    print("wrote slide6b_3d_b2_bars.png")


if __name__ == "__main__":
    slide2_mindcube()
    slide4_part_a()
    slide5a_b0_lr()
    slide5_b1a()
    slide5c_b1b_overfit()
    slide6a_b2_curve()
    slide6b_b2_bars()
