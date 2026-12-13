"""Plot standard Train Loss and Val Loss for LR probes (Step 1) and Final Cosine runs (Step 2).

Usage:
    # Step 1: compare all constant-LR probe dirs under a parent folder (e.g. runs_sweep/mindcube/probe_lr*)
    venv/bin/python scripts/plot_lr_sweeps.py probe runs_sweep/mindcube --title "MindCube LR Probe (B=64, 3 ep, const LR)"

    # Step 2: plot final cosine run (train loss + val loss)
    venv/bin/python scripts/plot_lr_sweeps.py final runs_sweep/mindcube/final_cosine --title "MindCube Final Run"
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({
    "font.size": 11.0,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 11.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = ["#7f7f7f", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#9467bd"]


def ema(xs: list[float], beta: float = 0.90) -> list[float]:
    out, m = [], None
    for x in xs:
        m = x if m is None else beta * m + (1.0 - beta) * x
        out.append(m)
    return out


def load_run(run_dir: Path, fallback_steps_per_ep: float | None = None):
    rows = [json.loads(line) for line in open(run_dir / "log.jsonl")]
    tr = [r for r in rows if "train_loss" in r]
    va = [r for r in rows if "val_loss" in r]
    summ = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    if summ:
        epochs = int(summ.get("args", {}).get("epochs", 1))
        total_steps = int(summ.get("steps", tr[-1]["step"] if tr else 1))
        steps_per_ep = total_steps / max(1, epochs)
        lr = float(summ.get("args", {}).get("lr", 0.0))
    else:
        steps_per_ep = fallback_steps_per_ep or (tr[-1]["step"] if tr else 1)
        epochs = max((r.get("epoch", 0) for r in tr), default=0) + 1
        total_steps = int(round(steps_per_ep * epochs))
        lr = max((float(r.get("lr", 0.0)) for r in tr), default=_sort_key(run_dir))
    return tr, va, summ, epochs, total_steps, steps_per_ep, lr


def _sort_key(d: Path) -> float:
    m = re.search(r"lr([0-9.eE+-]+)", d.name)
    return float(m.group(1)) if m else 0.0


def plot_probe(parent: Path, title: str, out_path: Path | None):
    dirs = sorted([d for d in parent.iterdir() if d.is_dir() and (d / "log.jsonl").exists() and "probe" in d.name],
                  key=_sort_key)
    if not dirs:
        raise SystemExit(f"No probe_* directories with log.jsonl found in {parent}")

    fig, (ax_tr, ax_va) = plt.subplots(1, 2, figsize=(12.2, 4.6), sharex=True)
    print(f"\n{'Run':22s} {'LR':>9s} {'Best Val':>10s} {'Best Ep':>8s} {'End Val':>10s} {'End Train':>10s} {'Med GN':>8s}")
    print("-" * 82)

    ref_spe = None
    for d in dirs:
        if (d / "summary.json").exists():
            s = json.loads((d / "summary.json").read_text())
            ref_spe = int(s["steps"]) / max(1, int(s["args"]["epochs"]))
            break

    best_overall = (float("inf"), None)
    for i, d in enumerate(dirs):
        tr, va, summ, epochs, total_steps, steps_per_ep, lr = load_run(d, ref_spe)
        col = COLORS[i % len(COLORS)]
        lbl = f"lr={lr:.1e}" + ("" if summ else " (stopped)")

        tx = [r["step"] / steps_per_ep for r in tr]
        ty = [r["train_loss"] for r in tr]
        vx = [r["step"] / steps_per_ep for r in va]
        vy = [r["val_loss"] for r in va]

        if tr:
            ax_tr.plot(tx, ema(ty, 0.90), color=col, lw=2.2, label=lbl)
        if va:
            ax_va.plot(vx, vy, "o-", color=col, lw=2.2, ms=4.5, label=f"{lbl} (best {min(vy):.4f})")
            bi = min(range(len(vy)), key=lambda k: vy[k])
            if vy[bi] < best_overall[0]:
                best_overall = (vy[bi], (vx[bi], vy[bi], lbl, col))

        b_val = min(vy) if vy else float("nan")
        b_ep = vx[min(range(len(vy)), key=lambda k: vy[k])] if vy else float("nan")
        e_val = vy[-1] if vy else float("nan")
        e_tr = statistics.mean(ty[-20:]) if ty else float("nan")
        med_gn = statistics.median([r["grad_norm"] for r in tr]) if tr else float("nan")
        print(f"{d.name:22s} {lr:9.1e} {b_val:10.4f} {b_ep:8.2f} {e_val:10.4f} {e_tr:10.4f} {med_gn:8.2f}")

    if best_overall[1] is not None:
        bx, by, blbl, bcol = best_overall[1]
        ax_va.scatter([bx], [by], s=140, marker="*", color=bcol, edgecolor="black", zorder=10)
        print(f"\n==> Lowest val_loss: {blbl} = {by:.4f} at epoch {bx:.2f}")

    for ax, sub in [(ax_tr, "Train Loss (EMA)"), (ax_va, "Val Loss (Unseen)")]:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.set_title(sub)
        ax.grid(alpha=0.25)
        ax.legend(frameon=True, fontsize=9.2)

    fig.suptitle(title or f"LR Probe: {parent.name}", fontsize=13.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = out_path or (parent / "lr_probe.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_final(run_dir: Path, title: str, out_path: Path | None):
    tr, va, summ, epochs, total_steps, steps_per_ep, lr = load_run(run_dir)
    tx = [r["step"] / steps_per_ep for r in tr]
    ty = [r["train_loss"] for r in tr]
    vx = [r["step"] / steps_per_ep for r in va]
    vy = [r["val_loss"] for r in va]

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(tx, ty, color="#ff7f0e", alpha=0.18, lw=0.9)
    ax.plot(tx, ema(ty, 0.90), color="#ff7f0e", lw=2.4, label="Train loss (EMA)")
    ax.plot(vx, vy, "o-", color="#1f77b4", lw=2.4, ms=5.2, label="Val loss (unseen)")

    for ep in range(1, epochs):
        ax.axvline(ep, color="grey", ls=":", lw=1.0, alpha=0.65)

    if va:
        bi = min(range(len(vy)), key=lambda k: vy[k])
        ax.scatter([vx[bi]], [vy[bi]], s=130, marker="*", color="#1f77b4", edgecolor="black", zorder=10)
        ax.annotate(
            f"Best val: {vy[bi]:.4f}\n(ep {vx[bi]:.2f})",
            xy=(vx[bi], vy[bi]), xytext=(min(epochs * 0.65, vx[bi] + 0.35), max(vy) * 0.82),
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
            fontsize=10.0, fontweight="bold", color="#1f77b4",
        )

    ax.set_xlabel(f"Epoch ({epochs} epochs = {total_steps} steps, lr={lr:.1e} cosine)")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title(title or f"Final Run: {run_dir.name}")
    ax.grid(alpha=0.25)
    ax.legend(frameon=True, fontsize=10.0, loc="upper right")
    fig.tight_layout()
    out = out_path or (run_dir / "final_curve.png")
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("probe")
    p1.add_argument("dir", type=Path)
    p1.add_argument("--title", default="")
    p1.add_argument("--out", type=Path, default=None)
    p2 = sub.add_parser("final")
    p2.add_argument("dir", type=Path)
    p2.add_argument("--title", default="")
    p2.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    if args.cmd == "probe":
        plot_probe(args.dir, args.title, args.out)
    else:
        plot_final(args.dir, args.title, args.out)


if __name__ == "__main__":
    main()
