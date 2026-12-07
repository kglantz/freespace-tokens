"""Training curves of a train_2d.py run.

- For overfitting runs (--eval-on-train): plots exact post-step full-set loss without EMA lag,
  plus optional pre-step mini-batch loss aligned to step - 1 (no artificial train > val shift).
- For train/val runs: plots train loss (raw + EMA) and val loss on the same unstratified task mix,
  plus a second panel with gradient norm and (if logged) content vs. EOS loss.

Usage: python scripts/plot_2d.py runs_2d/b3_k32 [--ema 0.95]   -> runs_2d/b3_k32/curves.png
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def ema(xs, beta):
    out, m = [], None
    for x in xs:
        m = x if m is None else beta * m + (1 - beta) * x
        out.append(m)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--ema", type=float, help="smoothing factor (default: averaging window ~ 1/20 of the run)")
    args = p.parse_args()
    rows = [json.loads(line) for line in open(args.run / "log.jsonl")]
    summary = json.loads((args.run / "summary.json").read_text()) if (args.run / "summary.json").exists() else {}
    sargs = summary.get("args", {})
    eval_on_train = sargs.get("eval_on_train") == "True"
    train = [r for r in rows if "train_loss" in r]
    val = [r for r in rows if "val_loss" in r]
    steps, loss = [r["step"] for r in train], [r["train_loss"] for r in train]
    gnorms = [r["grad_norm"] for r in train]
    full_batch = eval_on_train and int(sargs.get("grad_accum", 0)) >= int(summary.get("n_train", 1))
    zero_drop = float(sargs.get("lora_dropout", 0.05)) == 0.0

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.5, 6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    if eval_on_train:
        if full_batch and zero_drop:
            # Exact pre-step full-set loss at step s equals post-step full-set loss at step s - 1
            exact_x = [r["step"] - 1 for r in train] + ([val[-1]["step"]] if val and val[-1]["step"] == steps[-1] else [])
            exact_y = [r["train_loss"] for r in train] + ([val[-1]["val_loss"]] if val and val[-1]["step"] == steps[-1] else [])
            ax.plot(exact_x, exact_y, "o-", color="tab:blue", ms=3, lw=1.8, label="full-set train loss (exact)")
        else:
            # Align pre-step mini-batch loss to step - 1 so it matches post-step timing
            ax.plot([s - 1 for s in steps], loss, color="tab:orange", alpha=0.35, lw=0.9, label="mini-batch loss (pre-step)")
            ax.plot([r["step"] for r in val], [r["val_loss"] for r in val], "o-", color="tab:blue", ms=3.5, lw=2,
                    label="full train-set loss (post-step)")
    else:
        beta = args.ema if args.ema is not None else min(0.98, max(0.0, 1 - 20 / max(1, len(steps))))
        ax.plot(steps, loss, color="tab:orange", alpha=0.25, lw=0.8, label="train loss (every step)")
        ax.plot(steps, ema(loss, beta), color="tab:orange", lw=2, label=f"train loss (EMA {beta:.2f})")
        ax.plot([r["step"] for r in val], [r["val_loss"] for r in val], "o-", color="tab:blue", ms=3.5, lw=2, label="val loss")
        if val and "val_loss_content" in val[0]:
            ax.plot([r["step"] for r in val], [r["val_loss_content"] for r in val], "s--", color="tab:green",
                    ms=2.5, lw=1.2, alpha=0.85, label="val content loss")
            ax.plot([r["step"] for r in val], [r["val_loss_eos"] for r in val], "^:", color="tab:red",
                    ms=2.5, lw=1.2, alpha=0.85, label="val <|im_end|> loss")

    if train and train[-1]["epoch"] < 20 and not full_batch:
        for a, b in zip(train, train[1:]):
            if b["epoch"] != a["epoch"]:
                ax.axvline(a["step"] + 0.5, color="grey", ls=":", lw=1)
                ax2.axvline(a["step"] + 0.5, color="grey", ls=":", lw=1)

    title_parts = [args.run.name]
    if "n_params" in summary:
        title_parts.append(f"P={summary['n_params']/1e6:.1f}M")
    if "n_target_tokens" in summary:
        title_parts.append(f"C={summary['n_target_tokens']} tok")
    if "lr" in sargs:
        title_parts.append(f"lr={sargs['lr']} ({sargs.get('schedule', 'cosine')})")
    ax.set_title(" | ".join(title_parts), fontsize=10)
    ax.set_ylabel("cross-entropy loss")
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax2.plot(steps, gnorms, color="tab:purple", lw=1.0, alpha=0.85, label="grad norm (pre-clip)")
    ax2.axhline(1.0, color="tab:red", ls="--", lw=0.9, alpha=0.7, label="clip = 1.0")
    ax2.set_xlabel("optimizer step")
    ax2.set_ylabel("grad norm")
    ax2.set_ylim(bottom=0)
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(args.run / "curves.png", dpi=150)
    plt.close(fig)
    print(args.run / "curves.png")


if __name__ == "__main__":
    main()
