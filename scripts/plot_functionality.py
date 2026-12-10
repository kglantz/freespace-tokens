"""Plots for overfit_motion.py. Every function saves to the given path (inside the run folder).
SHOW = True also opens each plot in a window (blocks until closed); set False for unattended runs."""

from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from volumetric_reasoning.geometry.tsdf import BEHIND, FREE, OCCUPIED

SHOW = True


def _finish(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    if SHOW:
        plt.show()
    plt.close(fig)


def plot_loss(history: dict, path: Path, title: str = "", refs: dict | None = None):
    """Train (and val) loss per epoch, log axis.
    refs: {label: value} horizontal reference lines; values <= 0 (e.g. a floor of exactly 0) are drawn at 1e-16."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(history["train loss"], label="train")
    if history.get("val loss"):
        ax.plot(history["val loss"], label="val")
    for (label, value), ls in zip((refs or {}).items(), ["--", "-.", ":"]):
        ax.axhline(max(value, 1e-16), color="black", ls=ls, lw=1, label=f"{label} ({value:.2g})")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss (MSE, standardized step)")
    ax.set_title(title, fontsize=9)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    _finish(fig, path)


def plot_per_step_error(pred_m: np.ndarray, true_m: np.ndarray, path: Path, title: str = ""):
    """Top: error of each predicted step in cm (log). Bottom: true steps (lines) and predictions (circles) per axis."""
    err_cm = np.linalg.norm(pred_m - true_m, axis=1) * 100
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    ax1.plot(err_cm, marker="o", ms=3)
    ax1.set_yscale("log")
    ax1.set_ylabel("step error (cm)")
    ax1.set_title(title, fontsize=9)
    ax1.grid(True, which="both", alpha=0.3)
    for k, axis in enumerate("xyz"):
        line, = ax2.plot(true_m[:, k] * 100, label=f"true {axis}")
        ax2.plot(pred_m[:, k] * 100, "o", ms=4, mfc="none", color=line.get_color(), label=f"pred {axis}")
    ax2.set_xlabel("step")
    ax2.set_ylabel("step (cm)")
    ax2.legend(ncol=3, fontsize=8)
    ax2.grid(alpha=0.3)
    _finish(fig, path)


def plot_motion_rollouts(states, floor_z: float, placed: list, rollouts, val_motions, path: Path, title: str = ""):
    """Top view of the room, one panel per motion type: every placement in its own color, true pelvis path solid
    (o start, * target), the head's rollout dashed (rollouts=None: true paths only). Val motion titles in red."""
    z = states.z_centers()
    band = (z > floor_z + 0.1) & (z < floor_z + 1.5)
    furniture = np.isin(states.state[:, :, band], [OCCUPIED, BEHIND]).any(axis=2)
    free = (states.state[:, :, np.argmin(np.abs(z - floor_z - 0.9))] == FREE) & ~furniture
    room = np.where(furniture, 0.55, np.where(free, 0.97, 0.85))
    lo = states.origin[:2]
    hi = lo + np.array(states.state.shape[:2]) * states.voxel_size
    extent = (lo[0], hi[0], lo[1], hi[1])

    names = list(dict.fromkeys(m["name"] for m in placed))
    cols = 4
    rows = -(-len(names) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.6 * rows), squeeze=False)
    colors = plt.cm.tab10(np.arange(10))
    for ax, name in zip(axes.flat, names):
        ax.imshow(room.T, origin="lower", extent=extent, cmap="gray", vmin=0, vmax=1)
        for i, m in enumerate(placed):
            if m["name"] != name:
                continue
            c, p = colors[m.get("placement", 0) % 10], m["pelvis"]
            ax.plot(p[:, 0], p[:, 1], color=c, lw=1.8)
            ax.plot(*p[0, :2], "o", color=c, ms=4)
            ax.plot(*p[-1, :2], "*", color=c, ms=9, mec="k", mew=0.4)
            if rollouts is not None:
                ax.plot(rollouts[i][:, 0], rollouts[i][:, 1], "--", color=c, lw=1.2)
        ax.set_xlim(extent[:2])          # stay on the room even if a rollout runs away
        ax.set_ylim(extent[2:])
        val = name in val_motions
        ax.set_title(name + (" (VAL)" if val else ""), color="red" if val else "black", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.suptitle(f"{title}\nsolid: true, dashed: head's rollout", fontsize=10)
    _finish(fig, path)


def plot_optimizer_state(log: dict, path: Path, title: str = ""):
    """From log_optimizer_state: (1) norms of gradient, momentum, sqrt(v), update (log); (2) cos(g_t, g_t-1):
    -1 = the gradient reversed, i.e. the step jumped past the minimum; (3) gradient and momentum of single weights."""
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for k in ["gradient |g|", "momentum |m|", "sqrt(v)", "update |dw|"]:
        if k in log and np.isfinite(log[k]).any():
            axes[0].plot(log[k], label=k)
    axes[0].set_yscale("log")
    axes[0].set_title(title, fontsize=9)
    axes[0].legend(fontsize=8)
    axes[1].plot(log["cos(g_t, g_t-1)"], lw=0.8)
    axes[1].axhline(0, color="gray", lw=0.8)
    axes[1].set_ylim(-1.05, 1.05)
    axes[1].set_ylabel("cos(g_t, g_t-1)")
    for k in sorted(k for k in log if k[:2] in ("g[", "m[")):
        axes[2].plot(log[k], lw=0.8, ls="-" if k.startswith("g") else "--", label=k)
    axes[2].set_yscale("symlog", linthresh=1e-8)
    axes[2].set_xlabel("epoch")
    axes[2].legend(ncol=2, fontsize=8)
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
    _finish(fig, path)


def plot_solution_space(paths: dict, preds: dict, a, b, loss_grid, target, explained: float, path: Path, title: str = ""):
    """Left: log10 loss on a 2D plane of weight space with each run's path (o start, x end).
    Right: the predictions per epoch (first two outputs) around the target (*)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))
    cs = ax1.contourf(a, b, np.log10(loss_grid + 1e-30), levels=30, cmap="viridis")
    fig.colorbar(cs, ax=ax1, label="log10 loss")
    for (label, xy), c in zip(paths.items(), ["tab:red", "tab:orange", "white", "tab:pink"]):
        ax1.plot(xy[:, 0], xy[:, 1], color=c, lw=1, label=label)
        ax1.plot(*xy[0], "o", color=c)
        ax1.plot(*xy[-1], "x", color=c, ms=9)
    ax1.set_title(f"weight space (plane explains {explained:.1%})", fontsize=9)
    ax1.legend(fontsize=8)
    for (label, p), c in zip(preds.items(), ["tab:red", "tab:orange", "black", "tab:pink"]):
        ax2.plot(p[:, 0], p[:, 1], color=c, lw=0.8, marker=".", ms=2, label=label)
    ax2.plot(target[0], target[1], "*", color="gold", ms=16, mec="k", label="target")
    ax2.set_xlabel("output x (standardized)")
    ax2.set_ylabel("output y (standardized)")
    ax2.set_title("predictions per epoch", fontsize=9)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    fig.suptitle(title, fontsize=10)
    _finish(fig, path)