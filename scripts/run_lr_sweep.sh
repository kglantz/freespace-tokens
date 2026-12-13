#!/usr/bin/env bash
# Clean 2-step LR probing + final cosine runs for MindCube 2D, ViCA 3D, and ViCA 2D (cached frozen ViT).
#
# Usage:
#   bash scripts/run_lr_sweep.sh mindcube-probe
#   bash scripts/run_lr_sweep.sh mindcube-final <best_lr>
#   bash scripts/run_lr_sweep.sh vica3d-probe
#   bash scripts/run_lr_sweep.sh vica3d-final <best_lr>
#   bash scripts/run_lr_sweep.sh vica2d-extract
#   bash scripts/run_lr_sweep.sh vica2d-probe
#   bash scripts/run_lr_sweep.sh vica2d-final <best_lr>
#
# Optional env overrides:
#   LRS="1.5e-4 4.5e-4 1.2e-3"   (already have 5e-5; override e.g. LRS="3e-3" to add a bracket point)
#   PROBE_EPOCHS=2
#   OUT_ROOT="runs_sweep"
#   MINDCUBE_DIR="data/mindcube/data"
#   PYTHON="venv/bin/python"
set -euo pipefail

CMD="${1:-}"
BEST_LR="${2:-}"
PYTHON="${PYTHON:-venv/bin/python}"
OUT_ROOT="${OUT_ROOT:-runs_sweep}"
MINDCUBE_DIR="${MINDCUBE_DIR:-data/mindcube/data}"
LRS="${LRS:-1.5e-4 4.5e-4 1.2e-3}"
PROBE_EPOCHS="${PROBE_EPOCHS:-2}"

detect_mc_mem_flags() {
  local vram_gb
  vram_gb="$($PYTHON -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // (1024**3)) if torch.cuda.is_available() else 0)')"
  if [ "$vram_gb" -ge 60 ]; then
    echo "--micro-batch 8 --no-grad-ckpt"
  elif [ "$vram_gb" -ge 35 ]; then
    # A100-40GB verified: worst-case peak_reserved=31.0 GB, 3x faster than grad_ckpt=True (13.4s vs 40.3s/step)
    echo "--micro-batch 4 --no-grad-ckpt"
  else
    echo "--micro-batch 4"
  fi
}

best_adapter_dir() {
  local dir="$1"
  if [ -d "$dir/adapter_best" ]; then
    echo "$dir/adapter_best"
  else
    echo "$dir/adapter"
  fi
}

case "$CMD" in
  mindcube-probe)
    MC_FLAGS="$(detect_mc_mem_flags)"
    echo "[mindcube-probe] LRs=($LRS) flags=($MC_FLAGS)"
    for lr in $LRS; do
      out="$OUT_ROOT/mindcube/probe_lr${lr}"
      if [ -f "$out/summary.json" ]; then
        echo "  skipping existing $out"
        continue
      fi
      # shellcheck disable=SC2086
      $PYTHON scripts/train_2d.py \
        --dataset mindcube --mindcube-dir "$MINDCUBE_DIR" \
        --model Qwen/Qwen2.5-VL-3B-Instruct \
        --epochs "$PROBE_EPOCHS" --grad-accum 64 $MC_FLAGS \
        --lr "$lr" --schedule constant --warmup 0.05 \
        --weight-decay 0.01 --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
        --val-every 30 --val-loss-n 200 --val-sampling unstratified \
        --skip-start-score --skip-end-score --no-save-weights \
        --output "$out"
    done
    $PYTHON scripts/plot_lr_sweeps.py probe "$OUT_ROOT/mindcube" \
      --title "MindCube LR Probe (Qwen2.5-VL-3B, B=64, ${PROBE_EPOCHS} ep, const LR)"
    ;;

  mindcube-final)
    [ -n "$BEST_LR" ] || { echo "Usage: $0 mindcube-final <best_lr>"; exit 1; }
    MC_FLAGS="$(detect_mc_mem_flags)"
    dir="$OUT_ROOT/mindcube/final_lr${BEST_LR}"
    # shellcheck disable=SC2086
    $PYTHON scripts/train_2d.py \
      --dataset mindcube --mindcube-dir "$MINDCUBE_DIR" \
      --model Qwen/Qwen2.5-VL-3B-Instruct \
      --epochs 3 --grad-accum 64 $MC_FLAGS \
      --lr "$BEST_LR" --schedule cosine --warmup 0.05 \
      --weight-decay 0.01 --lora-r 16 --lora-alpha 32 --lora-dropout 0.05 \
      --val-every 30 --val-loss-n 200 --val-sampling unstratified \
      --save-best --skip-start-score --skip-end-score \
      --output "$dir"
    adp="$(best_adapter_dir "$dir")"
    $PYTHON scripts/train_2d.py \
      --dataset mindcube --mindcube-dir "$MINDCUBE_DIR" \
      --model Qwen/Qwen2.5-VL-3B-Instruct \
      --eval-only --load-adapter "$adp" \
      --val-loss-n 200 --val-sampling unstratified \
      --output "${dir}_eval_best"
    $PYTHON scripts/plot_lr_sweeps.py final "$dir" \
      --title "MindCube Final Run (lr=${BEST_LR} cosine, 3 ep)"
    ;;

  vica3d-probe)
    echo "[vica3d-probe] LRs=($LRS)"
    for lr in $LRS; do
      out="$OUT_ROOT/vica3d/probe_lr${lr}"
      if [ -f "$out/summary.json" ]; then
        echo "  skipping existing $out"
        continue
      fi
      $PYTHON scripts/train_2d.py \
        --dataset vica3d --model Qwen/Qwen3-VL-4B-Instruct \
        --epochs "$PROBE_EPOCHS" --grad-accum 16 --micro-batch 1 \
        --lr "$lr" --schedule constant --warmup 0.05 \
        --weight-decay 0.01 --lora-r 8 --lora-alpha 16 --lora-dropout 0.05 \
        --val-every 42 --val-loss-n 120 --val-sampling unstratified \
        --skip-start-score --skip-end-score --no-save-weights \
        --output "$out"
    done
    $PYTHON scripts/plot_lr_sweeps.py probe "$OUT_ROOT/vica3d" \
      --title "ViCA 3D LR Probe (Qwen3-VL-4B, B=16, ${PROBE_EPOCHS} ep, const LR)"
    ;;

  vica3d-final)
    [ -n "$BEST_LR" ] || { echo "Usage: $0 vica3d-final <best_lr>"; exit 1; }
    dir="$OUT_ROOT/vica3d/final_lr${BEST_LR}"
    $PYTHON scripts/train_2d.py \
      --dataset vica3d --model Qwen/Qwen3-VL-4B-Instruct \
      --epochs 4 --grad-accum 16 --micro-batch 1 \
      --lr "$BEST_LR" --schedule cosine --warmup 0.05 \
      --weight-decay 0.01 --lora-r 8 --lora-alpha 16 --lora-dropout 0.05 \
      --val-every 42 --val-loss-n 120 --val-sampling unstratified \
      --save-best --skip-start-score --skip-end-score \
      --output "$dir"
    adp="$(best_adapter_dir "$dir")"
    $PYTHON scripts/train_2d.py \
      --dataset vica3d --model Qwen/Qwen3-VL-4B-Instruct \
      --eval-only --load-adapter "$adp" \
      --val-loss-n 120 --val-sampling unstratified \
      --output "${dir}_eval_best"
    $PYTHON scripts/train_2d.py \
      --dataset vica3d --model Qwen/Qwen3-VL-4B-Instruct \
      --eval-only --load-adapter "$adp" --shuffle-scenes \
      --val-loss-n 120 --val-sampling unstratified \
      --output "${dir}_eval_best_shuffled"
    $PYTHON scripts/plot_lr_sweeps.py final "$dir" \
      --title "ViCA 3D Final Run (lr=${BEST_LR} cosine, 4 ep)"
    ;;

  vica2d-extract)
    $PYTHON scripts/extract_2d_features.py --device cuda --verify
    ;;

  vica2d-probe)
    echo "[vica2d-probe] LRs=($LRS)"
    for lr in $LRS; do
      out="$OUT_ROOT/vica2d/probe_lr${lr}"
      if [ -f "$out/summary.json" ]; then
        echo "  skipping existing $out"
        continue
      fi
      $PYTHON scripts/train_2d.py \
        --dataset vica2d_cached --frames 32 --model Qwen/Qwen3-VL-4B-Instruct \
        --epochs "$PROBE_EPOCHS" --grad-accum 16 --micro-batch 1 \
        --lr "$lr" --schedule constant --warmup 0.05 \
        --weight-decay 0.01 --lora-r 8 --lora-alpha 16 --lora-dropout 0.05 \
        --val-every 42 --val-loss-n 120 --val-sampling unstratified \
        --skip-start-score --skip-end-score --no-save-weights \
        --output "$out"
    done
    $PYTHON scripts/plot_lr_sweeps.py probe "$OUT_ROOT/vica2d" \
      --title "ViCA 2D LR Probe (Qwen3-VL-4B 32f, B=16, ${PROBE_EPOCHS} ep, const LR)"
    ;;

  vica2d-final)
    [ -n "$BEST_LR" ] || { echo "Usage: $0 vica2d-final <best_lr>"; exit 1; }
    dir="$OUT_ROOT/vica2d/final_lr${BEST_LR}"
    $PYTHON scripts/train_2d.py \
      --dataset vica2d_cached --frames 32 --model Qwen/Qwen3-VL-4B-Instruct \
      --epochs 4 --grad-accum 16 --micro-batch 1 \
      --lr "$BEST_LR" --schedule cosine --warmup 0.05 \
      --weight-decay 0.01 --lora-r 8 --lora-alpha 16 --lora-dropout 0.05 \
      --val-every 42 --val-loss-n 120 --val-sampling unstratified \
      --save-best --skip-start-score --skip-end-score \
      --output "$dir"
    adp="$(best_adapter_dir "$dir")"
    $PYTHON scripts/train_2d.py \
      --dataset vica2d_cached --frames 32 --model Qwen/Qwen3-VL-4B-Instruct \
      --eval-only --load-adapter "$adp" \
      --val-loss-n 120 --val-sampling unstratified \
      --output "${dir}_eval_best"
    # Matched Blind (0f) control at exact same winning LR
    bdir="$OUT_ROOT/vica2d/blind_lr${BEST_LR}"
    $PYTHON scripts/train_2d.py \
      --dataset vica --frames 0 --model Qwen/Qwen3-VL-4B-Instruct \
      --epochs 4 --grad-accum 16 --micro-batch 1 \
      --lr "$BEST_LR" --schedule cosine --warmup 0.05 \
      --weight-decay 0.01 --lora-r 8 --lora-alpha 16 --lora-dropout 0.05 \
      --val-every 42 --val-loss-n 120 --val-sampling unstratified \
      --save-best --skip-start-score --skip-end-score \
      --output "$bdir"
    badp="$(best_adapter_dir "$bdir")"
    $PYTHON scripts/train_2d.py \
      --dataset vica --frames 0 --model Qwen/Qwen3-VL-4B-Instruct \
      --eval-only --load-adapter "$badp" \
      --val-loss-n 120 --val-sampling unstratified \
      --output "${bdir}_eval_best"
    $PYTHON scripts/plot_lr_sweeps.py final "$dir" \
      --title "ViCA 2D Final Run (lr=${BEST_LR} cosine, 4 ep)"
    ;;

  *)
    echo "Usage: $0 {mindcube-probe|mindcube-final <lr>|vica3d-probe|vica3d-final <lr>|vica2d-extract|vica2d-probe|vica2d-final <lr>}"
    exit 1
    ;;
esac
