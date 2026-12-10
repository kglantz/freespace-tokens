#!/usr/bin/env bash
# Experiment 1 on a rented vast.ai GPU: VSI-Bench with 3D surface tokens instead of frames (scripts/vsibench_3d.py),
# for the questions in an ids file, with sequential and with 3D M-RoPE positions.
# Uses the environment that run_peter_vsi.sh installs (venv_peter), so run that first, e.g. the blind baseline:
#   bash /workspace/run_peter_vsi.sh Qwen/Qwen3-VL-2B-Instruct 0 /workspace/question_ids.json
#
# Copy to /workspace on the instance first (from the repo root on the Mac):
#   tar czf /tmp/scenes_2b.tgz outputs/scenes/*/tokens.npz outputs/scenes/*/features_Qwen3-VL-2B-Instruct.npz \
#       outputs/scenes/1ada7a0617/frame0_640x480.png
#   scp -P <PORT> scripts/vastai/run_3d_vsi.sh scripts/vsibench_3d.py scripts/check_vsibench_3d.py /tmp/scenes_2b.tgz \
#       root@<IP>:/workspace/
# (run_peter_vsi.sh, vsibench_2d.py, vsibench.py and question_ids.json as for the blind run.) Then ON THE INSTANCE:
#   bash /workspace/run_3d_vsi.sh /workspace/question_ids.json
# A rerun skips finished questions.

set -euo pipefail

IDS="${1:?usage: run_3d_vsi.sh <question_ids.json> [model]}"
MODEL="${2:-Qwen/Qwen3-VL-2B-Instruct}"
WORK=/workspace
REPO="$WORK/repo"
VENV="$WORK/venv_peter"
export HF_HOME="$WORK/hf_cache"
trap 'rc=$?; echo; echo "!!! FAILED at line $LINENO (exit code $rc)"' ERR

[ -f "$VENV/.install_done" ] || { echo "!!! run run_peter_vsi.sh first (it installs the environment)"; exit 1; }
for f in vsibench_3d.py check_vsibench_3d.py scenes_2b.tgz; do
    [ -f "$WORK/$f" ] || { echo "!!! /workspace/$f missing: copy it with scp first (see the top of this script)"; exit 1; }
done
cp "$WORK/vsibench_3d.py" "$WORK/check_vsibench_3d.py" "$REPO/scripts/"
tar xzf "$WORK/scenes_2b.tgz" -C "$REPO"
source "$VENV/bin/activate"
cd "$REPO"

echo "=== Check: manual 3D-token path == the model's own path (must say True / cosine 1.0) ==="
python scripts/check_vsibench_3d.py 2>&1 | tee "$WORK/check_3d.log"

TAG=$(basename "$IDS" .json)
for POS in sequential 3d; do
    OUT="$WORK/runs_3d/surface_mean_${POS}_${TAG}"
    mkdir -p "$OUT"
    echo "=== 3D surface tokens, positions=$POS ==="
    python scripts/vsibench_3d.py --ids "$IDS" --positions "$POS" --model "$MODEL" --output "$OUT" 2>&1 | tee "$OUT/run.log"
done

cd "$WORK"
ARCHIVE="results_3d_${TAG}_$(date +%Y%m%d_%H%M).tar.gz"
tar czf "$ARCHIVE" runs_3d $(ls -d runs_2d 2>/dev/null)
echo
echo "Done. Copy back on the Mac with (use this instance's port and address):"
echo "  scp -P <PORT> root@<IP>:$WORK/$ARCHIVE ~/dev/freespace-tokens/outputs/"
echo "Then destroy the instance on vast.ai."
