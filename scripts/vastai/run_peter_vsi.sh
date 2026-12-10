#!/usr/bin/env bash
# Run Peter's VSI-Bench protocol (scripts/vsibench_2d.py = lmms-eval vsibench_multiimage: 32 frames as separate
# images, greedy, transformers) on a rented vast.ai GPU instance.
# Reference for Qwen3-VL-2B-Instruct with the official EASI protocol (video input, sampling, vLLM): 49.45 (ours),
# 49.78 (leaderboard). Scoring is identical (checked on all 5130 EASI predictions), so any gap comes from the
# input form / prompt / decoding.
#
# Copy three files to /workspace on the instance first (from the repo root on the Mac):
#   scp -P <PORT> scripts/vastai/run_peter_vsi.sh scripts/vsibench_2d.py src/volumetric_reasoning/vsibench.py root@<IP>:/workspace/
# Then ON THE INSTANCE (vast.ai starts tmux automatically):
#   bash /workspace/run_peter_vsi.sh                                  # Qwen3-VL-2B-Instruct, 32 frames
#   bash /workspace/run_peter_vsi.sh Qwen/Qwen3-VL-2B-Instruct 16     # other model / frame count (0 = blind)
#   bash /workspace/run_peter_vsi.sh Qwen/Qwen3-VL-2B-Instruct 0 /workspace/question_ids.json
#       # only these questions (e.g. outputs/subset_baseline_6scenes/question_ids.json = our 6 scenes, 171
#       # questions; scp it to /workspace too). 0 frames (blind): no videos are downloaded; with an ids file only
#       # scannetpp.zip (enough for our scenes).
# A rerun skips finished questions (vsibench_2d.py resumes from predictions.jsonl).

set -euo pipefail

MODEL="${1:-Qwen/Qwen3-VL-2B-Instruct}"
FRAMES="${2:-32}"
IDS="${3:-}"                                   # optional JSON list of question ids -> vsibench_2d.py --ids

WORK=/workspace
REPO="$WORK/repo"                              # minimal copy of our repo: scripts/ + src/volumetric_reasoning/
VENV="$WORK/venv_peter"
LMMS_EVAL_COMMIT=9134731                       # the lmms-eval commit Peter's code follows
export HF_HOME="$WORK/hf_cache"                # lmms-eval looks for videos in $HF_HOME/vsibench/<dataset>/<scene>.mp4
unset UV_NO_CACHE                              # vast.ai images set UV_NO_CACHE=1 -> every install re-downloads
export UV_CACHE_DIR="$WORK/uv_cache"
export PATH="$HOME/.local/bin:$PATH"
RUN_NAME="$(basename "$MODEL")_k${FRAMES}${IDS:+_$(basename "$IDS" .json)}"
OUT="$WORK/runs_2d/$RUN_NAME"

mkdir -p "$WORK" "$OUT"
cd "$WORK"
exec > >(tee -a "$WORK/run_peter.log") 2>&1
trap 'rc=$?; echo; echo "!!! FAILED at line $LINENO (exit code $rc). See the lines above or /workspace/run_peter.log"' ERR

echo "=== GPU / disk ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
df -h "$WORK" | tail -1
echo "=== Download speed test (15 s) ==="
curl -sL -o /dev/null --max-time 15 -w "%{speed_download}\n" \
    https://huggingface.co/datasets/nyu-visionx/VSI-Bench/resolve/main/scannetpp.zip \
    | awk '{ mbs = $1/1e6; printf "%.1f MB/s\n", mbs; if (mbs < 5) print "!!! Slow host: the ~20 GB of downloads would take hours. Consider destroying this instance and renting another." }' || true

# ---- 0. Put Peter's two files into the repo layout vsibench_2d.py expects (it adds ../src to the path) ----
mkdir -p "$REPO/scripts" "$REPO/src/volumetric_reasoning"
for f in vsibench_2d.py vsibench.py; do
    [ -f "$WORK/$f" ] || { echo "!!! /workspace/$f missing: copy it with scp first (see the top of this script)"; exit 1; }
done
cp "$WORK/vsibench_2d.py" "$REPO/scripts/"
cp "$WORK/vsibench.py" "$REPO/src/volumetric_reasoning/"
touch "$REPO/src/volumetric_reasoning/__init__.py"

# ---- 1. Python environment (skipped once a previous run finished it) ----
if [ ! -f "$VENV/.install_done" ]; then
    echo "=== [1/4] Installing packages ==="
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -d "$VENV" ] || uv venv -p 3.11 "$VENV"
    source "$VENV/bin/activate"
    # Versions from Peter's requirements-train.txt (transformers 5, no vLLM).
    uv pip install "torch==2.15.0" "torchvision==0.29.2" "transformers==5.22.2" "tokenizers==0.23.3" \
        "peft==0.21.2" "numpy==2.4.6" accelerate "qwen-vl-utils>=0.0.14" decord datasets pyyaml loguru pillow
    # lmms-eval only for its VSI-Bench prompt / video path / scoring code: without its long dependency list
    # (wandb, openai, ...), which could also move the pinned torch / transformers.
    uv pip install --no-deps "lmms-eval @ git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git@$LMMS_EVAL_COMMIT"
    # Add the few small packages lmms-eval's modules still import, one by one, until the imports work.
    for i in $(seq 1 25); do
        missing=$(python -c "
import lmms_eval.tasks.vsibench.utils, lmms_eval.models.model_utils.load_video, qwen_vl_utils
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration" 2>&1 \
            | grep -oE "No module named '[^']+'" | head -1 | sed -E "s/No module named '([^'.]+).*/\1/") || true
        [ -z "$missing" ] && break
        case "$missing" in yaml) pkg=pyyaml;; cv2) pkg=opencv-python-headless;; PIL) pkg=pillow;;
                           sklearn) pkg=scikit-learn;; dateutil) pkg=python-dateutil;; *) pkg="$missing";; esac
        echo "  adding missing package: $pkg"
        uv pip install "$pkg"
    done
    python -c "import lmms_eval.tasks.vsibench.utils; from transformers import Qwen3VLForConditionalGeneration"
    touch "$VENV/.install_done"
fi
source "$VENV/bin/activate"
python -c "import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"
python -c "import torch; assert torch.cuda.is_available(), 'torch cannot use the GPU (driver too old for this torch build?)'"

# ---- 2. Model, questions and videos ----
echo "=== [2/4] Downloading model and VSI-Bench ==="
hf download "$MODEL"
VSI="$HF_HOME/vsibench"
# Videos are only needed to cut frames: none for the blind run (0 frames), only scannetpp.zip with an ids file
# (our scenes are ScanNet++). The questions themselves come from a few MB of parquet (datasets.load_dataset).
if [ "$FRAMES" = "0" ]; then ZIPS=(); elif [ -n "$IDS" ]; then ZIPS=(scannetpp); else ZIPS=(arkitscenes scannet scannetpp); fi
for z in "${ZIPS[@]+"${ZIPS[@]}"}"; do
    [ -f "$VSI/.unzipped_$z" ] || [ -f "$VSI/.unzipped" ] && continue
    hf download nyu-visionx/VSI-Bench "$z.zip" --repo-type dataset --local-dir "$VSI"
    echo "  unzipping $z.zip"
    python -m zipfile -e "$VSI/$z.zip" "$VSI"          # no need for the unzip tool on the image
    touch "$VSI/.unzipped_$z"
done
for z in arkitscenes scannet scannetpp; do
    echo "  $z: $(ls "$VSI/$z"/*.mp4 2>/dev/null | wc -l) videos"
done

# ---- 3. Peter's evaluation ----
echo "=== [3/4] Running $MODEL with $FRAMES frames (Peter's protocol) ==="
cd "$REPO"
if [ "$FRAMES" = "single" ]; then MODE=(--single); else MODE=(--frames "$FRAMES"); fi
if [ -n "$IDS" ]; then MODE+=(--ids "$IDS"); fi
python scripts/vsibench_2d.py "${MODE[@]}" --model "$MODEL" --output "$OUT" 2>&1 | tee "$OUT/run.log"

# ---- 4. Pack the results ----
echo "=== [4/4] Packing results ==="
cd "$WORK"
STAMP=$(date +%Y%m%d_%H%M)
ARCHIVE="results_peter_${RUN_NAME}_${STAMP}.tar.gz"
tar czf "$ARCHIVE" -C "$WORK" "runs_2d/$RUN_NAME" run_peter.log
echo
echo "Done. Summary: $OUT/summary.json"
echo "Reference (EASI protocol, same model 2B): overall 49.45"
echo
echo "Copy back on the Mac with (use this instance's port and address):"
echo "  scp -P <PORT> root@<IP>:$WORK/$ARCHIVE ~/dev/freespace-tokens/outputs/peter_eval/"
echo "Then destroy the instance on vast.ai."
