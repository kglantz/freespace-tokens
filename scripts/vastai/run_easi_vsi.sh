#!/usr/bin/env bash
# Reproduce the EASI leaderboard entry "Qwen3-VL-2B-Instruct" on VSI-Bench (32 frames)
# on a rented vast.ai GPU instance. Expected overall score: ~49.8 (leaderboard: 49.78).
#
# Run ON THE INSTANCE (not on the Mac), inside tmux so it survives an SSH disconnect:
#   tmux new -s easi
#   bash run_easi_vsi.sh                 # default: Qwen3-VL-2B-Instruct, vsi_bench
#   bash run_easi_vsi.sh <model> <bench> # e.g. Qwen3-VL-8B-Instruct vsi_debiased
#
# <model> must be a key of VLMEvalKit's vlmeval/config.py (e.g. Qwen3-VL-2B-Instruct),
# <bench> an EASI key (vsi_bench = VSI-Bench_32frame, vsi_debiased = VSI-Bench-Debiased_32frame).
#
# Settings come from EASI unchanged: 32 frames, sampling with temperature 0.7, vLLM, bf16.
# --no-judge: score by exact matching only (the leaderboard's vsi_bench column is not
# LLM-judged; this also avoids needing an OpenAI API key).

set -euo pipefail

MODEL="${1:-Qwen3-VL-2B-Instruct}"
BENCH="${2:-vsi_bench}"

WORK=/workspace
EASI_COMMIT=0c1a41e55d49837907ddd6380863222506a4be3e   # EASI v0.2.2 (pins VLMEvalKit @ ba60606)
export HF_HOME="$WORK/hf_cache"                         # model + dataset cache on the big disk
# vast.ai images set UV_NO_CACHE=1, so uv would re-download every package on each install
# step and on every rerun. Keep uv's downloads on /workspace instead.
unset UV_NO_CACHE
export UV_CACHE_DIR="$WORK/uv_cache"
# qwen-vl-utils otherwise tries torchcodec, which does not match vLLM 0.11's torch build and
# falls back to the torchvision reader: ~11 s per question instead of ~1-2 s. decord comes with VLMEvalKit.
export FORCE_QWENVL_VIDEO_READER=decord
RESULTS="$WORK/results"

mkdir -p "$WORK" "$RESULTS"
cd "$WORK"

# Everything printed from here on also goes to /workspace/run.log (screen output stays the same).
exec > >(tee -a "$WORK/run.log") 2>&1
trap 'rc=$?; echo; echo "!!! FAILED at line $LINENO (exit code $rc). See the lines above or /workspace/run.log"' ERR

echo "=== GPU / disk ==="
nvidia-smi --query-gpu=name,memory.total --format=csv
df -h "$WORK" | tail -1
echo "=== Download speed test (15 s) ==="
curl -sL -o /dev/null --max-time 15 -w "%{speed_download}\n" \
    https://huggingface.co/datasets/nyu-visionx/VSI-Bench/resolve/main/scannetpp.zip \
    | awk '{ mbs = $1/1e6; printf "%.1f MB/s\n", mbs; if (mbs < 5) print "!!! Slow host: the ~20 GB of downloads would take hours. Consider destroying this instance and renting another." }' || true

# ---- 1. Install EASI (skipped if a previous run finished the install) ----
export PATH="$HOME/.local/bin:$PATH"
if [ ! -f EASI/.install_done ]; then
    echo "=== [1/4] Installing EASI ==="
    command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -d EASI ] || git clone --recursive https://github.com/EvolvingLMMs-Lab/EASI.git
    cd EASI
    git checkout "$EASI_COMMIT"
    git submodule update --init --recursive
    # Same steps as EASI's scripts/setup.sh, minus flash-attn: it often has to compile from
    # source (30-60+ min) and is not needed, because vLLM brings its own attention kernels.
    [ -d .venv ] || uv venv -p 3.11
    source .venv/bin/activate
    uv pip install -e ./VLMEvalKit -e ./lmms-eval
    uv pip install "setuptools<81" "transformers>=4.45,<5" "filelock==3.20.3" "datasets==4.5.0" \
        requests accelerate
    # EASI's setup does not install vLLM, but the leaderboard config runs Qwen3-VL with
    # use_vllm=True. vLLM 0.11.0 is the first version with Qwen3-VL and still works with
    # transformers 4.x. Newer vLLM pulls in transformers 5, which breaks this VLMEvalKit version
    # (AutoModelForVision2Seq was removed). Qwen3-VL needs transformers >= 4.57.
    uv pip install "vllm==0.11.0" "transformers>=4.57,<5"
    python -c "from vlmeval.config import supported_VLM"   # fail fast if imports are broken
    touch .install_done
    cd "$WORK"
fi
source "$WORK/EASI/.venv/bin/activate"
python -c "import torch, vllm, transformers; print('torch', torch.__version__, '| vllm', vllm.__version__, '| transformers', transformers.__version__, '| cuda', torch.cuda.is_available())"

# ---- 2. Download model and dataset into the HF cache ----
echo "=== [2/4] Downloading model and VSI-Bench ==="
hf download "Qwen/$MODEL"
hf download nyu-visionx/VSI-Bench --repo-type dataset

# ---- 3. Run the evaluation ----
echo "=== [3/4] Running $MODEL on $BENCH ==="
cd "$WORK/EASI"
python scripts/submissions/run_easi_eval.py \
    --model "$MODEL" \
    --benchmarks "$BENCH" \
    --output-dir "$RESULTS" \
    --no-judge \
    --no-rich 2>&1 | tee "$RESULTS/${MODEL}_${BENCH}.log"

# ---- 4. Pack the results for copying back to the Mac ----
echo "=== [4/4] Packing results ==="
cd "$WORK"
STAMP=$(date +%Y%m%d_%H%M)
tar czf "results_${MODEL}_${BENCH}_${STAMP}.tar.gz" -C "$WORK" results
echo
echo "Done. Scores (overall + per task):"
find "$RESULTS" -name "*_acc.csv" -exec sh -c 'echo "--- $1"; cat "$1"' _ {} \;
echo
echo "Copy back on the Mac with:"
echo "  scp -P <PORT> root@<IP>:$WORK/results_${MODEL}_${BENCH}_${STAMP}.tar.gz ."
echo "Then destroy the instance on vast.ai."
