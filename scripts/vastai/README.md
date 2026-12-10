# Running evaluations on vast.ai

`run_easi_vsi.sh` reproduces the EASI leaderboard entry for **Qwen3-VL-2B-Instruct on VSI-Bench
(32 frames)**. Expected overall score ≈ **49.8** (leaderboard: 49.78; sampling at temperature 0.7
makes runs differ by about ±1 point).

| Task | Leaderboard |
|---|---|
| object_counting | 58.1 |
| object_abs_distance | 39.5 |
| object_size_estimation | 70.0 |
| room_size_estimation | 53.3 |
| object_rel_distance | 53.0 |
| object_rel_direction | 40.3 |
| route_planning | 26.8 |
| obj_appearance_order | 57.4 |

## 1. Rent an instance
On vast.ai → *Search*:
- **Template:** a PyTorch / CUDA 12.x template (e.g. "PyTorch (Vast)"), launch mode **SSH**.
- **GPU:** 1× RTX 4090 (24 GB) is enough for 2B and 4B. For 8B use an A100 / 48 GB+ card.
- **Disk:** set to **60 GB** before renting (it can't be increased later).
- **CPU:** ≥ 8 cores (video decoding runs on the CPU).
- Prefer hosts with high reliability (> 98 %).

Rent it, wait until it shows *Running*, then click the SSH/connect button. It shows a command like
`ssh -p 12345 root@1.2.3.4`. Note the **port** and **IP**.

## 2. Copy the script over and start it (on the Mac)
```bash
cd ~/dev/freespace-tokens
scp -P <PORT> scripts/vastai/run_easi_vsi.sh root@<IP>:/workspace/
ssh -p <PORT> root@<IP>
```

## 3. Run it (on the instance)
```bash
tmux new -s easi                  # keeps running if your SSH connection drops
bash /workspace/run_easi_vsi.sh   # default: Qwen3-VL-2B-Instruct, vsi_bench
```
- Detach from tmux: `Ctrl+B`, then `D`. Reattach later: `tmux attach -t easi`.
- The first part (install + downloads) takes ~20–30 min, the evaluation itself roughly 30–90 min.
- Other runs: `bash /workspace/run_easi_vsi.sh Qwen3-VL-2B-Instruct vsi_debiased`

At the end the script prints the scores and the `scp` command for copying the results back.

## 4. Copy the results back and destroy the instance (on the Mac)
```bash
mkdir -p ~/dev/freespace-tokens/outputs/easi
scp -P <PORT> root@<IP>:/workspace/results_*.tar.gz ~/dev/freespace-tokens/outputs/easi/
```
Then **destroy** the instance on vast.ai (destroying deletes its disk, so copy first).

---

# Peter's protocol: `run_peter_vsi.sh`

Runs `scripts/vsibench_2d.py` (lmms-eval `vsibench_multiimage`: 32 frames as separate images, greedy decoding,
transformers 5.22.2 / torch 2.15.0, no vLLM) with **Qwen3-VL-2B-Instruct**, for comparison with the EASI run above.
Scoring is identical to EASI's (checked on all 5130 EASI predictions → 49.45), so a difference comes only from
input form (images vs video), the numeric prompt and greedy vs sampling.

1. Rent an instance as above (60 GB disk, fast download, ≥ 8 CPU cores).
2. On the Mac, from the repo root, copy the script **and Peter's two files**:
   ```bash
   cd ~/dev/freespace-tokens
   scp -P <PORT> scripts/vastai/run_peter_vsi.sh scripts/vsibench_2d.py src/volumetric_reasoning/vsibench.py root@<IP>:/workspace/
   ssh -p <PORT> root@<IP>
   ```
3. On the instance:
   ```bash
   bash /workspace/run_peter_vsi.sh                                 # 2B, 32 frames
   bash /workspace/run_peter_vsi.sh Qwen/Qwen3-VL-2B-Instruct 0     # blind (no frames), optional
   ```
   Progress: `video i/288: n questions answered, t s` (one line per video). Log: `/workspace/run_peter.log`.
4. On the Mac:
   ```bash
   mkdir -p ~/dev/freespace-tokens/outputs/peter_eval
   scp -P <PORT> root@<IP>:/workspace/results_peter_*.tar.gz ~/dev/freespace-tokens/outputs/peter_eval/
   ```
   Then destroy the instance. The archive holds `predictions.jsonl` (one answer per question) and `summary.json`.

# Experiment 1, 3D scene tokens: `run_3d_vsi.sh`

Runs `scripts/vsibench_3d.py` (Peter's protocol, but the 32 images are replaced by the scene's 16 cm surface tokens:
mean-pooled Qwen3-VL-2B merger features per block, no training) on a subset of questions, once with sequential and
once with 3D M-RoPE positions. `scripts/check_vsibench_3d.py` runs first and compares the manual path with the
model's own image path (must print `True`, cosine ≈ 1.0, `True`).

1. On the Mac, build the scenes and features (once; `outputs/` is not in git) and the question ids:
   ```bash
   python3 scripts/build_scenes.py --scenes <scene ids> --jobs 4
   python3 scripts/extract_features.py --model Qwen/Qwen3-VL-2B-Instruct --scenes <scene ids>   # default is 4B!
   python3 scripts/vsibench_subset.py --scenes <scene ids> --output outputs/subset_baseline_<name>  # -> question_ids.json
   ```
   (`vsibench_subset.py` also scores the existing 2D runs on these questions; it needs their predictions in
   `outputs/peter_eval/` and `outputs/easi/`.) The check needs one cached frame: run
   `python3 scripts/check_vsibench_3d.py --quick` once on the Mac (writes `outputs/scenes/1ada7a0617/frame0_640x480.png`).
2. Copy everything (no videos are needed: blind and 3D runs use no frames):
   ```bash
   tar czf /tmp/scenes_2b.tgz outputs/scenes/*/tokens.npz outputs/scenes/*/features_Qwen3-VL-2B-Instruct.npz \
       outputs/scenes/1ada7a0617/frame0_640x480.png
   scp -P <PORT> scripts/vastai/run_peter_vsi.sh scripts/vsibench_2d.py src/volumetric_reasoning/vsibench.py \
       outputs/subset_baseline_<name>/question_ids.json \
       scripts/vastai/run_3d_vsi.sh scripts/vsibench_3d.py scripts/check_vsibench_3d.py /tmp/scenes_2b.tgz \
       root@<IP>:/workspace/
   ```
3. On the instance: blind run first (it also installs the environment), then the 3D runs:
   ```bash
   bash /workspace/run_peter_vsi.sh Qwen/Qwen3-VL-2B-Instruct 0 /workspace/question_ids.json
   bash /workspace/run_3d_vsi.sh /workspace/question_ids.json
   ```
4. On the Mac: `scp -P <PORT> 'root@<IP>:/workspace/results_3d_*.tar.gz' outputs/` (holds the blind and both 3D runs).

**If Hugging Face downloads fail** with `Consistency check failed: file should be of size … but has size 440`: on
some instances the Xet download path returns an error page instead of the file. Copy the model and the VSI-Bench
question cache from the Mac instead and run offline:
```bash
ssh -p <PORT> root@<IP> 'mkdir -p /workspace/hf_cache/hub'
COPYFILE_DISABLE=1 tar cf - --no-xattrs -C ~/.cache/huggingface/hub models--Qwen--Qwen3-VL-2B-Instruct \
  | ssh -p <PORT> root@<IP> 'tar xf - -C /workspace/hf_cache/hub'
COPYFILE_DISABLE=1 tar cf - --no-xattrs -C ~/.cache/huggingface hub/datasets--nyu-visionx--VSI-Bench datasets/nyu-visionx___vsi-bench \
  | ssh -p <PORT> root@<IP> 'tar xf - -C /workspace/hf_cache'
# then on the instance, prefix both runs with: HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
```
