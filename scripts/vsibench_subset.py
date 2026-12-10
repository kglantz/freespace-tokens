"""Experiment 0: the existing 2D baselines (Qwen3-VL-2B, 32 frames) restricted to a subset of VSI-Bench scenes.

No model is run: per-question scores come from runs that already exist,
  peter   outputs/peter_eval/unpacked/runs_2d/<run>/predictions.jsonl     (scripts/vsibench_2d.py, Peter's protocol)
  easi    outputs/easi/results/<model>/T*/..._extract_matching.xlsx       (EASI / VLMEvalKit repro)
and are re-aggregated with the official lmms-eval subscores (src/volumetric_reasoning/vsibench.task_scores).
Default subset: the ScanNet++ scenes that are on disk in data/scannetpp/data (the scenes our 3D pipeline can process).
Also reports the same numbers on all 50 ScanNet++ scenes and on all 5130 questions, plus a bootstrap 95% CI of the
overall score (questions resampled with replacement).

Usage:
    python3 scripts/vsibench_subset.py                       # -> outputs/subset_baseline/summary.json
    python3 scripts/vsibench_subset.py --scenes a b c --output outputs/subset_baseline_abc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from volumetric_reasoning.vsibench import load_questions, task_scores  # noqa: E402

PETER = ROOT / "outputs/peter_eval/unpacked/runs_2d/Qwen3-VL-2B-Instruct_k32/predictions.jsonl"
EASI_GLOB = "outputs/easi/results/Qwen3-VL-2B-Instruct/T*/Qwen3-VL-2B-Instruct_VSI-Bench_32frame_extract_matching.xlsx"


def peter_scores() -> dict[int, float]:
    rows = [json.loads(line) for line in open(PETER)]
    scores = {r["id"]: float(r["score"]) for r in rows}
    assert len(scores) == len(rows) == 5130, "expected one row per question"
    return scores


def easi_scores(docs: list[dict]) -> dict[int, float]:
    """EASI's 'index' is the VSI-Bench id; checked against question type and video for every row."""
    import pandas as pd
    paths = sorted(ROOT.glob(EASI_GLOB))
    assert len(paths) == 1, paths
    df = pd.read_excel(paths[0])
    by_id = {d["id"]: d for d in docs}
    scores = {}
    for r in df.to_dict("records"):
        d = by_id[int(r["index"])]
        assert d["question_type"] == r["question_type"], r["index"]
        assert r["video"] == f"{d['dataset']}/{d['scene_name']}.mp4", r["index"]
        scores[d["id"]] = float(r["hit"] if r["task_type"] == "MCQ" else r["MRA:.5:.95:.05"])
    assert len(scores) == 5130 and not any(np.isnan(v) for v in scores.values())
    return scores


def bootstrap_overall(docs: list[dict], scores: dict[int, float], n: int = 1000, seed: int = 0) -> list[float]:
    """95% CI of 'overall' when the questions are resampled with replacement within each question type (stratified,
    so every task keeps its question count and the official aggregation stays defined)."""
    rng = np.random.default_rng(seed)
    by_type: dict[str, list[dict]] = {}
    for d in docs:
        by_type.setdefault(d["question_type"], []).append(d)
    vals = []
    for _ in range(n):
        sample = [g[i] for g in by_type.values() for i in rng.integers(0, len(g), len(g))]
        # give resampled duplicates distinct ids so task_scores counts them
        dup = [dict(d, id=k) for k, d in enumerate(sample)]
        vals.append(task_scores(dup, {k: scores[d["id"]] for k, d in enumerate(sample)})["overall"])
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--scenes", nargs="+", help="ScanNet++ scene ids (default: those in data/scannetpp/data)")
    p.add_argument("--output", type=Path, default=ROOT / "outputs/subset_baseline")
    args = p.parse_args()
    scenes = sorted(args.scenes or [d.name for d in (ROOT / "data/scannetpp/data").iterdir() if d.is_dir()])

    docs = load_questions()
    subsets = {
        "our_scenes": [d for d in docs if d["dataset"] == "scannetpp" and d["scene_name"] in scenes],
        "all_scannetpp": [d for d in docs if d["dataset"] == "scannetpp"],
        "all": docs,
    }
    missing = set(scenes) - {d["scene_name"] for d in subsets["our_scenes"]}
    assert not missing, f"not in VSI-Bench: {missing}"

    runs = {"peter_k32": peter_scores(), "easi_32frame": easi_scores(docs)}
    out = {"scenes": scenes, "n_questions": {k: len(v) for k, v in subsets.items()}, "question_types": {}, "runs": {}}
    for d in subsets["our_scenes"]:
        out["question_types"][d["question_type"]] = out["question_types"].get(d["question_type"], 0) + 1
    for run, scores in runs.items():
        out["runs"][run] = {}
        for name, sub in subsets.items():
            res = task_scores(sub, scores)
            if name != "all":
                res["overall_ci95"] = bootstrap_overall(sub, scores)
            out["runs"][run][name] = res

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(out, indent=1))
    ids = sorted(d["id"] for d in subsets["our_scenes"])
    (args.output / "question_ids.json").write_text(json.dumps(ids))   # for scripts/vsibench_2d.py --ids

    tasks = [k for k in out["runs"]["peter_k32"]["all"] if k != "overall"] + ["overall"]
    cols = [(r, s) for r in runs for s in subsets]
    print(f"{'task':40s}" + "".join(f"{r[:5] + '/' + s[:8]:>16s}" for r, s in cols))
    for t in tasks:
        print(f"{t:40s}" + "".join(f"{100 * out['runs'][r][s][t]:16.1f}" for r, s in cols))
    for r in runs:
        for s in ("our_scenes", "all_scannetpp"):
            lo, hi = out["runs"][r][s]["overall_ci95"]
            print(f"{r} {s}: overall 95% CI [{100 * lo:.1f}, {100 * hi:.1f}]")
    print("question types (our scenes):", out["question_types"])
    print("wrote", args.output / "summary.json", "and question_ids.json")


if __name__ == "__main__":
    main()
