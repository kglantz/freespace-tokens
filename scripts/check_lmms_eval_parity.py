"""Compare official lmms-eval CLI samples against our saved scripts/vsibench_2d.py predictions.

Run official lmms-eval first (on GPU):
    python -m lmms_eval \
        --model qwen3_vl \
        --model_args pretrained=Qwen/Qwen3-VL-4B-Instruct \
        --tasks vsibench_multiimage \
        --limit 200 \
        --batch_size 1 \
        --log_samples \
        --output_path runs_2d_v2/lmms_parity

Then compare every question id against runs_2d/a0_k32/predictions.jsonl:
    python scripts/check_lmms_eval_parity.py \
        --ours runs_2d/a0_k32/predictions.jsonl \
        --lmms-dir runs_2d_v2/lmms_parity
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

SCORE_KEYS = ("accuracy", "MRA:.5:.95:.05")


def extract_lmms_prediction(row: dict) -> str:
    """Extract the single string prediction from an lmms-eval sample row."""
    raw = row.get("filtered_resps", row.get("resps"))
    while isinstance(raw, list):
        raw = raw[0] if raw else ""
    return str(raw)


def extract_lmms_score(row: dict) -> float | None:
    """Extract the per-question VSI-Bench score from an lmms-eval sample row."""
    for outer in ("vsibench_overall", "object_abs_distance_mra", "object_counting_mra",
                  "object_size_estimation_mra", "room_size_estimation_mra",
                  "obj_appearance_order_accuracy", "object_rel_distance_accuracy",
                  "route_planning_accuracy", "object_rel_direction_accuracy"):
        val = row.get(outer)
        if isinstance(val, dict):
            for k in SCORE_KEYS:
                if k in val:
                    return float(val[k])
        elif isinstance(val, (int, float)):
            return float(val)
    for k in SCORE_KEYS:
        if k in row:
            return float(row[k])
    return None


def find_samples_file(path: Path) -> Path:
    if path.is_file():
        return path
    found = sorted(path.rglob("*_samples_vsibench_multiimage*.jsonl"))
    if not found:
        raise FileNotFoundError(f"No *_samples_vsibench_multiimage*.jsonl found under {path}")
    return found[-1]


def compare(ours_path: Path, lmms_path: Path, max_print: int = 10) -> dict:
    ours = {r["id"]: r for r in (json.loads(line) for line in open(ours_path))}
    lmms_rows = [json.loads(line) for line in open(lmms_path)]
    assert lmms_rows, f"empty lmms-eval samples file: {lmms_path}"

    n_total = len(lmms_rows)
    n_pred_match = 0
    n_score_checked = 0
    n_score_match = 0
    our_scores, lmms_scores = [], []
    mismatches = []

    for row in lmms_rows:
        doc = row["doc"]
        qid = doc["id"]
        if qid not in ours:
            raise KeyError(f"Question id {qid!r} missing from {ours_path}")
        our_row = ours[qid]
        our_pred = str(our_row["prediction"])
        lmms_pred = extract_lmms_prediction(row)
        pred_eq = our_pred == lmms_pred
        if pred_eq:
            n_pred_match += 1

        our_sc = float(our_row["score"])
        lmms_sc = extract_lmms_score(row)
        our_scores.append(our_sc)
        score_eq = True
        if lmms_sc is not None:
            n_score_checked += 1
            lmms_scores.append(lmms_sc)
            score_eq = abs(our_sc - lmms_sc) < 1e-9
            if score_eq:
                n_score_match += 1

        if not (pred_eq and score_eq):
            mismatches.append({
                "id": qid,
                "question_type": doc.get("question_type"),
                "our_pred": our_pred,
                "lmms_pred": lmms_pred,
                "our_score": our_sc,
                "lmms_score": lmms_sc,
            })

    report = {
        "ours_path": str(ours_path),
        "lmms_path": str(lmms_path),
        "n_compared": n_total,
        "exact_pred_matches": n_pred_match,
        "exact_pred_rate": n_pred_match / n_total,
        "score_checked": n_score_checked,
        "exact_score_matches": n_score_match,
        "our_mean_score": float(np.mean(our_scores)),
        "lmms_mean_score": float(np.mean(lmms_scores)) if lmms_scores else None,
        "n_mismatches": len(mismatches),
        "sample_mismatches": mismatches[:max_print],
    }
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ours", type=Path, default=Path("runs_2d/a0_k32/predictions.jsonl"))
    p.add_argument("--lmms-dir", type=Path, required=True, help="lmms-eval output dir or samples jsonl file")
    p.add_argument("--output", type=Path, help="optional JSON report output path")
    p.add_argument("--strict", action="store_true", help="exit non-zero if any prediction or score differs")
    args = p.parse_args()

    lmms_file = find_samples_file(args.lmms_dir)
    report = compare(args.ours, lmms_file)
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    if args.strict and report["n_mismatches"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
