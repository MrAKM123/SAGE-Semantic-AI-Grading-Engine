"""Quantitative ML benchmark evaluating grading strategies against human ground-truth scores."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score, mean_absolute_error, root_mean_squared_error

from sage.config import settings
from sage.grader import grade_single_question
from sage.semantic import evaluate_semantic_signals

DATASET_PATH = Path(__file__).resolve().parent / "sample_dataset.json"


def _compute_metrics(y_true: List[float], y_pred: List[float], max_marks_list: List[float]) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))

    if len(set(y_true)) > 1 and len(set(y_pred)) > 1:
        p_r = float(pearsonr(y_true, y_pred).statistic)
        s_rho = float(spearmanr(y_true, y_pred).statistic)
    else:
        p_r, s_rho = 0.0, 0.0

    # Discretize normalized scores into 0..10 buckets for Quadratic Weighted Kappa
    true_bins = [int(round((t / m) * 10)) for t, m in zip(y_true, max_marks_list)]
    pred_bins = [int(round((p / m) * 10)) for p, m in zip(y_pred, max_marks_list)]
    try:
        qwk = float(cohen_kappa_score(true_bins, pred_bins, weights="quadratic"))
    except Exception:
        qwk = 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "pearson_r": round(p_r, 4),
        "spearman_rho": round(s_rho, 4),
        "qwk": round(qwk, 4),
    }


def run_benchmark(include_llm: bool = False) -> Dict[str, Any]:
    """Run ablation benchmark across SBERT-only, Key-Point Coverage, and SAGE Hybrid."""
    data = json.loads(DATASET_PATH.read_text(encoding="utf-8"))

    y_true: List[float] = []
    max_marks_list: List[float] = []
    pred_sbert: List[float] = []
    pred_kp: List[float] = []
    pred_sage_semantic: List[float] = []
    pred_sage_hybrid: List[float] = []
    per_item_rows: List[Dict[str, Any]] = []

    for row in data:
        max_m = float(row["max_marks"])
        human_m = float(row["human_marks"])
        sem = evaluate_semantic_signals(
            student_answer=row["student_answer"],
            reference_answer=row["reference_answer"],
            rubric_points=row.get("rubric_points"),
        )

        sbert_m = round(sem.whole_similarity * max_m, 2)
        kp_m = round(sem.keypoint_coverage * max_m, 2)
        sage_sem_m = round(sem.combined_semantic_score * max_m, 2)

        item_out = {
            "id": row["id"],
            "subject": row["subject"],
            "max_marks": max_m,
            "human_marks": human_m,
            "sbert_only": sbert_m,
            "keypoint_cov": kp_m,
            "sage_semantic": sage_sem_m,
        }

        if include_llm and settings.groq_api_key:
            graded = grade_single_question(
                q_no=1,
                question_text=row["question"],
                max_marks=max_m,
                student_answer=row["student_answer"],
                subject=row["subject"],
                teacher_reference=row["reference_answer"],
                rubric_points=row.get("rubric_points"),
            )
            pred_sage_hybrid.append(graded.final_marks)
            item_out["sage_hybrid"] = graded.final_marks

        y_true.append(human_m)
        max_marks_list.append(max_m)
        pred_sbert.append(sbert_m)
        pred_kp.append(kp_m)
        pred_sage_semantic.append(sage_sem_m)
        per_item_rows.append(item_out)

    strategies = [
        {"strategy": "SBERT Whole-Only Baseline", **_compute_metrics(y_true, pred_sbert, max_marks_list)},
        {"strategy": "Key-Point Coverage", **_compute_metrics(y_true, pred_kp, max_marks_list)},
        {"strategy": "SAGE Multi-Signal Semantic", **_compute_metrics(y_true, pred_sage_semantic, max_marks_list)},
    ]

    if include_llm and settings.groq_api_key and pred_sage_hybrid:
        strategies.append(
            {"strategy": "SAGE Full Hybrid (Semantic + LLM)", **_compute_metrics(y_true, pred_sage_hybrid, max_marks_list)}
        )

    return {
        "sample_count": len(data),
        "llm_included": bool(include_llm and settings.groq_api_key),
        "strategies": strategies,
        "items": per_item_rows,
    }


if __name__ == "__main__":
    import sys

    use_llm = "--llm" in sys.argv
    report = run_benchmark(include_llm=use_llm)
    print(json.dumps(report["strategies"], indent=2))
