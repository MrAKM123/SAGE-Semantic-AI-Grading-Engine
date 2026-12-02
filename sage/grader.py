"""Hybrid score fusion engine combining SBERT, Key-Point Coverage, and LLM evaluation."""

from __future__ import annotations

from typing import List, Optional

from sage.config import settings
from sage.llm_examiner import evaluate_with_llm, generate_ai_reference
from sage.schemas import GradedAnswer, SemanticBreakdown
from sage.semantic import evaluate_semantic_signals


def _normalize_weights(w_sbert: float, w_keypoint: float, w_llm: float) -> tuple[float, float, float]:
    total = w_sbert + w_keypoint + w_llm
    if total <= 0:
        return (0.20, 0.25, 0.55)
    return (w_sbert / total, w_keypoint / total, w_llm / total)


def grade_single_question(
    q_no: int,
    question_text: str,
    max_marks: float,
    student_answer: str,
    subject: str = "General",
    teacher_reference: str = "",
    rubric_points: Optional[List[str]] = None,
    weight_sbert: float = settings.sage_weight_sbert,
    weight_keypoint: float = settings.sage_weight_keypoint,
    weight_llm: float = settings.sage_weight_llm,
    ocr_confidence: float = 1.0,
) -> GradedAnswer:
    """Grade one question-answer pair using SAGE's multi-signal hybrid fusion."""
    clean_stu = (student_answer or "").strip()
    is_blank = not bool(clean_stu)

    if is_blank:
        empty_sem = SemanticBreakdown(
            whole_similarity=0.0,
            keypoint_coverage=0.0,
            keyword_recall=0.0,
            combined_semantic_score=0.0,
            keypoint_matches=[],
        )
        llm_eval = evaluate_with_llm(question_text, teacher_reference or "", "", empty_sem, max_marks, rubric_points)
        return GradedAnswer(
            q_no=q_no,
            question_text=question_text,
            max_marks=max_marks,
            student_answer="",
            is_blank=True,
            reference_answer=teacher_reference.strip() or "N/A",
            reference_mode="Teacher" if teacher_reference.strip() else "None",
            semantic=empty_sem,
            llm_eval=llm_eval,
            final_marks=0.0,
            effective_marks=0.0,
            needs_review=False,
            review_reasons=[],
        )

    # Dual-Mode Reference Router (Mode 1: Teacher Key, Mode 2: AI Generated)
    if teacher_reference and teacher_reference.strip():
        ref_answer = teacher_reference.strip()
        ref_mode = "Teacher"
    else:
        ref_answer = generate_ai_reference(question_text, subject, max_marks)
        ref_mode = "AI_Generated"

    # Multi-signal semantic analysis
    semantic = evaluate_semantic_signals(clean_stu, ref_answer, rubric_points=rubric_points)

    # LLM Examiner evaluation (with automatic offline fallback)
    llm_eval = evaluate_with_llm(
        question_text=question_text,
        ref_answer=ref_answer,
        student_answer=clean_stu,
        semantic=semantic,
        max_marks=max_marks,
        rubric_points=rubric_points,
    )

    w_s, w_k, w_l = _normalize_weights(weight_sbert, weight_keypoint, weight_llm)

    if llm_eval.mode == "offline_fallback":
        # In offline mode, rely directly on calibrated semantic signals
        fused_ratio = 0.40 * semantic.whole_similarity + 0.50 * semantic.keypoint_coverage + 0.10 * semantic.keyword_recall
    else:
        llm_ratio = llm_eval.llm_score / max(max_marks, 1e-6)
        fused_ratio = (w_s * semantic.whole_similarity) + (w_k * semantic.keypoint_coverage) + (w_l * llm_ratio)

    final_marks = round(fused_ratio * max_marks, 2)

    # Off-topic penalty (only if genuinely off-topic)
    if not llm_eval.answered_the_question:
        final_marks = round(final_marks * 0.5, 2)

    final_marks = float(min(max(final_marks, 0.0), max_marks))
    # Round to clean 0.1 increments like SAGE 2.0
    final_marks = round(final_marks, 1)

    # Human-in-the-loop review flagging
    review_reasons: List[str] = []
    if ocr_confidence < settings.sage_low_ocr_conf_threshold:
        review_reasons.append(f"Low OCR confidence ({ocr_confidence:.2f})")

    if llm_eval.mode == "llm":
        sem_norm = semantic.combined_semantic_score
        llm_norm = llm_eval.llm_score / max(max_marks, 1e-6)
        if abs(sem_norm - llm_norm) > settings.sage_disagreement_threshold:
            review_reasons.append(
                f"Signal disagreement (Semantic {sem_norm:.2f} vs LLM {llm_norm:.2f})"
            )

    if not llm_eval.answered_the_question:
        review_reasons.append("Flagged as off-topic")

    return GradedAnswer(
        q_no=q_no,
        question_text=question_text,
        max_marks=max_marks,
        student_answer=clean_stu,
        is_blank=False,
        reference_answer=ref_answer,
        reference_mode=ref_mode,
        semantic=semantic,
        llm_eval=llm_eval,
        final_marks=final_marks,
        effective_marks=final_marks,
        needs_review=bool(review_reasons),
        review_reasons=review_reasons,
    )
