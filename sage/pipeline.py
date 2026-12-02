"""End-to-end SAGE 2.0 grading orchestrator, human-in-the-loop regrader, and override handler."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from sage import db
from sage.grader import grade_single_question
from sage.matcher import match_questions_and_answers
from sage.ocr import extract_text_from_documents
from sage.parser import parse_answers_from_text, parse_questions_from_text
from sage.schemas import (
    ExamRecord,
    GradedAnswer,
    OverrideRequest,
    QuestionSpec,
    RegradeRequest,
    SubmissionRecord,
)


def extract_exam_questions_from_files(file_paths: List[str | Path], engine: str = "auto") -> tuple[str, List[QuestionSpec]]:
    """Run OCR on uploaded question paper files and parse structured questions."""
    ocr_res = extract_text_from_documents(file_paths, engine=engine)
    questions = parse_questions_from_text(ocr_res.text)
    return ocr_res.text, questions


def _compute_totals(graded_answers: List[GradedAnswer]) -> tuple[float, float, float, bool]:
    total_obtained = round(sum(a.effective_marks for a in graded_answers), 1)
    total_max = round(sum(a.max_marks for a in graded_answers), 1)
    pct = round((total_obtained / total_max) * 100.0, 1) if total_max > 0 else 0.0
    needs_review = any(a.needs_review for a in graded_answers)
    return total_obtained, total_max, pct, needs_review


def grade_submission_files(
    exam: ExamRecord,
    student_name: str,
    student_roll: str,
    file_paths: List[str | Path],
    engine: str = "auto",
) -> SubmissionRecord:
    """Ingest student answer sheet files (images/PDF/text), parse, match, and grade."""
    ocr_res = extract_text_from_documents(file_paths, engine=engine)
    q_numbers = [q.q_no for q in exam.questions]
    answers_map = parse_answers_from_text(ocr_res.text, q_numbers)
    return _grade_from_parsed(
        exam=exam,
        student_name=student_name,
        student_roll=student_roll,
        answers_map=answers_map,
        raw_ocr_text=ocr_res.text,
        ocr_engine=ocr_res.engine_used,
        ocr_confidence=ocr_res.confidence,
        source_files=[str(p) for p in file_paths],
        processed_images=ocr_res.processed_image_paths,
    )


def grade_submission_text(
    exam: ExamRecord,
    student_name: str,
    student_roll: str,
    raw_text: str = "",
    answers_override: Optional[Dict[int, str]] = None,
) -> SubmissionRecord:
    """Grade a student submission provided directly as text or per-question dict."""
    q_numbers = [q.q_no for q in exam.questions]
    if answers_override is not None:
        answers_map = {q: answers_override.get(q, "").strip() for q in q_numbers}
    else:
        answers_map = parse_answers_from_text(raw_text, q_numbers)

    return _grade_from_parsed(
        exam=exam,
        student_name=student_name,
        student_roll=student_roll,
        answers_map=answers_map,
        raw_ocr_text=raw_text,
        ocr_engine="manual_text",
        ocr_confidence=1.0,
        source_files=[],
        processed_images=[],
    )


def _grade_from_parsed(
    exam: ExamRecord,
    student_name: str,
    student_roll: str,
    answers_map: Dict[int, str],
    raw_ocr_text: str,
    ocr_engine: str,
    ocr_confidence: float,
    source_files: List[str],
    processed_images: List[str],
    submission_id: Optional[str] = None,
) -> SubmissionRecord:
    matched = match_questions_and_answers(exam.questions, answers_map)
    graded_answers: List[GradedAnswer] = []

    for item in matched:
        graded = grade_single_question(
            q_no=item["q_no"],
            question_text=item["question_text"],
            max_marks=item["marks"],
            student_answer=item["student_answer"],
            subject=exam.subject,
            teacher_reference=item["teacher_reference"],
            rubric_points=item["rubric_points"],
            weight_sbert=exam.weight_sbert,
            weight_keypoint=exam.weight_keypoint,
            weight_llm=exam.weight_llm,
            ocr_confidence=ocr_confidence,
        )
        graded_answers.append(graded)

    total_obtained, total_max, pct, needs_review = _compute_totals(graded_answers)
    sub = SubmissionRecord(
        id=submission_id or f"sub_{uuid.uuid4().hex[:8]}",
        exam_id=exam.id,
        student_name=student_name,
        student_roll=student_roll,
        source_files=source_files,
        processed_images=processed_images,
        raw_ocr_text=raw_ocr_text,
        ocr_engine=ocr_engine,
        ocr_confidence=ocr_confidence,
        total_obtained=total_obtained,
        total_max=total_max,
        percentage=pct,
        needs_review=needs_review,
        graded_answers=graded_answers,
        created_at=datetime.now(timezone.utc),
    )
    return db.save_submission(sub)


def regrade_submission(exam: ExamRecord, sub: SubmissionRecord, req: RegradeRequest) -> SubmissionRecord:
    """Re-parse and/or re-grade an existing submission after teacher edits OCR text or weights."""
    w_sbert = req.weight_sbert if req.weight_sbert is not None else exam.weight_sbert
    w_kp = req.weight_keypoint if req.weight_keypoint is not None else exam.weight_keypoint
    w_llm = req.weight_llm if req.weight_llm is not None else exam.weight_llm

    raw_text = req.raw_ocr_text if req.raw_ocr_text is not None else sub.raw_ocr_text
    q_numbers = [q.q_no for q in exam.questions]

    if req.answers_override is not None:
        answers_map = {int(k): str(v).strip() for k, v in req.answers_override.items() if str(k).isdigit()}
        for q_no in q_numbers:
            answers_map.setdefault(q_no, "")
    elif req.raw_ocr_text is not None:
        answers_map = parse_answers_from_text(raw_text, q_numbers)
    else:
        answers_map = {a.q_no: a.student_answer for a in sub.graded_answers}

    # Temporarily apply requested weights on a copy of exam
    exam_copy = exam.model_copy(
        update={
            "weight_sbert": w_sbert,
            "weight_keypoint": w_kp,
            "weight_llm": w_llm,
        }
    )

    updated = _grade_from_parsed(
        exam=exam_copy,
        student_name=sub.student_name,
        student_roll=sub.student_roll,
        answers_map=answers_map,
        raw_ocr_text=raw_text,
        ocr_engine=sub.ocr_engine,
        ocr_confidence=1.0 if (req.raw_ocr_text is not None or req.answers_override is not None) else sub.ocr_confidence,
        source_files=sub.source_files,
        processed_images=sub.processed_images,
        submission_id=sub.id,
    )
    return updated


def apply_teacher_override(sub: SubmissionRecord, override: OverrideRequest) -> SubmissionRecord:
    """Apply a human teacher's mark/comment override for one question and recalculate totals."""
    updated_answers: List[GradedAnswer] = []
    found = False
    for ans in sub.graded_answers:
        if ans.q_no == override.q_no:
            found = True
            new_override = override.override_marks
            if new_override is not None:
                new_override = round(min(max(float(new_override), 0.0), ans.max_marks), 1)
            eff = new_override if new_override is not None else ans.final_marks
            updated_answers.append(
                ans.model_copy(
                    update={
                        "teacher_override_marks": new_override,
                        "teacher_override_comment": override.override_comment,
                        "effective_marks": eff,
                        "needs_review": False,
                        "review_reasons": [],
                    }
                )
            )
        else:
            updated_answers.append(ans)

    if not found:
        raise ValueError(f"Question Q{override.q_no} not found in submission {sub.id}")

    total_obtained, total_max, pct, needs_review = _compute_totals(updated_answers)
    updated_sub = sub.model_copy(
        update={
            "graded_answers": updated_answers,
            "total_obtained": total_obtained,
            "total_max": total_max,
            "percentage": pct,
            "needs_review": needs_review,
        }
    )
    return db.save_submission(updated_sub)
