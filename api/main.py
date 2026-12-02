"""FastAPI backend for SAGE 2.0 Semantic AI Grading Engine."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from benchmark.evaluate import run_benchmark
from sage import db
from sage.config import settings
from sage.exporter import export_exam_csv, export_submission_pdf
from sage.grader import grade_single_question
from sage.llm_examiner import generate_ai_reference, generate_rubric_points
from sage.ocr import tesseract_available
from sage.pipeline import (
    apply_teacher_override,
    extract_exam_questions_from_files,
    grade_submission_files,
    grade_submission_text,
    regrade_submission,
)
from sage.schemas import (
    ExamCreate,
    ExamRecord,
    OverrideRequest,
    QuestionBankItem,
    QuickGradeRequest,
    RegradeRequest,
    SubmissionRecord,
)

settings.ensure_dirs()
db.init_db()

app = FastAPI(
    title="SAGE 2.0 - Semantic AI Grading Engine",
    version="2.0.0",
    description="Hybrid OCR + SBERT Key-Point Coverage + LLM Examiner grading platform.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> Dict[str, object]:
    """Return engine status, active models, and available OCR/LLM capabilities."""
    return {
        "status": "ok",
        "version": "2.0.0",
        "embed_model": settings.sage_embed_model,
        "llm_model": settings.sage_llm_model,
        "llm_configured": bool(settings.groq_api_key),
        "tesseract_available": tesseract_available(),
    }


# ---------- Question Paper Extraction & Exams ----------

@app.post("/api/exams/extract-questions")
async def api_extract_questions(
    files: List[UploadFile] = File(...),
    engine: str = Form("auto"),
):
    """Upload question paper image(s)/PDF and extract structured questions via OCR + parser."""
    saved_paths: List[Path] = []
    for up in files:
        dest = settings.sage_data_dir / "uploads" / "question_papers" / f"{uuid.uuid4().hex[:8]}_{up.filename}"
        dest.write_bytes(await up.read())
        saved_paths.append(dest)

    raw_text, questions = extract_exam_questions_from_files(saved_paths, engine=engine)
    return {
        "raw_ocr_text": raw_text,
        "questions": [q.model_dump() for q in questions],
        "source_files": [str(p) for p in saved_paths],
    }


@app.post("/api/exams/generate-rubric")
def api_generate_rubric(payload: Dict[str, object]):
    """Auto-generate a model reference answer (if blank) and atomic rubric key points."""
    question_text = str(payload.get("question_text", "")).strip()
    subject = str(payload.get("subject", "General")).strip()
    max_marks = float(payload.get("max_marks", 5.0))
    reference_answer = str(payload.get("reference_answer", "")).strip()

    if not question_text:
        raise HTTPException(status_code=400, detail="question_text is required")

    if not reference_answer:
        reference_answer = generate_ai_reference(question_text, subject, max_marks)

    rubric_points = generate_rubric_points(question_text, reference_answer, max_marks)
    return {
        "reference_answer": reference_answer,
        "rubric_points": rubric_points,
    }


@app.get("/api/exams", response_model=List[ExamRecord])
def api_list_exams():
    return db.list_exams()


@app.post("/api/exams", response_model=ExamRecord)
def api_create_exam(payload: ExamCreate):
    return db.create_exam(payload)


@app.get("/api/exams/{exam_id}", response_model=ExamRecord)
def api_get_exam(exam_id: str):
    exam = db.get_exam(exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")
    return exam


@app.put("/api/exams/{exam_id}", response_model=ExamRecord)
def api_update_exam(exam_id: str, payload: ExamCreate):
    updated = db.update_exam(exam_id, payload)
    if not updated:
        raise HTTPException(status_code=404, detail="Exam not found")
    return updated


@app.delete("/api/exams/{exam_id}")
def api_delete_exam(exam_id: str):
    if not db.delete_exam(exam_id):
        raise HTTPException(status_code=404, detail="Exam not found")
    return {"deleted": True}


# ---------- Question Bank ----------

@app.get("/api/question-bank", response_model=List[QuestionBankItem])
def api_list_question_bank(subject: Optional[str] = None):
    return db.list_question_bank(subject=subject)


@app.post("/api/question-bank", response_model=QuestionBankItem)
def api_add_question_bank(item: QuestionBankItem):
    return db.add_question_bank_item(item)


# ---------- Quick Single-Answer Playground ----------

@app.post("/api/quick-grade")
def api_quick_grade(req: QuickGradeRequest):
    """Instantly grade a single Q&A pair for live experimentation."""
    graded = grade_single_question(
        q_no=1,
        question_text=req.question_text,
        max_marks=req.max_marks,
        student_answer=req.student_answer,
        subject=req.subject,
        teacher_reference=req.reference_answer,
        rubric_points=req.rubric_points,
        weight_sbert=req.weight_sbert,
        weight_keypoint=req.weight_keypoint,
        weight_llm=req.weight_llm,
    )
    return graded


# ---------- Submissions & Batch Grading ----------

@app.post("/api/exams/{exam_id}/submissions/upload", response_model=SubmissionRecord)
async def api_upload_submission(
    exam_id: str,
    student_name: str = Form(...),
    student_roll: str = Form(""),
    engine: str = Form("auto"),
    files: List[UploadFile] = File(...),
):
    """Upload one or more answer sheet pages (PNG/JPG/PDF) and grade against the exam."""
    exam = db.get_exam(exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")

    saved_paths: List[Path] = []
    for up in files:
        dest = settings.sage_data_dir / "uploads" / "answer_sheets" / f"{uuid.uuid4().hex[:8]}_{up.filename}"
        dest.write_bytes(await up.read())
        saved_paths.append(dest)

    return grade_submission_files(
        exam=exam,
        student_name=student_name,
        student_roll=student_roll,
        file_paths=saved_paths,
        engine=engine,
    )


@app.post("/api/exams/{exam_id}/submissions/text", response_model=SubmissionRecord)
def api_submit_text(exam_id: str, payload: Dict[str, object]):
    """Submit a student's answers directly as raw text or per-question map."""
    exam = db.get_exam(exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")

    student_name = str(payload.get("student_name", "Anonymous Student")).strip()
    student_roll = str(payload.get("student_roll", "")).strip()
    raw_text = str(payload.get("raw_text", ""))
    answers_raw = payload.get("answers")
    answers_override = None
    if isinstance(answers_raw, dict):
        answers_override = {int(k): str(v) for k, v in answers_raw.items() if str(k).isdigit()}

    return grade_submission_text(
        exam=exam,
        student_name=student_name,
        student_roll=student_roll,
        raw_text=raw_text,
        answers_override=answers_override,
    )


@app.get("/api/submissions", response_model=List[SubmissionRecord])
def api_list_submissions(exam_id: Optional[str] = None):
    return db.list_submissions(exam_id=exam_id)


@app.get("/api/submissions/{submission_id}", response_model=SubmissionRecord)
def api_get_submission(submission_id: str):
    sub = db.get_submission(submission_id)
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")
    return sub


@app.post("/api/submissions/{submission_id}/regrade", response_model=SubmissionRecord)
def api_regrade_submission(submission_id: str, req: RegradeRequest):
    sub = db.get_submission(submission_id)
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")
    exam = db.get_exam(sub.exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")
    return regrade_submission(exam, sub, req)


@app.post("/api/submissions/{submission_id}/override", response_model=SubmissionRecord)
def api_override_submission(submission_id: str, override: OverrideRequest):
    sub = db.get_submission(submission_id)
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")
    try:
        return apply_teacher_override(sub, override)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ---------- Analytics, Exports & ML Benchmark ----------

@app.get("/api/exams/{exam_id}/analytics")
def api_exam_analytics(exam_id: str):
    exam = db.get_exam(exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")
    subs = db.list_submissions(exam_id=exam_id)
    if not subs:
        return {
            "exam_id": exam_id,
            "submission_count": 0,
            "average_percentage": 0.0,
            "review_flagged_count": 0,
            "question_stats": [],
        }

    avg_pct = round(sum(s.percentage for s in subs) / len(subs), 1)
    review_count = sum(1 for s in subs if s.needs_review)

    q_stats = []
    for q in exam.questions:
        matching = [
            a
            for s in subs
            for a in s.graded_answers
            if a.q_no == q.q_no
        ]
        if matching:
            q_stats.append(
                {
                    "q_no": q.q_no,
                    "max_marks": q.marks,
                    "avg_marks": round(sum(a.effective_marks for a in matching) / len(matching), 2),
                    "avg_sbert": round(sum(a.semantic.whole_similarity for a in matching) / len(matching), 3),
                    "avg_keypoint_cov": round(sum(a.semantic.keypoint_coverage for a in matching) / len(matching), 3),
                    "blank_count": sum(1 for a in matching if a.is_blank),
                }
            )

    return {
        "exam_id": exam_id,
        "submission_count": len(subs),
        "average_percentage": avg_pct,
        "review_flagged_count": review_count,
        "question_stats": q_stats,
    }


@app.get("/api/submissions/{submission_id}/pdf")
def api_download_pdf(submission_id: str):
    sub = db.get_submission(submission_id)
    if not sub:
        raise HTTPException(status_code=404, detail="Submission not found")
    exam = db.get_exam(sub.exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")
    pdf_path = export_submission_pdf(exam, sub)
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=f"SAGE_Report_{sub.student_name.replace(' ', '_')}_{sub.id}.pdf",
    )


@app.get("/api/exams/{exam_id}/csv")
def api_download_csv(exam_id: str):
    exam = db.get_exam(exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found")
    subs = db.list_submissions(exam_id=exam_id)
    csv_path = export_exam_csv(exam, subs)
    return FileResponse(
        path=str(csv_path),
        media_type="text/csv",
        filename=f"SAGE_Gradebook_{exam.id}.csv",
    )


@app.get("/api/files/image")
def api_get_image(path: str):
    """Serve uploaded or preprocessed images for side-by-side OCR inspection."""
    resolved = Path(path).resolve()
    data_root = settings.sage_data_dir.resolve()
    if not str(resolved).startswith(str(data_root)) or not resolved.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(str(resolved))


@app.post("/api/benchmark/run")
def api_run_benchmark(include_llm: bool = False):
    """Run quantitative ML benchmark comparing SBERT-only vs Key-Point Coverage vs SAGE Hybrid."""
    return run_benchmark(include_llm=include_llm)


# ---------- Serve Built Frontend (if present) ----------

_FRONTEND_DIST = Path(__file__).resolve().parent.parent / "frontend" / "dist"
if _FRONTEND_DIST.exists():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIST), html=True), name="frontend")
