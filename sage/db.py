"""SQLite persistence layer for exams, question bank, and student submissions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from sage.config import settings
from sage.schemas import (
    ExamCreate,
    ExamRecord,
    GradedAnswer,
    QuestionBankItem,
    QuestionSpec,
    SubmissionRecord,
)


def _db_path() -> Path:
    settings.ensure_dirs()
    return settings.sage_data_dir / "sage.db"


def get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(_db_path()), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create database tables if they do not exist."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS exams (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            subject TEXT NOT NULL,
            questions_json TEXT NOT NULL,
            weight_sbert REAL NOT NULL,
            weight_keypoint REAL NOT NULL,
            weight_llm REAL NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS submissions (
            id TEXT PRIMARY KEY,
            exam_id TEXT NOT NULL,
            student_name TEXT NOT NULL,
            student_roll TEXT NOT NULL,
            source_files_json TEXT NOT NULL,
            processed_images_json TEXT NOT NULL,
            raw_ocr_text TEXT NOT NULL,
            ocr_engine TEXT NOT NULL,
            ocr_confidence REAL NOT NULL,
            total_obtained REAL NOT NULL,
            total_max REAL NOT NULL,
            percentage REAL NOT NULL,
            needs_review INTEGER NOT NULL,
            graded_answers_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (exam_id) REFERENCES exams(id)
        )
        """
    )
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS question_bank (
            id TEXT PRIMARY KEY,
            subject TEXT NOT NULL,
            question_text TEXT NOT NULL,
            marks REAL NOT NULL,
            reference_answer TEXT NOT NULL,
            rubric_points_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    conn.commit()
    conn.close()


def create_exam(payload: ExamCreate) -> ExamRecord:
    init_db()
    exam_id = f"exam_{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc)
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO exams (id, title, subject, questions_json, weight_sbert, weight_keypoint, weight_llm, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            exam_id,
            payload.title,
            payload.subject,
            json.dumps([q.model_dump() for q in payload.questions]),
            payload.weight_sbert,
            payload.weight_keypoint,
            payload.weight_llm,
            now.isoformat(),
        ),
    )
    conn.commit()
    conn.close()
    return ExamRecord(id=exam_id, created_at=now, **payload.model_dump())


def list_exams() -> List[ExamRecord]:
    init_db()
    conn = get_connection()
    rows = conn.execute("SELECT * FROM exams ORDER BY created_at DESC").fetchall()
    conn.close()
    return [_row_to_exam(r) for r in rows]


def get_exam(exam_id: str) -> Optional[ExamRecord]:
    init_db()
    conn = get_connection()
    row = conn.execute("SELECT * FROM exams WHERE id = ?", (exam_id,)).fetchone()
    conn.close()
    return _row_to_exam(row) if row else None


def update_exam(exam_id: str, payload: ExamCreate) -> Optional[ExamRecord]:
    init_db()
    existing = get_exam(exam_id)
    if not existing:
        return None
    conn = get_connection()
    conn.execute(
        """
        UPDATE exams
        SET title = ?, subject = ?, questions_json = ?, weight_sbert = ?, weight_keypoint = ?, weight_llm = ?
        WHERE id = ?
        """,
        (
            payload.title,
            payload.subject,
            json.dumps([q.model_dump() for q in payload.questions]),
            payload.weight_sbert,
            payload.weight_keypoint,
            payload.weight_llm,
            exam_id,
        ),
    )
    conn.commit()
    conn.close()
    return get_exam(exam_id)


def delete_exam(exam_id: str) -> bool:
    init_db()
    conn = get_connection()
    conn.execute("DELETE FROM submissions WHERE exam_id = ?", (exam_id,))
    cur = conn.execute("DELETE FROM exams WHERE id = ?", (exam_id,))
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def _row_to_exam(row: sqlite3.Row) -> ExamRecord:
    questions = [QuestionSpec(**q) for q in json.loads(row["questions_json"])]
    return ExamRecord(
        id=row["id"],
        title=row["title"],
        subject=row["subject"],
        questions=questions,
        weight_sbert=row["weight_sbert"],
        weight_keypoint=row["weight_keypoint"],
        weight_llm=row["weight_llm"],
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def save_submission(sub: SubmissionRecord) -> SubmissionRecord:
    init_db()
    conn = get_connection()
    conn.execute(
        """
        INSERT OR REPLACE INTO submissions (
            id, exam_id, student_name, student_roll, source_files_json,
            processed_images_json, raw_ocr_text, ocr_engine, ocr_confidence,
            total_obtained, total_max, percentage, needs_review,
            graded_answers_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            sub.id,
            sub.exam_id,
            sub.student_name,
            sub.student_roll,
            json.dumps(sub.source_files),
            json.dumps(sub.processed_images),
            sub.raw_ocr_text,
            sub.ocr_engine,
            sub.ocr_confidence,
            sub.total_obtained,
            sub.total_max,
            sub.percentage,
            1 if sub.needs_review else 0,
            json.dumps([a.model_dump() for a in sub.graded_answers]),
            sub.created_at.isoformat(),
        ),
    )
    conn.commit()
    conn.close()
    return sub


def list_submissions(exam_id: Optional[str] = None) -> List[SubmissionRecord]:
    init_db()
    conn = get_connection()
    if exam_id:
        rows = conn.execute(
            "SELECT * FROM submissions WHERE exam_id = ? ORDER BY created_at DESC",
            (exam_id,),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM submissions ORDER BY created_at DESC").fetchall()
    conn.close()
    return [_row_to_submission(r) for r in rows]


def get_submission(submission_id: str) -> Optional[SubmissionRecord]:
    init_db()
    conn = get_connection()
    row = conn.execute("SELECT * FROM submissions WHERE id = ?", (submission_id,)).fetchone()
    conn.close()
    return _row_to_submission(row) if row else None


def _row_to_submission(row: sqlite3.Row) -> SubmissionRecord:
    graded = [GradedAnswer(**a) for a in json.loads(row["graded_answers_json"])]
    return SubmissionRecord(
        id=row["id"],
        exam_id=row["exam_id"],
        student_name=row["student_name"],
        student_roll=row["student_roll"],
        source_files=json.loads(row["source_files_json"]),
        processed_images=json.loads(row["processed_images_json"]),
        raw_ocr_text=row["raw_ocr_text"],
        ocr_engine=row["ocr_engine"],
        ocr_confidence=row["ocr_confidence"],
        total_obtained=row["total_obtained"],
        total_max=row["total_max"],
        percentage=row["percentage"],
        needs_review=bool(row["needs_review"]),
        graded_answers=graded,
        created_at=datetime.fromisoformat(row["created_at"]),
    )


def add_question_bank_item(item: QuestionBankItem) -> QuestionBankItem:
    init_db()
    item_id = item.id or f"qb_{uuid.uuid4().hex[:8]}"
    now = item.created_at or datetime.now(timezone.utc)
    conn = get_connection()
    conn.execute(
        """
        INSERT INTO question_bank (id, subject, question_text, marks, reference_answer, rubric_points_json, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            item_id,
            item.subject,
            item.question_text,
            item.marks,
            item.reference_answer,
            json.dumps(item.rubric_points),
            now.isoformat(),
        ),
    )
    conn.commit()
    conn.close()
    return QuestionBankItem(
        id=item_id,
        subject=item.subject,
        question_text=item.question_text,
        marks=item.marks,
        reference_answer=item.reference_answer,
        rubric_points=item.rubric_points,
        created_at=now,
    )


def list_question_bank(subject: Optional[str] = None) -> List[QuestionBankItem]:
    init_db()
    conn = get_connection()
    if subject:
        rows = conn.execute(
            "SELECT * FROM question_bank WHERE lower(subject) = lower(?) ORDER BY created_at DESC",
            (subject,),
        ).fetchall()
    else:
        rows = conn.execute("SELECT * FROM question_bank ORDER BY created_at DESC").fetchall()
    conn.close()
    return [
        QuestionBankItem(
            id=r["id"],
            subject=r["subject"],
            question_text=r["question_text"],
            marks=r["marks"],
            reference_answer=r["reference_answer"],
            rubric_points=json.loads(r["rubric_points_json"]),
            created_at=datetime.fromisoformat(r["created_at"]),
        )
        for r in rows
    ]
