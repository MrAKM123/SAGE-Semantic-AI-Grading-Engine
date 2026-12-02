"""PDF Report Card (fpdf2 + matplotlib) and CSV Gradebook exporters."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fpdf import FPDF
from fpdf.enums import XPos, YPos

from sage.config import settings
from sage.schemas import ExamRecord, SubmissionRecord


def _ascii_safe(text: str) -> str:
    """Sanitize Unicode characters for standard Helvetica PDF fonts."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2713": "[OK]",
        "\u2717": "[X]",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def generate_analytics_chart(submission: SubmissionRecord, output_path: Path) -> Path:
    """Generate a grouped bar chart comparing Max, Semantic, Key-Point, and Final Marks."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    questions = [f"Q{a.q_no}" for a in submission.graded_answers]
    max_marks = [a.max_marks for a in submission.graded_answers]
    sbert_marks = [round(a.semantic.whole_similarity * a.max_marks, 2) for a in submission.graded_answers]
    kp_marks = [round(a.semantic.keypoint_coverage * a.max_marks, 2) for a in submission.graded_answers]
    final_marks = [a.effective_marks for a in submission.graded_answers]

    x = np.arange(len(questions))
    width = 0.2

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    rects1 = ax.bar(x - 1.5 * width, max_marks, width, label="Max Marks", color="#CBD5E1")
    rects2 = ax.bar(x - 0.5 * width, sbert_marks, width, label="SBERT Whole", color="#FDA4AF")
    rects3 = ax.bar(x + 0.5 * width, kp_marks, width, label="Key-Point Cov", color="#FCD34D")
    rects4 = ax.bar(x + 1.5 * width, final_marks, width, label="SAGE Final", color="#2563EB")

    ax.set_ylabel("Marks")
    ax.set_title(
        f"SAGE 2.0 Performance Analysis - {submission.student_name} "
        f"({submission.total_obtained:.1f} / {submission.total_max:.1f} | {submission.percentage:.1f}%)"
    )
    ax.set_xticks(x)
    ax.set_xticklabels(questions)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for rects in (rects1, rects4):
        for rect in rects:
            h = rect.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(rect.get_x() + rect.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7,
                fontweight="bold",
            )

    plt.tight_layout()
    plt.savefig(str(output_path))
    plt.close(fig)
    return output_path


def export_submission_pdf(exam: ExamRecord, submission: SubmissionRecord) -> Path:
    """Create a polished PDF report card for a graded student submission."""
    settings.ensure_dirs()
    chart_path = settings.sage_data_dir / "reports" / f"chart_{submission.id}.png"
    pdf_path = settings.sage_data_dir / "reports" / f"report_{submission.id}.pdf"
    generate_analytics_chart(submission, chart_path)

    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=14)
    pdf.add_page()

    # Header Banner
    pdf.set_fill_color(30, 58, 138)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(12, 8)
    pdf.cell(0, 8, "SAGE 2.0 - Semantic AI Grading Report Card", new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_font("Helvetica", "", 10)
    pdf.set_x(12)
    pdf.cell(0, 6, _ascii_safe(f"Exam: {exam.title} ({exam.subject})"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Student Summary Box
    pdf.set_text_color(15, 23, 42)
    pdf.set_y(38)
    pdf.set_fill_color(241, 245, 249)
    pdf.rect(10, 38, 190, 22, "F")
    pdf.set_font("Helvetica", "B", 11)
    pdf.set_xy(14, 41)
    pdf.cell(95, 6, _ascii_safe(f"Student: {submission.student_name}"))
    pdf.cell(90, 6, _ascii_safe(f"Roll / ID: {submission.student_roll or 'N/A'}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
    pdf.set_x(14)
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(95, 6, _ascii_safe(f"Total Score: {submission.total_obtained:.1f} / {submission.total_max:.1f} ({submission.percentage:.1f}%)"))
    pdf.cell(90, 6, _ascii_safe(f"OCR Engine: {submission.ocr_engine} (conf {submission.ocr_confidence:.2f})"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

    # Embedded Analytics Chart
    pdf.set_y(64)
    if chart_path.exists():
        pdf.image(str(chart_path), x=12, w=186)
        pdf.ln(4)

    # Per-Question Breakdown
    for ans in submission.graded_answers:
        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_fill_color(226, 232, 240)
        override_tag = " [Teacher Override]" if ans.teacher_override_marks is not None else ""
        header = f"Q{ans.q_no} - Marks: {ans.effective_marks:.1f} / {ans.max_marks:.1f}{override_tag}"
        pdf.cell(0, 8, _ascii_safe(header), new_x=XPos.LMARGIN, new_y=YPos.NEXT, fill=True)

        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "B", 9)
        pdf.multi_cell(0, 5, _ascii_safe(f"Question: {ans.question_text}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        pdf.set_x(pdf.l_margin)
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(
            0,
            5,
            _ascii_safe(
                f"Signals -> SBERT: {ans.semantic.whole_similarity:.2f} | "
                f"Key-Point Cov: {ans.semantic.keypoint_coverage:.2f} | "
                f"Keyword Recall: {ans.semantic.keyword_recall:.2f} | "
                f"LLM: {ans.llm_eval.llm_score:.1f}/{ans.max_marks:.1f} ({ans.reference_mode} Key)"
            ),
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        pdf.set_x(pdf.l_margin)
        pdf.multi_cell(0, 5, _ascii_safe(f"Student Answer: {ans.student_answer or '[BLANK]'}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        comment = ans.teacher_override_comment or ans.llm_eval.feedback
        if comment:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "I", 9)
            pdf.multi_cell(0, 5, _ascii_safe(f"Feedback: {comment}"), new_x=XPos.LMARGIN, new_y=YPos.NEXT)

        if ans.llm_eval.strengths:
            pdf.set_x(pdf.l_margin)
            pdf.set_font("Helvetica", "", 8)
            pdf.multi_cell(0, 4.5, _ascii_safe("Strengths: " + "; ".join(ans.llm_eval.strengths)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        if ans.llm_eval.weaknesses:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(0, 4.5, _ascii_safe("Areas to Improve: " + "; ".join(ans.llm_eval.weaknesses)), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.ln(3)

    pdf.output(str(pdf_path))
    return pdf_path


def export_exam_csv(exam: ExamRecord, submissions: List[SubmissionRecord]) -> Path:
    """Export a class-wide CSV gradebook for an exam."""
    settings.ensure_dirs()
    csv_path = settings.sage_data_dir / "exports" / f"gradebook_{exam.id}.csv"

    q_numbers = [q.q_no for q in exam.questions]
    header = ["Submission ID", "Student Name", "Roll / ID", "Total Obtained", "Total Max", "Percentage", "Needs Review"]
    for q_no in q_numbers:
        header.append(f"Q{q_no} Marks")
        header.append(f"Q{q_no} SBERT")
        header.append(f"Q{q_no} KeyPointCov")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for sub in submissions:
            ans_map = {a.q_no: a for a in sub.graded_answers}
            row = [
                sub.id,
                sub.student_name,
                sub.student_roll,
                sub.total_obtained,
                sub.total_max,
                sub.percentage,
                "YES" if sub.needs_review else "NO",
            ]
            for q_no in q_numbers:
                a = ans_map.get(q_no)
                if a:
                    row.extend([a.effective_marks, a.semantic.whole_similarity, a.semantic.keypoint_coverage])
                else:
                    row.extend(["", "", ""])
            writer.writerow(row)

    return csv_path
