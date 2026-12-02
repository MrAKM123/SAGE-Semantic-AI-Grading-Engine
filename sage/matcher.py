"""Smart question-to-answer alignment."""

from __future__ import annotations

from typing import Any, Dict, List

from sage.schemas import QuestionSpec


def match_questions_and_answers(
    questions: List[QuestionSpec],
    answers: Dict[int, str],
) -> List[Dict[str, Any]]:
    """Pair each question specification with the corresponding student answer."""
    matched: List[Dict[str, Any]] = []
    for q in questions:
        student_ans = (answers.get(q.q_no) or "").strip()
        matched.append(
            {
                "q_no": q.q_no,
                "question_text": q.text,
                "marks": q.marks,
                "teacher_reference": q.reference_answer.strip(),
                "rubric_points": [p.strip() for p in q.rubric_points if p.strip()],
                "student_answer": student_ans,
                "is_blank": not bool(student_ans),
            }
        )
    return matched
