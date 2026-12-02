"""Dual-mode AI reference generator and rubric-aware LLM examiner with offline fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import List, Optional

from sage.config import settings
from sage.schemas import LLMFeedback, SemanticBreakdown

logger = logging.getLogger(__name__)


def _get_groq_client():
    if not settings.groq_api_key:
        return None
    from groq import Groq

    return Groq(api_key=settings.groq_api_key, timeout=settings.sage_llm_timeout)


def generate_ai_reference(question_text: str, subject: str, max_marks: float) -> str:
    """Generate a model reference answer when the teacher leaves the key blank (Mode 2)."""
    client = _get_groq_client()
    if client is None:
        # Offline graceful fallback: return question text as minimal anchor
        return f"Expected concise, accurate answer addressing: {question_text}"

    prompt = f"""You are an expert {subject} teacher.
A student will answer the following exam question worth {max_marks} marks.

Question: {question_text}

Generate a complete, ideal model answer that a full-marks student would write.
Cover all key points an examiner expects for a {max_marks}-mark question.
Write only the model answer — no preamble."""
    try:
        resp = client.chat.completions.create(
            model=settings.sage_llm_model,
            messages=[
                {"role": "system", "content": "You are an expert teacher. Write concise, accurate model answers."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=700,
        )
        return resp.choices[0].message.content.strip()
    except Exception as exc:
        logger.warning("AI reference generation failed: %s", exc)
        return f"Expected concise, accurate answer addressing: {question_text}"


def generate_rubric_points(question_text: str, reference_answer: str, max_marks: float) -> List[str]:
    """Use LLM (or sentence splitter fallback) to extract atomic grading rubric points."""
    client = _get_groq_client()
    if client is not None and reference_answer.strip():
        prompt = f"""Break the following model answer into 3 to 7 concise, atomic grading key points for a {max_marks}-mark question.

Question: {question_text}
Model Answer: {reference_answer}

Respond ONLY with a valid JSON array of short strings:
["key point 1", "key point 2"]"""
        try:
            resp = client.chat.completions.create(
                model=settings.sage_llm_model,
                messages=[
                    {"role": "system", "content": "Return only a JSON array of short rubric key points."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=500,
            )
            raw = re.sub(r"```json|```", "", resp.choices[0].message.content.strip()).strip()
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                pts = [str(p).strip() for p in json.loads(match.group()) if str(p).strip()]
                if pts:
                    return pts
        except Exception as exc:
            logger.warning("Rubric generation failed: %s", exc)

    from sage.semantic import extract_key_points_from_reference

    return extract_key_points_from_reference(reference_answer)


def _offline_fallback_feedback(
    student_answer: str,
    semantic: SemanticBreakdown,
    max_marks: float,
) -> LLMFeedback:
    """Deterministic, explainable fallback examiner when GROQ_API_KEY is unset or unavailable."""
    if not student_answer.strip():
        return LLMFeedback(
            llm_score=0.0,
            answered_the_question=False,
            strengths=[],
            weaknesses=["Blank answer"],
            tips=["Attempt the question using core definitions and examples."],
            feedback="Student left the answer blank.",
            mode="offline_fallback",
        )

    hit_points = [m.key_point for m in semantic.keypoint_matches if m.matched]
    missed_points = [m.key_point for m in semantic.keypoint_matches if not m.matched]

    answered = semantic.whole_similarity >= 0.22 or semantic.keypoint_coverage >= 0.25
    raw_score = round(semantic.combined_semantic_score * max_marks, 2)

    strengths = [f"Addressed: {kp[:90]}" for kp in hit_points[:3]]
    if not strengths and semantic.whole_similarity >= 0.45:
        strengths.append("Demonstrates relevant conceptual alignment with the reference answer.")

    weaknesses = [f"Missing or incomplete: {kp[:90]}" for kp in missed_points[:3]]
    if not answered:
        weaknesses.insert(0, "Answer appears off-topic relative to the expected concepts.")

    tips: List[str] = []
    if missed_points:
        tips.append(f"Explicitly cover: {missed_points[0][:100]}")
    if semantic.keyword_recall < 0.5:
        tips.append("Include key technical terminology from the topic.")
    if not tips:
        tips.append("Strong coverage; maintain precise terminology for full marks.")

    if len(hit_points) == len(semantic.keypoint_matches) and semantic.keypoint_matches:
        summary = "Comprehensive answer covering all expected key points (scored via offline semantic engine)."
    elif hit_points:
        summary = (
            f"Covered {len(hit_points)} of {len(semantic.keypoint_matches)} key points "
            f"(semantic similarity {semantic.whole_similarity:.2f}; scored via offline semantic engine)."
        )
    else:
        summary = (
            f"Limited conceptual alignment with key points "
            f"(semantic similarity {semantic.whole_similarity:.2f}; scored via offline semantic engine)."
        )

    return LLMFeedback(
        llm_score=min(max(raw_score, 0.0), max_marks),
        answered_the_question=answered,
        strengths=strengths,
        weaknesses=weaknesses,
        tips=tips,
        feedback=summary,
        mode="offline_fallback",
    )


def evaluate_with_llm(
    question_text: str,
    ref_answer: str,
    student_answer: str,
    semantic: SemanticBreakdown,
    max_marks: float,
    rubric_points: Optional[List[str]] = None,
) -> LLMFeedback:
    """Evaluate student answer with Groq LLM examiner, falling back cleanly if offline."""
    if not student_answer.strip():
        return _offline_fallback_feedback(student_answer, semantic, max_marks)

    client = _get_groq_client()
    if client is None:
        return _offline_fallback_feedback(student_answer, semantic, max_marks)

    rubric_block = ""
    if rubric_points:
        rubric_lines = "\n".join(f"- {p}" for p in rubric_points)
        rubric_block = f"\n━━━ GRADING RUBRIC KEY POINTS ━━━\n{rubric_lines}\n"

    kp_hits = sum(1 for m in semantic.keypoint_matches if m.matched)
    kp_total = len(semantic.keypoint_matches)

    prompt = f"""You are SAGE, a strict but fair academic examiner. Evaluate this student's answer.

━━━ EXAM QUESTION ({max_marks} marks) ━━━
{question_text}

━━━ MODEL REFERENCE ANSWER ━━━
{ref_answer}
{rubric_block}
━━━ STUDENT'S ANSWER ━━━
{student_answer}

━━━ AUTOMATED SEMANTIC SIGNALS ━━━
- Whole-answer SBERT similarity: {semantic.whole_similarity:.4f} (0=unrelated, 1=identical)
- Key-point semantic coverage: {semantic.keypoint_coverage:.4f} ({kp_hits}/{kp_total} key points matched)
- Technical keyword recall: {semantic.keyword_recall:.4f}

Evaluate factual accuracy, completeness against the rubric/reference, and clarity.
Respond ONLY with valid raw JSON:
{{
  "llm_score": <float between 0 and {max_marks}>,
  "answered_the_question": <true or false>,
  "strengths": ["<point 1>", "<point 2>"],
  "weaknesses": ["<point 1>", "<point 2>"],
  "tips": ["<improvement tip 1>"],
  "feedback": "<1-2 sentence examiner comment>"
}}"""
    try:
        resp = client.chat.completions.create(
            model=settings.sage_llm_model,
            messages=[
                {"role": "system", "content": "You are a strict but fair academic examiner. Return only valid raw JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=800,
        )
        raw = re.sub(r"```json|```", "", resp.choices[0].message.content.strip()).strip()
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise ValueError("LLM response did not contain JSON")

        data = json.loads(match.group())
        llm_score = float(data.get("llm_score", 0.0))
        llm_score = min(max(llm_score, 0.0), max_marks)

        return LLMFeedback(
            llm_score=round(llm_score, 2),
            answered_the_question=bool(data.get("answered_the_question", True)),
            strengths=[str(s) for s in data.get("strengths", [])][:5],
            weaknesses=[str(w) for w in data.get("weaknesses", [])][:5],
            tips=[str(t) for t in data.get("tips", [])][:4],
            feedback=str(data.get("feedback", "")).strip(),
            mode="llm",
        )
    except Exception as exc:
        logger.warning("LLM grading failed, using offline semantic fallback: %s", exc)
        return _offline_fallback_feedback(student_answer, semantic, max_marks)
