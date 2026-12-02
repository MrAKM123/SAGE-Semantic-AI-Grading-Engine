"""Structured question-paper and student-answer-sheet parsing with LLM + regex fallback."""

from __future__ import annotations

import json
import logging
import re
from typing import Dict, List

from sage.config import settings
from sage.schemas import QuestionSpec

logger = logging.getLogger(__name__)


def _get_groq_client():
    if not settings.groq_api_key:
        return None
    from groq import Groq

    return Groq(api_key=settings.groq_api_key, timeout=settings.sage_llm_timeout)


def _regex_parse_questions(full_text: str) -> List[QuestionSpec]:
    """Deterministic fallback parser for standard exam question formatting (Q1., 1., [5], (5 marks))."""
    pattern = re.compile(
        r"(?:^|\s)(?:Q\.?\s*|Question\s+)?(\d{1,2})\s*[\.\):\-]\s*(.+?)(?=(?:\s(?:Q\.?\s*|Question\s+)?\d{1,2}\s*[\.\):\-]\s)|$)",
        re.IGNORECASE | re.DOTALL,
    )
    questions: List[QuestionSpec] = []
    for match in pattern.finditer(full_text.strip()):
        q_no = int(match.group(1))
        body = match.group(2).strip()
        marks = 5.0
        marks_match = re.search(r"[\[\(]\s*(\d+(?:\.\d+)?)\s*(?:marks?|m|pts?)?\s*[\]\)]\s*$", body, re.IGNORECASE)
        if marks_match:
            marks = float(marks_match.group(1))
            body = body[: marks_match.start()].strip()
        if len(body) >= 5:
            questions.append(QuestionSpec(q_no=q_no, text=body, marks=marks))
    return questions


def _regex_parse_answers(full_text: str, num_questions: int) -> Dict[int, str]:
    """Deterministic fallback parser for student answer formatting (Ans 1:, Q1 Answer:, 1., etc.)."""
    pattern = re.compile(
        r"(?:^|\s)(?:Ans(?:wer)?\.?\s*|Q\.?\s*(\d{1,2})\s*(?:Ans(?:wer)?\.?\s*)?|(?<![\d\.])(\d{1,2})\s*[\.\):\-]\s*)(?::|-)?\s*",
        re.IGNORECASE,
    )
    # Use a cleaner token-based splitter targeting explicit answer headers
    header_re = re.compile(
        r"(?:^|\n|\s)(?:(?:Q\s*(\d{1,2})\s*Ans(?:wer)?)|(?:Ans(?:wer)?\s*\.?\s*(\d{1,2}))|(?:Q\.?\s*(\d{1,2})(?=\s*[:\.\)])))\s*[:\.\-]?\s*",
        re.IGNORECASE,
    )
    matches = list(header_re.finditer(full_text))
    answers: Dict[int, str] = {}
    if matches:
        for idx, m in enumerate(matches):
            q_str = next((g for g in m.groups() if g is not None), None)
            if not q_str:
                continue
            q_no = int(q_str)
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(full_text)
            answers[q_no] = full_text[start:end].strip()
    elif num_questions == 1 and full_text.strip():
        answers[1] = full_text.strip()

    for q_idx in range(1, num_questions + 1):
        answers.setdefault(q_idx, "")
    return answers


def parse_questions_from_text(full_text: str) -> List[QuestionSpec]:
    """Extract structured questions from OCR/raw text using Groq LLM with regex fallback."""
    if not full_text.strip():
        return []

    client = _get_groq_client()
    if client is not None:
        prompt = f"""You are a question paper parser.
Extract all questions from the following text of an exam paper.

TEXT:
{full_text}

Rules:
- Extract each question with its number and marks (if mentioned, otherwise 5)
- Keep the full question text accurately (fix obvious OCR typos only if unambiguous)
- Ignore instructions like "Answer all questions", headers, or page numbers

Respond ONLY with a valid raw JSON array:
[
  {{"q_no": 1, "text": "full question text here", "marks": 5}}
]"""
        try:
            resp = client.chat.completions.create(
                model=settings.sage_llm_model,
                messages=[
                    {"role": "system", "content": "You are a question paper parser. Return only valid raw JSON array."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=2000,
            )
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r"```json|```", "", raw).strip()
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if match:
                parsed = json.loads(match.group())
                questions = [
                    QuestionSpec(
                        q_no=int(q["q_no"]),
                        text=str(q["text"]).strip(),
                        marks=float(q.get("marks") or 5.0),
                    )
                    for q in parsed
                    if str(q.get("text", "")).strip()
                ]
                if questions:
                    return questions
        except Exception as exc:
            logger.warning("LLM question parsing failed, falling back to regex: %s", exc)

    return _regex_parse_questions(full_text)


def parse_answers_from_text(full_text: str, question_numbers: List[int]) -> Dict[int, str]:
    """Extract per-question student answers from OCR/raw text using Groq LLM with regex fallback."""
    num_q = len(question_numbers) or 1
    if not full_text.strip():
        return {q: "" for q in question_numbers}

    client = _get_groq_client()
    if client is not None:
        q_list_str = ", ".join(str(q) for q in question_numbers)
        prompt = f"""You are an answer sheet parser.
Extract individual answers from this student answer sheet.
Expected question numbers: [{q_list_str}].

TEXT:
{full_text}

Rules:
- Match each answer to its question number
- Student may write Q1, Ans 1, Answer 1, 1., etc.
- Keep the full answer text accurately
- If an answer is missing/blank, set it to empty string ""

Respond ONLY with a valid raw JSON object:
{{
  "1": "full answer text for question 1",
  "2": "full answer text for question 2"
}}"""
        try:
            resp = client.chat.completions.create(
                model=settings.sage_llm_model,
                messages=[
                    {"role": "system", "content": "You are an answer sheet parser. Return only valid raw JSON object."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=3000,
            )
            raw = resp.choices[0].message.content.strip()
            raw = re.sub(r"```json|```", "", raw).strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                raw_obj = json.loads(match.group())
                answers = {int(k): str(v).strip() for k, v in raw_obj.items() if str(k).isdigit()}
                for q in question_numbers:
                    answers.setdefault(q, "")
                return answers
        except Exception as exc:
            logger.warning("LLM answer parsing failed, falling back to regex: %s", exc)

    parsed = _regex_parse_answers(full_text, num_q)
    for q in question_numbers:
        parsed.setdefault(q, "")
    return parsed
