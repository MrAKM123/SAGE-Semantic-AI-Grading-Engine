"""Unit and integration tests for SAGE 2.0 core AI/ML modules."""

from __future__ import annotations

import pytest
from PIL import Image, ImageDraw

from sage.config import settings
from sage.grader import grade_single_question
from sage.matcher import match_questions_and_answers
from sage.ocr import preprocess_image
from sage.parser import parse_answers_from_text, parse_questions_from_text
from sage.schemas import QuestionSpec
from sage.semantic import evaluate_semantic_signals


def test_regex_question_and_answer_parsers():
    qp_text = (
        "Q1. What is the primary function of ARP? [2] "
        "Q2. Differentiate between TCP and UDP. [3]"
    )
    questions = parse_questions_from_text(qp_text)
    assert len(questions) == 2
    assert questions[0].q_no == 1
    assert questions[0].marks == 2.0
    assert "ARP" in questions[0].text
    assert questions[1].q_no == 2
    assert questions[1].marks == 3.0

    ans_text = (
        "Ans 1: ARP maps IP addresses to MAC addresses on a LAN. "
        "Ans 2: TCP is connection-oriented while UDP is connectionless."
    )
    answers = parse_answers_from_text(ans_text, [1, 2])
    assert "MAC addresses" in answers[1]
    assert "connectionless" in answers[2]


def test_matcher_flags_blank_answers():
    questions = [
        QuestionSpec(q_no=1, text="Define ARP.", marks=2.0),
        QuestionSpec(q_no=2, text="Explain TCP.", marks=3.0),
    ]
    matched = match_questions_and_answers(questions, {1: "Maps IP to MAC.", 2: ""})
    assert matched[0]["is_blank"] is False
    assert matched[1]["is_blank"] is True


def test_keypoint_coverage_distinguishes_partial_osi_answer():
    ref = (
        "The ISO-OSI model has 7 layers: Physical Layer, Data Link Layer, Network Layer, "
        "Transport Layer, Session Layer, Presentation Layer, Application Layer."
    )
    rubric = [
        "Physical Layer transmits raw bits",
        "Data Link Layer handles MAC addressing",
        "Network Layer handles IP routing",
        "Transport Layer provides TCP/UDP end-to-end delivery",
        "Session Layer manages sessions",
        "Presentation Layer handles encryption and formatting",
        "Application Layer provides user-facing services",
    ]
    partial_ans = (
        "The OSI model has layers: Physical Layer transmits raw bits. "
        "Data Link Layer handles MAC addresses. Network Layer routes packets with IP. "
        "Transport Layer uses TCP and UDP. Session Layer maintains sessions."
    )
    full_ans = (
        "Physical Layer sends raw bits. Data Link Layer handles MAC addressing. "
        "Network Layer performs IP routing. Transport Layer handles TCP/UDP delivery. "
        "Session Layer manages sessions. Presentation Layer handles encryption and formatting. "
        "Application Layer provides user-facing network services."
    )
    partial_sem = evaluate_semantic_signals(partial_ans, ref, rubric_points=rubric)
    full_sem = evaluate_semantic_signals(full_ans, ref, rubric_points=rubric)

    assert full_sem.keypoint_coverage > partial_sem.keypoint_coverage
    assert sum(1 for m in full_sem.keypoint_matches if m.matched) > sum(
        1 for m in partial_sem.keypoint_matches if m.matched
    )


def test_blank_grade_returns_zero():
    res = grade_single_question(
        q_no=1,
        question_text="Define ARP.",
        max_marks=2.0,
        student_answer="",
        teacher_reference="ARP resolves IP to MAC.",
    )
    assert res.is_blank is True
    assert res.final_marks == 0.0
    assert res.effective_marks == 0.0


def test_preprocess_image_pipeline(tmp_path):
    img_path = tmp_path / "sample.png"
    img = Image.new("RGB", (400, 150), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.text((20, 40), "Ans 1: ARP maps IP to MAC.", fill=(0, 0, 0))
    img.save(img_path)

    processed, saved_path = preprocess_image(img_path, save_processed_dir=tmp_path / "proc")
    assert processed.shape[:2] == (150, 400)
    assert saved_path is not None and saved_path.exists()
