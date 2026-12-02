"""API integration tests for SAGE 2.0 FastAPI backend."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from api.main import app
from sage import db
from sage.config import settings


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "sage_data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "groq_api_key", "")
    settings.ensure_dirs()
    db.init_db()
    return TestClient(app)


def test_health_endpoint(client):
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["embed_model"] == settings.sage_embed_model


def test_full_exam_grade_override_export_flow(client):
    # 1. Create exam
    exam_payload = {
        "title": "CN Quiz 1",
        "subject": "Computer Networks",
        "questions": [
            {
                "q_no": 1,
                "text": "What is the primary function of ARP?",
                "marks": 2.0,
                "reference_answer": "ARP maps a known IPv4 address to a MAC address on a local network.",
                "rubric_points": ["Maps IP address to MAC address", "Operates on local network"],
            },
            {
                "q_no": 2,
                "text": "Compare TCP and UDP.",
                "marks": 3.0,
                "reference_answer": "TCP is connection-oriented and reliable; UDP is connectionless and faster.",
                "rubric_points": ["TCP connection-oriented vs UDP connectionless", "TCP reliable vs UDP unreliable"],
            },
        ],
    }
    res_exam = client.post("/api/exams", json=exam_payload)
    assert res_exam.status_code == 200
    exam_id = res_exam.json()["id"]

    # 2. Submit student text answer
    sub_res = client.post(
        f"/api/exams/{exam_id}/submissions/text",
        json={
            "student_name": "Aarav Sharma",
            "student_roll": "CS-42",
            "raw_text": "Ans 1: ARP finds the MAC address from an IP address on the local network. Ans 2: TCP is reliable and connection-oriented while UDP is connectionless.",
        },
    )
    assert sub_res.status_code == 200
    sub = sub_res.json()
    assert sub["total_max"] == 5.0
    assert sub["total_obtained"] > 2.5

    # 3. Override Q1 marks
    ov_res = client.post(
        f"/api/submissions/{sub['id']}/override",
        json={"q_no": 1, "override_marks": 2.0, "override_comment": "Full credit verified."},
    )
    assert ov_res.status_code == 200
    updated_sub = ov_res.json()
    q1 = next(a for a in updated_sub["graded_answers"] if a["q_no"] == 1)
    assert q1["effective_marks"] == 2.0
    assert q1["teacher_override_comment"] == "Full credit verified."

    # 4. PDF & CSV exports
    pdf_res = client.get(f"/api/submissions/{sub['id']}/pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"] == "application/pdf"
    assert pdf_res.content[:4] == b"%PDF"

    csv_res = client.get(f"/api/exams/{exam_id}/csv")
    assert csv_res.status_code == 200
    assert "Aarav Sharma" in csv_res.text

    # 5. Analytics
    ana_res = client.get(f"/api/exams/{exam_id}/analytics")
    assert ana_res.status_code == 200
    assert ana_res.json()["submission_count"] == 1


def test_benchmark_endpoint(client):
    res = client.post("/api/benchmark/run")
    assert res.status_code == 200
    data = res.json()
    assert data["sample_count"] == 10
    assert len(data["strategies"]) >= 3
