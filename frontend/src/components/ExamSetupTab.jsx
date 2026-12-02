import React, { useEffect, useState } from "react";
import { api } from "../api.js";

export default function ExamSetupTab({ onExamCreated, onNotify }) {
  const [title, setTitle] = useState("Computer Networks Midterm");
  const [subject, setSubject] = useState("Computer Networks");
  const [questions, setQuestions] = useState([
    {
      q_no: 1,
      text: "What is the primary function of the ARP (Address Resolution Protocol)?",
      marks: 2,
      reference_answer: "ARP maps a known IPv4 address to its MAC address on a local area network via broadcast.",
      rubric_points: ["Maps IPv4 address to MAC address", "Uses broadcast on local area network"],
    },
    {
      q_no: 2,
      text: "Differentiate between TCP and UDP. Provide at least three key differences.",
      marks: 3,
      reference_answer: "",
      rubric_points: [],
    },
    {
      q_no: 3,
      text: "Explain the ISO-OSI Reference Model in detail and describe each of the seven layers.",
      marks: 6,
      reference_answer:
        "The ISO-OSI model has 7 layers: Physical, Data Link, Network, Transport, Session, Presentation, Application.",
      rubric_points: [
        "Physical Layer: raw bits",
        "Data Link Layer: MAC addresses",
        "Network Layer: IP routing",
        "Transport Layer: end-to-end TCP/UDP",
        "Session Layer: session management",
        "Presentation Layer: encryption and formatting",
        "Application Layer: user network applications",
      ],
    },
  ]);

  const [qpFiles, setQpFiles] = useState([]);
  const [ocrPreview, setOcrPreview] = useState("");
  const [busy, setBusy] = useState(false);
  const [bankItems, setBankItems] = useState([]);

  useEffect(() => {
    api.listQuestionBank().then(setBankItems).catch(() => {});
  }, []);

  async function handleExtractQP(e) {
    e.preventDefault();
    if (qpFiles.length === 0) return;
    setBusy(true);
    try {
      const res = await api.extractQuestions(qpFiles, "auto");
      setOcrPreview(res.raw_ocr_text || "");
      if (res.questions && res.questions.length > 0) {
        setQuestions(
          res.questions.map((q) => ({
            ...q,
            reference_answer: q.reference_answer || "",
            rubric_points: q.rubric_points || [],
          }))
        );
        onNotify?.(`Extracted ${res.questions.length} questions from question paper.`);
      } else {
        onNotify?.("OCR completed, but no structured questions matched. Review OCR text and add questions manually.");
      }
    } catch (err) {
      onNotify?.(`Extraction error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  function updateQuestion(idx, patch) {
    setQuestions((prev) => prev.map((q, i) => (i === idx ? { ...q, ...patch } : q)));
  }

  function addQuestion() {
    const nextNo = questions.length > 0 ? Math.max(...questions.map((q) => q.q_no)) + 1 : 1;
    setQuestions([...questions, { q_no: nextNo, text: "", marks: 5, reference_answer: "", rubric_points: [] }]);
  }

  function removeQuestion(idx) {
    setQuestions((prev) => prev.filter((_, i) => i !== idx));
  }

  async function handleAutoRubric(idx) {
    const q = questions[idx];
    if (!q.text.trim()) return;
    setBusy(true);
    try {
      const res = await api.generateRubric({
        question_text: q.text,
        subject,
        max_marks: q.marks,
        reference_answer: q.reference_answer,
      });
      updateQuestion(idx, {
        reference_answer: res.reference_answer,
        rubric_points: res.rubric_points,
      });
    } catch (err) {
      onNotify?.(`Rubric error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveToBank(q) {
    try {
      const created = await api.addQuestionBank({
        subject,
        question_text: q.text,
        marks: q.marks,
        reference_answer: q.reference_answer,
        rubric_points: q.rubric_points,
      });
      setBankItems((prev) => [created, ...prev]);
      onNotify?.("Saved question to Question Bank.");
    } catch (err) {
      onNotify?.(`Save failed: ${err.message}`);
    }
  }

  async function handleCreateExam(e) {
    e.preventDefault();
    setBusy(true);
    try {
      const created = await api.createExam({
        title,
        subject,
        questions,
      });
      onExamCreated(created);
    } catch (err) {
      onNotify?.(`Failed to create exam: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="split-grid">
      <div>
        <form className="card" onSubmit={handleExtractQP}>
          <h2>1. Extract Questions from Paper (Optional OCR)</h2>
          <p className="hint">Upload a PNG, JPG, or multi-page PDF question paper to auto-extract questions and marks.</p>
          <div className="field">
            <label htmlFor="qp-file">Question Paper File(s)</label>
            <input
              id="qp-file"
              name="qp_files"
              type="file"
              accept="image/*,.pdf"
              multiple
              onChange={(e) => setQpFiles(Array.from(e.target.files || []))}
            />
          </div>
          <button type="submit" className="btn" disabled={busy || qpFiles.length === 0}>
            {busy ? "Running OCR..." : "Extract Questions via OCR"}
          </button>
          {ocrPreview && (
            <div className="field" style={{ marginBlockStart: "1rem" }}>
              <label htmlFor="qp-ocr-raw">Raw Extracted OCR Text</label>
              <textarea id="qp-ocr-raw" rows={5} value={ocrPreview} readOnly />
            </div>
          )}
        </form>

        <div className="card">
          <h2>Question Bank ({bankItems.length})</h2>
          {bankItems.length === 0 ? (
            <p className="hint">Save reusable questions from your exams to build an institutional Question Bank.</p>
          ) : (
            <ul style={{ paddingInlineStart: "1.2rem" }}>
              {bankItems.map((b) => (
                <li key={b.id} style={{ marginBlockEnd: "0.65rem" }}>
                  <strong>[{b.subject} | {b.marks}m]</strong> {b.question_text}{" "}
                  <button
                    type="button"
                    className="btn"
                    style={{ minBlockSize: "32px", padding: "0.2rem 0.6rem" }}
                    onClick={() => {
                      const nextNo = questions.length > 0 ? Math.max(...questions.map((q) => q.q_no)) + 1 : 1;
                      setQuestions([
                        ...questions,
                        {
                          q_no: nextNo,
                          text: b.question_text,
                          marks: b.marks,
                          reference_answer: b.reference_answer,
                          rubric_points: b.rubric_points,
                        },
                      ]);
                    }}
                  >
                    + Add to Exam
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <form className="card" onSubmit={handleCreateExam}>
        <h2>2. Configure Exam & Answer Key / Rubrics</h2>
        <div className="split-grid">
          <div className="field">
            <label htmlFor="exam-title">Exam Title</label>
            <input id="exam-title" name="title" type="text" value={title} onChange={(e) => setTitle(e.target.value)} required />
          </div>
          <div className="field">
            <label htmlFor="exam-subject">Subject</label>
            <input id="exam-subject" name="subject" type="text" value={subject} onChange={(e) => setSubject(e.target.value)} required />
          </div>
        </div>

        {questions.map((q, idx) => (
          <fieldset
            key={idx}
            style={{ border: "1px solid var(--border-subtle)", borderRadius: "0.6rem", padding: "0.9rem", marginBlockEnd: "1rem" }}
          >
            <legend style={{ fontWeight: 700 }}>Question {q.q_no}</legend>
            <div className="split-grid">
              <div className="field">
                <label htmlFor={`qno-${idx}`}>Q#</label>
                <input
                  id={`qno-${idx}`}
                  type="number"
                  min="1"
                  value={q.q_no}
                  onChange={(e) => updateQuestion(idx, { q_no: Number(e.target.value) })}
                  required
                />
              </div>
              <div className="field">
                <label htmlFor={`qmarks-${idx}`}>Max Marks</label>
                <input
                  id={`qmarks-${idx}`}
                  type="number"
                  step="0.5"
                  min="0.5"
                  value={q.marks}
                  onChange={(e) => updateQuestion(idx, { marks: Number(e.target.value) })}
                  required
                />
              </div>
            </div>

            <div className="field">
              <label htmlFor={`qtext-${idx}`}>Question Text</label>
              <textarea
                id={`qtext-${idx}`}
                rows={2}
                value={q.text}
                onChange={(e) => updateQuestion(idx, { text: e.target.value })}
                required
              />
            </div>

            <div className="field">
              <label htmlFor={`qref-${idx}`}>Teacher Reference Answer (blank = Mode 2 AI Key)</label>
              <textarea
                id={`qref-${idx}`}
                rows={2}
                value={q.reference_answer}
                onChange={(e) => updateQuestion(idx, { reference_answer: e.target.value })}
              />
            </div>

            <div className="field">
              <label htmlFor={`qrubric-${idx}`}>Rubric Key Points (one per line)</label>
              <textarea
                id={`qrubric-${idx}`}
                rows={3}
                value={(q.rubric_points || []).join("\n")}
                onChange={(e) =>
                  updateQuestion(idx, {
                    rubric_points: e.target.value.split("\n").map((s) => s.trim()).filter(Boolean),
                  })
                }
              />
            </div>

            <div className="btn-row">
              <button type="button" className="btn" onClick={() => handleAutoRubric(idx)} disabled={busy}>
                Auto-Generate Key & Rubric
              </button>
              <button type="button" className="btn" onClick={() => handleSaveToBank(q)}>
                Save to Bank
              </button>
              <button type="button" className="btn" onClick={() => removeQuestion(idx)}>
                Remove
              </button>
            </div>
          </fieldset>
        ))}

        <div className="btn-row">
          <button type="button" className="btn" onClick={addQuestion}>
            + Add Question
          </button>
          <button type="submit" className="btn primary" disabled={busy || questions.length === 0}>
            {busy ? "Saving..." : "Create Exam"}
          </button>
        </div>
      </form>
    </div>
  );
}
