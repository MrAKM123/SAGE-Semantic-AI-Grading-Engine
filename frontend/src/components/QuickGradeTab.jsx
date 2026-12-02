import React, { useState } from "react";
import { api } from "../api.js";

export default function QuickGradeTab() {
  const [subject, setSubject] = useState("Computer Networks");
  const [questionText, setQuestionText] = useState(
    "Explain the ISO-OSI Reference Model and briefly describe its layers."
  );
  const [maxMarks, setMaxMarks] = useState(6);
  const [referenceAnswer, setReferenceAnswer] = useState(
    "The ISO-OSI model has 7 layers: Physical Layer transmits raw bits; Data Link Layer handles MAC addressing and framing; Network Layer performs IP routing; Transport Layer handles end-to-end delivery via TCP/UDP; Session Layer manages sessions; Presentation Layer handles encryption and formatting; Application Layer provides user-facing network services."
  );
  const [rubricText, setRubricText] = useState(
    "Physical Layer: raw bits\nData Link Layer: MAC addresses\nNetwork Layer: IP routing\nTransport Layer: TCP/UDP\nSession Layer: sessions\nPresentation Layer: encryption/formatting\nApplication Layer: user services"
  );
  const [studentAnswer, setStudentAnswer] = useState(
    "The ISO-OSI model has 7 layers: 1. Physical Layer deals with cables and raw bits. 2. Data Link Layer handles node-to-node delivery using MAC addresses. 3. Network Layer routes packets using IP. 4. Transport Layer provides end-to-end delivery via TCP/UDP. 5. Session Layer maintains sessions between applications."
  );
  const [wSbert, setWSbert] = useState(0.2);
  const [wKp, setWKp] = useState(0.25);
  const [wLlm, setWLlm] = useState(0.55);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setError("");
    try {
      const rubricPoints = rubricText
        .split("\n")
        .map((s) => s.trim())
        .filter(Boolean);
      const res = await api.quickGrade({
        subject,
        question_text: questionText,
        max_marks: Number(maxMarks),
        reference_answer: referenceAnswer,
        rubric_points: rubricPoints,
        student_answer: studentAnswer,
        weight_sbert: Number(wSbert),
        weight_keypoint: Number(wKp),
        weight_llm: Number(wLlm),
      });
      setResult(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="split-grid">
      <form className="card" onSubmit={handleSubmit} aria-labelledby="qg-heading">
        <h2 id="qg-heading">AI Grading Playground</h2>
        <p className="hint">
          Test SAGE&apos;s multi-signal semantic engine (Whole SBERT + Atomic Key-Point Coverage + LLM Examiner) on any answer. Leave Teacher Reference blank to trigger Mode 2 (AI Reference).
        </p>

        <div className="split-grid">
          <div className="field">
            <label htmlFor="qg-subject">Subject</label>
            <input
              id="qg-subject"
              name="subject"
              type="text"
              value={subject}
              onChange={(e) => setSubject(e.target.value)}
              required
            />
          </div>
          <div className="field">
            <label htmlFor="qg-marks">Max Marks</label>
            <input
              id="qg-marks"
              name="max_marks"
              type="number"
              step="0.5"
              min="1"
              max="100"
              value={maxMarks}
              onChange={(e) => setMaxMarks(e.target.value)}
              required
            />
          </div>
        </div>

        <div className="field">
          <label htmlFor="qg-question">Exam Question</label>
          <textarea
            id="qg-question"
            name="question_text"
            rows={2}
            value={questionText}
            onChange={(e) => setQuestionText(e.target.value)}
            required
          />
        </div>

        <div className="field">
          <label htmlFor="qg-ref">Teacher Reference Answer (optional — Mode 1 / Mode 2)</label>
          <textarea
            id="qg-ref"
            name="reference_answer"
            rows={3}
            value={referenceAnswer}
            onChange={(e) => setReferenceAnswer(e.target.value)}
          />
        </div>

        <div className="field">
          <label htmlFor="qg-rubric">Atomic Rubric Key Points (one per line, optional)</label>
          <textarea
            id="qg-rubric"
            name="rubric_points"
            rows={4}
            value={rubricText}
            onChange={(e) => setRubricText(e.target.value)}
          />
        </div>

        <div className="field">
          <label htmlFor="qg-student">Student Answer</label>
          <textarea
            id="qg-student"
            name="student_answer"
            rows={4}
            value={studentAnswer}
            onChange={(e) => setStudentAnswer(e.target.value)}
          />
        </div>

        <fieldset style={{ border: "1px solid var(--border-subtle)", borderRadius: "0.5rem", padding: "0.75rem", marginBlockEnd: "1rem" }}>
          <legend style={{ fontWeight: 600 }}>Hybrid Fusion Weights</legend>
          <div className="split-grid">
            <div className="field">
              <label htmlFor="w-sbert">SBERT ({wSbert})</label>
              <input id="w-sbert" type="range" min="0" max="1" step="0.05" value={wSbert} onChange={(e) => setWSbert(Number(e.target.value))} />
            </div>
            <div className="field">
              <label htmlFor="w-kp">Key-Point ({wKp})</label>
              <input id="w-kp" type="range" min="0" max="1" step="0.05" value={wKp} onChange={(e) => setWKp(Number(e.target.value))} />
            </div>
            <div className="field">
              <label htmlFor="w-llm">LLM ({wLlm})</label>
              <input id="w-llm" type="range" min="0" max="1" step="0.05" value={wLlm} onChange={(e) => setWLlm(Number(e.target.value))} />
            </div>
          </div>
        </fieldset>

        {error && (
          <div role="alert" className="status-banner error">
            {error}
          </div>
        )}

        <button type="submit" className="btn primary" disabled={loading}>
          {loading ? "Evaluating..." : "Grade Answer"}
        </button>
      </form>

      <div className="card" aria-live="polite">
        <h2>Evaluation Breakdown</h2>
        {!result ? (
          <p className="hint">Run an evaluation on the left to inspect semantic signals, key-point alignment, and fused marks.</p>
        ) : (
          <div>
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="kpi-label">SAGE Final Score</div>
                <div className="kpi-value">
                  {result.final_marks} / {result.max_marks}
                </div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">SBERT Whole Sim</div>
                <div className="kpi-value">{(result.semantic.whole_similarity * 100).toFixed(1)}%</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">Key-Point Coverage</div>
                <div className="kpi-value">{(result.semantic.keypoint_coverage * 100).toFixed(1)}%</div>
              </div>
              <div className="kpi-card">
                <div className="kpi-label">LLM Examiner</div>
                <div className="kpi-value">
                  {result.llm_eval.llm_score} / {result.max_marks}
                </div>
              </div>
            </div>

            <p>
              <strong>Reference Mode:</strong> <span className="pill">{result.reference_mode}</span>{" "}
              <strong>Examiner Mode:</strong> <span className="pill">{result.llm_eval.mode}</span>
              {result.needs_review && (
                <>
                  {" "}
                  <span className="pill warn">Flagged for Review</span>
                </>
              )}
            </p>

            <p>
              <strong>Feedback:</strong> {result.llm_eval.feedback}
            </p>

            {result.semantic.keypoint_matches.length > 0 && (
              <div tabIndex={0} role="region" aria-labelledby="qg-kp-caption" className="table-wrapper">
                <table className="data-table">
                  <caption id="qg-kp-caption">Atomic Key-Point Semantic Matching</caption>
                  <thead>
                    <tr>
                      <th scope="col">Rubric Key Point</th>
                      <th scope="col">Status</th>
                      <th scope="col">Similarity</th>
                      <th scope="col">Closest Student Clause</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.semantic.keypoint_matches.map((kp, idx) => (
                      <tr key={idx}>
                        <th scope="row">{kp.key_point}</th>
                        <td data-label="Status">
                          <span className={`pill ${kp.matched ? "ok" : "bad"}`}>
                            {kp.matched ? "Matched" : "Missed"}
                          </span>
                        </td>
                        <td data-label="Similarity">{kp.best_similarity.toFixed(2)}</td>
                        <td data-label="Closest Clause">{kp.best_student_sentence || "—"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
