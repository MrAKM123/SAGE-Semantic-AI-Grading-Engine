import React, { useEffect, useState } from "react";
import { api } from "../api.js";

export default function DashboardTab({
  exams,
  selectedExamId,
  onSelectExam,
  onOpenReview,
  onGoToSetup,
  onNotify,
}) {
  const [submissions, setSubmissions] = useState([]);
  const [analytics, setAnalytics] = useState(null);
  const [studentName, setStudentName] = useState("");
  const [studentRoll, setStudentRoll] = useState("");
  const [sheetFiles, setSheetFiles] = useState([]);
  const [manualText, setManualText] = useState("");
  const [ocrEngine, setOcrEngine] = useState("auto");
  const [busy, setBusy] = useState(false);

  const selectedExam = exams.find((e) => e.id === selectedExamId) || null;

  async function loadExamData(examId) {
    if (!examId) {
      setSubmissions([]);
      setAnalytics(null);
      return;
    }
    try {
      const [subs, stats] = await Promise.all([
        api.listSubmissions(examId),
        api.getExamAnalytics(examId),
      ]);
      setSubmissions(subs);
      setAnalytics(stats);
    } catch (err) {
      onNotify?.(`Error loading exam data: ${err.message}`);
    }
  }

  useEffect(() => {
    loadExamData(selectedExamId);
  }, [selectedExamId]);

  async function handleFileGrade(e) {
    e.preventDefault();
    if (!selectedExamId || sheetFiles.length === 0 || !studentName.trim()) return;
    setBusy(true);
    try {
      const sub = await api.uploadSubmission(
        selectedExamId,
        studentName.trim(),
        studentRoll.trim(),
        sheetFiles,
        ocrEngine
      );
      onNotify?.(`Graded ${sub.student_name}: ${sub.total_obtained}/${sub.total_max} (${sub.percentage}%).`);
      setStudentName("");
      setStudentRoll("");
      setSheetFiles([]);
      await loadExamData(selectedExamId);
    } catch (err) {
      onNotify?.(`Grading failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleTextGrade(e) {
    e.preventDefault();
    if (!selectedExamId || !studentName.trim() || !manualText.trim()) return;
    setBusy(true);
    try {
      const sub = await api.submitText(selectedExamId, {
        student_name: studentName.trim(),
        student_roll: studentRoll.trim(),
        raw_text: manualText,
      });
      onNotify?.(`Graded ${sub.student_name}: ${sub.total_obtained}/${sub.total_max} (${sub.percentage}%).`);
      setStudentName("");
      setStudentRoll("");
      setManualText("");
      await loadExamData(selectedExamId);
    } catch (err) {
      onNotify?.(`Grading failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  if (exams.length === 0) {
    return (
      <div className="card">
        <h2>Welcome to SAGE 2.0</h2>
        <p>No exams exist yet. Create your first exam and rubric to start grading student answer sheets.</p>
        <button type="button" className="btn primary" onClick={onGoToSetup}>
          Create First Exam
        </button>
      </div>
    );
  }

  return (
    <div>
      <div className="card">
        <div className="split-grid">
          <div className="field">
            <label htmlFor="active-exam-select">Active Exam</label>
            <select
              id="active-exam-select"
              value={selectedExamId}
              onChange={(e) => onSelectExam(e.target.value)}
            >
              {exams.map((ex) => (
                <option key={ex.id} value={ex.id}>
                  {ex.title} ({ex.subject} — {ex.questions.length} Qs)
                </option>
              ))}
            </select>
          </div>
          {selectedExam && (
            <div className="btn-row" style={{ alignSelf: "end", marginBlockEnd: "1rem" }}>
              <a className="btn" href={`/api/exams/${selectedExam.id}/csv`} download>
                Export CSV Gradebook
              </a>
              <button type="button" className="btn" onClick={onGoToSetup}>
                + New Exam
              </button>
            </div>
          )}
        </div>
      </div>

      {analytics && (
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Graded Submissions</div>
            <div className="kpi-value">{analytics.submission_count}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Class Average</div>
            <div className="kpi-value">{analytics.average_percentage}%</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Flagged for Review</div>
            <div className="kpi-value">{analytics.review_flagged_count}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Questions in Exam</div>
            <div className="kpi-value">{selectedExam?.questions.length || 0}</div>
          </div>
        </div>
      )}

      <div className="split-grid">
        <form className="card" onSubmit={handleFileGrade}>
          <h2>Grade Scanned Answer Sheet (Image / PDF)</h2>
          <div className="split-grid">
            <div className="field">
              <label htmlFor="stu-name-file">Student Name</label>
              <input
                id="stu-name-file"
                type="text"
                value={studentName}
                onChange={(e) => setStudentName(e.target.value)}
                required
              />
            </div>
            <div className="field">
              <label htmlFor="stu-roll-file">Roll / ID</label>
              <input
                id="stu-roll-file"
                type="text"
                value={studentRoll}
                onChange={(e) => setStudentRoll(e.target.value)}
              />
            </div>
          </div>
          <div className="split-grid">
            <div className="field">
              <label htmlFor="sheet-files">Answer Sheet Page(s)</label>
              <input
                id="sheet-files"
                type="file"
                accept="image/*,.pdf,.txt"
                multiple
                onChange={(e) => setSheetFiles(Array.from(e.target.files || []))}
                required
              />
            </div>
            <div className="field">
              <label htmlFor="ocr-engine">OCR Engine</label>
              <select id="ocr-engine" value={ocrEngine} onChange={(e) => setOcrEngine(e.target.value)}>
                <option value="auto">Auto (Best Quality)</option>
                <option value="easyocr">EasyOCR (Handwriting)</option>
                <option value="tesseract">Tesseract (Printed)</option>
              </select>
            </div>
          </div>
          <button type="submit" className="btn primary" disabled={busy || sheetFiles.length === 0}>
            {busy ? "OCR & Grading..." : "Upload & Grade Sheet"}
          </button>
        </form>

        <form className="card" onSubmit={handleTextGrade}>
          <h2>Quick Text Submission</h2>
          <div className="split-grid">
            <div className="field">
              <label htmlFor="stu-name-txt">Student Name</label>
              <input
                id="stu-name-txt"
                type="text"
                value={studentName}
                onChange={(e) => setStudentName(e.target.value)}
                required
              />
            </div>
            <div className="field">
              <label htmlFor="stu-roll-txt">Roll / ID</label>
              <input
                id="stu-roll-txt"
                type="text"
                value={studentRoll}
                onChange={(e) => setStudentRoll(e.target.value)}
              />
            </div>
          </div>
          <div className="field">
            <label htmlFor="manual-ans-txt">Raw Answer Text (e.g. Ans 1: ... Ans 2: ...)</label>
            <textarea
              id="manual-ans-txt"
              rows={4}
              value={manualText}
              onChange={(e) => setManualText(e.target.value)}
              required
            />
          </div>
          <button type="submit" className="btn primary" disabled={busy}>
            {busy ? "Grading..." : "Grade Text Submission"}
          </button>
        </form>
      </div>

      <div className="card">
        <div tabIndex={0} role="region" aria-labelledby="subs-caption" className="table-wrapper">
          <table className="data-table">
            <caption id="subs-caption">Graded Student Submissions</caption>
            <thead>
              <tr>
                <th scope="col">Student</th>
                <th scope="col">Roll / ID</th>
                <th scope="col">Score</th>
                <th scope="col">OCR Engine</th>
                <th scope="col">Status</th>
                <th scope="col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {submissions.length === 0 ? (
                <tr>
                  <td colSpan={6}>No submissions graded for this exam yet.</td>
                </tr>
              ) : (
                submissions.map((sub) => (
                  <tr key={sub.id}>
                    <th scope="row">{sub.student_name}</th>
                    <td data-label="Roll / ID">{sub.student_roll || "—"}</td>
                    <td data-label="Score">
                      <strong>
                        {sub.total_obtained} / {sub.total_max}
                      </strong>{" "}
                      ({sub.percentage}%)
                    </td>
                    <td data-label="OCR Engine">
                      {sub.ocr_engine} ({sub.ocr_confidence.toFixed(2)})
                    </td>
                    <td data-label="Status">
                      <span className={`pill ${sub.needs_review ? "warn" : "ok"}`}>
                        {sub.needs_review ? "Needs Review" : "Verified"}
                      </span>
                    </td>
                    <td data-label="Actions">
                      <div className="btn-row">
                        <button type="button" className="btn" onClick={() => onOpenReview(sub.id)}>
                          Review / Override
                        </button>
                        <a className="btn" href={`/api/submissions/${sub.id}/pdf`} download>
                          PDF Report
                        </a>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
