import React, { useEffect, useRef, useState } from "react";
import { api } from "../api.js";

export default function ReviewTab({
  selectedExamId,
  selectedSubmissionId,
  onSelectSubmission,
  onNotify,
}) {
  const [submissions, setSubmissions] = useState([]);
  const [sub, setSub] = useState(null);
  const [ocrDraft, setOcrDraft] = useState("");
  const [overrideMarksMap, setOverrideMarksMap] = useState({});
  const [overrideCommentMap, setOverrideCommentMap] = useState({});
  const [busy, setBusy] = useState(false);
  const [previewUrl, setPreviewUrl] = useState("");
  const dialogRef = useRef(null);

  async function loadSubmissions() {
    const list = await api.listSubmissions(selectedExamId || undefined);
    setSubmissions(list);
    const activeId = selectedSubmissionId || (list[0] && list[0].id) || "";
    if (activeId) {
      const found = list.find((s) => s.id === activeId) || list[0];
      if (found) {
        setSub(found);
        setOcrDraft(found.raw_ocr_text || "");
        const mMap = {};
        const cMap = {};
        found.graded_answers.forEach((a) => {
          mMap[a.q_no] = a.teacher_override_marks ?? a.effective_marks;
          cMap[a.q_no] = a.teacher_override_comment ?? a.llm_eval.feedback;
        });
        setOverrideMarksMap(mMap);
        setOverrideCommentMap(cMap);
      }
    } else {
      setSub(null);
    }
  }

  useEffect(() => {
    loadSubmissions().catch((err) => onNotify?.(err.message));
  }, [selectedExamId, selectedSubmissionId]);

  async function handleRegradeFromOcr() {
    if (!sub) return;
    setBusy(true);
    try {
      const updated = await api.regradeSubmission(sub.id, { raw_ocr_text: ocrDraft });
      setSub(updated);
      onNotify?.(`Re-graded ${updated.student_name} from edited OCR text.`);
      await loadSubmissions();
    } catch (err) {
      onNotify?.(`Re-grade error: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  async function handleSaveOverride(qNo) {
    if (!sub) return;
    setBusy(true);
    try {
      const updated = await api.overrideSubmission(sub.id, {
        q_no: qNo,
        override_marks: Number(overrideMarksMap[qNo]),
        override_comment: overrideCommentMap[qNo],
      });
      setSub(updated);
      onNotify?.(`Saved teacher override for Q${qNo}.`);
      await loadSubmissions();
    } catch (err) {
      onNotify?.(`Override failed: ${err.message}`);
    } finally {
      setBusy(false);
    }
  }

  function openImageModal(imgPath) {
    setPreviewUrl(`/api/files/image?path=${encodeURIComponent(imgPath)}`);
    dialogRef.current?.showModal();
  }

  if (submissions.length === 0) {
    return (
      <div className="card">
        <h2>Human-in-the-Loop Review</h2>
        <p className="hint">No submissions available yet. Grade a student answer sheet from the Exam Dashboard first.</p>
      </div>
    );
  }

  return (
    <div>
      <div className="card">
        <div className="split-grid">
          <div className="field">
            <label htmlFor="review-sub-select">Select Student Submission</label>
            <select
              id="review-sub-select"
              value={sub?.id || ""}
              onChange={(e) => onSelectSubmission(e.target.value)}
            >
              {submissions.map((s) => (
                <option key={s.id} value={s.id}>
                  {s.student_name} ({s.total_obtained}/{s.total_max} — {s.percentage}%)
                </option>
              ))}
            </select>
          </div>
          {sub && (
            <div className="btn-row" style={{ alignSelf: "end", marginBlockEnd: "1rem" }}>
              <a className="btn primary" href={`/api/submissions/${sub.id}/pdf`} download>
                Download PDF Report Card
              </a>
            </div>
          )}
        </div>
      </div>

      {sub && (
        <>
          <div className="split-grid">
            <div className="card">
              <h2>Scanned / Preprocessed Answer Sheet</h2>
              {sub.source_files.length === 0 && sub.processed_images.length === 0 ? (
                <p className="hint">Submitted as text (no scanned image attached).</p>
              ) : (
                <div className="btn-row">
                  {sub.source_files.map((fp, i) => (
                    <button key={`src-${i}`} type="button" className="btn" onClick={() => openImageModal(fp)}>
                      View Original Page {i + 1}
                    </button>
                  ))}
                  {sub.processed_images.map((fp, i) => (
                    <button key={`proc-${i}`} type="button" className="btn" onClick={() => openImageModal(fp)}>
                      View Preprocessed OCR Page {i + 1}
                    </button>
                  ))}
                </div>
              )}
              <p className="hint" style={{ marginBlockStart: "0.75rem" }}>
                OCR Engine: <strong>{sub.ocr_engine}</strong> | Avg Confidence:{" "}
                <strong>{sub.ocr_confidence.toFixed(2)}</strong>
              </p>
            </div>

            <div className="card">
              <h2>Editable OCR Transcript</h2>
              <div className="field">
                <label htmlFor="ocr-editor">Fix any OCR misreads and re-grade automatically</label>
                <textarea
                  id="ocr-editor"
                  rows={5}
                  value={ocrDraft}
                  onChange={(e) => setOcrDraft(e.target.value)}
                />
              </div>
              <button type="button" className="btn primary" onClick={handleRegradeFromOcr} disabled={busy}>
                {busy ? "Re-grading..." : "Re-parse & Re-grade"}
              </button>
            </div>
          </div>

          {sub.graded_answers.map((ans) => (
            <article key={ans.q_no} className="card">
              <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", gap: "0.5rem" }}>
                <h3>
                  Q{ans.q_no}: {ans.question_text}
                </h3>
                <div className="btn-row">
                  <span className="pill">
                    Effective: {ans.effective_marks} / {ans.max_marks}
                  </span>
                  {ans.needs_review && (
                    <span className="pill warn">{ans.review_reasons.join(" | ")}</span>
                  )}
                </div>
              </div>

              <div className="split-grid">
                <div>
                  <p>
                    <strong>Extracted Student Answer:</strong> {ans.student_answer || <em>[BLANK]</em>}
                  </p>
                  <p>
                    <strong>Reference ({ans.reference_mode}):</strong> {ans.reference_answer}
                  </p>
                  <p className="hint">
                    SBERT Whole: {ans.semantic.whole_similarity.toFixed(2)} | Key-Point Coverage:{" "}
                    {ans.semantic.keypoint_coverage.toFixed(2)} | Keyword Recall:{" "}
                    {ans.semantic.keyword_recall.toFixed(2)} | LLM Raw: {ans.llm_eval.llm_score}/{ans.max_marks}
                  </p>
                </div>

                <div>
                  <div className="field">
                    <label htmlFor={`ov-marks-${ans.q_no}`}>Teacher Override Marks (0 – {ans.max_marks})</label>
                    <input
                      id={`ov-marks-${ans.q_no}`}
                      type="number"
                      step="0.5"
                      min="0"
                      max={ans.max_marks}
                      value={overrideMarksMap[ans.q_no] ?? ans.effective_marks}
                      onChange={(e) =>
                        setOverrideMarksMap({ ...overrideMarksMap, [ans.q_no]: e.target.value })
                      }
                    />
                  </div>
                  <div className="field">
                    <label htmlFor={`ov-comment-${ans.q_no}`}>Teacher Comment</label>
                    <textarea
                      id={`ov-comment-${ans.q_no}`}
                      rows={2}
                      value={overrideCommentMap[ans.q_no] ?? ""}
                      onChange={(e) =>
                        setOverrideCommentMap({ ...overrideCommentMap, [ans.q_no]: e.target.value })
                      }
                    />
                  </div>
                  <button
                    type="button"
                    className="btn"
                    onClick={() => handleSaveOverride(ans.q_no)}
                    disabled={busy}
                  >
                    Save Override for Q{ans.q_no}
                  </button>
                </div>
              </div>
            </article>
          ))}
        </>
      )}

      <dialog ref={dialogRef} aria-labelledby="img-modal-title">
        <h2 id="img-modal-title">Answer Sheet Page Inspection</h2>
        {previewUrl && <img src={previewUrl} alt="Scanned student answer sheet page" className="preview-img" />}
        <form method="dialog" style={{ marginBlockStart: "1rem", textAlign: "end" }}>
          <button type="submit" className="btn primary" autoFocus>
            Close
          </button>
        </form>
      </dialog>
    </div>
  );
}
