const API_BASE = "";

async function request(url, options = {}) {
  const res = await fetch(`${API_BASE}${url}`, options);
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const err = await res.json();
      if (err.detail) detail = err.detail;
    } catch {
      // ignore non-json
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => request("/api/health"),
  listExams: () => request("/api/exams"),
  createExam: (payload) =>
    request("/api/exams", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  deleteExam: (examId) => request(`/api/exams/${examId}`, { method: "DELETE" }),
  extractQuestions: (files, engine = "auto") => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    fd.append("engine", engine);
    return request("/api/exams/extract-questions", { method: "POST", body: fd });
  },
  generateRubric: (payload) =>
    request("/api/exams/generate-rubric", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listQuestionBank: () => request("/api/question-bank"),
  addQuestionBank: (item) =>
    request("/api/question-bank", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(item),
    }),
  quickGrade: (payload) =>
    request("/api/quick-grade", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  uploadSubmission: (examId, studentName, studentRoll, files, engine = "auto") => {
    const fd = new FormData();
    fd.append("student_name", studentName);
    fd.append("student_roll", studentRoll);
    fd.append("engine", engine);
    files.forEach((f) => fd.append("files", f));
    return request(`/api/exams/${examId}/submissions/upload`, { method: "POST", body: fd });
  },
  submitText: (examId, payload) =>
    request(`/api/exams/${examId}/submissions/text`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  listSubmissions: (examId) =>
    request(examId ? `/api/submissions?exam_id=${encodeURIComponent(examId)}` : "/api/submissions"),
  regradeSubmission: (subId, payload) =>
    request(`/api/submissions/${subId}/regrade`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  overrideSubmission: (subId, payload) =>
    request(`/api/submissions/${subId}/override`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),
  getExamAnalytics: (examId) => request(`/api/exams/${examId}/analytics`),
  runBenchmark: (includeLlm = false) =>
    request(`/api/benchmark/run?include_llm=${includeLlm}`, { method: "POST" }),
};
