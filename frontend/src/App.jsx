import React, { useEffect, useState } from "react";
import { api } from "./api.js";
import QuickGradeTab from "./components/QuickGradeTab.jsx";
import ExamSetupTab from "./components/ExamSetupTab.jsx";
import DashboardTab from "./components/DashboardTab.jsx";
import ReviewTab from "./components/ReviewTab.jsx";
import BenchmarkTab from "./components/BenchmarkTab.jsx";

const TABS = [
  { id: "dashboard", label: "Exam Dashboard" },
  { id: "setup", label: "Exam & Rubric Studio" },
  { id: "review", label: "Review & Overrides" },
  { id: "quick", label: "AI Playground" },
  { id: "benchmark", label: "ML Benchmark" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("dashboard");
  const [health, setHealth] = useState(null);
  const [exams, setExams] = useState([]);
  const [selectedExamId, setSelectedExamId] = useState("");
  const [selectedSubmissionId, setSelectedSubmissionId] = useState("");
  const [theme, setTheme] = useState("auto");
  const [statusMsg, setStatusMsg] = useState("");

  async function refreshExams(selectId) {
    try {
      const list = await api.listExams();
      setExams(list);
      if (selectId) {
        setSelectedExamId(selectId);
      } else if (list.length > 0 && !selectedExamId) {
        setSelectedExamId(list[0].id);
      }
    } catch (err) {
      setStatusMsg(`Failed to load exams: ${err.message}`);
    }
  }

  useEffect(() => {
    api.health().then(setHealth).catch(() => {});
    refreshExams();
  }, []);

  useEffect(() => {
    if (theme === "auto") {
      document.documentElement.removeAttribute("data-theme");
    } else {
      document.documentElement.setAttribute("data-theme", theme);
    }
  }, [theme]);

  const handleOpenReview = (submissionId) => {
    setSelectedSubmissionId(submissionId);
    setActiveTab("review");
  };

  return (
    <div className="app-shell">
      <a href="#main-content" className="skip-link visually-hidden">
        Skip to main content
      </a>

      <header className="app-header">
        <div className="brand-row">
          <span className="brand-badge">SAGE 2.0</span>
          <div>
            <h1 className="brand-title">Semantic AI Grading Engine</h1>
            <p className="brand-subtitle">
              Multi-engine OCR + SBERT Key-Point Coverage + Hybrid LLM Examiner
            </p>
          </div>
        </div>

        <nav aria-label="Primary" className="nav-tabs" role="tablist">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              role="tab"
              id={`tab-${t.id}`}
              aria-selected={activeTab === t.id}
              aria-controls={`panel-${t.id}`}
              className="tab-btn"
              onClick={() => setActiveTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </nav>

        <div className="header-actions">
          {health && (
            <span className={`pill ${health.llm_configured ? "ok" : "warn"}`}>
              {health.llm_configured ? `LLM: ${health.llm_model}` : "Offline SBERT Mode"}
            </span>
          )}
          <label htmlFor="theme-select" className="visually-hidden">
            Color theme
          </label>
          <select
            id="theme-select"
            name="theme"
            value={theme}
            onChange={(e) => setTheme(e.target.value)}
            style={{ minInlineSize: "110px", inlineSize: "auto" }}
          >
            <option value="auto">Theme: Auto</option>
            <option value="light">Theme: Light</option>
            <option value="dark">Theme: Dark</option>
          </select>
        </div>
      </header>

      <main id="main-content" tabIndex={-1} className="main-container">
        {statusMsg && (
          <div role="status" aria-live="polite" className="status-banner">
            {statusMsg}
          </div>
        )}

        <section
          id={`panel-${activeTab}`}
          role="tabpanel"
          aria-labelledby={`tab-${activeTab}`}
        >
          {activeTab === "dashboard" && (
            <DashboardTab
              exams={exams}
              selectedExamId={selectedExamId}
              onSelectExam={setSelectedExamId}
              onOpenReview={handleOpenReview}
              onGoToSetup={() => setActiveTab("setup")}
              onNotify={setStatusMsg}
            />
          )}

          {activeTab === "setup" && (
            <ExamSetupTab
              onExamCreated={(exam) => {
                refreshExams(exam.id);
                setActiveTab("dashboard");
                setStatusMsg(`Created exam "${exam.title}".`);
              }}
              onNotify={setStatusMsg}
            />
          )}

          {activeTab === "review" && (
            <ReviewTab
              exams={exams}
              selectedExamId={selectedExamId}
              selectedSubmissionId={selectedSubmissionId}
              onSelectSubmission={setSelectedSubmissionId}
              onNotify={setStatusMsg}
            />
          )}

          {activeTab === "quick" && <QuickGradeTab />}

          {activeTab === "benchmark" && <BenchmarkTab health={health} />}
        </section>
      </main>
    </div>
  );
}
