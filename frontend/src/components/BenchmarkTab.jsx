import React, { useState } from "react";
import { api } from "../api.js";

export default function BenchmarkTab({ health }) {
  const [includeLlm, setIncludeLlm] = useState(false);
  const [loading, setLoading] = useState(false);
  const [report, setReport] = useState(null);
  const [error, setError] = useState("");

  async function handleRun() {
    setLoading(true);
    setError("");
    try {
      const res = await api.runBenchmark(includeLlm);
      setReport(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div>
      <div className="card">
        <h2>ML Ablation Benchmark (Human Ground-Truth Evaluation)</h2>
        <p className="hint">
          Evaluates SAGE&apos;s grading strategies on curated Computer Networks, Operating Systems, and DBMS answers with human-graded ground truth using MAE, RMSE, Pearson r, Spearman rho, and Quadratic Weighted Kappa (QWK).
        </p>
        <div className="btn-row">
          <label style={{ display: "inline-flex", alignItems: "center", gap: "0.4rem" }}>
            <input
              type="checkbox"
              checked={includeLlm}
              disabled={!health?.llm_configured}
              onChange={(e) => setIncludeLlm(e.target.checked)}
            />
            Include Live Groq LLM Hybrid Evaluation {!health?.llm_configured ? "(requires GROQ_API_KEY)" : ""}
          </label>
          <button type="button" className="btn primary" onClick={handleRun} disabled={loading}>
            {loading ? "Running Benchmark..." : "Run Evaluation Benchmark"}
          </button>
        </div>
        {error && (
          <div role="alert" className="status-banner error" style={{ marginBlockStart: "1rem" }}>
            {error}
          </div>
        )}
      </div>

      {report && (
        <>
          <div className="card">
            <div tabIndex={0} role="region" aria-labelledby="bench-strat-cap" className="table-wrapper">
              <table className="data-table">
                <caption id="bench-strat-cap">
                  Strategy Comparison ({report.sample_count} benchmark answers)
                </caption>
                <thead>
                  <tr>
                    <th scope="col">Strategy</th>
                    <th scope="col">MAE (lower better)</th>
                    <th scope="col">RMSE (lower better)</th>
                    <th scope="col">Pearson r</th>
                    <th scope="col">Spearman rho</th>
                    <th scope="col">QWK</th>
                  </tr>
                </thead>
                <tbody>
                  {report.strategies.map((s) => (
                    <tr key={s.strategy}>
                      <th scope="row">{s.strategy}</th>
                      <td data-label="MAE">{s.mae}</td>
                      <td data-label="RMSE">{s.rmse}</td>
                      <td data-label="Pearson r">{s.pearson_r}</td>
                      <td data-label="Spearman rho">{s.spearman_rho}</td>
                      <td data-label="QWK">
                        <strong>{s.qwk}</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="card">
            <div tabIndex={0} role="region" aria-labelledby="bench-items-cap" className="table-wrapper">
              <table className="data-table">
                <caption id="bench-items-cap">Per-Item Prediction Breakdown</caption>
                <thead>
                  <tr>
                    <th scope="col">Sample ID</th>
                    <th scope="col">Subject</th>
                    <th scope="col">Max</th>
                    <th scope="col">Human</th>
                    <th scope="col">SBERT-Only</th>
                    <th scope="col">Key-Point Cov</th>
                    <th scope="col">SAGE Semantic</th>
                    {report.llm_included && <th scope="col">SAGE Hybrid</th>}
                  </tr>
                </thead>
                <tbody>
                  {report.items.map((row) => (
                    <tr key={row.id}>
                      <th scope="row">{row.id}</th>
                      <td data-label="Subject">{row.subject}</td>
                      <td data-label="Max">{row.max_marks}</td>
                      <td data-label="Human">
                        <strong>{row.human_marks}</strong>
                      </td>
                      <td data-label="SBERT-Only">{row.sbert_only}</td>
                      <td data-label="Key-Point Cov">{row.keypoint_cov}</td>
                      <td data-label="SAGE Semantic">{row.sage_semantic}</td>
                      {report.llm_included && <td data-label="SAGE Hybrid">{row.sage_hybrid ?? "—"}</td>}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
