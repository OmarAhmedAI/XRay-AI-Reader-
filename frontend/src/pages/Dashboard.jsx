import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  Activity,
  BookOpen,
  Clock,
  Cpu,
  FileText,
  Plus,
  ShieldAlert,
} from "lucide-react";

import { fetchDashboardStats, fetchHealth } from "../services/api";
import "./Dashboard.css";

function Dashboard() {
  const navigate = useNavigate();
  const [stats, setStats] = useState(null);
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    Promise.all([
      fetchDashboardStats().catch(() => null),
      fetchHealth().catch(() => null),
    ]).then(([st, hl]) => {
      setStats(st);
      setHealth(hl);
      setLoading(false);
    });
  }, []);

  const total = stats?.total_analyses ?? 0;
  const reportsCount = stats?.reports_generated ?? 0;
  const recent7 = stats?.recent_7_days ?? 0;
  const positiveCount = stats?.positive_findings ?? 0;
  const chestCount = stats?.by_modality?.chest ?? 0;
  const fractureCount = stats?.by_modality?.fracture ?? 0;
  const recentItems = stats?.recent_analyses ?? [];

  return (
    <div className="dashboard">
      <header className="page-header">
        <div>
          <p className="page-eyebrow">OVERVIEW</p>
          <h1>Clinical Triage Dashboard</h1>
          <p className="page-description">
            Unified Chest &amp; Bone X-Ray platform powered by SwinV2,
            MobileNetV2, Grad-CAM/SHAP, Bilingual Intake, and Medical RAG.
          </p>
        </div>

        <button
          className="primary-button"
          onClick={() => navigate("/new-analysis")}
        >
          <Plus size={18} />
          New Analysis
        </button>
      </header>

      <section className="stats-grid">
        <div className="stat-card">
          <div className="stat-icon">
            <Activity size={20} />
          </div>
          <p>Total Analyses</p>
          <h2>{loading ? "..." : total}</h2>
          <span>
            Chest: {chestCount} · Fracture: {fractureCount}
          </span>
        </div>

        <div className="stat-card">
          <div className="stat-icon">
            <FileText size={20} />
          </div>
          <p>Reports Generated</p>
          <h2>{loading ? "..." : reportsCount}</h2>
          <span>Verified with safety guardrails</span>
        </div>

        <div className="stat-card">
          <div className="stat-icon">
            <Clock size={20} />
          </div>
          <p>Recent Analyses</p>
          <h2>{loading ? "..." : recent7}</h2>
          <span>Last 7 days</span>
        </div>

        <div className="stat-card">
          <div className="stat-icon stat-icon-warn">
            <ShieldAlert size={20} />
          </div>
          <p>Positive Triage Alerts</p>
          <h2>{loading ? "..." : positiveCount}</h2>
          <span>Above calibrated threshold</span>
        </div>
      </section>

      <section className="platform-status-grid">
        <div className="status-tile">
          <Cpu size={18} />
          <div>
            <strong>Active Vision Models</strong>
            <p>
              {health?.models?.fracture?.loaded
                ? "Fracture SwinV2-Tiny (Ready)"
                : "Fracture Model (Offline)"}{" "}
              ·{" "}
              {health?.models?.chest?.loaded
                ? "Chest MobileNetV2 (Ready)"
                : "Chest Model (Offline)"}
            </p>
          </div>
        </div>

        <div className="status-tile">
          <BookOpen size={18} />
          <div>
            <strong>Medical RAG Knowledge Base</strong>
            <p>
              {health?.rag_chunks_indexed ?? 0} clinical guideline sections
              indexed (WHO, BTS, ACR, BOAST, Law 151/2020)
            </p>
          </div>
        </div>
      </section>

      <section className="welcome-section">
        <div>
          <p className="page-eyebrow">MULTI-AGENT WORKFLOW</p>
          <h2>Start a new Chest or Bone X-ray analysis</h2>
          <p>
            Upload a radiograph and describe patient symptoms in Arabic or
            English. The LangGraph orchestrator runs Intake, Model Inference,
            XAI Heatmap, RAG Retrieval, and Safety Verification automatically.
          </p>
        </div>

        <button
          className="primary-button"
          onClick={() => navigate("/new-analysis")}
        >
          <Plus size={18} />
          Start Analysis
        </button>
      </section>

      {recentItems.length > 0 && (
        <section className="recent-card">
          <div className="recent-head">
            <h3>Recent Analyses</h3>
            <button
              type="button"
              className="text-link-btn"
              onClick={() => navigate("/history")}
            >
              View all
            </button>
          </div>
          <div className="recent-table-wrap">
            <table className="recent-table">
              <thead>
                <tr>
                  <th>File</th>
                  <th>Modality</th>
                  <th>Predicted</th>
                  <th>Score</th>
                  <th>Date</th>
                </tr>
              </thead>
              <tbody>
                {recentItems.map((item) => (
                  <tr
                    key={item.analysis_id}
                    onClick={() => navigate(`/reports?id=${item.analysis_id}`)}
                  >
                    <td>{item.filename}</td>
                    <td>
                      <span className="dash-badge">{item.modality}</span>
                    </td>
                    <td style={{ textTransform: "capitalize" }}>
                      {item.predicted_class}
                    </td>
                    <td>{(item.positive_probability * 100).toFixed(1)}%</td>
                    <td>{new Date(item.created_at).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}

export default Dashboard;
