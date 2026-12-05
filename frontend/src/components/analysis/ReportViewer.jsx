import { useState } from "react";
import {
  AlertTriangle,
  BookOpen,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  ExternalLink,
  Eye,
  FileJson,
  Printer,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
} from "lucide-react";

import { getJsonReportUrl, getMarkdownReportUrl } from "../../services/api";
import "./ReportViewer.css";

function ReportViewer({ report }) {
  const [viewMode, setViewMode] = useState("overlay");
  const [showTrace, setShowTrace] = useState(false);

  if (!report) return null;

  const isAr = report.language === "ar";
  const pct = ((report.positive_probability || 0) * 100).toFixed(1);
  const thresholdPct = ((report.threshold || 0.5) * 100).toFixed(1);
  const hasOverlay = Boolean(report.overlay_image_base64);
  const activeImage =
    viewMode === "overlay" && hasOverlay
      ? report.overlay_image_base64
      : report.original_image_base64;

  const ctx = report.patient_context || {};
  const symptoms = Array.isArray(ctx.symptoms) ? ctx.symptoms : [];

  return (
    <div className="report-viewer">
      {report.emergency_flagged && (
        <div className="emergency-banner">
          <ShieldAlert size={22} />
          <div>
            <strong>
              {isAr
                ? "تنبيه طوارئ طبية — مطلوب تقييم فوري"
                : "Urgent Medical Red-Flag Detected"}
            </strong>
            <p>
              {isAr
                ? "تم رصد أعراض خطيرة في وصف الحالة. يرجى التوجه لأقرب قسم طوارئ أو استشارة طبيب فوراً."
                : "High-risk symptoms were detected in patient intake. Seek immediate emergency medical evaluation rather than waiting on automated triage."}
            </p>
          </div>
        </div>
      )}

      <section className="rv-card rv-summary-card">
        <div className="rv-header-row">
          <div className="rv-title-group">
            <div className="rv-status-icon">
              <CheckCircle2 size={22} />
            </div>
            <div>
              <div className="rv-badges">
                <span className="rv-badge rv-badge-modality">
                  {report.modality === "chest"
                    ? "Chest X-Ray (MobileNetV2)"
                    : "Bone Fracture X-Ray (SwinV2)"}
                </span>
                <span className="rv-badge rv-badge-muted">
                  Routed: {report.modality_source}
                </span>
                {report.uncertain && (
                  <span className="rv-badge rv-badge-warn">
                    <AlertTriangle size={12} /> Uncertain (Near Threshold)
                  </span>
                )}
              </div>
              <h2 className="rv-predicted-class">{report.predicted_class}</h2>
            </div>
          </div>

          {report.analysis_id && (
            <div className="rv-export-actions">
              <a
                className="rv-btn-outline"
                href={getMarkdownReportUrl(report.analysis_id)}
                target="_blank"
                rel="noreferrer"
              >
                <Download size={15} /> Markdown
              </a>
              <a
                className="rv-btn-outline"
                href={getJsonReportUrl(report.analysis_id)}
                target="_blank"
                rel="noreferrer"
              >
                <FileJson size={15} /> JSON
              </a>
              <button
                type="button"
                className="rv-btn-outline"
                onClick={() => window.print()}
              >
                <Printer size={15} /> Print
              </button>
            </div>
          )}
        </div>

        <div className="rv-two-col">
          <div className="rv-visual-panel">
            <div className="rv-visual-header">
              <span>
                <Eye size={15} /> Explainability View (XAI)
              </span>
              {hasOverlay && report.original_image_base64 && (
                <div className="rv-toggle-group">
                  <button
                    type="button"
                    className={viewMode === "overlay" ? "active" : ""}
                    onClick={() => setViewMode("overlay")}
                  >
                    Heatmap Overlay
                  </button>
                  <button
                    type="button"
                    className={viewMode === "original" ? "active" : ""}
                    onClick={() => setViewMode("original")}
                  >
                    Original Scan
                  </button>
                </div>
              )}
            </div>

            {activeImage ? (
              <div className="rv-image-frame">
                <img src={activeImage} alt="X-ray XAI visualization" />
              </div>
            ) : (
              <div className="rv-image-empty">No image preview stored.</div>
            )}

            {hasOverlay ? (
              <p className="rv-caption">
                Red regions support the score · Blue regions argue against ·
                Gold boxes mark top salient patches (not confirmed pathology).
              </p>
            ) : (
              <p className="rv-caption">
                No positive finding exceeded the {thresholdPct}% decision
                threshold; heatmap overlay is skipped.
              </p>
            )}
          </div>

          <div className="rv-metrics-panel">
            <div className="rv-prob-box">
              <div className="rv-prob-head">
                <span>
                  {report.modality === "chest"
                    ? "Pneumonia Score"
                    : "Fracture Probability"}
                </span>
                <strong>{pct}%</strong>
              </div>
              <div className="rv-prob-track">
                <div
                  className={`rv-prob-fill ${
                    report.status === "ok" ? "positive" : "neutral"
                  }`}
                  style={{ width: `${Math.min(100, Number(pct))}%` }}
                />
              </div>
              <div className="rv-threshold-note">
                Decision threshold: {thresholdPct}% · Model:{" "}
                {report.model_name || "Trained CNN/ViT"}
              </div>
            </div>

            <div className="rv-scores-list">
              <h4>All Class Probabilities</h4>
              {(report.top_scores || []).map((s) => (
                <div className="rv-score-row" key={s.label}>
                  <span>{s.label}</span>
                  <strong>{(s.probability * 100).toFixed(2)}%</strong>
                </div>
              ))}
            </div>

            {(ctx.age || ctx.sex || symptoms.length > 0 || ctx.scan_region) && (
              <div className="rv-intake-box">
                <h4>
                  <UserCheck size={15} /> Patient Intake Context
                </h4>
                <div className="rv-pills">
                  {ctx.age !== undefined && ctx.age !== null && (
                    <span className="rv-pill">Age: {ctx.age}</span>
                  )}
                  {ctx.sex && <span className="rv-pill">Sex: {ctx.sex}</span>}
                  {ctx.scan_region && (
                    <span className="rv-pill">Region: {ctx.scan_region}</span>
                  )}
                  {ctx.symptom_duration_days !== undefined &&
                    ctx.symptom_duration_days !== null && (
                      <span className="rv-pill">
                        Duration: {ctx.symptom_duration_days}d
                      </span>
                    )}
                  {ctx.smoking_status && (
                    <span className="rv-pill">
                      Smoking: {ctx.smoking_status}
                    </span>
                  )}
                  {symptoms.map((s) => (
                    <span className="rv-pill rv-pill-teal" key={s.name}>
                      {s.name}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="rv-card">
        <div className="rv-section-head">
          <h3>Plain-Language AI Explanation</h3>
          <div className="rv-badges">
            <span className="rv-badge rv-badge-muted">
              Source: {report.explanation_source}
            </span>
            <span
              className={`rv-badge ${
                report.fallback_used ? "rv-badge-warn" : "rv-badge-ok"
              }`}
            >
              <ShieldCheck size={12} />{" "}
              {report.fallback_used ? "Guard Fallback Applied" : "Guard Verified"}
            </span>
          </div>
        </div>
        <p
          className="rv-explanation-text"
          dir={isAr ? "rtl" : "ltr"}
          style={{ textAlign: isAr ? "right" : "left" }}
        >
          {report.explanation}
        </p>
      </section>

      {report.rag_evidence && report.rag_evidence.length > 0 && (
        <section className="rv-card">
          <div className="rv-section-head">
            <h3>
              <BookOpen size={17} /> Medical Knowledge Base & RAG Citations
            </h3>
            <span className="rv-badge rv-badge-muted">
              {report.rag_evidence.length} verified references
            </span>
          </div>
          <div className="rv-rag-grid">
            {report.rag_evidence.map((ev) => (
              <article className="rv-rag-item" key={ev.evidence_id}>
                <div className="rv-rag-top">
                  <span className="rv-cite-id">[{ev.evidence_id}]</span>
                  <span className="rv-rag-score">
                    Relevance {(ev.relevance_score * 100).toFixed(0)}%
                  </span>
                </div>
                <h4>
                  {ev.source_title} — {ev.section}
                </h4>
                <p className="rv-rag-org">{ev.organization}</p>
                <p className="rv-rag-content">{ev.content}</p>
                {ev.url && (
                  <a
                    className="rv-rag-link"
                    href={ev.url}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Reference source <ExternalLink size={12} />
                  </a>
                )}
              </article>
            ))}
          </div>
        </section>
      )}

      {report.trace && report.trace.length > 0 && (
        <section className="rv-card">
          <button
            type="button"
            className="rv-trace-toggle"
            onClick={() => setShowTrace((v) => !v)}
          >
            <span>
              <Cpu size={16} /> LangGraph Multi-Agent Pipeline Trace (
              {report.trace.length} nodes)
            </span>
            {showTrace ? <ChevronUp size={17} /> : <ChevronDown size={17} />}
          </button>

          {showTrace && (
            <div className="rv-trace-table-wrap">
              <table className="rv-trace-table">
                <thead>
                  <tr>
                    <th>Node</th>
                    <th>Status</th>
                    <th>Latency</th>
                    <th>Detail</th>
                  </tr>
                </thead>
                <tbody>
                  {report.trace.map((t, idx) => (
                    <tr key={`${t.node}-${idx}`}>
                      <td>
                        <code>{t.node}</code>
                      </td>
                      <td>
                        <span className={`rv-trace-status ${t.status}`}>
                          {t.status}
                        </span>
                      </td>
                      <td>{t.ms.toFixed(1)} ms</td>
                      <td>{t.detail || "-"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>
      )}

      <div className="rv-disclaimer" dir={isAr ? "rtl" : "ltr"}>
        <ShieldCheck size={20} />
        <div>
          <strong>
            {isAr ? "إخلاء المسؤولية الطبية" : "Clinical Safety Disclaimer"}
          </strong>
          <p>{report.disclaimer}</p>
          {report.safety_message && <p>{report.safety_message}</p>}
        </div>
      </div>
    </div>
  );
}

export default ReportViewer;
