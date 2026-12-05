import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  BookOpen,
  ExternalLink,
  FileText,
  LoaderCircle,
  Search,
} from "lucide-react";

import ReportViewer from "../components/analysis/ReportViewer";
import {
  getAnalysis,
  listAnalyses,
  queryMedicalRag,
} from "../services/api";
import "./Reports.css";

function Reports() {
  const [searchParams, setSearchParams] = useSearchParams();
  const selectedId = searchParams.get("id");

  const [analyses, setAnalyses] = useState([]);
  const [selectedReport, setSelectedReport] = useState(null);
  const [loadingReport, setLoadingReport] = useState(false);

  // RAG Explorer state
  const [ragQuery, setRagQuery] = useState("");
  const [ragModality, setRagModality] = useState("all");
  const [ragResults, setRagResults] = useState([]);
  const [ragLoading, setRagLoading] = useState(false);

  useEffect(() => {
    listAnalyses({ limit: 50 })
      .then((res) => {
        const items = res.items || [];
        setAnalyses(items);
        if (!selectedId && items.length > 0) {
          setSearchParams({ id: items[0].analysis_id }, { replace: true });
        }
      })
      .catch(() => {});
  }, [selectedId, setSearchParams]);

  useEffect(() => {
    if (!selectedId) return undefined;
    let cancelled = false;
    Promise.resolve()
      .then(() => {
        if (!cancelled) setLoadingReport(true);
        return getAnalysis(selectedId);
      })
      .then((rep) => {
        if (!cancelled) setSelectedReport(rep);
      })
      .catch(() => {
        if (!cancelled) setSelectedReport(null);
      })
      .finally(() => {
        if (!cancelled) setLoadingReport(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedId]);

  const handleRagSearch = async (e) => {
    e.preventDefault();
    if (!ragQuery.trim()) return;
    setRagLoading(true);
    try {
      const res = await queryMedicalRag({
        query: ragQuery,
        modality: ragModality,
        topK: 4,
      });
      setRagResults(res.evidence || []);
    } finally {
      setRagLoading(false);
    }
  };

  return (
    <div className="reports-page">
      <header className="page-header">
        <div>
          <p className="page-eyebrow">DOCUMENTATION &amp; KNOWLEDGE BASE</p>
          <h1>Medical Reports &amp; Clinical RAG</h1>
          <p className="page-description">
            Review complete saved triage reports, export Markdown/JSON, or query
            the Medical Guidelines Knowledge Base in English or Arabic.
          </p>
        </div>
      </header>

      <section className="rag-explorer-card">
        <div className="rag-explorer-head">
          <BookOpen size={19} />
          <div>
            <h2>Medical Guidelines RAG Explorer (AR / EN)</h2>
            <p>
              Ask follow-up questions about Chest Pneumonia, Bone Fractures, XAI
              heatmaps, or Law 151/2020 privacy rules.
            </p>
          </div>
        </div>

        <form className="rag-search-row" onSubmit={handleRagSearch}>
          <input
            type="text"
            value={ragQuery}
            onChange={(e) => setRagQuery(e.target.value)}
            placeholder="e.g., What causes false negative chest X-ray? or كسر المعصم..."
            dir="auto"
          />
          <select
            value={ragModality}
            onChange={(e) => setRagModality(e.target.value)}
          >
            <option value="all">All Guidelines</option>
            <option value="chest">Chest</option>
            <option value="fracture">Bone Fracture</option>
          </select>
          <button type="submit" className="primary-button" disabled={ragLoading}>
            {ragLoading ? (
              <LoaderCircle className="loading-spinner" size={16} />
            ) : (
              <Search size={16} />
            )}
            Retrieve Evidence
          </button>
        </form>

        {ragResults.length > 0 && (
          <div className="rag-results-grid">
            {ragResults.map((ev) => (
              <article className="rag-result-item" key={ev.evidence_id}>
                <div className="rag-result-top">
                  <code>[{ev.evidence_id}]</code>
                  <span>Relevance {(ev.relevance_score * 100).toFixed(0)}%</span>
                </div>
                <h4>
                  {ev.source_title} — {ev.section}
                </h4>
                <p>{ev.content}</p>
                {ev.url && (
                  <a href={ev.url} target="_blank" rel="noreferrer">
                    Reference <ExternalLink size={12} />
                  </a>
                )}
              </article>
            ))}
          </div>
        )}
      </section>

      {analyses.length === 0 ? (
        <div className="empty-state">
          <div className="empty-icon">
            <FileText size={30} />
          </div>
          <h2>No saved reports yet</h2>
          <p>
            Completed analyses from the New Analysis workspace are saved
            automatically and appear here with full XAI overlays and citations.
          </p>
        </div>
      ) : (
        <div className="reports-split">
          <aside className="reports-sidebar-list">
            <h3>Saved Reports ({analyses.length})</h3>
            {analyses.map((item) => (
              <button
                type="button"
                key={item.analysis_id}
                className={`report-list-item ${
                  selectedId === item.analysis_id ? "active" : ""
                }`}
                onClick={() => setSearchParams({ id: item.analysis_id })}
              >
                <div className="rli-top">
                  <span className="rli-mod">{item.modality}</span>
                  <span>{(item.positive_probability * 100).toFixed(0)}%</span>
                </div>
                <strong>{item.filename}</strong>
                <small>{item.predicted_class}</small>
              </button>
            ))}
          </aside>

          <div className="reports-detail-pane">
            {loadingReport ? (
              <div className="empty-state">
                <LoaderCircle className="loading-spinner" size={28} />
                <p>Loading clinical report...</p>
              </div>
            ) : selectedReport ? (
              <ReportViewer report={selectedReport} />
            ) : (
              <div className="empty-state">
                <p>Select a report from the list to inspect details.</p>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default Reports;
