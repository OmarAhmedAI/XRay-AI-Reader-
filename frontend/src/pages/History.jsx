import { useCallback, useEffect, useState } from "react";
import { useNavigate, useSearchParams } from "react-router-dom";
import {
  Eye,
  History,
  LoaderCircle,
  Search,
  Trash2,
} from "lucide-react";

import { deleteAnalysis, listAnalyses } from "../services/api";
import "./History.css";

function HistoryPage() {
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const [query, setQuery] = useState(searchParams.get("q") || "");
  const [modality, setModality] = useState("all");
  const [items, setItems] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setLoading(true);
    setError("");
    try {
      const res = await listAnalyses({ q: query, modality });
      setItems(res.items || []);
    } catch (err) {
      setError(err.message || "Failed to load analyses.");
    } finally {
      setLoading(false);
    }
  }, [query, modality]);

  useEffect(() => {
    const timer = setTimeout(load, 200);
    return () => clearTimeout(timer);
  }, [load]);

  const handleDelete = async (id, e) => {
    e.stopPropagation();
    try {
      await deleteAnalysis(id);
      setItems((prev) => prev.filter((item) => item.analysis_id !== id));
    } catch (err) {
      setError(err.message || "Could not delete record.");
    }
  };

  return (
    <div className="history-page">
      <header className="page-header">
        <div>
          <p className="page-eyebrow">WORKSPACE</p>
          <h1>Previous Analyses</h1>
          <p className="page-description">
            Search, review, or remove stored X-ray triage sessions (Egyptian Law
            151/2020 deletion compliant).
          </p>
        </div>
      </header>

      <div className="history-toolbar">
        <div className="history-search">
          <Search size={18} />
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by filename, prediction, or modality..."
          />
        </div>

        <div className="history-filters">
          <button
            type="button"
            className={modality === "all" ? "active" : ""}
            onClick={() => setModality("all")}
          >
            All
          </button>
          <button
            type="button"
            className={modality === "chest" ? "active" : ""}
            onClick={() => setModality("chest")}
          >
            Chest
          </button>
          <button
            type="button"
            className={modality === "fracture" ? "active" : ""}
            onClick={() => setModality("fracture")}
          >
            Fracture
          </button>
        </div>
      </div>

      {error && <div className="history-error">{error}</div>}

      {loading ? (
        <div className="empty-state">
          <LoaderCircle className="loading-spinner" size={28} />
          <p>Loading analysis history...</p>
        </div>
      ) : items.length === 0 ? (
        <div className="empty-state">
          <div className="empty-icon">
            <History size={30} />
          </div>
          <h2>No analyses found</h2>
          <p>
            Run a new Chest or Fracture X-ray analysis to see stored results,
            heatmaps, and clinical reports here.
          </p>
        </div>
      ) : (
        <div className="history-list">
          {items.map((item) => (
            <article
              className="history-card"
              key={item.analysis_id}
              onClick={() => navigate(`/reports?id=${item.analysis_id}`)}
            >
              <div className="history-card-top">
                <div>
                  <span className="history-modality">{item.modality}</span>
                  <h3>{item.filename}</h3>
                </div>
                <span className="history-score">
                  {(item.positive_probability * 100).toFixed(1)}%
                </span>
              </div>

              <div className="history-pred">
                <strong>{item.predicted_class}</strong>
                {item.uncertain && <span className="tag-warn">Uncertain</span>}
                {item.emergency_flagged && (
                  <span className="tag-urgent">Emergency Flag</span>
                )}
              </div>

              {item.explanation_preview && (
                <p className="history-preview">{item.explanation_preview}...</p>
              )}

              <div className="history-card-foot">
                <span>{new Date(item.created_at).toLocaleString()}</span>
                <div className="history-actions">
                  <button
                    type="button"
                    className="btn-view"
                    onClick={(e) => {
                      e.stopPropagation();
                      navigate(`/reports?id=${item.analysis_id}`);
                    }}
                  >
                    <Eye size={14} /> Open Report
                  </button>
                  <button
                    type="button"
                    className="btn-delete"
                    onClick={(e) => handleDelete(item.analysis_id, e)}
                    aria-label="Delete analysis"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}

export default HistoryPage;
