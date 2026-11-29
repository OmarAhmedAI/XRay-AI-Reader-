
import { History, Search } from "lucide-react";
import "./History.css";

function HistoryPage() {
  return (
    <div className="history-page">
      <header className="page-header">
        <div>
          <p className="page-eyebrow">WORKSPACE</p>
          <h1>Previous Analyses</h1>
          <p className="page-description">
            Review your previous X-ray analysis sessions.
          </p>
        </div>
      </header>

      <div className="history-toolbar">
        <div className="history-search">
          <Search size={18} />
          <input placeholder="Search analyses..." />
        </div>
      </div>

      <div className="empty-state">
        <div className="empty-icon">
          <History size={30} />
        </div>
        <h2>No analyses yet</h2>
        <p>
          Your completed X-ray analyses will appear here
          once analysis history is connected.
        </p>
      </div>
    </div>
  );
}

export default HistoryPage;
