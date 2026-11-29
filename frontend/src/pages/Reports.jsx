
import { FileText, } from "lucide-react";
import "./Reports.css";

function Reports() {
  return (
    <div className="reports-page">
      <header className="page-header">
        <div>
          <p className="page-eyebrow">DOCUMENTATION</p>
          <h1>Medical Reports</h1>
          <p className="page-description">
            Access and review generated analysis reports.
          </p>
        </div>
      </header>

      <div className="empty-state">
        <div className="empty-icon">
          <FileText size={30} />
        </div>
        <h2>No reports available</h2>
        <p>
          Reports will appear here when report generation
          and storage are integrated.
        </p>
      </div>
    </div>
  );
}

export default Reports;
