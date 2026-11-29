
import { Plus, Activity, FileText, Clock } from "lucide-react";
import "./Dashboard.css";

function Dashboard() {
  return (
    <div className="dashboard">
      <header className="page-header">
        <div>
          <p className="page-eyebrow">OVERVIEW</p>
          <h1>Dashboard</h1>
          <p className="page-description">
            Welcome to XRay AI Reader. Analyze X-rays and review your reports.
          </p>
        </div>

        <button className="primary-button">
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
          <h2>0</h2>
          <span>All time</span>
        </div>

        <div className="stat-card">
          <div className="stat-icon">
            <FileText size={20} />
          </div>
          <p>Reports Generated</p>
          <h2>0</h2>
          <span>All time</span>
        </div>

        <div className="stat-card">
          <div className="stat-icon">
            <Clock size={20} />
          </div>
          <p>Recent Analyses</p>
          <h2>0</h2>
          <span>Last 7 days</span>
        </div>
      </section>

      <section className="welcome-section">
        <div>
          <p className="page-eyebrow">GET STARTED</p>
          <h2>Start a new X-ray analysis</h2>
          <p>
            Upload a chest X-ray to begin the AI-assisted analysis workflow.
          </p>
        </div>

        <button className="primary-button">
          <Plus size={18} />
          Start Analysis
        </button>
      </section>
    </div>
  );
}

export default Dashboard;
