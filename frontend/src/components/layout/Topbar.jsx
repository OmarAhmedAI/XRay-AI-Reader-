import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Search, Bell, UserRound } from "lucide-react";
import "./Topbar.css";

function Topbar() {
  const navigate = useNavigate();
  const [search, setSearch] = useState("");

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    const q = search.trim();
    navigate(q ? `/history?q=${encodeURIComponent(q)}` : "/history");
  };

  return (
    <header className="topbar">
      <form className="topbar-search" onSubmit={handleSearchSubmit}>
        <Search size={18} />
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search analyses (press Enter)..."
        />
      </form>

      <div className="topbar-actions">
        <button
          type="button"
          className="icon-button"
          aria-label="System Status"
          onClick={() => navigate("/settings")}
        >
          <Bell size={19} />
          <span className="notification-dot" />
        </button>

        <div className="user-profile">
          <div className="user-avatar">
            <UserRound size={19} />
          </div>
          <div className="user-info">
            <strong>Medical Team</strong>
            <span>Decision-Support Triage</span>
          </div>
        </div>
      </div>
    </header>
  );
}

export default Topbar;
