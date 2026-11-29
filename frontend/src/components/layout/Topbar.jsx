
import { Search, Bell, UserRound } from "lucide-react";
import "./Topbar.css";

function Topbar() {
  return (
    <header className="topbar">
      <div className="topbar-search">
        <Search size={18} />
        <input type="text" placeholder="Search anything..." />
      </div>

      <div className="topbar-actions">
        <button className="icon-button" aria-label="Notifications">
          <Bell size={19} />
          <span className="notification-dot" />
        </button>

        <div className="user-profile">
          <div className="user-avatar">
            <UserRound size={19} />
          </div>
          <div className="user-info">
            <strong>Medical Team</strong>
            <span>Healthcare Professional</span>
          </div>
        </div>
      </div>
    </header>
  );
}

export default Topbar;
