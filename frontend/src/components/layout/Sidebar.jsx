import {
  LayoutDashboard,
  PlusCircle,
  History,
  FileText,
  Settings,
  Activity,
} from "lucide-react";

import { NavLink } from "react-router-dom";
import "./Sidebar.css";

const navigationItems = [
  { label: "Dashboard", icon: LayoutDashboard, path: "/" },
  { label: "New Analysis", icon: PlusCircle, path: "/new-analysis" },
  { label: "Previous Analyses", icon: History, path: "/history" },
  { label: "Reports & RAG", icon: FileText, path: "/reports" },
];

function Sidebar() {
  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="brand-icon">
          <Activity size={22} />
        </div>

        <div>
          <h2>XRay AI</h2>
          <span>Unified Triage Platform</span>
        </div>
      </div>

      <nav className="sidebar-nav">
        <p className="nav-heading">WORKSPACE</p>

        {navigationItems.map((item) => {
          const Icon = item.icon;
          return (
            <NavLink
              key={item.path}
              to={item.path}
              end={item.path === "/"}
              className={({ isActive }) =>
                `nav-item ${isActive ? "active" : ""}`
              }
            >
              <Icon size={19} />
              <span>{item.label}</span>
            </NavLink>
          );
        })}
      </nav>

      <div className="sidebar-bottom">
        <NavLink
          to="/settings"
          className={({ isActive }) => `nav-item ${isActive ? "active" : ""}`}
        >
          <Settings size={19} />
          <span>System &amp; Settings</span>
        </NavLink>
      </div>
    </aside>
  );
}

export default Sidebar;
