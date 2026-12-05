"""SQLite persistence layer for analyses, reports, and multi-turn intake sessions."""

from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from app.agents.intake.schemas import PatientContext
from app.orchestrator.schemas import AnalysisReport


class PlatformDB:
    """Thread-safe lightweight SQLite store for X-ray analyses and intake sessions."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self):
        with closing(sqlite3.connect(str(self.db_path), check_same_thread=False)) as conn:
            conn.row_factory = sqlite3.Row
            yield conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS analyses (
                    id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    modality TEXT,
                    model_name TEXT,
                    status TEXT NOT NULL,
                    predicted_class TEXT,
                    positive_probability REAL NOT NULL DEFAULT 0.0,
                    uncertain INTEGER NOT NULL DEFAULT 0,
                    emergency_flagged INTEGER NOT NULL DEFAULT 0,
                    language TEXT NOT NULL DEFAULT 'en',
                    report_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS intake_sessions (
                    session_id TEXT PRIMARY KEY,
                    updated_at TEXT NOT NULL,
                    patient_context_json TEXT NOT NULL,
                    asked_fields_json TEXT NOT NULL,
                    messages_json TEXT NOT NULL
                )
                """
            )
            conn.commit()

    # ------------------------------------------------------------------ analyses
    def save_analysis(self, report: AnalysisReport) -> AnalysisReport:
        analysis_id = report.analysis_id or str(uuid.uuid4())
        created_at = report.created_at or datetime.now(timezone.utc).isoformat()
        stored = report.model_copy(update={"analysis_id": analysis_id, "created_at": created_at})
        payload = stored.model_dump_json()

        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses (
                    id, created_at, filename, modality, model_name, status,
                    predicted_class, positive_probability, uncertain, emergency_flagged,
                    language, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    created_at,
                    stored.filename,
                    stored.modality,
                    stored.model_name,
                    stored.status,
                    stored.predicted_class,
                    float(stored.positive_probability),
                    int(stored.uncertain),
                    int(stored.emergency_flagged),
                    stored.language,
                    payload,
                ),
            )
            conn.commit()
        return stored

    def list_analyses(
        self,
        query: str = "",
        modality: str = "",
        status: str = "",
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []

        if modality and modality != "all":
            clauses.append("modality = ?")
            params.append(modality)
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        if query:
            clauses.append("(filename LIKE ? OR predicted_class LIKE ? OR modality LIKE ?)")
            like = f"%{query}%"
            params.extend([like, like, like])

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT id, created_at, filename, modality, model_name, status,
                   predicted_class, positive_probability, uncertain, emergency_flagged,
                   language, report_json
            FROM analyses
            {where}
            ORDER BY created_at DESC
            LIMIT ?
        """
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            rep = json.loads(row["report_json"])
            results.append(
                {
                    "analysis_id": row["id"],
                    "created_at": row["created_at"],
                    "filename": row["filename"],
                    "modality": row["modality"],
                    "model_name": row["model_name"],
                    "status": row["status"],
                    "predicted_class": row["predicted_class"],
                    "positive_probability": row["positive_probability"],
                    "uncertain": bool(row["uncertain"]),
                    "emergency_flagged": bool(row["emergency_flagged"]),
                    "language": row["language"],
                    "explanation_preview": (rep.get("explanation") or "")[:180],
                    "citations_count": len(rep.get("citations") or []),
                    "has_overlay": bool(rep.get("overlay_image_base64")),
                }
            )
        return results

    def get_analysis(self, analysis_id: str) -> AnalysisReport | None:
        with self._connect() as conn:
            row = conn.execute("SELECT report_json FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
        if row is None:
            return None
        return AnalysisReport.model_validate_json(row["report_json"])

    def delete_analysis(self, analysis_id: str) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
            conn.commit()
            return cur.rowcount > 0

    def get_dashboard_stats(self) -> dict[str, Any]:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM analyses").fetchone()[0]
            recent_7d = conn.execute(
                "SELECT COUNT(*) FROM analyses WHERE created_at >= ?", (cutoff,)
            ).fetchone()[0]
            chest_cnt = conn.execute(
                "SELECT COUNT(*) FROM analyses WHERE modality = 'chest'"
            ).fetchone()[0]
            fracture_cnt = conn.execute(
                "SELECT COUNT(*) FROM analyses WHERE modality = 'fracture'"
            ).fetchone()[0]
            positive_cnt = conn.execute(
                "SELECT COUNT(*) FROM analyses WHERE status = 'ok'"
            ).fetchone()[0]
            emergency_cnt = conn.execute(
                "SELECT COUNT(*) FROM analyses WHERE emergency_flagged = 1"
            ).fetchone()[0]

        recent_items = self.list_analyses(limit=5)
        return {
            "total_analyses": total,
            "reports_generated": total,
            "recent_7_days": recent_7d,
            "by_modality": {"chest": chest_cnt, "fracture": fracture_cnt},
            "positive_findings": positive_cnt,
            "emergency_flagged": emergency_cnt,
            "recent_analyses": recent_items,
        }

    # ------------------------------------------------------------------ intake sessions
    def get_intake_session(self, session_id: str) -> tuple[PatientContext | None, set[str], list[dict[str, Any]]]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT patient_context_json, asked_fields_json, messages_json FROM intake_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if row is None:
            return None, set(), []
        ctx = PatientContext.model_validate_json(row["patient_context_json"])
        asked = set(json.loads(row["asked_fields_json"]))
        messages = json.loads(row["messages_json"])
        return ctx, asked, messages

    def save_intake_session(
        self,
        session_id: str,
        patient_context: PatientContext,
        asked_fields: set[str],
        messages: list[dict[str, Any]],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO intake_sessions (
                    session_id, updated_at, patient_context_json, asked_fields_json, messages_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    now,
                    patient_context.model_dump_json(),
                    json.dumps(sorted(asked_fields)),
                    json.dumps(messages, ensure_ascii=False),
                ),
            )
            conn.commit()

    def delete_intake_session(self, session_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM intake_sessions WHERE session_id = ?", (session_id,))
            conn.commit()
