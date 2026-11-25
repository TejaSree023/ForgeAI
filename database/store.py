import json
import sqlite3
from pathlib import Path
from typing import Any

from core.config import get_settings


class RunStore:
    def __init__(self, db_path: str | None = None) -> None:
        self.db_path = db_path or get_settings().forgeai_db_path
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    project_name TEXT NOT NULL,
                    brief TEXT NOT NULL,
                    status TEXT NOT NULL,
                    requirements_json TEXT,
                    agent_json TEXT,
                    evaluations_json TEXT,
                    report_json TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    def save_run(
        self,
        run_id: str,
        project_name: str,
        brief: str,
        status: str,
        requirements: dict[str, Any] | None = None,
        agent: dict[str, Any] | None = None,
        evaluations: dict[str, Any] | None = None,
        report: dict[str, Any] | None = None,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, project_name, brief, status, requirements_json,
                    agent_json, evaluations_json, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    requirements_json=excluded.requirements_json,
                    agent_json=excluded.agent_json,
                    evaluations_json=excluded.evaluations_json,
                    report_json=excluded.report_json
                """,
                (
                    run_id,
                    project_name,
                    brief,
                    status,
                    json.dumps(requirements) if requirements else None,
                    json.dumps(agent) if agent else None,
                    json.dumps(evaluations) if evaluations else None,
                    json.dumps(report) if report else None,
                ),
            )

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]
