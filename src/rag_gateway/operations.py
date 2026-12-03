import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import Any
from uuid import uuid4

from rag_gateway.config import DEFAULT_PIPELINE_ID


class OperationsStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS document_loader_jobs (
                    job_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS model_usage (
                    event_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    request_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    operation TEXT NOT NULL,
                    model TEXT NOT NULL,
                    outcome TEXT NOT NULL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    total_tokens INTEGER,
                    estimated_cost_usd REAL,
                    pricing_json TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_model_usage_tenant_model "
                "ON model_usage(tenant_id, provider, operation, model)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS retrieval_evaluations (
                    run_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    top_k INTEGER NOT NULL,
                    result_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    case_count INTEGER NOT NULL DEFAULT 0,
                    dataset_hash TEXT NOT NULL DEFAULT '',
                    rerank_enabled INTEGER,
                    hybrid_enabled INTEGER,
                    run_name TEXT NOT NULL DEFAULT '',
                    pipeline TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
            evaluation_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(retrieval_evaluations)")
            }
            if "metrics_json" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE retrieval_evaluations "
                    "ADD COLUMN metrics_json TEXT NOT NULL DEFAULT '{}'"
                )
            if "case_count" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE retrieval_evaluations "
                    "ADD COLUMN case_count INTEGER NOT NULL DEFAULT 0"
                )
            if "dataset_hash" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE retrieval_evaluations "
                    "ADD COLUMN dataset_hash TEXT NOT NULL DEFAULT ''"
                )
            if "rerank_enabled" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE retrieval_evaluations ADD COLUMN rerank_enabled INTEGER"
                )
            if "hybrid_enabled" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE retrieval_evaluations ADD COLUMN hybrid_enabled INTEGER"
                )
            if "run_name" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE retrieval_evaluations "
                    "ADD COLUMN run_name TEXT NOT NULL DEFAULT ''"
                )
            if "pipeline" not in evaluation_columns:
                connection.execute(
                    "ALTER TABLE retrieval_evaluations "
                    "ADD COLUMN pipeline TEXT NOT NULL DEFAULT ''"
                )
            evaluations_missing_hash = connection.execute(
                "SELECT run_id, result_json FROM retrieval_evaluations WHERE dataset_hash = ''"
            ).fetchall()
            for row in evaluations_missing_hash:
                evaluation = json.loads(row["result_json"])
                connection.execute(
                    "UPDATE retrieval_evaluations SET dataset_hash = ? WHERE run_id = ?",
                    (_evaluation_dataset_hash(evaluation), row["run_id"]),
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_loader_jobs_tenant_created "
                "ON document_loader_jobs(tenant_id, created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_evaluations_tenant_created "
                "ON retrieval_evaluations(tenant_id, created_at DESC)"
            )
            interrupted_jobs = connection.execute(
                """
                SELECT job_id, data_json FROM document_loader_jobs
                WHERE status NOT IN (
                    'completed', 'completed_with_errors', 'failed', 'interrupted', 'cancelled'
                )
                """
            ).fetchall()
            for row in interrupted_jobs:
                job = json.loads(row["data_json"])
                job["status"] = "interrupted"
                job["events"].append(
                    {
                        "stage": "interrupted",
                        "message": "Gateway stopped before this job completed",
                    }
                )
                connection.execute(
                    "UPDATE document_loader_jobs SET status = ?, data_json = ?, updated_at = ? "
                    "WHERE job_id = ?",
                    ("interrupted", json.dumps(job, ensure_ascii=False), _now(), row["job_id"]),
                )
        path.chmod(0o600)

    @contextmanager
    def _connect(self) -> Generator[sqlite3.Connection, None, None]:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def save_job(self, job: dict[str, Any]) -> None:
        now = _now()
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO document_loader_jobs
                    (job_id, tenant_id, status, data_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    tenant_id = excluded.tenant_id,
                    status = excluded.status,
                    data_json = excluded.data_json,
                    updated_at = excluded.updated_at
                """,
                (
                    job["job_id"],
                    job["tenant_id"],
                    job["status"],
                    json.dumps(job, ensure_ascii=False),
                    job.get("created_at", now),
                    now,
                ),
            )

    def save_model_usage(self, event: dict[str, Any]) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO model_usage (
                    event_id, created_at, request_id, trace_id, tenant_id, provider,
                    operation, model, outcome, input_tokens, output_tokens, total_tokens,
                    estimated_cost_usd, pricing_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uuid4().hex, _now(), event["request_id"], event["trace_id"],
                    event["tenant_id"], event["provider"], event["operation"],
                    event["model"], event["outcome"], event["input_tokens"],
                    event["output_tokens"], event["total_tokens"], event["estimated_cost_usd"],
                    json.dumps(event["pricing"], separators=(",", ":")),
                ),
            )

    def model_usage_summary(self, tenant_id: str | None = None) -> list[dict[str, Any]]:
        where = "" if tenant_id is None else "WHERE tenant_id = ?"
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT tenant_id, provider, operation, model, COUNT(*) AS calls,
                       SUM(CASE WHEN outcome != 'success' THEN 1 ELSE 0 END) AS failed_calls,
                       SUM(input_tokens) AS input_tokens,
                       SUM(output_tokens) AS output_tokens,
                       SUM(total_tokens) AS total_tokens,
                       SUM(estimated_cost_usd) AS estimated_cost_usd,
                       SUM(CASE WHEN total_tokens IS NULL THEN 1 ELSE 0 END) AS missing_usage_calls,
                       SUM(CASE WHEN estimated_cost_usd IS NULL THEN 1 ELSE 0 END) AS unpriced_calls
                FROM model_usage {where}
                GROUP BY tenant_id, provider, operation, model
                ORDER BY tenant_id, provider, operation, model
                """,
                () if tenant_id is None else (tenant_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_job(
        self, job_id: str, allowed_tenants: list[str] | None = None
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT data_json, tenant_id FROM document_loader_jobs WHERE job_id = ?",
                (job_id,),
            ).fetchone()
        if row is None or (
            allowed_tenants is not None and row["tenant_id"] not in allowed_tenants
        ):
            return None
        return json.loads(row["data_json"])

    def list_jobs(
        self, allowed_tenants: list[str] | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        with self._connect() as connection:
            if allowed_tenants is None:
                rows = connection.execute(
                    "SELECT data_json FROM document_loader_jobs "
                    "ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            elif not allowed_tenants:
                return []
            else:
                placeholders = ",".join("?" for _ in allowed_tenants)
                rows = connection.execute(
                    "SELECT data_json FROM document_loader_jobs "
                    f"WHERE tenant_id IN ({placeholders}) ORDER BY created_at DESC LIMIT ?",
                    (*allowed_tenants, limit),
                ).fetchall()
        jobs = [json.loads(row["data_json"]) for row in rows]
        summary_fields = (
            "job_id",
            "tenant_id",
            "status",
            "created_at",
            "discovered",
            "eligible",
            "skipped",
            "unchanged",
            "processed",
            "succeeded",
            "failed",
            "deleted_missing_documents",
            "folder_sync_root",
            "retryable",
        )
        return [
            {
                **{key: job[key] for key in summary_fields if key in job},
                "pipeline": job.get("pipeline") or DEFAULT_PIPELINE_ID,
                "retryable": job.get("status") in {"completed_with_errors", "failed"}
                and bool(job.get("failed"))
                and job.get("directory") != "browser upload",
            }
            for job in jobs
        ]

    def clear_completed_jobs(self, allowed_tenants: list[str] | None = None) -> int:
        terminal_statuses = ("completed", "completed_with_errors", "failed", "interrupted", "cancelled")
        status_placeholders = ",".join("?" for _ in terminal_statuses)
        with self._connect() as connection:
            if allowed_tenants is None:
                cursor = connection.execute(
                    "DELETE FROM document_loader_jobs "
                    f"WHERE status IN ({status_placeholders})",
                    terminal_statuses,
                )
            elif not allowed_tenants:
                return 0
            else:
                tenant_placeholders = ",".join("?" for _ in allowed_tenants)
                cursor = connection.execute(
                    "DELETE FROM document_loader_jobs "
                    f"WHERE status IN ({status_placeholders}) "
                    f"AND tenant_id IN ({tenant_placeholders})",
                    (*terminal_statuses, *allowed_tenants),
                )
        return cursor.rowcount

    def save_evaluation(self, result: dict[str, Any]) -> str:
        run_id = uuid4().hex
        created_at = _now()
        dataset_hash = _evaluation_dataset_hash(result)
        rerank_enabled = result.get("rerank_enabled")
        hybrid_enabled = result.get("hybrid_enabled")
        run_name = result.get("run_name") or _evaluation_run_name(
            result["tenant_id"], rerank_enabled, hybrid_enabled
        )
        saved = {
            **result,
            "run_id": run_id,
            "created_at": created_at,
            "dataset_id": dataset_hash,
            "rerank_enabled": rerank_enabled,
            "hybrid_enabled": hybrid_enabled,
            "run_name": run_name,
            "pipeline": result.get("pipeline") or DEFAULT_PIPELINE_ID,
        }
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO retrieval_evaluations
                    (run_id, tenant_id, top_k, result_json, metrics_json, case_count,
                     dataset_hash, rerank_enabled, hybrid_enabled, run_name, pipeline, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    result["tenant_id"],
                    result["top_k"],
                    json.dumps(saved, ensure_ascii=False),
                    json.dumps(result["metrics"], separators=(",", ":")),
                    len(result["cases"]),
                    dataset_hash,
                    None if rerank_enabled is None else int(rerank_enabled),
                    None if hybrid_enabled is None else int(hybrid_enabled),
                    run_name,
                    saved["pipeline"],
                    created_at,
                ),
            )
        return run_id

    def list_evaluations(
        self,
        allowed_tenants: list[str] | None = None,
        tenant_id: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            parameters.append(tenant_id)
        if allowed_tenants is not None:
            if not allowed_tenants:
                return []
            placeholders = ",".join("?" for _ in allowed_tenants)
            clauses.append(f"tenant_id IN ({placeholders})")
            parameters.extend(allowed_tenants)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT run_id, tenant_id, top_k, metrics_json, case_count, dataset_hash, "
                "rerank_enabled, hybrid_enabled, run_name, pipeline, created_at "
                "FROM retrieval_evaluations "
                f"{where} ORDER BY created_at DESC LIMIT ?",
                (*parameters, limit),
            ).fetchall()
        return [
            {
                "run_id": row["run_id"],
                "tenant_id": row["tenant_id"],
                "top_k": row["top_k"],
                "metrics": json.loads(row["metrics_json"]),
                "case_count": row["case_count"],
                "dataset_id": row["dataset_hash"],
                "rerank_enabled": (
                    bool(row["rerank_enabled"]) if row["rerank_enabled"] is not None else None
                ),
                "hybrid_enabled": (
                    bool(row["hybrid_enabled"]) if row["hybrid_enabled"] is not None else None
                ),
                "run_name": row["run_name"] or _evaluation_run_name(
                    row["tenant_id"], row["rerank_enabled"], row["hybrid_enabled"]
                ),
                "pipeline": row["pipeline"] or DEFAULT_PIPELINE_ID,
                "created_at": row["created_at"],
            }
            for row in rows
        ]

    def get_evaluation(
        self, run_id: str, allowed_tenants: list[str] | None = None
    ) -> dict[str, Any] | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT result_json, tenant_id, dataset_hash "
                "FROM retrieval_evaluations WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None or (
            allowed_tenants is not None and row["tenant_id"] not in allowed_tenants
        ):
            return None
        result = json.loads(row["result_json"])
        if "dataset_id" not in result:
            result["dataset_id"] = row["dataset_hash"] or _evaluation_dataset_hash(result)
        result.setdefault("rerank_enabled", None)
        result.setdefault("hybrid_enabled", None)
        result.setdefault("pipeline", DEFAULT_PIPELINE_ID)
        result.setdefault(
            "run_name",
            _evaluation_run_name(
                result["tenant_id"], result["rerank_enabled"], result["hybrid_enabled"]
            ),
        )
        return result


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _evaluation_run_name(
    tenant_id: str,
    rerank_enabled: bool | None,
    hybrid_enabled: bool | None,
) -> str:
    rerank = "unknown" if rerank_enabled is None else "on" if rerank_enabled else "off"
    hybrid = "unknown" if hybrid_enabled is None else "on" if hybrid_enabled else "off"
    return f"tenant={tenant_id} | rerank={rerank} | hybrid={hybrid}"


def _evaluation_dataset_hash(result: dict[str, Any]) -> str:
    if result.get("answer_quality"):
        dataset = sorted(
            (case["query"], sorted(case["expected_document_ids"]), case["expected_answer"])
            for case in result["cases"]
        )
    else:
        dataset = sorted(
            (case["query"], sorted(case["expected_document_ids"]))
            for case in result["cases"]
        )
    serialized = json.dumps(dataset, ensure_ascii=False, separators=(",", ":"))
    return sha256(serialized.encode("utf-8")).hexdigest()
