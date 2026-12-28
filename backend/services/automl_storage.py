"""AutoML history queries and file integrity. Runtime objects stay out of history reads."""

from __future__ import annotations

import json
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from backend.runtime_state import RuntimeStateStore
from backend.services.manual_training_results import (
    file_signature as file_signature,
    file_status,
    publish_model as publish_model,
    write_report as write_report,
)
from backend.services.manual_training_submissions import claim_submission as claim_submission

SUBMISSION_ID = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
RESULT_CACHE_SIZE = 3
HISTORY_CACHE_SIZE = 32
DETAILS_NAMESPACE = "automl_experiment_details"


class ExperimentDetails(BaseModel):
    """Editable labels live separately from the immutable training record."""
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field("", max_length=100)
    notes: str = Field("", max_length=2000)
    favorite: bool = False


def experiment_details(store: RuntimeStateStore, job_id: str) -> dict:
    return store.get(DETAILS_NAMESPACE, job_id) or ExperimentDetails().model_dump()


def readable(path: Path, signature: dict | None) -> bool:
    # Older versions did not record checksums. Never downgrade a signed file to a legacy read.
    state = file_status(path, signature)
    return state == "available" or (state == "unknown" and not signature)


def validate_report(report: Any, job_id: str) -> None:
    if (
        not isinstance(report, dict)
        or report.get("job_id") != job_id
        or not isinstance(report.get("metrics"), dict)
        or not isinstance(report.get("best_model"), str)
    ):
        raise ValueError("AutoML 报告与任务不匹配或内容不完整")


def read_report(path: Path, job_id: str) -> dict:
    with path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    validate_report(report, job_id)
    if "_artifact" in report:
        raise ValueError("独立报告不能包含模型对象")
    return report


def model_path(directory: Path, root: Path, job_id: str) -> tuple[Path, str]:
    root = root.resolve()
    directory = directory.resolve()
    destination = directory / f"automl_{job_id}.joblib"
    if destination.parent != directory or not directory.is_relative_to(root) or destination.is_symlink():
        raise ValueError("模型保存路径无效")
    return destination, str(destination.relative_to(root))


def availability(job: Any, blob: Path, directory: Path, root: Path) -> dict:
    signatures = job.signatures
    result = file_status(blob, signatures.get("result"))
    report = file_status(blob.with_suffix(".json"), signatures["report"]) if "report" in signatures else "unknown"
    model = "unsaved"
    if job.artifact_path:
        try:
            path, relative = model_path(directory, root, job.job_id)
            model = file_status(path, signatures.get("model")) if relative == job.artifact_path else "damaged"
        except (OSError, ValueError, RuntimeError):
            model = "damaged"
    return {
        "result_status": result,
        "report_status": report,
        "model_status": model,
        "can_save_model": result == "available" or (result == "unknown" and not signatures.get("result")),
        "artifact_path": job.artifact_path if model in {"available", "unknown"} else None,
    }


def experiments(
    store: RuntimeStateStore, namespace: str, status: str, query: str, limit: int, offset: int, *,
    best_model: str = "", created_from: str = "", created_to: str = "",
    dataset_fingerprint: str = "", favorite: bool = False,
) -> tuple[list[tuple[dict, dict]], int]:
    """Filter the joined metadata in one read snapshot, then page over matching runs."""
    where = ["j.namespace = ?"]
    args = [DETAILS_NAMESPACE, namespace]
    for key, value in (
        ("status", status if status != "all" else ""), ("best_model", best_model),
        ("decision_summary.dataset_fingerprint", dataset_fingerprint),
    ):
        if value:
            where.append(f"json_extract(j.payload, '$.{key}') = ?")
            args.append(value)
    for op, day in ((">=", created_from), ("<=", created_to)):
        if day:
            where.append(f"substr(json_extract(j.payload, '$.created_at'), 1, 10) {op} ?")
            args.append(day)
    if favorite:
        where.append("json_extract(d.payload, '$.favorite') = 1")
    if query:
        fields = (
            "job_id", "target_col", "optimization_metric", "best_model", "problem_spec.resolved_type",
            "decision_summary.filename", "decision_summary.source_label", "decision_summary.dataset_id",
            "decision_summary.business_context",
        )
        # Field names are fixed. User searches are literal, including % and _.
        conditions = [f"instr(lower(json_extract(j.payload, '$.{key}')), lower(?)) > 0" for key in fields]
        conditions += [f"instr(lower(json_extract(d.payload, '$.{key}')), lower(?)) > 0" for key in ("name", "notes")]
        where.append("(" + " OR ".join(conditions) + ")")
        args.extend([query] * len(conditions))
    clause = (
        " FROM runtime_state j LEFT JOIN runtime_state d ON d.namespace = ? AND d.entity_id = j.entity_id WHERE "
        + " AND ".join(where)
    )
    with closing(sqlite3.connect(store.db_path, timeout=10)) as connection:
        connection.execute("BEGIN")
        total = connection.execute("SELECT count(*)" + clause, args).fetchone()[0]
        rows = connection.execute(
            "SELECT j.payload, d.payload" + clause
            + " ORDER BY json_extract(j.payload, '$.created_at') DESC, j.rowid DESC LIMIT ? OFFSET ?",
            [*args, limit, offset],
        )
        return [
            (json.loads(payload), json.loads(details) if details else ExperimentDetails().model_dump())
            for payload, details in rows
        ], total
