"""Run management shared by the workbench and external clients."""

from __future__ import annotations

import logging
import re
import threading
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from backend.runtime_state import background_tasks, runtime_state
from backend.services.agent_pipeline import (
    recover_agent_pipeline_result,
    run_agent_pipeline,
)
from backend.storage.training_datasets import load_training_dataset
from core.automl.automl_optimizer import OptimizationCancelled
from core.automl.problem_spec import ProblemSpecError


logger = logging.getLogger(__name__)
RUN_NAMESPACE = "agent_runs"
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_RUN_ID = re.compile(r"[a-f0-9]{32}")
_IDEMPOTENCY_NAMESPACE = uuid.UUID("763f4894-abb9-46bb-9dcf-ee62b8ea1deb")
_lock = threading.RLock()
_cancel_events: dict[str, threading.Event] = {}


@dataclass(frozen=True)
class RunOptions:
    dataset_id: str
    target_col: str
    problem_type: str
    n_trials: int
    cv_folds: int


class IdempotencyConflict(ValueError):
    """An existing submission used the same idempotency key with other options."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _get_record(run_id: str) -> dict[str, Any]:
    if not _RUN_ID.fullmatch(run_id):
        raise ValueError("无效的 run_id")
    record = runtime_state.get(RUN_NAMESPACE, run_id)
    if record is None:
        raise KeyError(run_id)
    return record


def _snapshot(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if key != "events"}


def get_run(run_id: str) -> dict[str, Any]:
    return _snapshot(_get_record(run_id))


def get_run_events(run_id: str, cursor: int) -> tuple[list[dict[str, Any]], str]:
    record = _get_record(run_id)
    return record["events"][cursor:], record["status"]


def _append(
    record: dict[str, Any], *, stage: str, status: str, message: str, **data: Any
) -> None:
    """Commit a status snapshot and its matching event in one SQLite write."""
    seq = record["last_seq"] + 1
    timestamp = _now()
    record.update(stage=stage, last_seq=seq, updated_at=timestamp)
    record["events"].append(
        {
            **data,
            "seq": seq,
            "run_id": record["run_id"],
            "stage": stage,
            "status": status,
            "message": message,
            "timestamp": timestamp,
        }
    )
    runtime_state.put(RUN_NAMESPACE, record["run_id"], record)


def start_run(
    options: RunOptions, idempotency_key: uuid.UUID | None = None
) -> dict[str, Any]:
    run_id = (
        uuid.uuid4().hex
        if idempotency_key is None
        else uuid.uuid5(_IDEMPOTENCY_NAMESPACE, idempotency_key.hex).hex
    )
    fields = asdict(options)

    def existing_submission() -> dict[str, Any] | None:
        if idempotency_key is None:
            return None
        record = runtime_state.get(RUN_NAMESPACE, run_id)
        if record is not None and any(
            record[key] != value for key, value in fields.items()
        ):
            raise IdempotencyConflict("这个 Idempotency-Key 已用于其他建模参数")
        return record

    with _lock:
        existing = existing_submission()
        if existing is not None:
            return _snapshot(existing)

    try:
        stored = load_training_dataset(runtime_state, options.dataset_id)
    except FileNotFoundError:
        stored = None
    if stored is None:
        raise KeyError(options.dataset_id)
    _, frame = stored
    if options.target_col not in frame.columns:
        raise ProblemSpecError(
            "unknown_target", "target_col", "目标列不在已上传的数据集中"
        )

    with _lock:
        existing = existing_submission()
        if existing is not None:
            return _snapshot(existing)
        record = {
            **fields,
            "run_id": run_id,
            "status": "queued",
            "last_seq": 0,
            "created_at": _now(),
            "error": None,
            "result": None,
            "cancel_requested": False,
            "events": [],
        }
        cancel_event = threading.Event()
        _append(record, stage="data", status="queued", message="建模任务已排队")
        _cancel_events[run_id] = cancel_event
        try:
            background_tasks.submit(
                f"agent-run-{run_id}", _execute, run_id, frame, cancel_event
            )
        except Exception:
            _cancel_events.pop(run_id, None)
            runtime_state.delete(RUN_NAMESPACE, run_id)
            raise
        return _snapshot(record)


def _finish(
    record: dict[str, Any],
    status: str,
    message: str,
    *,
    result: dict[str, Any] | None = None,
) -> None:
    record.update(
        status=status, result=result, error=message if status == "failed" else None
    )
    stage = "evaluation" if status == "completed" else record["stage"]
    _append(record, stage=stage, status=status, message=message, terminal=True)


def _execute(run_id: str, frame: pd.DataFrame, cancel_event: threading.Event) -> None:
    def emit(event: dict[str, Any]) -> None:
        with _lock:
            record = _get_record(run_id)
            if record["status"] == "running" and not record["cancel_requested"]:
                _append(record, **event)

    try:
        with _lock:
            record = _get_record(run_id)
            if record["status"] == "cancelled":
                return
            record["status"] = "running"
            _append(record, stage="data", status="running", message="开始执行建模任务")
        result = run_agent_pipeline(
            frame=frame,
            dataset_id=record["dataset_id"],
            run_id=run_id,
            target_col=record["target_col"],
            problem_type=record["problem_type"],
            n_trials=record["n_trials"],
            cv_folds=record["cv_folds"],
            emit=emit,
            cancel_event=cancel_event,
        )
    except OptimizationCancelled:
        with _lock:
            _finish(_get_record(run_id), "cancelled", "建模任务已取消")
    except ProblemSpecError as exc:
        with _lock:
            _finish(_get_record(run_id), "failed", exc.message)
    except Exception:
        logger.exception("Agent 建模任务失败 run_id=%s", run_id)
        with _lock:
            _finish(
                _get_record(run_id),
                "failed",
                "建模失败，请检查数据集、目标列和训练参数",
            )
    else:
        with _lock:
            _finish(
                _get_record(run_id),
                "completed",
                "训练与留出集评估已完成",
                result=result,
            )
    finally:
        with _lock:
            _cancel_events.pop(run_id, None)


def cancel_run(run_id: str) -> dict[str, Any]:
    with _lock:
        record = _get_record(run_id)
        if record["status"] in TERMINAL_STATUSES or record["cancel_requested"]:
            return _snapshot(record)
        record["cancel_requested"] = True
        if record["status"] == "queued":
            _finish(record, "cancelled", "建模任务已取消")
        else:
            _append(
                record,
                stage=record["stage"],
                status="cancelling",
                message="已请求取消建模任务",
            )
        signal = _cancel_events.get(run_id)
        if signal is not None:
            signal.set()
        return _snapshot(record)


def recover_interrupted_agent_runs() -> int:
    """Reconcile committed results and terminate interrupted local runs at startup."""
    count = 0
    with _lock:
        for record in runtime_state.list(RUN_NAMESPACE):
            run_id = record["run_id"]
            if record["status"] in TERMINAL_STATUSES or run_id in _cancel_events:
                continue
            result = (
                recover_agent_pipeline_result(run_id)
                if record["status"] == "running"
                else None
            )
            if result is not None:
                _finish(record, "completed", "已恢复训练与评估结果", result=result)
            elif record["cancel_requested"]:
                _finish(record, "cancelled", "建模任务已取消")
            else:
                _finish(record, "failed", "服务重启中断了建模任务，请重新提交")
            count += 1
    return count
