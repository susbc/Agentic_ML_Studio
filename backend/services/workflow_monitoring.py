"""工作流监控只使用同一次已提交运行的原始训练输入。"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

import pandas as pd

from backend.runtime_state import RuntimeStateStore
from backend.storage.training_datasets import load_training_dataset
from backend.storage.workflow_artifacts import (
    artifact_transaction_lock,
    committed_completed_state,
    workflow_state_path,
    write_json_atomic,
)
from core.llm.agent_schemas import FeatureStrategy
from model_code.mlops_monitor import DataDriftMonitor

logger = logging.getLogger(__name__)
PREFIX = "workflow:model_"
LEGACY = "legacy"
TASK_ID_PATTERN = re.compile(r"task_(?:[a-f0-9]{8}|[a-f0-9]{32})")
# 注册表还会发现使用旧名称的模型。只扩展监控查找范围，训练 API 仍要求规范任务 ID。
_SAVED_TASK = re.compile(r"task_[A-Za-z0-9_.-]{1,108}")
_RUN = re.compile(r"[A-Za-z0-9_-]{1,64}")


def model_id(task_id: str) -> str:
    return f"{PREFIX}{task_id}"


def _committed_state(saved_dir: Path, identity: str) -> dict[str, Any] | None:
    task_id = identity.removeprefix(PREFIX)
    if not identity.startswith(PREFIX) or not _SAVED_TASK.fullmatch(task_id):
        return None
    try:
        # 重跑期间仍可预测已提交的上一个模型，不能采用处于 running 状态的新 run_id。
        path = workflow_state_path(saved_dir.parent, task_id)
        state = json.loads(path.read_text(encoding="utf-8"))
        committed = (
            committed_completed_state(state) if isinstance(state, dict) else None
        )
    except (OSError, ValueError):
        return None
    if (
        committed
        and committed.get("task_id", task_id) == task_id
        and _RUN.fullmatch(committed["run_id"])
    ):
        return committed
    return None


def current_run_id(saved_dir: Path, identity: str) -> str | None:
    if not identity.startswith(PREFIX) or not _SAVED_TASK.fullmatch(
        identity.removeprefix(PREFIX)
    ):
        return None
    state = _committed_state(saved_dir, identity)
    return state["run_id"] if state else LEGACY


def input_columns(features: pd.DataFrame, strategy: FeatureStrategy) -> list[str]:
    dropped = {action.column for action in strategy.actions if action.action == "drop"}
    return [col for col in features.columns if col not in dropped]


def baseline_path(saved_dir: Path, identity: str, run_id: str) -> Path:
    task_id = identity.removeprefix(PREFIX)
    if (
        not identity.startswith(PREFIX)
        or not _SAVED_TASK.fullmatch(task_id)
        or not _RUN.fullmatch(run_id)
    ):
        raise ValueError("工作流标识无效")
    return saved_dir / f"baseline_workflow_model_{task_id}_{run_id}.json"


def publish_baseline(
    saved_dir: Path, identity: str, run_id: str, train: pd.DataFrame, columns: list[str]
) -> Path | None:
    """先提交模型，再独立发布同版本基线。失败保留模型，由巡检尝试回填。"""
    try:
        if not columns or not set(columns).issubset(train.columns):
            raise ValueError("工作流输入特征不可用")
        baseline = DataDriftMonitor().extract_baseline(train, features=columns)
        path = baseline_path(saved_dir, identity, run_id)
        with artifact_transaction_lock:
            if current_run_id(saved_dir, identity) != run_id:
                return None
            write_json_atomic(path, baseline)
        return path
    except Exception as exc:
        logger.warning(
            "工作流基线写入失败 model=%s error=%s", identity, type(exc).__name__
        )
        return None


def backfill(saved_dir: Path, identity: str, store: RuntimeStateStore) -> Path | None:
    """只有分区与已提交运行的指纹相符，才能回填。旧的变换后基线不可复用。"""
    from backend.services.workflow_training import (
        _build_workflow_partition,
        _validate_workflow_partition,
    )

    state = _committed_state(saved_dir, identity)
    if not state:
        return None
    task_id = identity.removeprefix(PREFIX)
    result = state.get("agent_pipeline_result")
    if result is not None and (
        not isinstance(result, dict) or result.get("model_id") != identity
    ):
        return None
    metadata = result or state
    provenance = metadata.get("data_provenance") or {}
    if (
        not isinstance(provenance, dict)
        or not provenance.get("partition_id")
        or not provenance.get("dataset_fingerprint")
    ):
        return None
    try:
        target = metadata["target_col"]
        if result:
            stored = load_training_dataset(store, result["dataset_id"])
            if stored is None:
                return None
            _, frame = stored
            partition = _build_workflow_partition(
                frame, target, result["problem_spec"]["requested_type"]
            )
            columns = input_columns(
                frame.drop(columns=[target]),
                FeatureStrategy.model_validate(result["feature_strategy"]),
            )
        else:
            directory = workflow_state_path(saved_dir.parent, task_id).parent
            frame = pd.read_parquet(directory / "raw_data.parquet")
            partition = json.loads(
                (directory / "workflow_partition.json").read_text(encoding="utf-8")
            )
            columns = state["input_columns"]
        if (
            not isinstance(columns, list)
            or partition["provenance_id"] != provenance["partition_id"]
            or partition["dataset_fingerprint"] != provenance["dataset_fingerprint"]
            or target in columns
        ):
            return None
        train, _ = _validate_workflow_partition(partition, frame, target)
        return publish_baseline(
            saved_dir, identity, state["run_id"], frame.iloc[train], columns
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        logger.warning(
            "工作流基线来源不可用 model=%s error=%s", identity, type(exc).__name__
        )
        return None
