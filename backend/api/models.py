"""Unified model registry API for saved training artifacts."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import os
import re
import sqlite3
import stat
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Iterable, List

import joblib
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from core.automl.problem_spec import ProblemType

from ._common import validate_entity_id
from backend.services.datasets import (
    feature_importance_rows,
    parse_artifact_problem_metadata,
    predict_with_artifact,
    resolve_artifact_problem_type,
)
from backend.services.manual_training_results import is_candidate_path, model_source
from backend.services.mlops_monitoring import append_predictions, baseline_path
from backend.storage.workflow_artifacts import (
    ABSENT_ARTIFACT,
    INVALID_ARTIFACT,
    ArtifactIdentity,
    artifact_identity,
    artifact_transaction_lock,
    reconcile_workflow_artifact,
    workflow_artifact_candidates,
)

from core.paths import ARTIFACT_ROOT as PROJECT_ROOT

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/models", tags=["Model Registry"])

MODEL_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.:-]{1,128}$")


class ModelPredictionRequest(BaseModel):
    features: Dict[str, Any] = Field(default_factory=dict)


class ModelBatchPredictionRequest(BaseModel):
    rows: List[Dict[str, Any]] = Field(default_factory=list, max_length=1000)


def validate_model_id(model_id: str) -> str:
    return validate_entity_id(model_id, "model_id", MODEL_ID_PATTERN)


def _safe_path(path: Path) -> Path:
    # 不能通过项目内的别名绕过发布保护，也不能把别名解析成待删除的真实模型。
    resolved = path.parent.resolve() / path.name
    root = PROJECT_ROOT.resolve()
    if root not in resolved.parents or path.name == "..":
        raise HTTPException(status_code=400, detail="模型路径不在项目目录内")
    if resolved.is_symlink():
        raise HTTPException(status_code=400, detail="模型文件不能使用符号链接")
    return resolved


def _metric_values(values: dict) -> dict:
    """Undefined scores in one artifact must not break the entire JSON inventory."""
    return {
        key: None if isinstance(value, float) and not math.isfinite(value) else value
        for key, value in values.items()
        if isinstance(key, str) and (isinstance(value, (int, float, str, bool)) or value is None)
    }


def _registry_metadata(artifact: Any) -> Dict[str, Any]:
    """Extract only the fields needed to render a registry record.

    Only schema-v3 artifacts expose their resolved problem semantics.  Older
    artifacts intentionally remain classification-compatible at prediction
    time, but are marked as legacy instead of assigning them new metadata.
    """
    metadata: Dict[str, Any] = {
        "metrics": {},
        "metrics_evaluation": None,
        "optimization_metric": None,
        "best_metric": None,
        "problem_type": None,
        "problem_spec": None,
        "legacy": True,
        "metadata_error": None,
    }
    if not isinstance(artifact, dict):
        return metadata

    metadata["has_retrain_config"] = isinstance(artifact.get("retrain_config"), dict)
    metrics = artifact.get("metrics") or {}
    if isinstance(metrics, dict):
        metadata["metrics"] = _metric_values(metrics)
    else:
        best_value = artifact.get("best_value")
        if isinstance(best_value, (int, float)):
            metadata["metrics"] = _metric_values({"best_value": best_value})

    metrics_evaluation = artifact.get("metrics_evaluation")
    if isinstance(metrics_evaluation, dict):
        metadata["metrics_evaluation"] = _metric_values(metrics_evaluation)

    try:
        problem_metadata = parse_artifact_problem_metadata(artifact)
    except HTTPException as exc:
        metadata["legacy"] = False
        metadata["metadata_error"] = exc.detail
        return metadata

    metadata["legacy"] = problem_metadata is None
    if problem_metadata is None:
        return metadata

    decision_summary = artifact.get("decision_summary")
    persisted_optimization_metric = artifact.get("optimization_metric")
    if not isinstance(persisted_optimization_metric, str) and isinstance(decision_summary, dict):
        persisted_optimization_metric = decision_summary.get("optimization_metric")
    if isinstance(persisted_optimization_metric, str) and persisted_optimization_metric.strip():
        metadata["optimization_metric"] = persisted_optimization_metric.strip()

    persisted_best_metric = artifact.get("best_metric")
    if not isinstance(persisted_best_metric, str):
        persisted_best_metric = artifact.get("metric")
    if isinstance(persisted_best_metric, str) and persisted_best_metric.strip():
        metadata["best_metric"] = persisted_best_metric.strip()

    metadata["problem_spec"] = problem_metadata.problem_spec.to_dict()
    metadata["problem_type"] = problem_metadata.problem_type.value
    return metadata


# Limit concurrent cold reads of the same file without a lock per saved model.
_metadata_locks = tuple(Lock() for _ in range(16))


def _file_version(info: os.stat_result) -> tuple[int, ...]:
    # Atomic publication may preserve both file size and modification time.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@dataclass
class _MetadataEntry:
    value: tuple[dict, ArtifactIdentity] | None = None


@lru_cache(maxsize=512)
def _cached_metadata(path: Path, version: tuple[int, ...]) -> _MetadataEntry:
    """只在对应的路径锁内填充。缓存不持有文件对象或模型。"""
    return _MetadataEntry()


def _registry_snapshot(path: Path) -> tuple[dict, ArtifactIdentity, float] | None:
    with _metadata_locks[hash(path) % len(_metadata_locks)]:
        for _ in range(2):
            try:
                info = path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                return None
            if not stat.S_ISREG(info.st_mode):
                return None
            version = _file_version(info)
            entry = _cached_metadata(path, version)
            try:
                with model_source(path, info) as source:
                    if entry.value is None:
                        artifact = joblib.load(source)
                        if _file_version(path.lstat()) != version:
                            raise InterruptedError("模型在读取期间被替换")
                        entry.value = _registry_metadata(artifact), artifact_identity(artifact)
                    elif is_candidate_path(path) and _file_version(path.lstat()) != version:
                        raise InterruptedError("模型在读取期间被替换")
                    metadata, identity = entry.value
            except InterruptedError:
                # 再次提交时 FAT 上的新文件可能与旧记录有完全相同的缓存键。
                entry.value = None
                continue
            except Exception as exc:
                entry.value = None
                # A transient read failure must not poison the cache. A file
                # removed during enumeration should disappear from this list.
                if (is_candidate_path(path) and isinstance(exc, OSError)) or not path.is_file():
                    return None
                return _registry_metadata(None), INVALID_ARTIFACT, info.st_mtime
            return metadata, identity, info.st_mtime
    # Publication is still in progress. Pick it up on the next poll.
    return None


def _registry_identity(path: Path) -> ArtifactIdentity:
    _safe_path(path)
    snapshot = _registry_snapshot(path)
    return snapshot[1] if snapshot else ABSENT_ARTIFACT


def _record(path: Path, source: str, prefix: str, *, task_id: str | None = None) -> Dict[str, Any] | None:
    try:
        artifact_path = str(_safe_path(path).relative_to(PROJECT_ROOT.resolve()))
        if task_id is not None and not reconcile_workflow_artifact(
            PROJECT_ROOT, task_id, identity_reader=_registry_identity
        ):
            return None
        snapshot = _registry_snapshot(path)
    except (HTTPException, OSError, RuntimeError) as exc:
        # Isolate inaccessible files and broken links during inventory scans.
        logger.warning("忽略无法访问的模型 file=%s error=%s", path.name, type(exc).__name__)
        return None
    if not snapshot:
        return None
    metadata, identity, updated_at = snapshot
    return {
        "model_id": f"{prefix}:{path.stem}",
        "source": source,
        "name": path.stem,
        "artifact_path": artifact_path,
        **({"workflow_run_id": identity.run_id} if task_id is not None else {}),
        **deepcopy(metadata),
        "updated_at": updated_at,
    }


def _iter_existing(patterns: Iterable[tuple[Path, str, str, str]]) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for directory, glob_pattern, source, prefix in patterns:
        for path in sorted(directory.glob(glob_pattern)):
            # macOS 会在 exFAT 等卷上创建同扩展名的 AppleDouble 元数据文件。
            if path.name.startswith("._"):
                continue
            # Legacy globs overlap. A batch consumes the sample window once per model.
            key = prefix, path.stem
            if key in seen:
                continue
            seen.add(key)
            if record := _record(path, source, prefix):
                records.append(record)
    return sorted(records, key=lambda item: item["updated_at"], reverse=True)


def list_model_records() -> List[Dict[str, Any]]:
    records = _iter_existing(
        [
            (PROJECT_ROOT / "saved" / "automl", "*.joblib", "automl", "automl"),
            (PROJECT_ROOT / "saved" / "manual_training", "*.joblib", "manual_training", "manual"),
            (PROJECT_ROOT / "model_code" / "saved", "model_*.joblib", "legacy", "legacy"),
            (PROJECT_ROOT / "model_code" / "saved", "*_model_*.joblib", "legacy", "legacy"),
        ]
    )
    for task_id, path in workflow_artifact_candidates(PROJECT_ROOT / "saved"):
        with artifact_transaction_lock:
            if record := _record(path, "agent_workflow", "workflow", task_id=task_id):
                records.append(record)
    return sorted(records, key=lambda item: item["updated_at"], reverse=True)


def _find_record(model_id: str) -> Dict[str, Any]:
    validate_model_id(model_id)
    for record in list_model_records():
        if record["model_id"] == model_id:
            return record
    raise HTTPException(status_code=404, detail="未找到模型")


def _load_artifact(record: Dict[str, Any]) -> Dict[str, Any]:
    path = _safe_path(PROJECT_ROOT / record["artifact_path"])
    try:
        if record.get("source") == "agent_workflow":
            task_id = path.stem.removeprefix("model_")
            with artifact_transaction_lock:
                if not reconcile_workflow_artifact(PROJECT_ROOT, task_id) or not path.is_file():
                    raise HTTPException(status_code=404, detail="未找到模型")
                artifact = joblib.load(path)
        else:
            with model_source(path) as source:
                artifact = joblib.load(source)
    except InterruptedError as exc:
        raise HTTPException(status_code=409, detail="模型尚未提交或已被替换，请重新选择") from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("模型产物读取失败 model_id=%s", record.get("model_id"))
        raise HTTPException(status_code=400, detail="模型产物无法读取") from exc
    if not isinstance(artifact, dict):
        raise HTTPException(status_code=400, detail="暂不支持该 legacy 模型产物格式")
    return artifact


def _n_classes_of(artifact: Dict[str, Any]) -> int:
    """推断类别数：优先 label_encoder，其次模型 classes_，缺省按二分类。"""
    label_encoder = artifact.get("label_encoder")
    if label_encoder is not None and hasattr(label_encoder, "classes_"):
        return int(len(label_encoder.classes_))
    classes = getattr(artifact.get("model"), "classes_", None)
    if classes is not None:
        return int(len(classes))
    return 2


def _finite_values(value: Any) -> bool:
    if isinstance(value, dict):
        return all(map(_finite_values, value.values()))
    if isinstance(value, list):
        return all(map(_finite_values, value))
    return not isinstance(value, float) or math.isfinite(value)


def prediction_is_finite(row: dict) -> bool:
    return all(_finite_values(row[field]) for field in ("prediction", "encoded_prediction", "probability"))


def predict_checked(artifact: dict, features: list[dict]) -> list[dict]:
    """Validate the complete result before the all-or-nothing endpoints log any inputs."""
    if not _finite_values(features):
        raise HTTPException(400, "输入特征包含非有限数值，请检查输入范围。")
    rows = predict_with_artifact(artifact, features)
    if len(rows) != len(features):
        raise HTTPException(400, "模型返回的预测数量与输入行数不一致，请检查模型。")
    if not all(prediction_is_finite(row) for row in rows):
        raise HTTPException(400, "预测结果包含非有限数值，请检查输入范围及模型。")
    return rows


def _summarize_predictions(
    rows: List[Dict[str, Any]], n_classes: int, problem_type: ProblemType | None
) -> Dict[str, float | int | None]:
    """汇总批量预测：positive_rate 仅二分类有定义（encoded==1 占比），多分类为 None。"""
    if not rows:
        return {"count": 0, "positive_rate": None, "average_probability": None}
    if problem_type == ProblemType.REGRESSION:
        return {"count": len(rows), "positive_rate": None, "average_probability": None}
    encoded = [float(row["encoded_prediction"]) for row in rows]
    probabilities = [float(row["probability"]) for row in rows if row.get("probability") is not None]
    positive_rate = None
    if n_classes == 2:
        positive_rate = sum(1 for value in encoded if value == 1.0) / len(encoded)
    return {
        "count": len(rows),
        "positive_rate": positive_rate,
        "average_probability": (sum(probabilities) / len(probabilities)) if probabilities else None,
    }


@router.get("")
async def list_models():
    return {"models": list_model_records()}


@router.post("/{model_id:path}/predict")
async def predict_with_model(model_id: str, payload: ModelPredictionRequest):
    record = _find_record(model_id)
    artifact = _load_artifact(record)
    result = predict_checked(artifact, [payload.features])[0]
    append_predictions(record["model_id"], [payload.features], artifact=artifact)
    return {
        "model_id": record["model_id"],
        "source": record["source"],
        "input_features": payload.features,
        **result,
    }


@router.post("/{model_id:path}/batch-predict")
async def batch_predict_with_model(model_id: str, payload: ModelBatchPredictionRequest):
    if not payload.rows:
        raise HTTPException(status_code=400, detail="批量预测至少需要一行特征")
    record = _find_record(model_id)
    artifact = _load_artifact(record)
    problem_type = resolve_artifact_problem_type(artifact)
    predictions = predict_checked(artifact, payload.rows)
    rows = [
        {
            "index": index,
            "features": features,
            **prediction,
        }
        for index, (features, prediction) in enumerate(zip(payload.rows, predictions))
    ]
    summary = _summarize_predictions(rows, _n_classes_of(artifact), problem_type)
    append_predictions(record["model_id"], payload.rows, artifact=artifact)
    return {
        "model_id": record["model_id"],
        "source": record["source"],
        "summary": summary,
        "rows": rows,
    }


@router.get("/{model_id:path}/weights")
async def get_model_weights(model_id: str):
    """返回模型字段权重：树模型取 feature_importances_，线性模型取 coef_。"""
    record = _find_record(model_id)
    artifact = _load_artifact(record)
    model = artifact.get("model")
    feature_columns = artifact.get("feature_columns") or []
    if model is None or not feature_columns:
        raise HTTPException(status_code=400, detail="该模型产物不含权重信息（缺少模型对象或特征列）")
    if hasattr(model, "feature_importances_"):
        kind = "feature_importances"
    elif hasattr(model, "coef_"):
        kind = "coefficients"
    else:
        raise HTTPException(status_code=400, detail="该模型不支持导出字段权重")
    weights = feature_importance_rows(model, list(feature_columns), top_n=100)
    return {"model_id": record["model_id"], "kind": kind, "weights": weights}


def _delete_candidate(path: Path) -> None:
    """等待队列核实期间，文件可能已被替换或原地改写。"""
    from backend.services import mlops_retrains

    def identity():
        info = path.lstat()
        with model_source(path, info) as stream:
            return _file_version(info), hashlib.file_digest(stream, "sha256").digest()

    try:
        original = identity()
        job_id = path.stem.casefold().removeprefix("manual_training_")
        if mlops_retrains.is_publishing(job_id):
            raise HTTPException(409, "重训模型尚在登记或核实中，请在任务结束后再删除")
        if original != identity() or _file_version(path.lstat()) != original[0]:
            raise InterruptedError
        path.unlink()
    except (InterruptedError, FileNotFoundError) as exc:
        raise HTTPException(409, "模型在核实期间已变更，请刷新后再删除") from exc
    except (OSError, sqlite3.Error) as exc:
        raise HTTPException(503, "暂时无法核实重训发布状态，请稍后重试") from exc


def _delete_model(model_id: str):
    record = _find_record(model_id)
    if record["source"] == "agent_workflow":
        raise HTTPException(status_code=400, detail="Agent 工作流模型由工作流状态管理，请在工作流目录中清理")
    path = _safe_path(PROJECT_ROOT / record["artifact_path"])
    if is_candidate_path(path):
        _delete_candidate(path)
    else:
        path.unlink(missing_ok=True)
    baseline_path(record["model_id"]).unlink(missing_ok=True)
    logger.info("模型已删除 model_id=%s artifact=%s", record["model_id"], record["artifact_path"])
    return {"status": "deleted", "model_id": record["model_id"]}


@router.delete("/{model_id:path}")
async def delete_model(model_id: str):
    """在同一工作线程查找、核实并删除模型及其监控基线。"""
    return await asyncio.to_thread(_delete_model, model_id)


@router.get("/{model_id:path}")
async def get_model(model_id: str):
    return _find_record(model_id)
