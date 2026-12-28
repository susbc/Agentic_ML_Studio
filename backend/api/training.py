"""
Manual training API.

This module provides the first Vue-facing manual-training workflow:
dataset upload, inferred field config, EDA, single-model training jobs, result
recovery, and artifact save.
"""

from __future__ import annotations

import heapq
import logging
import sqlite3
import threading
import uuid
from contextlib import closing, nullcontext
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, File, Form, HTTPException, Query, Response, UploadFile, status
from pathlib import Path
from pydantic import BaseModel, ConfigDict, Field

from ._common import validate_entity_id
from backend.runtime_state import TaskQueueFullError, background_tasks, runtime_state
from backend.storage.training_datasets import (
    DATASET_BLOB_NAMESPACE,
    DATASET_NAMESPACE,
    load_training_dataset,
)
from backend.services.mlops_monitoring import write_baseline_for_saved_model
from backend.services.retrain_recipe import fitted_rows, manual_config, prepare_retrain_bundle
from backend.services.manual_training_diagnostics import (
    EvaluationPredictions,
    classification_diagnostics,
    regression_diagnostics,
)
from backend.services.manual_training_preflight import preview_training_split, split_summary, validate_manual_split
from backend.services.manual_training_results import file_signature, file_status, publish_model, read_report, write_report
from backend.services.manual_training_submissions import (
    SubmissionId,
    claim_submission,
    request_digest,
    submission_job_id,
)
from backend.services.datasets import (
    TrainBundle,
    calibrate_binary_threshold,
    compute_classification_metrics,
    compute_regression_metrics,
    dataframe_quality_report,
    detect_key_columns,
    detect_target_col,
    feature_importance_rows,
    prepare_train_pipeline,
    read_uploaded_dataframe,
    save_job_artifact,
    with_runtime_params,
)
from core.automl.problem_spec import (
    ALGORITHMS,
    ProblemSpec,
    ProblemSpecError,
    ProblemType,
    capabilities_payload,
    normalize_problem_type,
    resolve_problem_spec,
    validate_algorithm,
)

from core.paths import ARTIFACT_ROOT as PROJECT_ROOT

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/training", tags=["Manual Training"])

ARTIFACT_DIR = PROJECT_ROOT / "saved" / "manual_training"

TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


@dataclass
class TrainingDataset:
    dataset_id: str
    filename: str
    df: pd.DataFrame = field(repr=False)
    target_col: str
    fields: List[Dict[str, Any]]
    created_at: str
    problem_spec: Dict[str, Any] = field(default_factory=dict)
    source_columns: Optional[int] = None


@dataclass
class TrainingJob:
    job_id: str
    dataset_id: str
    algorithm: str
    params: Dict[str, Any]
    status: str
    progress: int
    created_at: str
    updated_at: str
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    artifact_path: Optional[str] = None
    problem_spec: Dict[str, Any] = field(default_factory=dict)
    test_size: float = 0.3
    random_state: int = 42
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    feature_columns: Optional[List[str]] = None
    # 只有从手动训练接口创建的任务才记录实验，自动重训也会使用 TrainingJob。
    experiment: Optional[Dict[str, Any]] = None
    save_lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)


training_datasets: Dict[str, TrainingDataset] = {}
training_jobs: Dict[str, TrainingJob] = {}
training_lock = threading.RLock()
JOB_NAMESPACE = "training_jobs"
RESULT_BLOB_NAMESPACE = "training_job_results"
MANUAL_RESULT_CACHE_LIMIT = 3
# 用户编辑的信息单独保存，训练进度、结果发布与保存模型都不会覆盖它。
EXPERIMENT_DETAILS_NAMESPACE = "manual_training_experiment_details"
_experiment_details_lock = threading.Lock()


class ExperimentDetails(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)

    name: str = Field("", max_length=80)
    notes: str = Field("", max_length=1000)
    favorite: bool = False


class TrainingSplitRequest(BaseModel):
    dataset_id: str
    problem_type: Optional[str] = None
    test_size: float = Field(0.3, ge=0.1, le=0.5)
    random_state: int = Field(42, ge=0, le=10000)


class TrainingPreflightRequest(TrainingSplitRequest):
    class_offset: int = Field(0, ge=0, strict=True)


class TrainingJobRequest(TrainingSplitRequest):
    algorithm: str
    client_request_id: Optional[SubmissionId] = None
    feature_columns: Optional[List[str]] = Field(
        None, description="训练特征名称。省略时使用全部非目标、非键列，指定时按数据集字段顺序训练。"
    )
    params: Dict[str, Any] = Field(default_factory=dict)


class EdaRequest(BaseModel):
    dataset_id: str
    problem_type: Optional[str] = None
    screen_features: bool = False


def _now() -> str:
    return datetime.now().isoformat(timespec="microseconds")


def _persist_dataset(dataset: TrainingDataset) -> None:
    runtime_state.save_blob(DATASET_BLOB_NAMESPACE, dataset.dataset_id, dataset.df)
    runtime_state.put(
        DATASET_NAMESPACE,
        dataset.dataset_id,
        {
            "dataset_id": dataset.dataset_id,
            "filename": dataset.filename,
            "target_col": dataset.target_col,
            "fields": dataset.fields,
            "created_at": dataset.created_at,
            "problem_spec": dataset.problem_spec,
        },
    )


def _restore_dataset(dataset_id: str) -> Optional[TrainingDataset]:
    try:
        stored = load_training_dataset(runtime_state, dataset_id)
    except FileNotFoundError:
        logger.error("Persisted training dataset is incomplete: %s", dataset_id)
        return None
    if stored is None:
        return None
    payload, frame = stored
    restored_payload = dict(payload)
    if "problem_spec" not in restored_payload:
        try:
            restored_payload["problem_spec"] = resolve_problem_spec(
                frame[restored_payload["target_col"]], restored_payload["target_col"], "auto"
            ).to_dict()
        except (KeyError, ProblemSpecError):
            restored_payload["problem_spec"] = _legacy_classification_problem_spec()
    return TrainingDataset(df=frame, **restored_payload)


def _job_feature_columns(job: TrainingJob) -> Optional[List[str]]:
    return (job.result or {}).get("feature_columns", job.feature_columns)


def _job_metadata(job: TrainingJob) -> Dict[str, Any]:
    experiment = job.experiment
    if experiment is not None and job.result is not None:
        # 将小型指标与任务一起持久化，查看历史无需反序列化模型或重新加载数据集。
        experiment = {
            **experiment,
            "metrics": job.result["metrics"],
            "train_rows": job.result["train_size"],
            "test_rows": job.result["test_size"],
            **({"runtime_adjustments": job.result["runtime_adjustments"]} if "runtime_adjustments" in job.result else {}),
        }
    return {
        **_job_snapshot(job),
        "params": job.params,
        "test_size": job.test_size,
        "random_state": job.random_state,
        "has_result": job.result is not None,
        **({"experiment": experiment} if experiment is not None else {}),
    }


def _persist_job(job: TrainingJob, *, write_result: bool = True) -> None:
    if write_result and job.result is not None:
        runtime_state.save_blob(RESULT_BLOB_NAMESPACE, job.job_id, job.result)
        if job.experiment is not None:
            job.experiment = _publish_report(job, job.result)
    runtime_state.put(JOB_NAMESPACE, job.job_id, _job_metadata(job))


def _result_path(job_id: str) -> Path:
    validate_entity_id(job_id, "job_id")
    return runtime_state.blob_dir / RESULT_BLOB_NAMESPACE / f"{job_id}.joblib"


def _publish_report(job: TrainingJob, result: Dict[str, Any]) -> Dict[str, Any]:
    blob = _result_path(job.job_id)
    return {
        **job.experiment,
        "result_file": file_signature(blob),
        "report_file": write_report(blob.with_suffix(".json"), result),
    }


def _remove_unpublished_result(job_id: str) -> None:
    blob = _result_path(job_id)
    for path in (blob, blob.with_suffix(".json")):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("未发布的训练结果清理失败 job=%s", job_id)


def _trim_manual_results(current: Optional[TrainingJob] = None) -> None:
    """调用方持有 training_lock。仅淘汰已落盘的手动完成任务，不打断正在保存的模型。"""
    if current is not None:
        if current.experiment is None or current.status != "completed" or current.result is None:
            return
        # 以模型加载或训练完成的时间为准，长时间排队的任务也会保留在末尾。
        training_jobs.pop(current.job_id, None)
        training_jobs[current.job_id] = current
    cached = [
        job for job in training_jobs.values()
        if job.experiment is not None and job.status == "completed" and job.result is not None
    ]
    for job in cached[:-MANUAL_RESULT_CACHE_LIMIT]:
        if not job.save_lock.locked():
            training_jobs.pop(job.job_id, None)


def _restore_job(job_id: str, *, load_result: bool = True) -> Optional[TrainingJob]:
    payload = runtime_state.get(JOB_NAMESPACE, job_id)
    if payload is None:
        return None
    restored_payload = dict(payload)
    has_result = bool(restored_payload.pop("has_result", False))
    result = None
    if has_result and load_result:
        try:
            result = runtime_state.load_blob(RESULT_BLOB_NAMESPACE, job_id)
            if not isinstance(result, dict) or not isinstance(result.get("metrics"), dict):
                raise ValueError("Incomplete training result")
            if payload.get("experiment") and (
                result.get("job_id", job_id) != job_id
                or result.get("dataset_id", payload["dataset_id"]) != payload["dataset_id"]
            ):
                raise ValueError("Training result identity mismatch")
        except Exception as exc:
            # 截断或旧版本无法反序列化的结果不影响任务状态和实验历史。
            result = None
            logger.error("Cannot read training result job=%s error_type=%s", job_id, type(exc).__name__)
    if "problem_spec" not in restored_payload:
        try:
            dataset = _get_dataset(restored_payload["dataset_id"])
        except HTTPException:
            restored_payload["problem_spec"] = _legacy_classification_problem_spec()
        else:
            restored_payload["problem_spec"] = dataset.problem_spec or _legacy_classification_problem_spec()
    if isinstance(result, dict) and "problem_spec" not in result:
        result["problem_spec"] = restored_payload["problem_spec"]
    return TrainingJob(result=result, **restored_payload)


def _legacy_classification_problem_spec() -> Dict[str, Any]:
    """Provide a safe snapshot for pre-v3 jobs that have no recoverable target."""
    spec = resolve_problem_spec(pd.Series([0, 1]), "legacy_target", "binary")
    payload = spec.to_dict()
    payload["source"] = "legacy_compatibility"
    return payload


def _resolve_problem_spec_or_422(target: pd.Series, target_col: str, problem_type: Any) -> ProblemSpec:
    try:
        return resolve_problem_spec(target, target_col, problem_type)
    except ProblemSpecError as exc:
        raise HTTPException(status_code=422, detail=exc.as_detail()) from exc


def _training_problem_spec(dataset: TrainingDataset, problem_type: Optional[str]) -> ProblemSpec:
    """EDA 与训练共用同一解析规则。省略类型时沿用数据快照，显式 auto 时重新推断。"""
    if problem_type is None:
        try:
            return ProblemSpec.from_dict(dataset.problem_spec)
        except (KeyError, TypeError, ProblemSpecError):
            problem_type = "auto"
    return _resolve_problem_spec_or_422(dataset.df[dataset.target_col], dataset.target_col, problem_type)


def recover_interrupted_training_jobs() -> int:
    """只清理仍处于原快照状态且没有活跃重训执行者的任务。"""
    from backend.services import mlops_retrains

    recovered = 0
    with closing(sqlite3.connect(runtime_state.db_path, timeout=10)) as db:
        jobs = db.execute(
            "SELECT entity_id, payload, json_extract(payload, '$.experiment') FROM runtime_state "
            "WHERE namespace=? AND json_valid(payload) AND json_extract(payload, '$.job_id')=entity_id "
            "AND json_extract(payload, '$.status') IN ('queued','running','cancelling')",
            (JOB_NAMESPACE,),
        ).fetchall()
        owners = mlops_retrains.active_candidates(db) if jobs else {}
        for job_id, snapshot, experiment in jobs:
            try:
                lock = mlops_retrains.worker_lock(owners[job_id]) if job_id in owners else nullcontext()
            except OSError:
                logger.exception("无法核实重训执行者，暂不清理候选任务 job=%s", job_id)
                continue
            if lock is None:
                continue
            with lock, db:
                # 快照读取后另一进程可能已完成模型登记。条件更新成功后才清理未发布的文件。
                updated = db.execute(
                    "UPDATE runtime_state SET payload=json_set(payload, '$.status', 'failed', "
                    "'$.error', ?, '$.updated_at', ?), updated_at=CURRENT_TIMESTAMP "
                    "WHERE namespace=? AND entity_id=? AND payload=?",
                    ("服务曾重启，原训练进程已中断，请重新提交任务", _now(), JOB_NAMESPACE, job_id, snapshot),
                )
                if updated.rowcount:
                    if experiment:
                        _remove_unpublished_result(job_id)
                    recovered += 1
    return recovered


def prune_training_runtime(retention_days: int) -> int:
    """Remove expired datasets and terminal job snapshots from local storage."""
    cutoff = datetime.now() - timedelta(days=retention_days)
    removed = 0
    for payload in runtime_state.list(DATASET_NAMESPACE):
        try:
            expired = datetime.fromisoformat(payload["created_at"]) < cutoff
        except (KeyError, TypeError, ValueError):
            expired = False
        if expired:
            dataset_id = payload["dataset_id"]
            runtime_state.delete(DATASET_NAMESPACE, dataset_id, (DATASET_BLOB_NAMESPACE,))
            with training_lock:
                training_datasets.pop(dataset_id, None)
            removed += 1

    for payload in runtime_state.list(JOB_NAMESPACE):
        try:
            expired = datetime.fromisoformat(payload["updated_at"]) < cutoff
        except (KeyError, TypeError, ValueError):
            expired = False
        if payload.get("status") in TERMINAL_STATUSES and expired:
            job_id = payload["job_id"]
            with _experiment_details_lock:
                runtime_state.delete(JOB_NAMESPACE, job_id, (RESULT_BLOB_NAMESPACE,))
                if payload.get("experiment"):
                    _result_path(job_id).with_suffix(".json").unlink(missing_ok=True)
                    runtime_state.delete(EXPERIMENT_DETAILS_NAMESPACE, job_id)
            with training_lock:
                training_jobs.pop(job_id, None)
            removed += 1
    return removed


def _get_dataset(dataset_id: str) -> TrainingDataset:
    validate_entity_id(dataset_id, "dataset_id")
    with training_lock:
        dataset = training_datasets.get(dataset_id)
        if dataset is None:
            dataset = _restore_dataset(dataset_id)
            if dataset is not None:
                training_datasets[dataset_id] = dataset
    if dataset is None:
        raise HTTPException(status_code=404, detail="未找到训练数据集")
    return dataset


def _get_job(job_id: str, *, load_result: bool = True) -> TrainingJob:
    validate_entity_id(job_id, "job_id")
    with training_lock:
        job = training_jobs.get(job_id)
        if job is not None:
            return job
    # 恢复模型时不持有所有任务共用的锁。纯状态查询和读取失败都不能缓存残缺的完成态。
    job = _restore_job(job_id, load_result=load_result)
    if job is None:
        raise HTTPException(status_code=404, detail="未找到训练任务")
    with training_lock:
        # 本进程的候选由重训线程登记和释放。外部快照不持有真正的取消事件，
        # 缓存它还会遮蔽其他进程稍后补写的模型路径。
        if job.experiment is None or (job.status == "completed" and job.result is None):
            return training_jobs.get(job_id, job)
        job = training_jobs.setdefault(job_id, job)
        _trim_manual_results(job)
        return job


def _infer_fields(df: pd.DataFrame, target_col: str) -> List[Dict[str, Any]]:
    fields: List[Dict[str, Any]] = []
    key_columns = set(detect_key_columns(df, target_col))
    for col in df.columns:
        if col == target_col:
            field_type = "label"
        elif str(col) in key_columns:
            field_type = "key"
        elif pd.api.types.is_numeric_dtype(df[col]):
            field_type = "num"
        else:
            field_type = "str"
        fields.append(
            {
                "field_name": str(col),
                "field_type": field_type,
                "dtype": str(df[col].dtype),
                "missing_rate": round(float(df[col].isna().mean()), 6),
                "unique_count": int(df[col].nunique(dropna=True)),
                "encoding": "one-hot" if field_type == "str" else None,
                "scaling": "standard" if field_type == "num" else None,
            }
        )
    return fields


def _dataset_snapshot(dataset: TrainingDataset) -> Dict[str, Any]:
    preview = dataset.df.head(20).replace([np.inf, -np.inf], np.nan).astype(object)
    preview = preview.where(pd.notna(preview), None)
    return {
        "dataset_id": dataset.dataset_id,
        "filename": dataset.filename,
        "rows": int(dataset.df.shape[0]),
        "columns": int(dataset.df.shape[1]),
        "target_col": dataset.target_col,
        "problem_spec": dataset.problem_spec,
        "created_at": dataset.created_at,
        "quality": dataframe_quality_report(dataset.df, dataset.target_col),
        "preview": preview.to_dict(orient="records"),
    }


def _job_snapshot(job: TrainingJob) -> Dict[str, Any]:
    return {
        "job_id": job.job_id,
        "dataset_id": job.dataset_id,
        "algorithm": job.algorithm,
        "feature_columns": _job_feature_columns(job),
        "status": job.status,
        "progress": job.progress,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "error": job.error,
        "artifact_path": job.artifact_path,
        "problem_spec": job.problem_spec,
    }


def _outlier_rows(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """IQR 1.5 倍法则的异常值统计（与旧版 Streamlit EDA 同语义）。"""
    rows: List[Dict[str, Any]] = []
    for col in df.select_dtypes(include=[np.number]).columns:
        series = df[col].replace([np.inf, -np.inf], np.nan).dropna()
        if len(series) < 8:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if pd.isna(iqr) or iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        rows.append(
            {
                "field": str(col),
                "count": count,
                "rate": round(count / max(len(series), 1), 6),
                "lower": round(float(lower), 4),
                "upper": round(float(upper), 4),
            }
        )
    return rows


def _finite(value: float) -> Optional[float]:
    return round(float(value), 6) if np.isfinite(value) else None


def _significance_rows(df: pd.DataFrame, target_col: str, problem_type: str) -> List[Dict[str, Any]]:
    """字段与目标的关联性检验：分类目标用卡方/ANOVA F，回归目标用 Pearson/ANOVA F。"""
    from scipy import stats as scipy_stats
    from sklearn.feature_selection import f_classif

    rows: List[Dict[str, Any]] = []
    target = df[target_col]
    is_classification = problem_type != "regression"
    for col in df.drop(columns=[target_col], errors="ignore").columns:
        pair = pd.DataFrame({"x": df[col], "y": target}).dropna()
        if len(pair) < 8 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
            continue
        numeric_x = pd.api.types.is_numeric_dtype(df[col])
        statistic: float
        p_value: float
        method: str
        association: Optional[float] = None
        try:
            if is_classification:
                if numeric_x:
                    f_stat, f_p = f_classif(pair[["x"]], pair["y"])
                    method, statistic, p_value = "ANOVA F", float(f_stat[0]), float(f_p[0])
                else:
                    table = pd.crosstab(pair["x"], pair["y"])
                    if table.shape[0] < 2 or table.shape[1] < 2:
                        continue
                    chi2, chi_p, _, _ = scipy_stats.chi2_contingency(table)
                    n = int(table.values.sum())
                    method, statistic, p_value = "卡方", float(chi2), float(chi_p)
                    denominator = n * min(table.shape[0] - 1, table.shape[1] - 1)
                    association = float(np.sqrt(chi2 / denominator)) if denominator > 0 else None
            elif numeric_x:
                r, p = scipy_stats.pearsonr(pair["x"], pair["y"])
                method, statistic, p_value, association = "Pearson", float(r), float(p), float(r)
            else:
                groups = [group["y"].to_numpy() for _, group in pair.groupby("x")]
                if len(groups) < 2 or any(len(item) < 2 for item in groups):
                    continue
                f_stat, f_p = scipy_stats.f_oneway(*groups)
                method, statistic, p_value = "ANOVA F", float(f_stat), float(f_p)
        except (ValueError, ZeroDivisionError):
            continue
        rows.append(
            {
                "field": str(col),
                "method": method,
                "statistic": _finite(statistic),
                "p_value": _finite(p_value),
                "target_association": None if association is None else round(association, 4),
            }
        )
    return sorted(rows, key=lambda row: row["p_value"] if row["p_value"] is not None else 1.0)[:50]


def _high_correlation_pairs(corr: pd.DataFrame) -> List[Dict[str, Any]]:
    pairs: List[Dict[str, Any]] = []
    columns = list(corr.columns)
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            value = corr.iloc[i, j]
            if pd.notna(value) and abs(value) > 0.7:
                pairs.append(
                    {
                        "field_a": str(columns[i]),
                        "field_b": str(columns[j]),
                        "correlation": round(float(value), 4),
                    }
                )
    return sorted(pairs, key=lambda pair: abs(pair["correlation"]), reverse=True)[:50]


def _screen_correlations(dataset: TrainingDataset, analysis: pd.DataFrame) -> Dict[str, Any]:
    """只看有效目标行。保留全部高相关候选，供用户改变选列后重新判断。"""
    names = [field["field_name"] for field in dataset.fields
             if field["field_type"] == "num" and field["field_name"] != dataset.target_col]
    features = analysis.loc[analysis[dataset.target_col].notna(), names]
    with np.errstate(over="ignore", invalid="ignore"):
        matrix = features.corr(min_periods=8, numeric_only=True)
    # 只传上三角中符合条件的系数，避免向浏览器传输整张方阵。
    sparse = {}
    columns = matrix.columns
    for i, row in enumerate(matrix.to_numpy(copy=False)):
        upper = row[i + 1:]
        indices = np.flatnonzero(np.isfinite(upper) & (np.abs(upper) > 0.7))
        if indices.size:
            sparse[columns[i]] = {columns[i + 1 + j]: float(upper[j]) for j in indices}
    pairs = heapq.nlargest(
        50, ((a, b, r) for a, row in sparse.items() for b, r in row.items()), key=lambda pair: abs(pair[2])
    )
    return {
        "correlations": {},
        "feature_correlations": sparse,
        "high_correlation_pairs": [
            {"field_a": a, "field_b": b, "correlation": round(r, 6)} for a, b, r in pairs
        ],
    }


def _eda_summary(
    dataset: TrainingDataset, problem_type: Optional[str] = None, *, screen_features: bool = False
) -> Dict[str, Any]:
    spec = _training_problem_spec(dataset, problem_type)
    df = dataset.df
    # 质量报告保留原始无穷值计数，统计检验与训练一致地忽略非有限观测值。
    quality = dataframe_quality_report(df, dataset.target_col)
    analysis = df.replace([np.inf, -np.inf], np.nan)
    if spec.resolved_type == ProblemType.REGRESSION:
        analysis[dataset.target_col] = pd.to_numeric(analysis[dataset.target_col]).astype(float)
    feature_df = analysis.drop(columns=[dataset.target_col])
    numeric = feature_df.select_dtypes(include=[np.number])
    if screen_features:
        correlation_data = _screen_correlations(dataset, analysis)
    else:
        correlations = numeric.corr(numeric_only=True).round(4).fillna(0) if len(numeric.columns) else pd.DataFrame()
        correlation_data = {
            "correlations": correlations.to_dict(),
            "high_correlation_pairs": _high_correlation_pairs(correlations) if len(correlations.columns) else [],
        }
    # 极端有限值也可能令四分位距或相关性溢出，无法表示的边界不参与异常值判断。
    with np.errstate(over="ignore", invalid="ignore"):
        significance = _significance_rows(analysis, dataset.target_col, spec.resolved_type.value)
        outliers = [
            row for row in _outlier_rows(df)
            if np.isfinite(row["lower"]) and np.isfinite(row["upper"])
        ]
    for row in significance:
        if row["target_association"] is not None and not np.isfinite(row["target_association"]):
            row["target_association"] = None
    return {
        "dataset_id": dataset.dataset_id,
        "summary": {
            "rows": int(df.shape[0]),
            "columns": int(df.shape[1]),
            "target_col": dataset.target_col,
            "problem_type": spec.resolved_type.value,
            "missing_rate": round(float(df.isna().sum().sum()) / max(df.size, 1), 6),
            "numeric_features": int(len(numeric.columns)),
            "categorical_features": int(len(feature_df.select_dtypes(include=["object", "category"]).columns)),
            "target_unique": int(df[dataset.target_col].nunique(dropna=True)),
        },
        "columns": dataset.fields,
        "quality": quality,
        **correlation_data,
        "outliers": outliers,
        "significance": significance,
    }


def _validate_feature_columns(dataset: TrainingDataset, requested: Optional[List[str]]) -> Optional[List[str]]:
    if requested is None:
        return None
    if not requested:
        raise ProblemSpecError("empty_feature_columns", "feature_columns", "请至少选择一个训练特征")
    selected = set(requested)
    if len(selected) != len(requested):
        raise ProblemSpecError("duplicate_feature_columns", "feature_columns", "训练特征不能重复")
    eligible = {
        item["field_name"] for item in dataset.fields
        if item["field_type"] in {"num", "str"} and item["field_name"] != dataset.target_col
    }
    if not selected.issubset(eligible) or not selected.issubset(dataset.df.columns):
        raise ProblemSpecError(
            "invalid_feature_columns", "feature_columns", "训练特征不能包含目标列、键列或不存在的字段"
        )
    return [name for name in dataset.df.columns if name in selected]


def _dataset_for_job(job: TrainingJob) -> TrainingDataset:
    """仅为当前任务选取数据和字段配置，保留源数据供其他实验和 EDA 复用。"""
    source = _get_dataset(job.dataset_id)
    features = _job_feature_columns(job)
    if features is None:
        return source
    names = [*features, source.target_col]
    included = set(names)
    return replace(
        source,
        df=source.df.loc[:, names],
        fields=[item for item in source.fields if item["field_name"] in included],
        source_columns=len(source.df.columns),
    )


def _prepare_data(dataset: TrainingDataset, test_size: float, random_state: int, problem_spec: ProblemSpec):
    key_cols = [item["field_name"] for item in dataset.fields if item["field_type"] == "key"]
    return prepare_train_pipeline(
        dataset.df,
        dataset.target_col,
        key_cols,
        test_size=test_size,
        random_state=random_state,
        problem_spec=problem_spec,
    )


def _mark_cancelled(job: TrainingJob) -> bool:
    """阶段边界取消检查：已置位则转为 cancelled 并返回 True。"""
    if job.status == "cancelled":
        return True
    if not job.cancel_event.is_set():
        return False
    with training_lock:
        job.status = "cancelled"
        job.progress = min(job.progress, 99)
        job.updated_at = _now()
    _persist_job(job)
    return True


def _job_log_context(job: TrainingJob) -> tuple[str, str, str, str]:
    """Return non-sensitive lifecycle log fields from the durable job snapshot."""
    saved_spec = job.problem_spec if isinstance(job.problem_spec, dict) else {}
    capabilities = saved_spec.get("capabilities") if isinstance(saved_spec.get("capabilities"), dict) else {}
    return (
        job.job_id,
        str(saved_spec.get("resolved_type", "unknown")),
        job.algorithm,
        str(capabilities.get("default_metric", "unknown")),
    )


def _publish_manual_result(job: TrainingJob, result: Dict[str, Any]) -> bool:
    """模型与独立报告均写入后，再用一次元数据提交发布完成状态。"""
    if _mark_cancelled(job):
        return False
    try:
        runtime_state.save_blob(RESULT_BLOB_NAMESPACE, job.job_id, result)
        if _mark_cancelled(job):
            return False
        experiment = _publish_report(job, result)
        with training_lock:
            if _mark_cancelled(job):
                return False
            completed = replace(
                job, result=result, experiment=experiment, status="completed", progress=100, updated_at=_now()
            )
            _persist_job(completed, write_result=False)
            job.result = result
            job.experiment = experiment
            job.progress = completed.progress
            job.updated_at = completed.updated_at
            job.status = completed.status
            _trim_manual_results(job)
        return True
    except Exception as exc:
        raise RuntimeError("训练结果写入失败，请检查存储空间与写入权限后重新训练。") from exc
    finally:
        if job.result is None:
            _remove_unpublished_result(job.job_id)


@dataclass(frozen=True)
class RetrainPlan:
    """重训、复评和基线共用同一次划分。采样只改变实际拟合行。"""

    config: dict
    bundle: TrainBundle
    X_fit: pd.DataFrame
    y_fit: pd.Series
    groups: Optional[np.ndarray] = None


def _run_training_job(
    job_id: str, test_size: float, random_state: int, retrain: Optional[RetrainPlan] = None,
) -> Optional[Dict[str, Any]]:
    from backend.services.manual_training_weights import SampleWeightedClassifier, encode_class_weights
    from model_code.model_factory import ModelFactory
    from sklearn.base import clone
    from sklearn.pipeline import Pipeline

    job = _get_job(job_id)
    try:
        if _mark_cancelled(job):
            return
        dataset = _dataset_for_job(job)
        with training_lock:
            if _mark_cancelled(job):
                return
            job.status = "running"
            job.progress = 20
            job.updated_at = _now()
        _persist_job(job)
        if _mark_cancelled(job):
            return

        spec = ProblemSpec.from_dict(job.problem_spec) if job.problem_spec else _resolve_problem_spec_or_422(
            dataset.df[dataset.target_col], dataset.target_col, "auto"
        )
        bundle = retrain.bundle if retrain else _prepare_data(dataset, test_size, random_state, spec)
        if (job.experiment is not None or retrain) and spec.resolved_type != ProblemType.REGRESSION:
            # 分层舍入在少数类样本稀少时会随种子变化，必须核对真正用于训练的划分。
            if any(labels.nunique() != spec.target.unique_count for labels in (bundle.y_train, bundle.y_test)):
                raise ValueError("训练集和测试集必须覆盖全部类别，请调整测试集比例或随机种子后重新训练。")
        with training_lock:
            job.progress = 45
            job.updated_at = _now()
        _persist_job(job)
        if _mark_cancelled(job):
            return

        task_type = spec.resolved_type.value
        preprocessor = bundle.preprocessor
        runtime_params = with_runtime_params(job.algorithm, job.params)
        model_params = runtime_params
        sample_weights = None
        if job.experiment is not None or retrain:
            classes = getattr(bundle.label_encoder, "classes_", None)
            model_params = encode_class_weights(job.algorithm, runtime_params, classes).copy()
            if job.algorithm == "xgboost":
                sample_weights = model_params.pop("class_weight", None)
            elif job.algorithm == "catboost" and isinstance(model_params.get("class_weights"), list):
                # CatBoost 会深拷贝列表，导致二分类校准时 sklearn.clone 的参数一致性检查失败。
                # 用不可变序列保持类别顺序，用户提交和实验记录中的 JSON 不变。
                model_params["class_weights"] = tuple(model_params["class_weights"])
        model = ModelFactory.build(job.algorithm, task_type=task_type, params=model_params)
        # XGBoost 仅在拟合时接收逐行权重。评估、特征重要性和保存仍使用原生模型。
        fit_model = SampleWeightedClassifier(model, sample_weights) if sample_weights is not None else model
        calibration = None if spec.resolved_type == ProblemType.REGRESSION else {
            "threshold": 0.5,
            "source": "default",
            "calibration_size": 0,
        }
        config = retrain.config if retrain else {}
        selector = None
        if config.get("enable_feature_selection"):
            from backend.services.retrain_recipe import build_selector_step

            selector = build_selector_step(task_type, random_state)
        if spec.resolved_type == ProblemType.BINARY:
            steps = [("prep", clone(preprocessor))]
            if selector is not None:
                steps.append(("select", clone(selector)))
            pipeline = Pipeline([*steps, ("model", clone(fit_model))])
            if retrain and config["source"] == "automl":
                from backend.services.automl_evaluation import calibrate_binary_threshold as automl_threshold
                from backend.services.automl_search import SampledClassifier

                if config.get("enable_sampling"):
                    pipeline = SampledClassifier(pipeline, config["sampling_negative_ratio"], random_state)
                calibration = automl_threshold(
                    pipeline, bundle.X_train, bundle.y_train, metric=config["optimization_metric"],
                    random_state=random_state, groups=retrain.groups,
                )
            else:
                calibration = calibrate_binary_threshold(
                    pipeline, bundle.X_train, bundle.y_train, random_state=random_state,
                )
            if _mark_cancelled(job):
                return
        X_fit, y_fit = (retrain.X_fit, retrain.y_fit) if retrain else (bundle.X_train, bundle.y_train)
        X_train = preprocessor.fit_transform(X_fit)
        X_test = preprocessor.transform(bundle.X_test)
        feature_names = preprocessor.get_feature_names_out()
        if selector is not None:
            support = selector.fit(X_train, y_fit).get_support()
            if support.any():
                X_train = selector.transform(X_train)
                X_test = selector.transform(X_test)
                feature_names = feature_names[support]
            else:
                selector = None
        if _mark_cancelled(job):
            return
        fit_model.fit(X_train, y_fit)
        with training_lock:
            job.progress = 75
            job.updated_at = _now()
        _persist_job(job)
        if _mark_cancelled(job):
            return

        regression = spec.resolved_type == ProblemType.REGRESSION
        evaluation = EvaluationPredictions(model, regression=regression) if job.experiment is not None else model
        if regression:
            metrics = compute_regression_metrics(evaluation, X_test, bundle.y_test)
            confusion_matrix = None
            threshold_calibration = None
        else:
            metrics = compute_classification_metrics(
                evaluation,
                X_test,
                bundle.y_test,
                decision_threshold=float(calibration["threshold"]) if calibration else 0.5,
            )
            confusion_matrix = metrics["confusion_matrix"]
            threshold_calibration = calibration
        feature_importance = feature_importance_rows(model, list(feature_names))
        display_metric = "r2" if spec.resolved_type == ProblemType.REGRESSION else (
            "roc_auc" if "roc_auc" in metrics else "accuracy"
        )
        result = {
            "job_id": job.job_id,
            "dataset_id": job.dataset_id,
            "algorithm": job.algorithm,
            "params": job.params,
            "problem_spec": spec.to_dict(),
            "metrics": {key: value for key, value in metrics.items() if key != "confusion_matrix"},
            "confusion_matrix": confusion_matrix,
            "feature_importance": feature_importance,
            "train_size": int(len(X_fit)),
            "test_size": int(len(bundle.X_test)),
            "feature_columns": bundle.feature_columns,
            "threshold_calibration": threshold_calibration,
            "_artifact": {
                "artifact_schema_version": 3,
                "problem_type": spec.resolved_type.value,
                "problem_spec": spec.to_dict(),
                "metric_directions": spec.metric_directions,
                "best_metric": display_metric,
                "model": model,
                "preprocessor": preprocessor,
                "label_encoder": bundle.label_encoder,
                "feature_columns": bundle.feature_columns,
                "decision_threshold": float(calibration["threshold"]) if calibration else None,
                "threshold_calibration": threshold_calibration,
                "field_config": dataset.fields,
                "metrics": metrics,
            },
        }
        candidate = None
        if retrain:
            # 只向发起复评的线程交付候选模型，避免手动保存接口绕过留出集复评。
            candidate = result.pop("_artifact")
            candidate.update(
                retrain_config=config, feature_selector=selector,
                best_metric=config["optimization_metric"], optimization_metric=config["optimization_metric"],
            )
        else:
            result["_artifact"]["retrain_config"] = manual_config(vars(job), result["_artifact"])
        if job.experiment is not None:
            if _mark_cancelled(job):
                return
            result["test_ratio"] = test_size
            result["random_state"] = random_state
            result["dataset_summary"] = {
                "dataset_id": dataset.dataset_id,
                "filename": dataset.filename,
                "target_col": dataset.target_col,
                "rows": len(dataset.df),
                "columns": dataset.source_columns or len(dataset.df.columns),
            }
            # 保留原始提交值供复用，另记运行时补充、覆盖或移除的参数。
            adjustments = [
                {"key": key, "value": value} for key, value in runtime_params.items()
                if key not in job.params or job.params[key] != value or type(job.params[key]) is not type(value)
            ] + [{"key": key} for key in job.params if key not in runtime_params]
            if adjustments:
                result["runtime_adjustments"] = adjustments
            try:
                result["diagnostics"] = (
                    regression_diagnostics(bundle.y_test, evaluation.values, random_state)
                    if regression else classification_diagnostics(bundle.y_test, evaluation.values, bundle.label_encoder)
                )
            except Exception as exc:
                # 可视化失败不影响已算出的指标、训练结果和模型保存。
                logger.warning("Manual training diagnostics unavailable: job_id=%s error_type=%s",
                               job.job_id, type(exc).__name__)
            finally:
                del evaluation
            if not _publish_manual_result(job, result):
                return
        else:
            with training_lock:
                if _mark_cancelled(job):
                    return
                job.result = result
                job.status = "completed"
                job.progress = 100
                job.updated_at = _now()
            _persist_job(job)
        logger.info(
            "Manual training job completed: job_id=%s problem_type=%s algorithm=%s metric=%s",
            *_job_log_context(job),
        )
        return candidate
    except Exception as exc:
        with training_lock:
            if _mark_cancelled(job):
                return
            job.status = "failed"
            job.error = str(exc)
            job.updated_at = _now()
        logger.error(
            "Manual training job failed: job_id=%s problem_type=%s algorithm=%s metric=%s error_type=%s",
            *_job_log_context(job),
            type(exc).__name__,
        )
        _persist_job(job)


@router.post("/datasets", status_code=status.HTTP_201_CREATED)
async def upload_training_dataset(
    file: UploadFile = File(...), target_col: Optional[str] = Form(None), problem_type: str = Form("auto")
):
    df = await read_uploaded_dataframe(file)
    if df.shape[1] < 2:
        raise HTTPException(status_code=400, detail="数据至少需要 1 个特征列和 1 个目标列")
    target = detect_target_col(df, target_col)
    spec = _resolve_problem_spec_or_422(df[target], target, problem_type)
    dataset_id = uuid.uuid4().hex
    dataset = TrainingDataset(
        dataset_id=dataset_id,
        filename=file.filename or "dataset",
        df=df,
        target_col=target,
        fields=_infer_fields(df, target),
        created_at=_now(),
        problem_spec=spec.to_dict(),
    )
    _persist_dataset(dataset)
    with training_lock:
        training_datasets[dataset_id] = dataset
    return _dataset_snapshot(dataset)


@router.get("/capabilities")
async def get_training_capabilities():
    return capabilities_payload()


@router.get("/datasets/{dataset_id}")
async def get_training_dataset(dataset_id: str):
    return _dataset_snapshot(_get_dataset(dataset_id))


@router.get("/datasets/{dataset_id}/field-config")
async def get_field_config(dataset_id: str):
    dataset = _get_dataset(dataset_id)
    return {"dataset_id": dataset.dataset_id, "fields": dataset.fields}


@router.get("/datasets/{dataset_id:path}")
async def reject_invalid_dataset_path(dataset_id: str):
    validate_entity_id(dataset_id, "dataset_id")
    raise HTTPException(status_code=404, detail="未找到训练数据集")


@router.post("/eda")
def run_training_eda(payload: EdaRequest):
    return _eda_summary(_get_dataset(payload.dataset_id), payload.problem_type, screen_features=payload.screen_features)


@router.post("/preflight")
def preflight_training(payload: TrainingPreflightRequest):
    dataset = _get_dataset(payload.dataset_id)
    target = dataset.df[dataset.target_col]
    try:
        spec = _training_problem_spec(dataset, payload.problem_type)
    except HTTPException as exc:
        # 类型有效而目标不兼容时给出明确阻塞信息，避免页面将其当成可重试的网络异常。
        if exc.status_code != 422 or not isinstance(exc.detail, dict) or exc.detail.get("code") not in {
            "invalid_binary_target", "invalid_multiclass_target", "non_numeric_regression_target",
        }:
            raise
        result = split_summary(
            target, normalize_problem_type(payload.problem_type), payload.test_size, payload.random_state,
            exc.detail["message"],
        )
    else:
        result = preview_training_split(
            target, spec, payload.test_size, payload.random_state, class_offset=payload.class_offset
        )
    return {"dataset_id": dataset.dataset_id, "class_offset": payload.class_offset, **result}


@router.patch("/experiments/{job_id}", response_model=ExperimentDetails)
def update_training_experiment(job_id: str, payload: ExperimentDetails):
    validate_entity_id(job_id, "job_id")
    changes = payload.model_dump(exclude_unset=True)
    if not changes:
        raise HTTPException(422, "请至少提供一项实验信息。")

    # 串行合并局部更新，避免编辑备注时覆盖同时提交的收藏状态。
    with _experiment_details_lock:
        try:
            job = runtime_state.get(JOB_NAMESPACE, job_id)
            if not job or not job.get("experiment"):
                raise HTTPException(404, "未找到手动训练实验。")
            record = runtime_state.get(EXPERIMENT_DETAILS_NAMESPACE, job_id) or {}
            details = ExperimentDetails(**{**record.get("details", {}), **changes})
            runtime_state.put(EXPERIMENT_DETAILS_NAMESPACE, job_id, {
                "job_id": job_id, "details": details.model_dump(),
            })
        except HTTPException:
            raise
        except Exception as exc:
            logger.error("手动实验信息保存失败 job=%s error_type=%s", job_id, type(exc).__name__)
            raise HTTPException(503, "实验信息保存失败，请稍后重试。") from exc
    return details


def _experiment_records(namespace: str, job_id: Optional[str]) -> List[Dict[str, Any]]:
    try:
        if job_id is None:
            return runtime_state.list(namespace)
        record = runtime_state.get(namespace, job_id)
        return [record] if record else []
    except Exception as exc:
        logger.error("手动实验记录读取失败 job=%s error_type=%s", job_id, type(exc).__name__)
        raise HTTPException(503, "实验记录读取失败，请稍后重试。") from exc


@router.get("/experiments")
def list_training_experiments(
    dataset_id: Optional[str] = None,
    offset: int = Query(0, ge=0),
    limit: int = Query(10, ge=1, le=50),
    job_id: Optional[str] = None,
    algorithm: Optional[str] = None,
    status: Optional[Literal["queued", "running", "cancelling", "cancelled", "completed", "failed"]] = None,
    created_from: Optional[str] = Query(None, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
    created_to: Optional[str] = Query(None, pattern=r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$"),
    favorite: bool = False,
    q: str = Query("", max_length=1000),
):
    """Filter manual runs before pagination, reading only lightweight metadata."""
    if dataset_id is not None:
        validate_entity_id(dataset_id, "dataset_id")
    if job_id is not None:
        validate_entity_id(job_id, "job_id")
    if algorithm is not None and not any(algorithm in names for names in ALGORITHMS.values()):
        raise HTTPException(422, "无效的训练算法。")
    for value in (created_from, created_to):
        if value:
            try:
                date.fromisoformat(value)
            except ValueError as exc:
                raise HTTPException(422, "请输入有效的创建日期。") from exc
    if created_from and created_to and created_from > created_to:
        raise HTTPException(422, "开始日期不能晚于结束日期。")

    keyword = q.strip().casefold()
    empty_details = ExperimentDetails().model_dump()
    details_by_job = {
        record["job_id"]: record["details"]
        for record in _experiment_records(EXPERIMENT_DETAILS_NAMESPACE, job_id)
    }
    jobs = []
    for row in _experiment_records(JOB_NAMESPACE, job_id):
        if not row.get("experiment") or (dataset_id is not None and row["dataset_id"] != dataset_id):
            continue
        if algorithm is not None and row["algorithm"] != algorithm:
            continue
        created_day = row["created_at"][:10]
        if (created_from and created_day < created_from) or (created_to and created_day > created_to):
            continue
        details = details_by_job.get(row["job_id"], empty_details)
        if favorite and not details["favorite"]:
            continue
        if keyword and not any(keyword in text.casefold() for text in (
            details["name"], details["notes"], row["experiment"]["filename"],
            row["problem_spec"]["target"]["column"], "#" + row["job_id"],
        )):
            continue
        # 大模型还在写入磁盘时，任务接口可能已经返回完成状态。此时以同一份内存快照为准。
        if row["status"] not in TERMINAL_STATUSES:
            with training_lock:
                current = training_jobs.get(row["job_id"])
                if current and current.experiment:
                    row = _job_metadata(current)
        if status is None or row["status"] == status:
            jobs.append(row)

    jobs.sort(key=lambda row: row["created_at"], reverse=True)
    items = []
    for row in jobs[offset:offset + limit]:
        summary = row["experiment"]
        spec = row["problem_spec"]
        items.append({
            "job_id": row["job_id"],
            **details_by_job.get(row["job_id"], empty_details),
            "dataset_id": row["dataset_id"],
            "filename": summary["filename"],
            "target_col": spec["target"]["column"],
            "problem_type": spec["resolved_type"],
            "algorithm": row["algorithm"],
            "params": row["params"],
            **({"runtime_adjustments": summary["runtime_adjustments"]} if "runtime_adjustments" in summary else {}),
            "feature_columns": row.get("feature_columns"),
            "test_size": row["test_size"],
            "random_state": row["random_state"],
            "status": row["status"],
            **({"error": row.get("error")} if row["status"] == "failed" else {}),
            "created_at": row["created_at"],
            "train_rows": summary.get("train_rows"),
            "test_rows": summary.get("test_rows"),
            "metrics": summary.get("metrics", {}),
        })
    return {"items": items, "total": len(jobs)}


def _existing_submission(request_id: str, digest: Optional[str] = None) -> Optional[Dict[str, Any]]:
    # 另一个进程可能持有执行中的任务。只读持久化的状态，避免将查询时的进度缓存为本地任务。
    job = _restore_job(submission_job_id(request_id), load_result=False)
    if not job or not job.experiment or job.experiment.get("client_request_id") != request_id:
        return None
    if digest is not None and job.experiment.get("request_digest") != digest:
        raise HTTPException(409, "该提交编号已用于另一份训练配置，请核对原任务。")
    return _job_response(job)


@router.get("/submissions/{client_request_id}")
def get_training_submission(client_request_id: SubmissionId, response: Response):
    snapshot = _existing_submission(client_request_id)
    if snapshot is None:
        raise HTTPException(404, "未找到该提交对应的训练任务", headers={"Cache-Control": "no-store"})
    response.headers["Cache-Control"] = "no-store"
    return snapshot


@router.post("/jobs", status_code=status.HTTP_201_CREATED)
def create_training_job(payload: TrainingJobRequest):
    from backend.services.manual_training_weights import WEIGHT_KEYS, encode_class_weights

    request_id = payload.client_request_id
    digest = request_digest(payload) if request_id is not None else None
    submission = {}
    if request_id is not None:
        # 原数据可能已过期。已受理的请求直接返回任务，无需再次读取数据或执行划分。
        existing = _existing_submission(request_id, digest)
        if existing is not None:
            return existing
        submission = {"client_request_id": request_id, "request_digest": digest}
    dataset = _get_dataset(payload.dataset_id)
    spec = _training_problem_spec(dataset, payload.problem_type)
    try:
        validate_algorithm(spec, payload.algorithm)
        feature_columns = _validate_feature_columns(dataset, payload.feature_columns)
        validate_manual_split(dataset.df[dataset.target_col], spec, payload.test_size, payload.random_state)
        if WEIGHT_KEYS.intersection(payload.params):
            from sklearn.preprocessing import LabelEncoder

            classes = None
            if spec.resolved_type != ProblemType.REGRESSION:
                classes = LabelEncoder().fit(dataset.df[dataset.target_col].dropna().unique()).classes_
            encode_class_weights(payload.algorithm, payload.params, classes)
    except ProblemSpecError as exc:
        raise HTTPException(status_code=422, detail=exc.as_detail()) from exc
    job_id = submission_job_id(request_id) if request_id is not None else uuid.uuid4().hex
    now = _now()
    job = TrainingJob(
        job_id=job_id,
        dataset_id=dataset.dataset_id,
        algorithm=payload.algorithm,
        params=payload.params,
        status="queued",
        progress=0,
        created_at=now,
        updated_at=now,
        test_size=payload.test_size,
        random_state=payload.random_state,
        feature_columns=feature_columns,
        problem_spec=spec.to_dict(),
        experiment={"filename": dataset.filename, **submission},
    )
    if request_id is None:
        _persist_job(job)
    elif not claim_submission(runtime_state, JOB_NAMESPACE, _job_metadata(job)):
        # 预检期间，另一请求可能已经先完成入库。
        existing = _existing_submission(request_id, digest)
        if existing is None:
            raise HTTPException(409, "提交记录已变更，请核对训练任务后重试。")
        return existing
    with training_lock:
        # 入库后到登记前，查询或取消接口可能已恢复了同一任务。
        job = training_jobs.setdefault(job_id, job)
    try:
        background_tasks.submit(f"training-{job_id}", _run_training_job, job_id, payload.test_size, payload.random_state)
    except TaskQueueFullError as exc:
        with training_lock:
            job.status = "failed"
            job.error = str(exc)
            job.updated_at = _now()
        _persist_job(job)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return _job_snapshot(job)


def _job_response(job: TrainingJob) -> Dict[str, Any]:
    with training_lock:
        snapshot = _job_snapshot(job)
    # 核验文件不占用全部任务共用的锁，也不把临时状态写回训练记录。
    if job.experiment is not None and snapshot["status"] == "completed":
        snapshot.update(_manual_file_status(job))
    return snapshot


@router.get("/jobs/{job_id}")
def get_training_job(job_id: str):
    return _job_response(_get_job(job_id, load_result=False))


@router.post("/jobs/{job_id}/cancel")
def cancel_training_job(job_id: str):
    job = _get_job(job_id, load_result=False)
    with training_lock:
        if job.status not in TERMINAL_STATUSES:
            if job.experiment is None and training_jobs.get(job_id) is not job:
                raise HTTPException(409, "当前进程未执行该训练任务，无法取消，请刷新任务状态。")
            job.cancel_event.set()
            if job.experiment is not None and job.status == "queued":
                _mark_cancelled(job)
            else:
                job.status = "cancelling"
                job.updated_at = _now()
                # 持久化与响应保持同一状态，避免稍后写回 cancelling 覆盖工作线程的终态。
                _persist_job(job)
            return _job_snapshot(job)
    return _job_response(job)


def _require_training_result(job: TrainingJob) -> Dict[str, Any]:
    if job.status != "completed":
        raise HTTPException(status_code=400, detail=f"任务尚未完成，当前状态：{job.status}")
    if job.result is None:
        raise HTTPException(status_code=410, detail="训练结果文件已缺失或无法读取，请检查结果文件或重新训练。")
    return job.result


def _has_manual_model(result: Dict[str, Any]) -> bool:
    artifact = result.get("_artifact")
    return isinstance(artifact, dict) and artifact.get("model") is not None


def _manual_file_status(job: TrainingJob) -> Dict[str, Any]:
    experiment = job.experiment or {}
    blob = _result_path(job.job_id)
    result_status = file_status(blob, experiment.get("result_file"))
    report_status = "unknown"
    if experiment.get("report_file"):
        report_status = file_status(blob.with_suffix(".json"), experiment["report_file"])
    model_status = _saved_model_status(job)
    return {
        "result_status": result_status,
        "report_status": report_status,
        "model_status": model_status,
        "artifact_path": job.artifact_path if model_status in {"available", "unknown"} else None,
        "can_save_model": result_status in {"available", "unknown"} and (
            job.result is None or _has_manual_model(job.result)
        ),
    }


def _manual_report(job: TrainingJob) -> Dict[str, Any]:
    availability = _manual_file_status(job)
    report = None
    if availability["report_status"] == "available":
        try:
            report = read_report(_result_path(job.job_id).with_suffix(".json"), job.job_id, job.dataset_id)
        except (OSError, ValueError):
            availability["report_status"] = "damaged"
    if report is None:
        # 旧实验只有完整结果。报告丢失时也可回退，但绝不反序列化已知损坏的文件。
        if availability["result_status"] in {"missing", "damaged"}:
            raise HTTPException(410, "实验报告不可用，训练结果文件已缺失或损坏，请恢复原文件或重新训练。")
        result = _require_training_result(_get_job(job.job_id))
        availability["can_save_model"] = _has_manual_model(result)
        report = {key: value for key, value in result.items() if key != "_artifact"}
    return {
        "job_id": job.job_id,
        "dataset_id": job.dataset_id,
        "algorithm": job.algorithm,
        "problem_spec": job.problem_spec,
        "test_ratio": job.test_size,
        "random_state": job.random_state,
        **report,
        **availability,
    }


@router.get("/jobs/{job_id}/result")
def get_training_result(job_id: str):
    snapshot = _get_job(job_id, load_result=False)
    if snapshot.experiment is not None and snapshot.status == "completed":
        return _manual_report(snapshot)
    job = _get_job(job_id)
    result = _require_training_result(job)
    return {key: value for key, value in result.items() if key != "_artifact"}


def _manual_artifact_path(job_id: str) -> tuple[Path, str]:
    directory = ARTIFACT_DIR.resolve()
    destination = directory / f"manual_training_{job_id}.joblib"
    root = PROJECT_ROOT.resolve()
    if destination.parent != directory or not directory.is_relative_to(root) or destination.is_symlink():
        raise HTTPException(status_code=400, detail="无效的模型保存路径")
    return destination, str(destination.relative_to(root))


def _saved_model_status(job: TrainingJob) -> str:
    if not job.artifact_path:
        return "unsaved"
    try:
        destination, relative = _manual_artifact_path(job.job_id)
    except (HTTPException, OSError):
        return "damaged"
    if job.artifact_path != relative:
        return "damaged"
    experiment = job.experiment or {}
    return file_status(destination, experiment.get("artifact_file"), legacy_size=experiment.get("artifact_size"))


def _save_manual_artifact(job: TrainingJob, artifact: Dict[str, Any]) -> tuple[str, bool]:
    """同一训练任务的产物不可变。返回相对路径及本次是否实际写入。"""
    if _saved_model_status(job) == "available":
        return job.artifact_path, False
    destination, relative = _manual_artifact_path(job.job_id)
    try:
        with publish_model(destination, artifact) as signature:
            saved = replace(job, artifact_path=relative, updated_at=_now(), experiment={
                **job.experiment, "artifact_size": signature["size"], "artifact_file": signature,
            })
            _persist_job(saved, write_result=False)
        with training_lock:
            job.updated_at = saved.updated_at
            job.experiment = saved.experiment
            job.artifact_path = relative
        return relative, True
    except Exception as exc:
        logger.error("手动模型保存失败 job=%s error_type=%s", job.job_id, type(exc).__name__)
        raise HTTPException(status_code=500, detail="模型保存失败，请检查存储空间和写入权限后重试。") from exc


@router.post("/jobs/{job_id}/save")
def save_training_result(job_id: str):
    snapshot = _get_job(job_id, load_result=False)
    if snapshot.experiment is not None and snapshot.status == "completed":
        availability = _manual_file_status(snapshot)
        if availability["model_status"] == "available":
            return {"status": "saved", "job_id": job_id, "artifact_path": snapshot.artifact_path}
        if availability["result_status"] in {"missing", "damaged"}:
            raise HTTPException(410, "训练结果文件已缺失或损坏，无法读取模型，请恢复原文件或重新训练。")
    job = _get_job(job_id)
    result = _require_training_result(job)
    if "_artifact" not in result or (job.experiment is not None and not _has_manual_model(result)):
        raise HTTPException(status_code=410, detail="该训练结果仅保留了评估信息，无法保存模型，请重新训练。")
    artifact = result["_artifact"]
    if isinstance(artifact, dict) and "retrain_config" not in artifact:
        # 旧结果首次保存时附加配置，不改写已签名的原训练结果。
        artifact = {**artifact, "retrain_config": manual_config(vars(job), artifact)}
    if job.experiment is not None:
        try:
            with job.save_lock:
                relative_path, written = _save_manual_artifact(job, artifact)
        finally:
            # 并发保存结束后，补上模型写入期间暂缓的淘汰。
            with training_lock:
                _trim_manual_results()
    else:
        relative_path = save_job_artifact(ARTIFACT_DIR, "manual_training", job_id, artifact, PROJECT_ROOT)
        with training_lock:
            job.artifact_path = relative_path
            job.updated_at = _now()
        _persist_job(job)
        written = True
    if written:
        _write_training_baseline(job, relative_path, artifact)
    return {"status": "saved", "job_id": job_id, "artifact_path": relative_path}


def _write_training_baseline(job: TrainingJob, relative_path: str, artifact: dict) -> None:
    """保存模型后写入 MLOps 漂移监控基线（失败不影响保存结果）。"""
    try:
        dataset = _get_dataset(job.dataset_id)
        model_id = f"manual:{Path(relative_path).stem}"
        config = artifact["retrain_config"]
        spec = ProblemSpec.from_dict(artifact.get("problem_spec") or job.problem_spec)
        bundle = prepare_retrain_bundle(dataset.df, config, spec)
        features, _ = fitted_rows(bundle, config)
        write_baseline_for_saved_model(model_id, features, dataset.target_col)
    except Exception as exc:
        logger.warning("训练监控基线写入失败 job=%s：%s", job.job_id, exc)


@router.get("/jobs/{job_id:path}")
async def reject_invalid_job_path(job_id: str):
    validate_entity_id(job_id, "job_id")
    raise HTTPException(status_code=404, detail="未找到训练任务")
