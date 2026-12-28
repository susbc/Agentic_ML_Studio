"""
AutoML jobs API.

The Vue frontend creates a job by uploading a dataset. The backend owns the
whole training lifecycle: target detection, model recommendation, Optuna search,
status recovery, SSE progress, cancellation, result retrieval, and artifact save.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import uuid
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import APIRouter, Form, HTTPException, Query, status
from starlette.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pathlib import Path

from ._common import validate_entity_id
from backend.runtime_state import TaskQueueFullError, background_tasks, runtime_state
from backend.services import automl_storage
from backend.services.automl_evaluation import (
    PREVIEW_CLASS_LIMIT, calibrate_binary_threshold, threshold_comparison, validate_search_split,
)
from backend.services.automl_features import detect_automl_keys, validate_automl_features
from backend.services.automl_inputs import (
    AutoMLForm, fingerprint, inspect_frame, load_source, request_digest,
)
from backend.services.automl_replay import STRATEGY_VERSIONS, retrain_differences
from backend.services.automl_uploads import cache_upload, prune_uploads
from backend.services.mlops_monitoring import write_baseline_for_saved_model
from backend.services.retrain_recipe import (
    automl_config, build_selector_step as _build_selector_step, effective_automl_params as _effective_params,
    fitted_rows, prepare_retrain_bundle,
)
from backend.services.datasets import (
    compute_classification_metrics,
    compute_regression_metrics,
    dataframe_quality_report,
    detect_target_col,
    feature_importance_rows,
    prepare_train_pipeline,
)
from core.automl.problem_spec import (
    ProblemSpec,
    ProblemSpecError,
    ProblemType,
    normalize_problem_type,
    resolve_metric,
    resolve_problem_spec,
    validate_algorithm,
    validate_train_test_split,
)

from core.paths import ARTIFACT_ROOT as PROJECT_ROOT

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/automl", tags=["AutoML"])

ARTIFACT_DIR = PROJECT_ROOT / "saved" / "automl"
TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


@dataclass
class AutoMLJob:
    job_id: str
    status: str
    created_at: str
    updated_at: str
    n_trials: int
    cv_folds: int
    optimization_metric: str
    target_col: str
    decision_summary: Dict[str, Any]
    problem_spec: Dict[str, Any] = field(default_factory=dict)
    candidate_models: List[str] = field(default_factory=list)
    early_stopping_rounds: int = 0
    min_improvement: float = 0.001
    enable_feature_selection: bool = False
    enable_sampling: bool = False
    sampling_negative_ratio: float = 1.0
    progress: int = 0
    current_trial: int = 0
    error: Optional[str] = None
    result: Optional[Dict[str, Any]] = None
    artifact_path: Optional[str] = None
    events: List[Dict[str, Any]] = field(default_factory=list)
    request_digest: str = ""
    test_size: Optional[float] = None
    random_state: int = 42
    excluded_columns: List[str] = field(default_factory=list)
    best_value: Optional[float] = None
    best_model: Optional[str] = None
    signatures: Dict[str, Any] = field(default_factory=dict)
    save_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    queued_task: Future | None = field(default=None, repr=False)
    save_requests: int = field(default=0, repr=False)


automl_jobs: Dict[str, AutoMLJob] = {}
jobs_lock = threading.RLock()
JOB_NAMESPACE = "automl_jobs"
INPUT_BLOB_NAMESPACE = "automl_job_inputs"
RESULT_BLOB_NAMESPACE = "automl_job_results"


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _job_metadata(job: AutoMLJob) -> Dict[str, Any]:
    # Never deepcopy a fitted model or a threading primitive into the SQLite snapshot.
    transient = {"result", "save_lock", "cancel_event", "queued_task", "save_requests"}
    return {
        **{key: value for key, value in vars(job).items() if key not in transient},
        "has_result": job.status == "completed",
    }


def _persist_job(job: AutoMLJob) -> None:
    """Only _publish_result writes model blobs. A status change must never rewrite them."""
    with jobs_lock:
        runtime_state.put(JOB_NAMESPACE, job.job_id, _job_metadata(job))


def _submission_job_id(client_request_id: str) -> str:
    validate_entity_id(client_request_id, "client_request_id", automl_storage.SUBMISSION_ID)
    return uuid.uuid5(uuid.NAMESPACE_URL, "automl/submissions/" + client_request_id).hex


def _lookup_submission(client_request_id: str, digest: str | None = None) -> Optional[AutoMLJob]:
    # Read the durable receipt even when a different worker accepted the request.
    job = _restore_job(_submission_job_id(client_request_id))
    if job is not None and digest is not None and job.request_digest != digest:
        raise HTTPException(409, "此提交编号已用于其他训练数据或参数，请核对原任务。")
    return job


def _claim_submission(job: AutoMLJob) -> bool:
    with jobs_lock:
        if not automl_storage.claim_submission(runtime_state, JOB_NAMESPACE, _job_metadata(job)):
            return False
        automl_jobs[job.job_id] = job
        return True


def _from_metadata(payload: dict) -> AutoMLJob:
    fields = dict(payload)
    fields.pop("has_result", None)
    if not fields.get("problem_spec"):
        fields["problem_spec"] = _legacy_classification_problem_spec()
    return AutoMLJob(**fields)


def _restore_job(job_id: str) -> Optional[AutoMLJob]:
    payload = runtime_state.get(JOB_NAMESPACE, job_id)
    return _from_metadata(payload) if payload else None


def _input_path(job_id: str) -> Path:
    validate_entity_id(job_id, "job_id")
    return runtime_state.blob_dir / INPUT_BLOB_NAMESPACE / f"{job_id}.joblib"


def _load_job_input(job: AutoMLJob) -> pd.DataFrame:
    if automl_storage.readable(_input_path(job.job_id), job.signatures.get("input")):
        try:
            frame = runtime_state.load_blob(INPUT_BLOB_NAMESPACE, job.job_id)
            if isinstance(frame, pd.DataFrame) and job.target_col in frame.columns:
                return frame
        except Exception:
            logger.warning("AutoML 输入不可读 job=%s", job.job_id)
    raise HTTPException(410, "原训练数据缺失或损坏，请重新选择数据。")


def _result_path(job_id: str) -> Path:
    validate_entity_id(job_id, "job_id")
    return runtime_state.blob_dir / RESULT_BLOB_NAMESPACE / f"{job_id}.joblib"


def _trim_history(current: AutoMLJob) -> None:
    """Keep a small LRU of results and metadata, never evict active jobs or saves."""
    if automl_jobs.get(current.job_id) is current:
        automl_jobs.pop(current.job_id)
        automl_jobs[current.job_id] = current
    if current.result is not None:
        cached = [job for job in automl_jobs.values() if job.result is not None]
        for old in cached[:-automl_storage.RESULT_CACHE_SIZE]:
            old.result = None
    if len(automl_jobs) <= automl_storage.HISTORY_CACHE_SIZE:
        return
    history = [
        key for key, item in automl_jobs.items()
        if item.status in TERMINAL_STATUSES and item.result is None and not item.save_requests
    ]
    for key in history[:-automl_storage.HISTORY_CACHE_SIZE]:
        automl_jobs.pop(key)


def _publish_result(job: AutoMLJob, result: dict, trial_count: int) -> None:
    """Stage both files before atomically committing completion or honouring cancellation."""
    blob = _result_path(job.job_id)
    committed = False
    try:
        signatures = dict(job.signatures)
        if not job.cancel_event.is_set():
            automl_storage.validate_report(result, job.job_id)
            runtime_state.save_blob(RESULT_BLOB_NAMESPACE, job.job_id, result)
        if not job.cancel_event.is_set():
            signatures["result"] = automl_storage.file_signature(blob)
            signatures["report"] = automl_storage.write_report(blob.with_suffix(".json"), result)
        with jobs_lock:
            if job.cancel_event.is_set():
                if job.status != "cancelled":
                    job.status = "cancelled"
                    _append_event(job, {"event": "done", "status": "cancelled", "message": "AutoML 任务已取消"})
                return
            now = _now()
            event = {
                "event": "done", "status": "completed", "progress": 100, "timestamp": now,
                "problem_spec": job.problem_spec, "message": "AutoML 全流程完成",
            }
            changes = {
                "status": "completed", "progress": 100, "current_trial": trial_count,
                "best_value": result["best_value"], "best_model": result["best_model"],
                "signatures": signatures, "updated_at": now, "events": [*job.events, event], "result": result,
            }
            _persist_job(replace(job, **changes))
            committed = True
            # Existing event streams and cancellation requests hold the original job object.
            vars(job).update(changes)
            _trim_history(job)
    except Exception as exc:
        raise RuntimeError("AutoML 训练结果写入失败，请检查存储空间和写入权限后重新训练。") from exc
    finally:
        if not committed:
            for path in (blob, blob.with_suffix(".json")):
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    logger.warning("未发布的 AutoML 结果清理失败 job=%s", job.job_id)


def _legacy_classification_problem_spec() -> Dict[str, Any]:
    """Provide task metadata for persisted pre-schema-v3 AutoML jobs."""
    payload = resolve_problem_spec(pd.Series([0, 1]), "legacy_target", "binary").to_dict()
    payload["source"] = "legacy_compatibility"
    return payload


def recover_interrupted_automl_jobs() -> int:
    """Mark process-local searches interrupted by a prior server exit as failed."""
    recovered = 0
    for payload in runtime_state.list(JOB_NAMESPACE):
        if payload.get("status") not in {"queued", "running", "cancelling"}:
            continue
        payload["status"] = "failed"
        payload["error"] = "服务曾重启，原 AutoML 进程已中断，请重新提交任务"
        payload["updated_at"] = _now()
        problem_spec = payload.setdefault("problem_spec", _legacy_classification_problem_spec())
        events = payload.setdefault("events", [])
        events.append(
            {
                "timestamp": payload["updated_at"],
                "problem_spec": problem_spec,
                "event": "error",
                "status": "failed",
                "message": payload["error"],
            }
        )
        runtime_state.put(JOB_NAMESPACE, payload["job_id"], payload)
        recovered += 1
    return recovered


def prune_automl_runtime(retention_days: int) -> int:
    """Remove expired terminal AutoML metadata, inputs, events, and results."""
    prune_uploads(runtime_state)
    cutoff = datetime.now() - timedelta(days=retention_days)
    removed = 0
    for payload in runtime_state.list(JOB_NAMESPACE):
        try:
            expired = datetime.fromisoformat(payload["updated_at"]) < cutoff
        except (KeyError, TypeError, ValueError):
            expired = False
        if payload.get("status") not in TERMINAL_STATUSES or not expired:
            continue
        job_id = payload["job_id"]
        with jobs_lock:
            job = automl_jobs.get(job_id)
            if job and (job.save_requests or job.save_lock.locked() or job.updated_at != payload["updated_at"]):
                continue
            runtime_state.delete(JOB_NAMESPACE, job_id, (INPUT_BLOB_NAMESPACE, RESULT_BLOB_NAMESPACE))
            runtime_state.delete(automl_storage.DETAILS_NAMESPACE, job_id)
            _result_path(job_id).with_suffix(".json").unlink(missing_ok=True)
            automl_jobs.pop(job_id, None)
        removed += 1
    return removed


def _safe_job(job_id: str) -> AutoMLJob:
    validate_entity_id(job_id, "job_id")
    with jobs_lock:
        job = automl_jobs.get(job_id)
        if job is None:
            job = _restore_job(job_id)
            if job is not None:
                automl_jobs[job_id] = job
        if job is not None and job.status in TERMINAL_STATUSES and job.result is None:
            _trim_history(job)
    if job is None:
        raise HTTPException(status_code=404, detail="未找到 AutoML 任务")
    return job


def _job_snapshot(job: AutoMLJob, details: dict | None = None, *, compact: bool = False) -> Dict[str, Any]:
    with jobs_lock:
        # A cursor always describes the exact set of trials in the same snapshot.
        internal = {"request_digest", "signatures", "events", "has_result"}
        snapshot = {key: value for key, value in _job_metadata(job).items() if key not in internal}
        snapshot["event_cursor"] = len(job.events)
        if not compact:
            snapshot["trial_history"] = [
                {key: value for key, value in event.items() if key != "problem_spec"}
                for event in job.events if event.get("event") == "trial"
            ]
        snapshot["status_message"] = next(
            (event["message"] for event in reversed(job.events) if event.get("message")), ""
        )
        if snapshot["best_value"] is None:
            snapshot["best_value"] = next(
                (trial["best_value"] for trial in reversed(job.events)
                 if trial.get("event") == "trial" and trial.get("best_value") is not None), None
            )
    snapshot.update(details if details is not None else automl_storage.experiment_details(runtime_state, job.job_id))
    snapshot["input_available"] = automl_storage.readable(_input_path(job.job_id), job.signatures.get("input"))
    snapshot["retrain_available"] = snapshot["input_available"] and not job.decision_summary.get("dataset_id")
    if snapshot["status"] == "completed":
        snapshot.update(automl_storage.availability(job, _result_path(job.job_id), ARTIFACT_DIR, PROJECT_ROOT))
    return snapshot


def _append_event(job: AutoMLJob, event: Dict[str, Any]) -> None:
    with jobs_lock:
        if job.cancel_event.is_set() and event.get("status") == "running":
            return
        event = {"timestamp": _now(), "problem_spec": job.problem_spec, **event}
        job.events.append(event)
        job.updated_at = event["timestamp"]
        _persist_job(job)
        if job.status in TERMINAL_STATUSES:
            _trim_history(job)


def _eda_summary(df: pd.DataFrame, target_col: str, key_cols: List[str]) -> Dict[str, Any]:
    feature_df = df.drop(columns=[target_col, *key_cols], errors="ignore")
    target = df[target_col]
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "target_col": target_col,
        "feature_count": int(feature_df.shape[1]),
        "numeric_features": int(len(feature_df.select_dtypes(include=[np.number]).columns)),
        "categorical_features": int(len(feature_df.select_dtypes(include=["object", "category"]).columns)),
        "missing_rate": round(float(feature_df.isna().sum().sum()) / max(feature_df.size, 1), 4),
        "target_classes": int(target.nunique(dropna=True)),
        "key_columns": key_cols,
        "quality": dataframe_quality_report(df, target_col),
    }


def _parse_candidate_models(candidate_models: Optional[str]) -> Optional[List[str]]:
    if not candidate_models:
        return None
    try:
        parsed = json.loads(candidate_models)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="candidate_models 必须是 JSON 数组") from exc
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise HTTPException(status_code=400, detail="candidate_models 必须是字符串数组")
    if not parsed:
        raise HTTPException(status_code=400, detail="candidate_models 不能为空数组")
    return parsed


def _recommend_models(
    feature_df: pd.DataFrame,
    target: pd.Series,
    requested: Optional[List[str]],
    spec: ProblemSpec,
) -> Dict[str, Any]:
    if requested is not None:
        return {
            "candidate_models": requested,
            "recommendation_reason": "使用手动指定的候选模型。",
            "recommendation_source": "user",
        }

    allowed = spec.algorithms
    regression = spec.resolved_type == ProblemType.REGRESSION
    baseline = "linear_regression" if regression else "logistic_regression"

    def candidates(ranked):
        # Keep one simple reference in the three-model shortlist, even when boosters rank highest.
        compatible = list(dict.fromkeys(name for name in [*ranked, *allowed] if name in allowed))
        if baseline in compatible and baseline not in compatible[:3]:
            return [*compatible[:2], baseline]
        return compatible[:3]

    if regression:
        # Repeated numeric values are not class imbalance. Use only training features to rank regressors.
        n = len(feature_df)
        if n < 1000:
            ranked = [baseline, "random_forest", "lightgbm"]
            reason = "训练样本较少，优先比较线性回归、随机森林与梯度提升树。"
        else:
            ranked = ["lightgbm", "xgboost", baseline]
            reason = "采用梯度提升树搜索非线性关系，并用线性回归作为基准。"
        return {
            "candidate_models": candidates(ranked),
            "recommendation_reason": f"回归训练集共 {n:,} 行。{reason}",
            "recommendation_source": "heuristic",
        }

    try:
        from model_code.auto_selector import AutoModelSelector

        recommendation = AutoModelSelector.recommend(feature_df, target)
        return {
            "candidate_models": candidates(recommendation["candidates"]),
            "recommendation_reason": recommendation["reason"].replace(
                "CatBoost 原生支持类别特征，无需独热编码", "CatBoost 可比较类别特征的非线性关系，本次使用统一独热编码"
            ).rstrip("。") + "。加入逻辑回归作为分类基准。",
            "recommendation_source": "heuristic",
            "selector_analysis": recommendation.get("analysis", {}),
        }
    except Exception as exc:
        logger.warning("AutoML model recommendation failed: %s", exc)
        return {
            "candidate_models": candidates(["random_forest", baseline]),
            "recommendation_reason": "自动推荐暂不可用，使用包含逻辑回归基准的默认候选模型。",
            "recommendation_source": "fallback",
        }


def _suggest_params(trial, model_name: str) -> Dict[str, Any]:
    if model_name == "logistic_regression":
        return {
            "C": trial.suggest_float("C", 0.01, 10.0, log=True),
        }
    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 140),
            "max_depth": trial.suggest_int("max_depth", 3, 14),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 5),
        }
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 240),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 96),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 220),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
        }
    if model_name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 80, 220),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
            "depth": trial.suggest_int("depth", 3, 9),
        }
    if model_name == "linear_regression":
        return {}
    raise ValueError(f"没有为 {model_name} 定义 AutoML 搜索空间")


def _check_candidates(recommendation: dict, spec: ProblemSpec, form: AutoMLForm, summary: dict) -> None:
    """Construct estimators without fitting. Only automatic recommendations may substitute models."""
    try:
        import optuna
        from model_code.model_factory import ModelFactory
        if not callable(optuna.create_study):
            raise ImportError
    except (ImportError, AttributeError, OSError) as exc:
        raise ValueError("自动搜索组件不可用，请检查 Optuna 和模型运行环境") from exc

    original = recommendation["candidate_models"]
    fixed = recommendation["recommendation_source"] == "user" or bool(form.retrain_job_id)
    pool = original if fixed else list(dict.fromkeys([*original, *spec.algorithms]))
    available, unavailable = [], []
    for name in pool:
        if len(available) == len(original):
            break
        try:
            task = spec.resolved_type.value
            ModelFactory.build(name, task_type=task, params=_effective_params(name, task, form.random_state, {}))
        except MemoryError:
            raise
        except Exception as exc:
            logger.warning("AutoML candidate unavailable: %s (%s)", name, type(exc).__name__)
            unavailable.append(name)
        else:
            available.append(name)
    if not unavailable:
        return
    summary["unavailable_models"] = unavailable
    names = "、".join(ModelFactory.get_display_name(name) for name in unavailable)
    if fixed or not available:
        raise ValueError(f"无法初始化候选模型 {names}，请检查运行依赖或调整候选模型。")
    recommendation["candidate_models"] = available
    recommendation["recommendation_reason"] = "已跳过无法初始化的模型，按任务类型从其余可用模型中推荐。"


def _training_partitions(df, target, ignored, spec, test_size, seed, folds, metric, group):
    """Use identical deterministic partitions in preflight, submission and the worker."""
    if group:
        from backend.services.automl_partitions import group_cv, prepare_group_pipeline

        bundle = prepare_group_pipeline(
            df, target, [*ignored, group], group_col=group, test_size=test_size, random_state=seed,
            problem_spec=spec, cv_folds=folds, metric=metric,
        )
        return bundle, group_cv(bundle, df, group, folds, seed, metric=metric)
    bundle = prepare_train_pipeline(
        df, target, ignored, test_size=test_size, random_state=seed, problem_spec=spec,
    )
    return bundle, _cross_validator(spec.resolved_type.value, folds, seed)


def _scoring(metric: str, resolved_type: str) -> str:
    mapping = {
        "accuracy": "accuracy",
        "f1": "f1_weighted",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "r2": "r2",
    }
    if metric == "roc_auc":
        return "roc_auc" if resolved_type == ProblemType.BINARY.value else "roc_auc_ovr_weighted"
    return mapping[metric]


def _readable_cv_value(metric: str, scores: np.ndarray) -> float:
    mean = float(np.mean(scores))
    return -mean if metric in {"rmse", "mae"} else mean


def _optimization_direction(spec: ProblemSpec, metric: str) -> str:
    return spec.metric_directions[metric]


def _cross_validator(resolved_type: str, cv_folds: int, random_state: int = 42):
    from backend.services.automl_search import cross_validator

    return cross_validator(resolved_type, cv_folds, random_state)


class _TrialFailure(Exception):
    """An estimator or scorer failed. Other candidates can still be tried."""


class _SearchCancelled(Exception):
    """Cancellation between search, calibration, fitting and evaluation."""


def _run_job(
    job_id: str,
    df: Optional[pd.DataFrame] = None,
    candidate_models: Optional[List[str]] = None,
) -> None:
    import optuna
    from sklearn.base import clone
    from sklearn.metrics import get_scorer
    from sklearn.model_selection import cross_val_score
    from sklearn.pipeline import Pipeline

    from backend.services.automl_folds import FoldCache
    from backend.services.automl_search import (
        SampledClassifier, SearchBudget, binary_classification_score, evaluation_diagnostics, parameter_importance,
        sample_negative_rows, validate_search_cv,
    )
    from backend.services.manual_training_diagnostics import EvaluationPredictions
    from model_code.model_factory import ModelFactory

    job = _safe_job(job_id)

    def check_cancel() -> None:
        if job.cancel_event.is_set():
            raise _SearchCancelled()

    def stage(message: str) -> None:
        with jobs_lock:
            check_cancel()
            _append_event(job, {"event": "status", "status": "running", "message": message})

    try:
        with jobs_lock:
            job.queued_task = None
            if job.status in TERMINAL_STATUSES:
                return
            check_cancel()
            job.status = "running"
            stage("正在准备训练数据")
        if df is None:
            df = _load_job_input(job)
        check_cancel()
        candidate_models = list(dict.fromkeys(
            candidate_models or job.candidate_models or job.decision_summary["candidate_models"]
        ))
        key_cols = [*job.decision_summary.get("key_columns", []), *job.excluded_columns]
        spec = ProblemSpec.from_dict(job.problem_spec) if job.problem_spec else resolve_problem_spec(
            df[job.target_col], job.target_col, "auto"
        )
        if not job.problem_spec:
            job.problem_spec = spec.to_dict()
        task_type = spec.resolved_type.value
        seed = job.random_state
        group = job.decision_summary.get("group_column")
        bundle, cv = _training_partitions(
            df, job.target_col, key_cols, spec, job.test_size, seed, job.cv_folds, job.optimization_metric, group,
        )
        validate_search_cv(
            spec, bundle.y_train, job.cv_folds, job.optimization_metric,
            job.enable_sampling, job.sampling_negative_ratio, seed, cv=cv if group else None,
        )
        stage(f"正在搜索候选模型，每次试验执行 {job.cv_folds} 折验证")
        direction = _optimization_direction(spec, job.optimization_metric)
        budget = SearchBudget(candidate_models, job.n_trials)
        sampler = optuna.samplers.TPESampler(seed=seed, n_startup_trials=budget.startup)
        study = optuna.create_study(direction=direction, sampler=sampler)
        # Cover distinct models first so one broken dependency cannot consume the whole budget.
        for name in candidate_models[:job.n_trials]:
            study.enqueue_trial({"model_type": name})
        trial_history: List[Dict[str, Any]] = []
        scorer = get_scorer(_scoring(job.optimization_metric, task_type))

        def score_fold(estimator, X, y):
            check_cancel()
            if spec.resolved_type == ProblemType.BINARY and job.optimization_metric in {"accuracy", "f1"}:
                value = binary_classification_score(estimator, X, y, job.optimization_metric)
            else:
                value = scorer(estimator, X, y)
            check_cancel()
            if not np.isfinite(value):
                raise ValueError("验证分数无效，请检查目标列分布和优化指标")
            return value

        def validation_steps():
            steps = [("prep", clone(bundle.preprocessor))]
            if job.enable_feature_selection:
                steps.append(("select", _build_selector_step(task_type, seed)))
            return steps

        def validation_model(model):
            # Calibration and uncached CV always fit their own preprocessing.
            pipeline = Pipeline([*validation_steps(), ("model", model)])
            if job.enable_sampling:
                return SampledClassifier(pipeline, job.sampling_negative_ratio, seed)
            return pipeline

        def sample_fold(X, y):
            return sample_negative_rows(X, y, job.sampling_negative_ratio, seed)

        fold_cache = FoldCache(
            bundle.X_train, bundle.y_train, cv, validation_steps, check_cancel,
            sample_fold if job.enable_sampling else None,
        )

        def objective(trial) -> float:
            model_name = trial.suggest_categorical("model_type", candidate_models)
            try:
                check_cancel()
                params = _effective_params(model_name, task_type, seed, _suggest_params(trial, model_name))
                if budget.duplicate(model_name, params):
                    raise optuna.TrialPruned("已评估相同模型及参数")
                trial.set_user_attr("effective_params", params)
                model = ModelFactory.build(model_name, task_type=task_type, params=params)
                scores = fold_cache.scores(model, score_fold) if budget.limit > 1 else None
                if scores is None:
                    check_cancel()
                    scores = cross_val_score(
                        validation_model(model), bundle.X_train, bundle.y_train, cv=cv,
                        scoring=score_fold, n_jobs=1, error_score="raise",
                    )
                readable = -scores if job.optimization_metric in {"rmse", "mae"} else scores
                trial.set_user_attr("fold_scores", readable.tolist())
                trial.set_user_attr("fold_std", float(np.std(readable)))
                return _readable_cv_value(job.optimization_metric, scores)
            except _SearchCancelled as exc:
                raise optuna.TrialPruned("用户取消任务") from exc
            except (MemoryError, optuna.TrialPruned):
                raise
            except Exception as exc:
                reason = (str(exc).strip() or type(exc).__name__)[:500]
                trial.set_user_attr("error", reason)
                raise _TrialFailure(reason) from exc

        def callback(study_obj, trial) -> None:
            with jobs_lock:
                if job.cancel_event.is_set():
                    study_obj.stop()
                    return
                params = dict(trial.params)
                if trial.state == optuna.trial.TrialState.PRUNED:
                    budget.retry(study_obj, params["model_type"])
                    return
                if trial.value is not None:
                    job.best_value = float(study_obj.best_value)
                    job.best_model = study_obj.best_params["model_type"]
                job.current_trial = len(trial_history) + 1
                job.progress = min(95, int(job.current_trial * 95 / budget.limit))
                event = {
                    "event": "trial", "status": "running", "trial_number": len(trial_history),
                    "value": float(trial.value) if trial.value is not None else None,
                    "best_value": job.best_value, "params": params, "model_type": params.get("model_type"),
                    "progress": job.progress,
                }
                if trial.value is None:
                    event["error"] = trial.user_attrs.get("error", "本次试验未产生有效分数")
                else:
                    event.update(fold_scores=trial.user_attrs["fold_scores"], fold_std=trial.user_attrs["fold_std"])
                trial_history.append(event)
                _append_event(job, event)
                if len(trial_history) >= budget.limit:
                    study_obj.stop()

        # 平台期早停（移植自历史 AutoTrainer.check_early_stopping）：
        # 连续 early_stopping_rounds 轮改进幅度不足 min_improvement 即停止搜索
        early_stop = {"triggered": False, "best": None, "stale": 0}

        def early_stopping_callback(study_obj, trial) -> None:
            if job.early_stopping_rounds <= 0 or trial.value is None or job.cancel_event.is_set():
                return
            value = float(trial.value)
            best = early_stop["best"]
            if direction == "minimize":
                improved = best is None or value < best - job.min_improvement
            else:
                improved = best is None or value > best + job.min_improvement
            if improved:
                early_stop["best"] = value
                early_stop["stale"] = 0
                return
            early_stop["stale"] += 1
            if (early_stop["stale"] >= job.early_stopping_rounds
                    and len(candidate_models) <= len(trial_history) < budget.limit):
                early_stop["triggered"] = True
                study_obj.stop()

        try:
            study.optimize(
                objective,
                # The callback stops at the evaluation budget or the consecutive duplicate limit.
                n_trials=None,
                callbacks=[callback, early_stopping_callback],
                catch=(_TrialFailure,),
                show_progress_bar=False,
            )
        finally:
            fold_cache.close()

        check_cancel()
        if job.best_value is None:
            reason = trial_history[-1]["error"] if trial_history else "候选模型没有产生可用分数"
            raise ValueError(f"全部 {len(trial_history)} 次试验失败。最后一次失败原因为 {reason}")
        if early_stop["triggered"]:
            stage(f"触发早停，已完成 {len(trial_history)}/{job.n_trials} 次试验")
        search_summary = budget.summary(trial_history, study.best_value, early_stop["triggered"])

        best_model_name = study.best_params["model_type"]
        best_params = study.best_trial.user_attrs["effective_params"]
        best_model = ModelFactory.build(best_model_name, task_type=task_type, params=best_params)
        calibration = None if spec.resolved_type == ProblemType.REGRESSION else {
            "threshold": 0.5,
            "source": "default",
            "calibration_size": 0,
        }
        if spec.resolved_type == ProblemType.BINARY:
            stage("正在确定二分类决策阈值")
            from backend.services.automl_partitions import training_groups

            calibration = calibrate_binary_threshold(
                validation_model(clone(best_model)), bundle.X_train, bundle.y_train,
                metric=job.optimization_metric, random_state=seed, groups=training_groups(bundle, df, group),
            )
        stage("正在拟合最佳模型")
        X_train, y_train = bundle.X_train, bundle.y_train
        sampling_info = None
        if job.enable_sampling:
            X_train, y_train, sampling_info = sample_negative_rows(
                X_train, y_train, job.sampling_negative_ratio, seed,
            )
        check_cancel()
        preprocessor = clone(bundle.preprocessor).fit(X_train)
        X_train_transformed = preprocessor.transform(X_train)
        X_test_transformed = preprocessor.transform(bundle.X_test)
        transformed_names = [str(name) for name in preprocessor.get_feature_names_out()]

        # 特征选择（可选）：在全部训练集上拟合选择器并随 artifact 持久化，
        # 推理侧 predict_with_artifact 会复用同一 selector，保证训练/推理一致
        feature_selector = None
        feature_selection_info: Optional[Dict[str, Any]] = None
        if job.enable_feature_selection:
            check_cancel()
            selector = _build_selector_step(task_type, seed)
            selector.fit(X_train_transformed, y_train)
            support = selector.get_support()
            if int(support.sum()) > 0:
                feature_selector = selector
                X_train_transformed = selector.transform(X_train_transformed)
                X_test_transformed = selector.transform(X_test_transformed)
                transformed_names = [name for name, keep in zip(transformed_names, support) if keep]
                feature_selection_info = {
                    "enabled": True,
                    "applied": True,
                    "threshold": "median",
                    "original_feature_count": int(len(support)),
                    "selected_feature_count": int(support.sum()),
                }
            else:
                logger.warning("特征选择未保留任何特征，回退为使用全部特征")
                feature_selection_info = {
                    "enabled": True,
                    "applied": False,
                    "reason": "选择器未保留任何特征，已回退为全部特征",
                }

        check_cancel()
        best_model.fit(X_train_transformed, y_train)
        stage("正在评估独立测试集并生成报告")
        captured = EvaluationPredictions(best_model, regression=spec.resolved_type == ProblemType.REGRESSION)
        if spec.resolved_type == ProblemType.REGRESSION:
            metrics = compute_regression_metrics(captured, X_test_transformed, bundle.y_test)
        else:
            metrics = compute_classification_metrics(
                captured,
                X_test_transformed,
                bundle.y_test,
                decision_threshold=float(calibration["threshold"]) if calibration else 0.5,
            )
            if spec.resolved_type == ProblemType.BINARY:
                calibration["comparison"] = threshold_comparison(bundle.y_test, captured.values, calibration["threshold"])
        check_cancel()
        diagnostics = evaluation_diagnostics(bundle.y_test, captured.values, bundle.label_encoder, metrics, seed)
        diagnostics.update(parameter_importance(study, best_model_name, seed))
        feature_importance = feature_importance_rows(best_model, transformed_names)

        result = {
            "job_id": job_id,
            "status": "completed",
            "best_model": best_model_name,
            "best_params": {"model_type": best_model_name, **best_params},
            "best_value": float(study.best_value),
            "metrics": metrics,
            "diagnostics": diagnostics,
            "trial_history": trial_history,
            "decision_summary": job.decision_summary,
            "problem_spec": spec.to_dict(),
            "feature_importance": feature_importance,
            "feature_columns": bundle.feature_columns,
            "threshold_calibration": calibration,
            "search_summary": search_summary,
            "early_stopped": early_stop["triggered"],
            "feature_selection": feature_selection_info,
            "sampling": sampling_info,
            "_artifact": {
                "artifact_schema_version": 3,
                "problem_type": spec.resolved_type.value,
                "problem_spec": spec.to_dict(),
                "metric_directions": spec.metric_directions,
                "model": best_model,
                "preprocessor": preprocessor,
                "feature_selector": feature_selector,
                "label_encoder": bundle.label_encoder,
                "feature_columns": bundle.feature_columns,
                "decision_threshold": float(calibration["threshold"]) if calibration else None,
                "threshold_calibration": calibration,
                "decision_summary": job.decision_summary,
                "metrics": metrics,
            },
        }
        result["_artifact"]["retrain_config"] = automl_config(vars(job), result)
        check_cancel()
        _publish_result(job, result, len(trial_history))
    except Exception as exc:
        with jobs_lock:
            if job.status in TERMINAL_STATUSES:
                return
            if job.cancel_event.is_set():
                job.status = "cancelled"
                _append_event(job, {"event": "done", "status": "cancelled", "message": "AutoML 任务已取消"})
            else:
                logger.exception("AutoML job failed: %s", exc)
                job.status = "failed"
                job.error = str(exc.detail) if isinstance(exc, HTTPException) else str(exc)
                _append_event(job, {"event": "error", "status": "failed", "message": job.error})


def _read_snapshot(job_id: str):
    job = _safe_job(job_id)
    source = job.decision_summary
    if source.get("dataset_id"):
        raise HTTPException(409, "此实验依赖受管数据版本，无法直接使用快照重训")
    return _load_job_input(job), {
        "source_job_id": job_id, "default_target": job.target_col,
        "source_label": source.get("source_label", f"实验 #{job_id[:8]}"),
        "filename": source.get("filename", f"实验 #{job_id[:8]}"),
    }


def _prepare_search(form: AutoMLForm, df: pd.DataFrame, source: dict, preview: bool):
    """Preview and enqueue use the same split, sampling rules and candidate selection."""
    from backend.services.automl_search import validate_search_cv

    signature = fingerprint(df)
    if form.dataset_fingerprint and signature != form.dataset_fingerprint:
        raise HTTPException(409, "训练数据与预检版本不一致，请重新预检")
    digest = request_digest(form, signature, source)
    if not preview and form.client_request_id:
        existing = _lookup_submission(form.client_request_id, digest)
        if existing is not None:
            return _job_snapshot(existing)

    target = detect_target_col(df, form.target_col or source.get("default_target"))
    group = form.group_column or None
    detected = [name for name in detect_automl_keys(df, target) if name != group]
    summary = inspect_frame(df, target, detected) if preview else {}
    summary.update(source, dataset_fingerprint=signature, target_col=target, detected_keys=detected,
                   strategy_versions=STRATEGY_VERSIONS.copy())
    try:
        if group:
            if group not in df.columns or group == target:
                raise ValueError("请选择数据中存在且不同于目标列的分组列")
            summary["group_column"] = group
        excluded = [name for name in form.exclusions(df.columns, target) if name != group]
        retained = form.retained(df.columns, target)
        if group in retained:
            raise ValueError("分组列用于隔离同组样本，不能同时作为输入特征")
        if set(retained).intersection(excluded):
            raise ValueError("同一字段不能同时保留和排除，请重新选择")
        retained_set = set(retained)
        keys = [name for name in detected if name not in retained_set]
        summary.update(key_columns=keys, retained_keys=[name for name in detected if name in retained_set])
        ignored = list(dict.fromkeys([*keys, *excluded]))
        spec = resolve_problem_spec(df[target], target, form.problem_type)
        metric = resolve_metric(spec, form.optimization_metric)
        summary.update(problem_spec=spec.to_dict(), optimization_metric=metric)
        if form.enable_sampling and spec.resolved_type != ProblemType.BINARY:
            raise ProblemSpecError("unsupported_sampling_task", "enable_sampling", "智能采样当前仅支持二分类任务")
        requested = _parse_candidate_models(form.candidate_models)
        if requested:
            requested = list(dict.fromkeys(requested))
            for model in requested:
                validate_algorithm(spec, model)
        valid_rows = int(df[target].count())
        test_size = form.test_size or (0.25 if valid_rows >= 20 else 0.3)
        if not group:
            validate_train_test_split(spec, df[target], test_size)
        bundle, cv = _training_partitions(
            df, target, ignored, spec, test_size, form.random_state, form.cv_folds, metric, group,
        )
        features = bundle.X_train
        summary.update(train_rows=len(features), test_rows=len(bundle.y_test), test_size=test_size,
                       feature_count=len(bundle.feature_columns), feature_columns=bundle.feature_columns)
        validate_search_split(
            bundle, form.cv_folds, form.enable_sampling, form.sampling_negative_ratio, summary,
            preview=preview, cv=cv if group else None,
        )
        validate_automl_features(bundle, df[target], summary, preview=preview)
        summary["cv"] = validate_search_cv(
            spec, bundle.y_train, form.cv_folds, metric, form.enable_sampling,
            form.sampling_negative_ratio, form.random_state, cv=cv if group else None,
        )
        from backend.services.automl_partitions import inspect_partitions

        inspect_partitions(
            bundle, df, cv, summary, group_col=group, enable_sampling=form.enable_sampling,
            negative_ratio=form.sampling_negative_ratio, random_state=form.random_state, metric=metric,
        )
        # Neither the holdout nor its diagnostics influence model selection.
        recommendation = _recommend_models(features, bundle.y_train, requested, spec)
        _check_candidates(recommendation, spec, form, summary)
    except (TypeError, ValueError, HTTPException) as exc:
        if isinstance(exc, TypeError):
            detail = "字段包含不兼容的数据类型，请统一为文本或数值后重试"
        elif isinstance(exc, ProblemSpecError):
            detail = exc.as_detail()
        elif isinstance(exc, HTTPException):
            detail = exc.detail
        else:
            detail = str(exc)
        if preview:
            # A blocked split may have no encoded partitions. Still show the least common labels.
            resolved = summary.get("problem_spec", {}).get("resolved_type")
            if not summary.get("classes") and resolved in {ProblemType.BINARY.value, ProblemType.MULTICLASS.value}:
                counts = df[target].value_counts()
                summary["classes"] = [
                    {"label": str(k), "count": int(v)} for k, v in counts.nsmallest(PREVIEW_CLASS_LIMIT).items()
                ]
                summary["class_count"] = len(counts)
            return {**summary, "blocked": True, "message": detail.get("message") if isinstance(detail, dict) else detail}
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(422, detail) from exc

    summary.update(recommendation)
    original_config = {
        "problem_type": normalize_problem_type(form.problem_type).value,
        "optimization_metric": "auto" if form.optimization_metric == "auto" else metric,
        "candidate_models": requested,
    }
    if form.retrain_job_id:
        original = _safe_job(form.retrain_job_id)
        differences = retrain_differences(original, form, summary, df.columns)
        if differences:
            message = "原配置重训已暂停，请核对以下差异。"
            if preview:
                return {**summary, "blocked": True, "message": message, "retrain_differences": differences}
            raise HTTPException(409, message + "、".join(differences))
        prior = original.decision_summary
        original_config = prior.get("original_config") or {
            "problem_type": "auto" if prior.get("inherited_problem_type") else original.problem_spec.get("requested_type", "auto"),
            "optimization_metric": original.optimization_metric,
            "candidate_models": prior.get("requested_models"),
        }
        summary["retrain_job_id"] = original.job_id
        summary["recommendation_reason"] = "按原实验固定候选模型和顺序。"
        summary["recommendation_source"] = "retrain"
    if preview:
        return {**summary, "blocked": False}

    summary.pop("problem_spec")
    summary.update(_eda_summary(df, target, [*ignored, group] if group else ignored))
    summary.update(
        original_config=original_config, column_types={name: str(dtype) for name, dtype in df.dtypes.items()},
        key_columns=keys, excluded_columns=excluded, random_state=form.random_state,
        use_llm_requested=form.use_llm, llm_status="not_used" if form.use_llm else "disabled",
        business_context=form.business_context, requested_models=requested,
        early_stopping={"rounds": form.early_stopping_rounds, "min_improvement": form.min_improvement},
        feature_selection=form.enable_feature_selection,
        sampling={"enabled": form.enable_sampling, "negative_ratio": form.sampling_negative_ratio},
    )
    request_id = form.client_request_id
    job_id = _submission_job_id(request_id) if request_id else uuid.uuid4().hex
    now = _now()
    job = AutoMLJob(
        job_id=job_id, status="queued", created_at=now, updated_at=now, request_digest=digest if request_id else "",
        n_trials=form.n_trials, cv_folds=form.cv_folds, target_col=target, optimization_metric=metric,
        test_size=test_size, random_state=form.random_state, excluded_columns=excluded,
        decision_summary=summary, problem_spec=spec.to_dict(), candidate_models=recommendation["candidate_models"],
        early_stopping_rounds=form.early_stopping_rounds, min_improvement=form.min_improvement,
        enable_feature_selection=form.enable_feature_selection, enable_sampling=form.enable_sampling,
        sampling_negative_ratio=form.sampling_negative_ratio,
    )
    if request_id and not _claim_submission(job):
        existing = _lookup_submission(request_id, digest)
        if not existing:
            raise HTTPException(409, "提交记录已变更，请核对实验记录")
        return _job_snapshot(existing)
    try:
        runtime_state.save_blob(INPUT_BLOB_NAMESPACE, job_id, df)
        signature_info = automl_storage.file_signature(_input_path(job_id))
        with jobs_lock:
            job.signatures["input"] = signature_info
            _persist_job(job)
            automl_jobs[job_id] = job
            if job.status == "cancelled":
                return _job_snapshot(job)
        future = background_tasks.submit(f"automl-{job_id}", _run_job, job_id, None, job.candidate_models)
        with jobs_lock:
            # A worker or a cancellation may have won the race with submit().
            if job.status == "queued":
                job.queued_task = future
            elif job.status == "cancelled" and future is not None:
                future.cancel()
    except Exception as exc:
        with jobs_lock:
            if job.status == "cancelled":
                return _job_snapshot(job)
            job.status = "failed"
            job.error = str(exc) if isinstance(exc, TaskQueueFullError) else "训练数据保存或任务入队失败"
            job.updated_at = _now()
            _persist_job(job)
            _trim_history(job)
        raise HTTPException(503, job.error) from exc
    return _job_snapshot(job)


async def _prepare_form(form: AutoMLForm, *, preview: bool):
    frame, source = await load_source(form, runtime_state, _read_snapshot)
    result = await run_in_threadpool(_prepare_search, form, frame, source, preview)
    if preview and form.file and form.cache_upload:
        token = await run_in_threadpool(cache_upload, runtime_state, frame, source, result["dataset_fingerprint"])
        if token:
            result["upload_id"] = token
    return result


@router.post("/preflight")
async def preflight_automl(form: AutoMLForm = Form(media_type="multipart/form-data")):
    return await _prepare_form(form, preview=True)


@router.post("/jobs", status_code=status.HTTP_201_CREATED)
async def create_automl_job(form: AutoMLForm = Form(media_type="multipart/form-data")):
    return await _prepare_form(form, preview=False)


@router.patch("/experiments/{job_id}", response_model=automl_storage.ExperimentDetails)
def update_automl_experiment(job_id: str, payload: automl_storage.ExperimentDetails):
    validate_entity_id(job_id, "job_id")
    with jobs_lock:
        if not runtime_state.get(JOB_NAMESPACE, job_id):
            raise HTTPException(404, "未找到 AutoML 实验")
        current = automl_storage.experiment_details(runtime_state, job_id)
        updated = {**current, **payload.model_dump(exclude_unset=True)}
        runtime_state.put(automl_storage.DETAILS_NAMESPACE, job_id, updated)
    return updated


@router.get("/experiments")
def list_automl_experiments(
    status: str = Query("", pattern="^(all|queued|running|cancelling|completed|failed|cancelled)?$"),
    q: str = Query("", max_length=256),
    best_model: str = Query("", max_length=64),
    created_from: str = Query("", pattern=r"^(\d{4}-\d{2}-\d{2})?$"),
    created_to: str = Query("", pattern=r"^(\d{4}-\d{2}-\d{2})?$"),
    dataset_fingerprint: str = Query("", max_length=128),
    favorite: bool = False,
    compact: bool = False,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    try:
        for day in (created_from, created_to):
            if day:
                date.fromisoformat(day)
    except ValueError as exc:
        raise HTTPException(422, "请输入有效的创建日期") from exc
    if created_from and created_to and created_from > created_to:
        raise HTTPException(422, "开始日期不能晚于结束日期")
    records, total = automl_storage.experiments(
        runtime_state, JOB_NAMESPACE, status, q.strip(), limit, offset, best_model=best_model,
        created_from=created_from, created_to=created_to, dataset_fingerprint=dataset_fingerprint, favorite=favorite,
    )
    return {"items": [_job_snapshot(_from_metadata(row), details, compact=compact) for row, details in records],
            "total": total}


@router.get("/submissions/{client_request_id}")
def get_automl_submission(client_request_id: str):
    job = _lookup_submission(client_request_id)
    if job is None:
        raise HTTPException(404, "暂未查到本次 AutoML 提交")
    return _job_snapshot(job)


@router.get("/jobs/{job_id}")
def get_automl_job(job_id: str):
    return _job_snapshot(_safe_job(job_id))


@router.get("/jobs/{job_id}/stream")
async def stream_automl_job(job_id: str, cursor: int = Query(0, ge=0)):
    job = _safe_job(job_id)

    async def generator():
        index = cursor
        idle = 0
        while True:
            with jobs_lock:
                events = list(job.events[index:])
                current_status = job.status
            for event in events:
                index += 1
                item = {**event, "cursor": index}
                yield f"data: {json.dumps(item, ensure_ascii=False)}\n\n"
            if current_status in TERMINAL_STATUSES:
                break
            idle = 0 if events else idle + 1
            if idle == 30:
                yield ": keep-alive\n\n"
                idle = 0
            await asyncio.sleep(0.5)

    return StreamingResponse(
        generator(), media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/jobs/{job_id}/cancel")
def cancel_automl_job(job_id: str):
    job = _safe_job(job_id)
    with jobs_lock:
        if job.status in {"queued", "running"}:
            queued = job.status == "queued"
            job.cancel_event.set()
            job.status = "cancelled" if queued else "cancelling"
            job.progress = min(job.progress, 99)
            _append_event(job, {
                "event": "done" if queued else "status",
                "status": job.status,
                "message": "AutoML 任务已取消" if queued else "正在取消 AutoML 任务",
            })
            if queued and job.queued_task is not None:
                # Cancelling the future runs the executor's capacity-release callback immediately.
                job.queued_task.cancel()
                job.queued_task = None
    return _job_snapshot(job)


def _require_completed(job_id: str) -> AutoMLJob:
    job = _safe_job(job_id)
    if job.status != "completed":
        raise HTTPException(status_code=400, detail=f"任务尚未完成，当前状态：{job.status}")
    return job


def _full_result(job: AutoMLJob, availability: dict) -> dict:
    if not availability["can_save_model"]:
        raise HTTPException(410, "完整结果文件缺失、损坏或无法核验，请恢复文件或重新训练。")
    with jobs_lock:
        cached = job.result
    if cached is not None:
        return cached
    try:
        result = runtime_state.load_blob(RESULT_BLOB_NAMESPACE, job.job_id)
        automl_storage.validate_report(result, job.job_id)
        result.setdefault("problem_spec", job.problem_spec)
    except Exception as exc:
        raise HTTPException(410, "原训练结果已缺失或无法读取，请恢复文件或重新训练。") from exc
    with jobs_lock:
        job.result = result
        _trim_history(job)
    return result


@router.get("/jobs/{job_id}/result")
def get_automl_result(job_id: str):
    job = _require_completed(job_id)
    blob = _result_path(job_id)
    availability = automl_storage.availability(job, blob, ARTIFACT_DIR, PROJECT_ROOT)
    report = None
    if availability["report_status"] == "available":
        try:
            report = automl_storage.read_report(blob.with_suffix(".json"), job_id)
        except (OSError, ValueError):
            availability["report_status"] = "damaged"
    if report is None:
        # Legacy jobs have only a full blob. Never load one known to be broken.
        if not availability["can_save_model"]:
            raise HTTPException(410, "完整训练结果和独立报告均不可用，请恢复文件后重新读取，或按原配置重训。")
        result = _full_result(job, availability)
        report = {key: value for key, value in result.items() if key != "_artifact"}
        artifact = result.get("_artifact")
        availability["can_save_model"] = isinstance(artifact, dict) and artifact.get("model") is not None
    return {**report, **availability}


@contextmanager
def _saving_job(job_id: str):
    # Pin before waiting on the per-job lock, without holding jobs_lock during file I/O.
    with jobs_lock:
        job = _require_completed(job_id)
        job.save_requests += 1
    try:
        with job.save_lock:
            yield job
    finally:
        with jobs_lock:
            job.save_requests -= 1
            _trim_history(job)


@router.post("/jobs/{job_id}/save")
def save_automl_result(job_id: str):
    with _saving_job(job_id) as job:
        availability = automl_storage.availability(job, _result_path(job_id), ARTIFACT_DIR, PROJECT_ROOT)
        if availability["model_status"] == "available":
            return {"status": "saved", "job_id": job_id, **availability}
        result = _full_result(job, availability)
        artifact = result.get("_artifact")
        if not isinstance(artifact, dict) or artifact.get("model") is None:
            raise HTTPException(410, "此结果仅保留评估信息，无法保存模型，请重新训练。")
        if "retrain_config" not in artifact:
            # 用原始记录区分“旧任务没有记录”和显式默认值，避免重建任务时的
            # dataclass 默认值覆盖最佳参数中的种子与训练结果中的采样比例。
            metadata = runtime_state.get(JOB_NAMESPACE, job_id) or vars(job)
            artifact = {**artifact, "retrain_config": automl_config(metadata, result)}
        try:
            path, relative = automl_storage.model_path(ARTIFACT_DIR, PROJECT_ROOT, job_id)
            with automl_storage.publish_model(path, artifact) as signature:
                saved = replace(job, artifact_path=relative, updated_at=_now(), signatures={
                    **job.signatures, "model": signature,
                })
                with jobs_lock:
                    _persist_job(saved)
                    job.updated_at = saved.updated_at
                    job.artifact_path = relative
                    job.signatures = saved.signatures
        except Exception as exc:
            logger.warning("AutoML 模型保存失败 job=%s error=%s", job_id, type(exc).__name__)
            raise HTTPException(500, "模型保存失败，请检查存储空间和写入权限后重试。") from exc
    _write_automl_baseline(job, relative, artifact)
    return {"status": "saved", "job_id": job_id, **availability, "model_status": "available", "artifact_path": relative}


def _write_automl_baseline(job: AutoMLJob, relative_path: str, artifact: dict) -> None:
    """保存模型后写入 MLOps 漂移监控基线（失败不影响保存结果）。"""
    try:
        frame = _load_job_input(job)
        model_id = f"automl:{Path(relative_path).stem}"
        config = artifact["retrain_config"]
        spec = ProblemSpec.from_dict(artifact.get("problem_spec") or job.problem_spec)
        bundle = prepare_retrain_bundle(frame, config, spec)
        features, _ = fitted_rows(bundle, config)
        excluded = [*job.decision_summary.get("key_columns", []), *job.excluded_columns]
        if job.decision_summary.get("group_column"):
            excluded.append(job.decision_summary["group_column"])
        write_baseline_for_saved_model(model_id, features, job.target_col, excluded)
    except Exception as exc:
        logger.warning("AutoML 监控基线写入失败 job=%s：%s", job.job_id, exc)


@router.get("/jobs/{job_id:path}")
async def reject_invalid_job_path(job_id: str):
    validate_entity_id(job_id, "job_id")
    raise HTTPException(status_code=404, detail="未找到 AutoML 任务")
