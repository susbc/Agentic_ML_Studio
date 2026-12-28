"""从模型及仍保留的训练任务恢复原始特征、划分参数和输入快照。"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from backend.runtime_state import RuntimeStateStore
from backend.services.automl_storage import readable
from backend.services.manual_training_results import model_source
from backend.services.retrain_recipe import automl_config, fitted_rows, manual_config, prepare_retrain_bundle
from backend.storage.training_datasets import DATASET_NAMESPACE, load_training_dataset
from core.automl.problem_spec import ProblemSpec, resolve_problem_spec

SourceJob = tuple[str, dict[str, Any]]


def iter_jobs(store: RuntimeStateStore) -> Iterator[SourceJob]:
    for kind, namespace in (("manual", "training_jobs"), ("automl", "automl_jobs")):
        for payload in store.list(namespace):
            if isinstance(payload, dict) and isinstance(payload.get("artifact_path"), str) and payload["artifact_path"]:
                yield kind, payload


def find_job(record: dict, store: RuntimeStateStore) -> SourceJob | None:
    path = record.get("artifact_path")
    if not path:
        return None
    for kind, payload in iter_jobs(store):
        if payload["artifact_path"] == path:
            return kind, payload
    return None


def _automl_blob(store: RuntimeStateStore, payload: dict, kind: str):
    namespace = {"result": "automl_job_results", "input": "automl_job_inputs"}[kind]
    job_id = payload["job_id"]
    signature = (payload.get("signatures") or {}).get(kind)
    if signature and not readable(store.blob_dir / namespace / f"{job_id}.joblib", signature):
        raise ValueError("原 AutoML 任务文件已缺失或损坏")
    return store.load_blob(namespace, job_id)


def source_frame(job: SourceJob | None, store: RuntimeStateStore) -> pd.DataFrame:
    if job is None:
        raise ValueError("原训练任务已不存在，请绑定含目标列的重训数据源")
    kind, payload = job
    if kind == "manual":
        dataset = load_training_dataset(store, payload["dataset_id"])
        if dataset is None:
            raise ValueError("原训练数据集已不存在，请绑定含目标列的重训数据源")
        return dataset[1]
    return _automl_blob(store, payload, "input")


def recover_config(
    artifact: dict, job: SourceJob | None, store: RuntimeStateStore, *, baseline_only: bool = False,
) -> dict:
    """新模型独立于任务历史。旧版 AutoML 仅在重训或回填缺少划分信息时读取结果。"""
    if "retrain_config" in artifact:
        return dict(artifact["retrain_config"])
    if job is None:
        raise ValueError("模型未保存重训配置且原任务已不存在，请重新训练并保存模型")
    kind, payload = job
    if kind == "manual":
        return manual_config(payload, artifact)
    result = {}
    split_keys = ("random_state", "test_size", "enable_sampling", "sampling_negative_ratio")
    if not baseline_only or any(payload.get(key) is None for key in split_keys):
        try:
            result = _automl_blob(store, payload, "result")
        except FileNotFoundError:
            if not baseline_only:
                raise
        if not isinstance(result, dict) or result.get("job_id", payload["job_id"]) != payload["job_id"]:
            raise ValueError("原 AutoML 结果与任务不匹配")
        if not baseline_only and not isinstance(result.get("best_params"), dict):
            raise ValueError("原 AutoML 结果缺少最佳参数，无法重训")
    return automl_config(payload, {**result, "_artifact": artifact})


def baseline_rows(record: dict, store: RuntimeStateStore, saved_dir: Path) -> pd.DataFrame | None:
    """仅以原模型实际拟合的训练行与原始列回填，兼容只留存任务元数据的旧记录。"""
    job = find_job(record, store)
    if not job:
        return None
    kind, payload = job
    path = saved_dir.parent / record["artifact_path"]
    if path.is_symlink() or not path.resolve().is_relative_to(saved_dir.resolve()):
        return None
    artifact = {}
    if path.is_file():
        try:
            with model_source(path) as source:
                artifact = joblib.load(source)
        except InterruptedError:
            return None
    frame = source_frame(job, store)
    config = recover_config(artifact, job, store, baseline_only=True)
    summary = payload.get("decision_summary") or {}
    dataset = store.get(DATASET_NAMESPACE, payload["dataset_id"]) if kind == "manual" else {}
    target = config.get("target_col") or dataset.get("target_col")
    config["target_col"] = target
    features = artifact.get("feature_columns")
    if features and config.get("feature_columns") != features:
        raise ValueError("模型输入列与基线配置不一致")
    if config.get("feature_columns") is None:
        # 旧任务可能未记录白名单，只允许从原始快照和原任务的字段配置还原。
        excluded = {target, config.get("group_column"), *summary.get("key_columns", [])}
        excluded.update(payload.get("excluded_columns") or summary.get("excluded_columns") or [])
        excluded.update(item["field_name"] for item in dataset.get("fields", []) if item.get("field_type") == "key")
        config["feature_columns"] = [name for name in frame.columns if name not in excluded]
    raw_spec = artifact.get("problem_spec") or payload.get("problem_spec") or record.get("problem_spec")
    spec = ProblemSpec.from_dict(raw_spec) if raw_spec else resolve_problem_spec(frame[target], target)
    bundle = prepare_retrain_bundle(frame, config, spec)
    return fitted_rows(bundle, config)[0]
