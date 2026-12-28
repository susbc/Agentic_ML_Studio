"""模型随附的轻量重训配置，以及基线、重训共用的原始特征划分。"""

from __future__ import annotations

from typing import Any

import pandas as pd

from backend.services.datasets import TrainBundle, prepare_train_pipeline, with_runtime_params
from core.automl.problem_spec import ProblemSpec, ProblemType


def effective_automl_params(model_name: str, task_type: str, seed: int, suggested: dict) -> dict:
    """搜索、校准、最终训练和旧实验重训使用同一套估计器参数。"""
    params = with_runtime_params(model_name, suggested)
    if model_name == "linear_regression":
        params.pop("random_state", None)
    elif params.get("random_state") is None:
        params["random_state"] = seed
    if model_name == "logistic_regression" and task_type in {ProblemType.MULTICLASS.value, "multiclass"}:
        params["solver"] = "lbfgs"
    return params


def build_selector_step(task_type: str, seed: int):
    """按随机森林重要性筛选特征，搜索、校准与最终训练分别拟合。"""
    from sklearn.feature_selection import SelectFromModel
    from model_code.model_factory import ModelFactory

    base = ModelFactory.build(
        "random_forest",
        task_type=task_type,
        params=effective_automl_params("random_forest", task_type, seed, {"n_estimators": 50, "max_depth": 8}),
    )
    return SelectFromModel(base, threshold="median")


def manual_config(metadata: dict[str, Any], artifact: dict[str, Any]) -> dict[str, Any]:
    """保留原始标签对应的权重，重训时再按当次 LabelEncoder 转换。"""
    spec = artifact.get("problem_spec") or metadata.get("problem_spec") or {}
    algorithm = metadata.get("algorithm")
    params = with_runtime_params(algorithm, metadata.get("params") or {})
    # 旧的 AutoML 重训会将搜索参数原样写入手动训练任务。
    params.pop("model_type", None)
    return {
        "source": "manual",
        "algorithm": algorithm,
        "params": params,
        "target_col": metadata.get("target_col") or (spec.get("target") or {}).get("column"),
        "feature_columns": artifact.get("feature_columns") or metadata.get("feature_columns"),
        "test_size": metadata.get("test_size", 0.3),
        "random_state": metadata.get("random_state", 42),
        "optimization_metric": (
            artifact.get("best_metric") or artifact.get("optimization_metric")
            or (spec.get("capabilities") or {}).get("default_metric")
        ),
    }


def automl_config(metadata: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """兼容原有实验结果中混合保存的搜索元数据与估计器参数。"""
    artifact = result.get("_artifact") or {}
    summary = {
        **(artifact.get("decision_summary") or {}),
        **(result.get("decision_summary") or {}),
        **(metadata.get("decision_summary") or {}),
    }
    spec = artifact.get("problem_spec") or result.get("problem_spec") or metadata.get("problem_spec") or {}
    target = spec.get("target") or {}
    params = dict(result.get("best_params") or {})
    model_type = params.pop("model_type", None)
    algorithm = result.get("best_model") or model_type or metadata.get("best_model")
    task_type = (
        spec.get("resolved_type") or artifact.get("problem_type")
        or result.get("problem_type") or metadata.get("problem_type")
    )
    seed = next(
        (item["random_state"] for item in (metadata, summary, params) if item.get("random_state") is not None),
        42,
    )
    sampling = summary.get("sampling") or result.get("sampling") or {}
    # 旧任务没有记录测试集比例，原划分按非空目标行数决定。
    test_size = metadata.get("test_size") or summary.get("test_size")
    if test_size is None:
        test_size = 0.25 if target.get("valid_rows", summary.get("rows", 20)) >= 20 else 0.3
    return {
        "source": "automl",
        "algorithm": algorithm,
        "params": effective_automl_params(algorithm, task_type, seed, params),
        "target_col": metadata.get("target_col") or summary.get("target_col") or target.get("column"),
        "feature_columns": (
            artifact.get("feature_columns") or result.get("feature_columns")
            or metadata.get("feature_columns") or summary.get("feature_columns")
        ),
        "test_size": test_size,
        "random_state": seed,
        "optimization_metric": (
            metadata.get("optimization_metric") or summary.get("optimization_metric")
            or artifact.get("optimization_metric") or artifact.get("best_metric")
            or (spec.get("capabilities") or {}).get("default_metric")
        ),
        "group_column": metadata.get("group_column") or summary.get("group_column"),
        "cv_folds": metadata.get("cv_folds") or (summary.get("cv") or {}).get("cv_folds", 3),
        "enable_feature_selection": (
            artifact.get("feature_selector") is not None
            or metadata.get("enable_feature_selection", summary.get("feature_selection", False))
        ),
        "enable_sampling": metadata.get("enable_sampling", sampling.get("enabled", False)),
        "sampling_negative_ratio": metadata.get("sampling_negative_ratio", sampling.get("negative_ratio", 1.0)),
    }


def prepare_retrain_bundle(frame: pd.DataFrame, config: dict[str, Any], spec: ProblemSpec) -> TrainBundle:
    """只读取原模型输入、目标和可选分组列。缺列时禁止按新表重新推断特征。"""
    features = config.get("feature_columns")
    target = config.get("target_col")
    group = config.get("group_column")
    if not isinstance(features, list) or not features or not target or target != spec.target.column:
        raise ValueError("原模型缺少有效的输入特征或目标列信息")
    required = [*features, target, *([group] if group else [])]
    if not frame.columns.is_unique or len(set(required)) != len(required):
        raise ValueError("重训输入、目标和分组列必须各自唯一")
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError("重训数据缺少必要字段：" + "、".join(missing))
    selected = frame.loc[:, required]
    split = dict(test_size=config.get("test_size"), random_state=config["random_state"], problem_spec=spec)
    if group:
        from backend.services.automl_partitions import prepare_group_pipeline

        return prepare_group_pipeline(
            selected, target, [], group_col=group, cv_folds=config["cv_folds"],
            metric=config["optimization_metric"], **split,
        )
    return prepare_train_pipeline(selected, target, [], **split)


def fitted_rows(bundle: TrainBundle, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.Series]:
    """仅对训练分区执行原配置中的负样本采样，保留原始列和行索引。"""
    if not config.get("enable_sampling"):
        return bundle.X_train, bundle.y_train
    if bundle.problem_spec.resolved_type != ProblemType.BINARY:
        raise ValueError("仅二分类任务支持负样本采样")
    from backend.services.automl_search import sample_negative_rows

    X, y, _ = sample_negative_rows(
        bundle.X_train, bundle.y_train, config["sampling_negative_ratio"], config["random_state"],
    )
    return X, y
