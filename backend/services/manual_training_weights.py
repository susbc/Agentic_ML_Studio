"""Translate user-facing label names to the codes used by manual classifiers."""

import sys
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.class_weight import compute_sample_weight

from backend.services.manual_training_preflight import alternate_label
from core.automl.problem_spec import ProblemSpecError


class SampleWeightedClassifier(ClassifierMixin, BaseEstimator):
    """在每次 fit 时按该次样本计算权重，校准子集与全量训练互相独立。"""

    def __init__(self, estimator, weights):
        self.estimator = estimator
        self.weights = weights

    def fit(self, X, y):
        self.estimator.fit(X, y, sample_weight=compute_sample_weight(self.weights, y))
        self.classes_ = self.estimator.classes_
        return self

    def predict_proba(self, X):
        return self.estimator.predict_proba(X)


UNBALANCED_KEYS = ("is_unbalance", "is_unbalanced", "unbalanced")
WEIGHT_KEYS = {"class_weight", "class_weights", "auto_class_weights", "scale_pos_weight", *UNBALANCED_KEYS}


def _valid_weight(value: Any) -> bool:
    return type(value) in (int, float) and 0 <= value <= sys.float_info.max


def encode_class_weights(
    algorithm: str, params: dict[str, Any], classes: np.ndarray | None,
) -> dict[str, Any]:
    """只转换权重字典，保留原始提交参数供实验复用和导出。"""
    key = "class_weights" if algorithm == "catboost" else "class_weight"
    weights = params.get(key)
    supplied = WEIGHT_KEYS.intersection(params)
    if not supplied:
        return params

    def invalid(message: str) -> ProblemSpecError:
        return ProblemSpecError("invalid_class_weight", f"params.{key}", message)

    if classes is None or algorithm == "linear_regression":
        raise invalid("回归任务不支持类别权重。")
    allowed = {key}
    if algorithm in {"catboost", "lightgbm", "xgboost"}:
        allowed.add("scale_pos_weight")
    if algorithm == "catboost":
        allowed.add("auto_class_weights")
    if algorithm == "lightgbm":
        allowed.update(UNBALANCED_KEYS)
    if supplied - allowed:
        raise invalid(f"当前算法不支持 {sorted(supplied - allowed)[0]}。")
    auto = params.get("auto_class_weights")
    scale = params.get("scale_pos_weight")
    if auto not in (None, "None", "Balanced", "SqrtBalanced"):
        raise invalid("auto_class_weights 应为 Balanced、SqrtBalanced 或 None。")
    if scale is not None and not _valid_weight(scale):
        raise invalid("scale_pos_weight 应为非负有限数。")
    if sum((
        weights is not None, auto not in (None, "None"),
        scale is not None and (algorithm == "catboost" or scale != 1),
        any(str(params.get(k)).lower() in ("true", "1", "+") for k in UNBALANCED_KEYS),
    )) > 1:
        raise invalid("请仅使用一种类别权重设置，避免重复加权。")
    if weights is None or (algorithm != "catboost" and weights == "balanced"):
        return params
    if algorithm == "random_forest" and weights == "balanced_subsample":
        return params
    if algorithm == "catboost" and isinstance(weights, list):
        if len(weights) != len(classes) or not all(map(_valid_weight, weights)) or not any(weights):
            raise invalid("class_weights 需按类别顺序提供非负有限数，且至少有一个正权重。")
        return params
    if not isinstance(weights, dict):
        raise invalid(f"{key} 的格式不正确，请使用类别权重表重新设置。")

    # 使用与预检、混淆矩阵相同的标签。数字目标因空值升为浮点时，同时接受 1 和 1.0。
    indices = {str(label): i for i, label in enumerate(classes)}
    if len(indices) != len(classes):
        raise invalid("类别名称转换为文本后有重复，请先统一目标列类型。")
    for i, label in enumerate(classes):
        if (alias := alternate_label(label)) is not None:
            indices.setdefault(alias, i)

    # 兼容明确以完整的 0..n-1 编码指定的权重，不能混用或猜测有歧义的部分编码。
    if not weights.keys() <= indices.keys() and set(weights) == {str(i) for i in range(len(classes))}:
        if any(k in indices and indices[k] != int(k) for k in weights):
            raise invalid(f"{key} 的类别编码存在歧义，请使用预检中显示的原始类别名称。")
        indices = {str(i): i for i in range(len(classes))}

    encoded = {}
    for label, value in weights.items():
        if label not in indices or indices[label] in encoded:
            raise invalid(f"{key} 包含未知或重复的类别，请按预检中显示的类别名称填写。")
        if not _valid_weight(value):
            raise invalid(f"{key} 的权重必须是非负有限数。")
        encoded[indices[label]] = value
    if len(encoded) == len(classes) and not any(encoded.values()):
        raise invalid(f"{key} 至少需要一个正权重。")
    # CatBoost 的字典顺序会决定类别顺序。按编码排列，确保概率列与混淆矩阵一致。
    values = [encoded.get(i, 1) for i in range(len(classes))] if algorithm == "catboost" else encoded
    return {**params, key: values}
