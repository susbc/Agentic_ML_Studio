"""在同一份原始留出集上复评已登记模型与候选模型，不读历史分数，也不写预测日志。"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np
import pandas as pd

from backend.services.datasets import (
    compute_classification_metrics,
    compute_regression_metrics,
    parse_artifact_problem_metadata,
)
from core.automl.problem_spec import ProblemSpec, ProblemType


class _AlignedClassifier:
    """训练指标函数按编码 0..K-1 读取概率列，先校验并对齐模型的 classes_。"""

    def __init__(self, model, size: int):
        self.model = model
        classes = np.asarray(model.classes_)
        self.encoded = np.arange(size)
        self.order = np.argsort(classes)
        if classes.shape != (size,) or not np.array_equal(classes[self.order], self.encoded):
            raise ValueError("分类模型输出与标签编码不匹配")

    def predict(self, matrix):
        predicted = np.asarray(self.model.predict(matrix)).reshape(-1)
        if len(predicted) != matrix.shape[0] or not np.isin(predicted, self.encoded).all():
            raise ValueError("分类模型预测标签无效")
        return predicted

    def predict_proba(self, matrix):
        probabilities = np.asarray(self.model.predict_proba(matrix), dtype=float)
        if (
            probabilities.shape != (matrix.shape[0], len(self.order))
            or not np.isfinite(probabilities).all()
            or np.any((probabilities < 0) | (probabilities > 1))
            or not np.allclose(probabilities.sum(axis=1), 1)
        ):
            raise ValueError("分类模型预测概率无效")
        return probabilities if np.array_equal(self.order, self.encoded) else probabilities[:, self.order]


def _score(artifact: dict, X: pd.DataFrame, y: pd.Series, metric: str, spec: ProblemSpec) -> float:
    metadata = parse_artifact_problem_metadata(artifact)
    if (
        metadata is None
        or metadata.problem_type != spec.resolved_type
        or metadata.problem_spec.target.column != spec.target.column
    ):
        raise ValueError("模型产物的任务类型或目标列不匹配")

    columns = artifact.get("feature_columns")
    if not isinstance(columns, list) or len(columns) != X.shape[1] or set(columns) != set(X.columns):
        raise ValueError("留出集与模型原始特征列不一致")
    matrix = artifact["preprocessor"].transform(X.loc[:, columns])
    selector = artifact.get("feature_selector")
    if selector is not None:
        matrix = selector.transform(matrix)
    if matrix.shape[0] != len(y):
        raise ValueError("模型预处理改变了留出集样本数")

    model = artifact["model"]
    encoder = artifact.get("label_encoder")
    if spec.resolved_type == ProblemType.REGRESSION:
        if encoder is not None:
            raise ValueError("回归模型不应带有分类标签编码器")
        metrics = compute_regression_metrics(model, matrix, pd.to_numeric(y, errors="raise").astype(float))
    else:
        size = spec.target.unique_count
        if (
            encoder is None
            or metadata.problem_spec.target.unique_count != size
            or len(encoder.classes_) != size
            or (spec.resolved_type == ProblemType.BINARY and size != 2)
            or (spec.resolved_type == ProblemType.MULTICLASS and size < 3)
        ):
            raise ValueError("模型标签空间不匹配")
        # 逐个产物使用原训练编码器。反向校验避免编码时把字符串等静默强转为另一类别。
        encoded = encoder.transform(y)
        if not np.array_equal(np.unique(encoded), np.arange(size)) or not np.array_equal(
            encoder.inverse_transform(encoded), y.to_numpy()
        ):
            raise ValueError("留出集必须覆盖模型的全部原始标签")
        threshold = 0.5
        if spec.resolved_type == ProblemType.BINARY:
            threshold = artifact.get("decision_threshold")
            if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0 <= threshold <= 1:
                raise ValueError("模型缺少有效的二分类决策阈值")
        metrics = compute_classification_metrics(
            _AlignedClassifier(model, size), matrix, encoded, decision_threshold=float(threshold)
        )
    value = metrics.get(metric)
    if value is None or not math.isfinite(value):
        raise ValueError(f"留出集无法计算有效的 {metric}")
    return float(value)


def compare_on_holdout(
    old_artifact: dict,
    new_artifact: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metric: str,
    spec: ProblemSpec,
) -> dict:
    """两个模型仅执行 transform 和推理。留出集必须按相同行序提供原始特征和未编码标签。"""
    if (
        not isinstance(spec, ProblemSpec)
        or spec.resolved_type == ProblemType.AUTO
        or metric not in spec.metrics
    ):
        raise ValueError("重训评估指标与任务类型不匹配")
    if (
        not isinstance(X_test, pd.DataFrame)
        or not isinstance(y_test, pd.Series)
        or X_test.empty
        or not X_test.index.equals(y_test.index)
        or X_test.columns.has_duplicates
        or spec.target.column in X_test.columns
        or (y_test.name is not None and y_test.name != spec.target.column)
        or y_test.isna().any()
        or any(isinstance(label, Real) and not math.isfinite(label) for label in y_test)
    ):
        raise ValueError("留出集特征或目标无效，请检查行索引、字段与标签")

    try:
        old = _score(old_artifact, X_test, y_test, metric, spec)
        new = _score(new_artifact, X_test, y_test, metric, spec)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("模型产物缺失、损坏或不支持同一留出集评估") from exc

    direction = spec.metric_directions[metric]
    return {
        "metric": metric,
        "direction": direction,
        "old_value": old,
        "new_value": new,
        "improved": new > old if direction == "maximize" else new < old,
        "n_samples": len(y_test),
    }
