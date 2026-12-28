"""Bounded test-set diagnostics for the manual training result view."""

from typing import Any

import numpy as np


class EvaluationPredictions:
    """复用评估器实际读取的预测结果，避免为图表再次推理或复制整个概率矩阵。"""

    def __init__(self, model: Any, *, regression: bool):
        self._model = model
        self._method = "predict" if regression else "predict_proba"
        self.values = None

    def __getattr__(self, name: str):
        method = getattr(self._model, name)
        if name != self._method:
            return method

        def capture(*args, **kwargs):
            self.values = method(*args, **kwargs)
            return self.values

        return capture


def _roc_coordinates(fpr: np.ndarray, tpr: np.ndarray) -> list[list[float]]:
    """按单调路径 FPR + TPR 分段，保留原始折点，避免密集的小步长挤掉大跨度转折。"""
    limit = 256
    if len(fpr) <= limit:
        return np.column_stack((fpr, tpr)).tolist()

    # 在 128 个区间的每个边界两侧各保留一点，跨界的线段不变。
    # 区间内 Δx + Δy ≤ 2/128，折线改为弦的面积误差 ≤ Δx·Δy/2，
    # 全曲线面积误差因此不超过 128 × (2/128)² / 8 = 1/256。
    boundaries = np.linspace(0, 2, limit // 2 + 1)[1:-1]
    right = np.searchsorted(fpr + tpr, boundaries)
    indices = np.unique(np.r_[0, right - 1, right, len(fpr) - 1])
    # 大步长可能一次跨越多个边界，剩余名额用于补充密集区域的真实折点。
    missing = limit - len(indices)
    if missing:
        candidates = np.linspace(0, len(fpr) - 1, limit, dtype=int)
        extras = np.setdiff1d(candidates, indices, assume_unique=True)
        chosen = np.linspace(0, len(extras) - 1, missing, dtype=int)
        indices = np.union1d(indices, extras[chosen])
    return np.column_stack((fpr[indices], tpr[indices])).tolist()


def classification_diagnostics(y_test, probabilities, label_encoder) -> dict[str, Any]:
    """标签顺序与混淆矩阵相同。二分类仅画正类，多分类按标签顺序逐类计算。"""
    from sklearn.metrics import auc, roc_curve

    labels = [str(label) for label in label_encoder.classes_]
    curves = []
    result = {"kind": "classification", "labels": labels, "roc_curves": curves, "roc_total": 0}
    y = np.asarray(y_test)
    scores = np.asarray(probabilities)
    if scores.shape != (len(y), len(labels)):
        return result
    counts = np.bincount(y, minlength=len(labels))
    for index in range(1 if len(labels) == 2 else 0, len(labels)):
        column = scores[:, index]
        if not 0 < counts[index] < len(y) or not np.isfinite(column).all():
            continue
        result["roc_total"] += 1
        if len(curves) >= 10:
            continue
        fpr, tpr, _ = roc_curve(y, column, pos_label=index)
        area = float(auc(fpr, tpr))
        if not np.isfinite(area):
            result["roc_total"] -= 1
            continue
        # 只压缩绘图坐标，AUC 始终使用完整曲线。
        points = _roc_coordinates(fpr, tpr)
        curves.append({"label": labels[index], "auc": area, "points": points})
    return result


def regression_diagnostics(y_test, predicted, random_state: int) -> dict[str, Any]:
    """散点图使用确定性抽样，直方图始终统计测试集全部残差。"""
    actual = np.asarray(y_test, dtype=float)
    estimate = np.asarray(predicted, dtype=float).reshape(-1)
    total = len(actual)
    if not total or actual.shape != estimate.shape:
        raise ValueError("测试集与预测结果长度不一致")
    residuals = actual - estimate
    if not np.isfinite(residuals).all():
        raise ValueError("测试集残差包含非有限值")
    bins = 1 if residuals.min() == residuals.max() else min(24, int(np.ceil(np.sqrt(total))))
    counts, edges = np.histogram(residuals, bins=bins)
    if not np.isfinite(edges).all():
        raise ValueError("测试集残差区间包含非有限值")
    if total > 1000:
        indices = np.random.default_rng(random_state).choice(total, size=1000, replace=False)
        actual, estimate = actual[indices], estimate[indices]
    return {
        "kind": "regression",
        "total": total,
        "points": np.column_stack((actual, estimate)).tolist(),
        "residual_bins": [
            {"lower": float(edges[i]), "upper": float(edges[i + 1]), "count": int(count)}
            for i, count in enumerate(counts)
        ],
    }
