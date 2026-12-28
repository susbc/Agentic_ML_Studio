"""AutoML split checks, training-only threshold selection and held-out comparisons."""

from typing import Any

import numpy as np

from backend.services.datasets import TrainBundle
from core.automl.problem_spec import ProblemSpecError

PREVIEW_CLASS_LIMIT = 500
SAVED_CLASS_LIMIT = 30


def validate_search_split(
    bundle: TrainBundle, cv_folds: int, sampling_enabled: bool, negative_ratio: float,
    summary: dict[str, Any], *, preview: bool, cv=None,
) -> None:
    """Inspect the actual split. Count all classes, bounding only the returned details."""
    warnings = summary["split_warnings"] = []
    if bundle.label_encoder is None:
        # The report always computes R², even when search optimises MAE or RMSE.
        if bundle.y_test.nunique() < 2:
            raise ProblemSpecError(
                "constant_regression_test_target", "random_state",
                "测试集目标值没有方差，无法计算 R²。请调整测试集比例或随机种子。",
            )
        if bundle.y_train.nunique() < 2:
            raise ProblemSpecError(
                "constant_regression_train_target", "random_state",
                "训练集的目标值完全相同，模型无法学习目标变化。请调整测试集比例或随机种子。",
            )
        return

    labels = bundle.label_encoder.classes_
    train = np.bincount(bundle.y_train, minlength=len(labels))
    test = np.bincount(bundle.y_test, minlength=len(labels))
    counts = train + test
    # StratifiedKFold allocates either floor(n/k) or ceil(n/k) rows per class.
    min_valid = train // cv_folds
    min_train = train - (train + cv_folds - 1) // cv_folds
    if cv is not None:
        # Group constraints can produce very different counts from row-wise stratification.
        valid_counts = np.array([
            np.bincount(bundle.y_train.iloc[valid], minlength=len(labels))
            for _, valid in cv.split(bundle.X_train, bundle.y_train)
        ])
        min_valid = valid_counts.min(axis=0)
        min_train = train - valid_counts.max(axis=0)
    rare = (test <= 1) | (min_valid <= 1) | (min_train <= 1)
    limit = PREVIEW_CLASS_LIMIT if preview else SAVED_CLASS_LIMIT
    summary.update(
        class_count=len(labels), rare_class_count=int(rare.sum()),
        classes=[
            {
                "label": str(labels[i]), "count": int(counts[i]), "train": int(train[i]), "test": int(test[i]),
                "min_fold_train": int(min_train[i]), "min_fold_valid": int(min_valid[i]), "rare": bool(rare[i]),
            }
            for i in np.lexsort((~rare, counts))[:limit]
        ],
    )
    if np.any(train == 0) or np.any(test == 0):
        raise ProblemSpecError(
            "insufficient_classification_split", "test_size",
            "训练集和测试集必须覆盖全部类别，请调整测试集比例或随机种子",
        )
    if cv is not None and (np.any(min_valid == 0) or np.any(min_train == 0)):
        raise ValueError("按组交叉验证时每折训练集和验证集都必须覆盖全部类别，请减少折数或更换分组列。")
    if np.any(test == 1):
        warnings.append(f"测试集中有 {int((test == 1).sum())} 个类别仅有 1 条样本，单类指标易受个别预测影响。")
    if np.any(min_valid == 1):
        fewer_folds = int(train.min() // 2)
        advice = f"建议减少至 {fewer_folds} 折或补充样本" if 2 <= fewer_folds < cv_folds else "建议补充样本"
        warnings.append(f"有 {int((min_valid == 1).sum())} 个类别在部分验证折仅有 1 条样本，{advice}。")
    if len(labels) == 2:
        summary.update(negative_label=str(labels[0]), positive_label=str(labels[1]))
        if sampling_enabled and negative_ratio < 1:
            from backend.services.automl_search import _kept

            kept = _kept(int(train[0]), negative_ratio)
            if kept < train[1]:
                warnings.append(
                    f"采样后负类「{labels[0]}」仅保留 {kept} 条，少于正类的 {train[1]} 条。"
                    "请核对负类标签并考虑提高保留比例。"
                )
            if _kept(int(min_train[0]), negative_ratio) == 1:
                warnings.append("采样后部分训练折仅保留 1 条负样本，建议提高负样本保留比例或关闭智能采样。")


def _best_threshold(labels: np.ndarray, scores: np.ndarray, metric: str) -> float:
    """Score every distinct cut in O(n log n) using cumulative confusion counts."""
    order = np.argsort(scores)
    ordered_scores = scores[order]
    # The comparison is >=. 1 also allows predicting no positives when max(score) < 1.
    thresholds = np.unique(np.r_[ordered_scores, 0.5, 1.0])
    below = np.searchsorted(ordered_scores, thresholds, side="left")
    prefix = np.r_[0, np.cumsum(labels[order])]
    positives, negatives = prefix[-1], len(labels) - prefix[-1]
    fn = prefix[below]
    tp, tn = positives - fn, below - fn
    if metric == "accuracy":
        values = (tp + tn) / len(labels)
    else:
        # Each class F1 is 2 * correct / (actual support + predicted support).
        values = (
            positives * (2 * tp / (positives + len(labels) - below))
            + negatives * (2 * tn / (negatives + below))
        ) / len(labels)
    tied = thresholds[np.isclose(values, values.max(), atol=1e-14, rtol=0)]
    return float(tied[np.argmin(np.abs(tied - 0.5))])


def calibrate_binary_threshold(model, X, y, *, metric: str, random_state: int = 42, groups=None) -> dict[str, Any]:
    """Choose the decision rule exclusively on a stratified subset of the training rows."""
    from sklearn.base import clone
    from backend.services.automl_partitions import calibration_split
    from backend.services.automl_search import SampledClassifier

    default = {"threshold": 0.5, "source": "default", "calibration_size": 0, "metric": metric}
    if metric == "roc_auc":
        return {**default, "strategy": "ROC AUC 衡量概率排序，与分类阈值无关。分类预测使用默认阈值 0.5。"}
    if metric not in {"accuracy", "f1"}:
        raise ValueError(f"不支持的二分类优化指标 {metric}")
    ratio = model.negative_ratio if isinstance(model, SampledClassifier) else 1.0
    fit, cal, reason = calibration_split(X, y, groups, random_state, ratio)
    if reason:
        return {**default, "strategy": reason}
    X_fit, X_cal, y_fit, y_cal = X.iloc[fit], X.iloc[cal], y.iloc[fit], y.iloc[cal]
    candidate = clone(model).fit(X_fit, y_fit)
    if not hasattr(candidate, "predict_proba"):
        return {**default, "strategy": "模型不提供分类概率，使用默认分类规则。"}
    scores = np.asarray(candidate.predict_proba(X_cal))[:, 1]
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        return {**default, "strategy": "校准集含无效分类概率，使用默认阈值 0.5。"}
    threshold = _best_threshold(np.asarray(y_cal), scores, metric)
    criterion = "准确率最高" if metric == "accuracy" else "加权 F1 最高"
    origin = "按组划分的" if groups is not None else ""
    strategy = f"使用训练集内部{origin}校准样本选择{criterion}的阈值，同分时优先选择最接近 0.5 的阈值。"
    predicted_positive = int(np.count_nonzero(scores >= threshold))
    if predicted_positive in (0, len(scores)):
        label = "正类" if predicted_positive else "负类"
        strategy += f"该阈值将校准样本全部判为{label}，请结合测试集混淆矩阵检查各类识别效果。"
    return {
        "threshold": threshold,
        "source": "training_calibration_split", "calibration_size": len(y_cal), "metric": metric,
        "strategy": strategy,
    }


def threshold_comparison(y_test, probabilities, threshold: float) -> dict[str, Any] | None:
    """Compare two fixed thresholds on the same test probabilities, without refitting."""
    from sklearn.metrics import precision_recall_fscore_support

    if probabilities is None:
        return None
    scores = np.asarray(probabilities)[:, 1]

    def measure(cut: float) -> dict[str, float]:
        predicted = (scores >= cut).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predicted, average="weighted", zero_division=0,
        )
        return {
            "threshold": cut, "accuracy": float(np.mean(predicted == y_test)), "f1": float(f1),
            "precision": float(precision), "recall": float(recall),
        }

    default = measure(0.5)
    return {"default": default, "current": measure(threshold) if threshold != 0.5 else default.copy()}
