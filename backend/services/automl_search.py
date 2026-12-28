"""AutoML cross-validation, training-only sampling and bounded evaluation diagnostics."""

import logging
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import KFold, StratifiedKFold

from backend.services.manual_training_diagnostics import classification_diagnostics, regression_diagnostics
from core.automl.problem_spec import ProblemSpec, ProblemType, validate_cv

logger = logging.getLogger(__name__)


def binary_classification_score(estimator, X, y, metric: str) -> float:
    """Use the published model's inclusive decision rule, without calibrating on validation rows."""
    from sklearn.metrics import accuracy_score, f1_score

    probabilities = np.asarray(estimator.predict_proba(X))[:, 1]
    if not np.isfinite(probabilities).all() or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("验证折出现无效的分类概率")
    predicted = (probabilities >= 0.5).astype(int)
    if metric == "accuracy":
        return float(accuracy_score(y, predicted))
    return float(f1_score(y, predicted, average="weighted", zero_division=0))


class SearchBudget:
    """Count distinct evaluations independently from Optuna's internal proposal numbers."""

    def __init__(self, candidates: list[str], budget: int):
        self.candidates = candidates
        self.budget = budget
        self.tunable = [name for name in candidates if name != "linear_regression"]
        self.limit = budget if self.tunable else 1
        # Explore every model first. With the standard budget, start using scores after three trials.
        self.startup = min(self.limit, max(len(candidates), 2, min(10, math.ceil(budget * 0.3))))
        self.seen = set()
        self.duplicates = 0
        self.consecutive = 0

    def duplicate(self, model: str, params: dict) -> bool:
        key = (model, tuple(sorted(params.items())))
        if key in self.seen:
            self.duplicates += 1
            self.consecutive += 1
            return True
        self.seen.add(key)
        self.consecutive = 0
        return False

    def retry(self, study, previous: str) -> None:
        # No duplicate consumes a fit, an early-stopping round or a user-facing trial number.
        if self.consecutive >= 10 or not self.tunable:
            study.stop()
            return
        choices = [model for model in self.tunable if model != previous] or self.tunable
        study.enqueue_trial({"model_type": choices[(self.duplicates - 1) % len(choices)]})

    def summary(self, history: list[dict], best: float, early_stopped: bool) -> dict:
        scores = [item["value"] for item in history if item["value"] is not None]
        if self.limit < self.budget:
            reason = "exhausted"
        elif early_stopped:
            reason = "early_stopping"
        elif len(history) < self.budget:
            reason = "duplicate_limit"
        else:
            reason = "budget"
        return {
            "budget": self.budget, "evaluated": len(history), "successful": len(scores),
            "failed": len(history) - len(scores), "startup_trials": self.startup,
            "skipped_duplicates": self.duplicates + self.budget - self.limit,
            "candidates": self.candidates,
            "covered_models": list(dict.fromkeys(item["model_type"] for item in history)),
            "first_value": scores[0], "improvement": abs(best - scores[0]), "stop_reason": reason,
        }


def cross_validator(resolved_type: str, cv_folds: int, random_state: int):
    splitter = KFold if resolved_type == ProblemType.REGRESSION.value else StratifiedKFold
    return splitter(n_splits=cv_folds, shuffle=True, random_state=random_state)


def _kept(rows: int, ratio: float) -> int:
    # Avoid rounding 100 * 0.29 down to 28.
    return max(1, math.floor(rows * ratio + 1e-10))


def validate_search_cv(
    spec: ProblemSpec, y_train, cv_folds: int, metric: str, sampling_enabled: bool,
    negative_ratio: float, random_state: int, *, cv=None,
) -> dict[str, Any]:
    """Check the actual encoded training split. Validation folds keep the original distribution."""
    y = pd.Series(y_train)
    validate_cv(spec, y, cv_folds)
    info = {"train_rows": len(y), "cv_folds": cv_folds}
    if sampling_enabled and spec.resolved_type != ProblemType.BINARY:
        raise ValueError("智能采样仅适用于二分类任务，请关闭智能采样")
    if spec.resolved_type == ProblemType.REGRESSION and y.nunique() < 2:
        raise ValueError("训练集的目标值完全相同，模型无法学习目标变化。请调整测试集比例或随机种子。")
    if metric == "r2":
        if len(y) < 2 * cv_folds:
            advice = f"请将折数调整至 {len(y) // 2} 或以下" if len(y) >= 4 else "请增加训练样本或改用 RMSE"
            raise ValueError(f"R² 每个验证折至少需要 2 条样本，{advice}")
        splitter = cv if cv is not None else cross_validator(spec.resolved_type.value, cv_folds, random_state)
        if any(y.iloc[valid].nunique() < 2 for _, valid in splitter.split(y, y)):
            raise ValueError("部分验证折的目标值完全相同，无法计算 R²。请减少折数、调整随机种子或改用 RMSE")
    if spec.resolved_type != ProblemType.BINARY:
        return info

    negatives = int((y == 0).sum())
    # StratifiedKFold places at most ceil(n / k) negatives into a validation fold.
    min_fold = (negatives - math.ceil(negatives / cv_folds) if cv is None else
                min(int((y.iloc[train] == 0).sum()) for train, _ in cv.split(y, y)))
    minimum = math.ceil(200 / negatives) / 100
    ratio = negative_ratio if sampling_enabled else 1.0
    kept = _kept(negatives, ratio)
    info.update(
        negative_rows=negatives, positive_rows=len(y) - negatives, minimum_ratio=minimum,
        min_fold_negatives=min_fold, min_fold_kept=_kept(min_fold, ratio), kept_negative_rows=kept,
    )
    if kept < 2:
        raise ValueError(
            f"智能采样后仅保留 {kept} 个负样本，最终训练至少需要 2 个。"
            f"请将负样本保留比例提高到 {minimum:.0%}（{minimum:.2f}）或关闭智能采样"
        )
    return info


def sample_negative_rows(X, y, negative_ratio: float, random_state: int):
    """Deterministic sampling on a fit partition, never on validation/calibration/test rows."""
    positive = np.asarray(y) == 1
    negatives = np.flatnonzero(~positive)
    count = len(negatives)
    keep = _kept(count, negative_ratio)
    info = {
        "enabled": True, "negative_ratio": float(negative_ratio),
        "original_rows": len(y), "positive_rows": len(y) - count, "negative_rows": count,
        "sampled_rows": len(y) - count + keep, "kept_negative_rows": keep,
        "applied": keep < count,
    }
    if not count or count == len(y):
        raise ValueError("采样前的训练分区缺少类别，请检查类别分布")
    if keep >= count:
        return X, y, info
    rng = np.random.default_rng(random_state)
    indices = np.concatenate([np.flatnonzero(positive), rng.choice(negatives, size=keep, replace=False)])
    rng.shuffle(indices)
    return X.iloc[indices], y.iloc[indices], info


class SampledClassifier(ClassifierMixin, BaseEstimator):
    """Fit after sampling only the training side of a CV or threshold-calibration split."""

    def __init__(self, estimator, negative_ratio: float, random_state: int):
        self.estimator = estimator
        self.negative_ratio = negative_ratio
        self.random_state = random_state

    def fit(self, X, y):
        X_fit, y_fit, _ = sample_negative_rows(X, y, self.negative_ratio, self.random_state)
        self.estimator_ = clone(self.estimator).fit(X_fit, y_fit)
        self.classes_ = self.estimator_.classes_
        return self

    def predict(self, X):
        return self.estimator_.predict(X)

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)


def parameter_importance(study, best_model: str, seed: int) -> dict[str, Any]:
    """Only compare successful trials with the same algorithm and parameter space."""
    import optuna

    complete = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
    trials = [trial for trial in complete if trial.params["model_type"] == best_model]
    result = {"parameter_importance": []}
    if best_model == "linear_regression":
        result["parameter_note"] = "线性回归使用固定参数，无需估算搜索参数重要性。"
        return result
    if len(trials) < 5:
        result["parameter_note"] = f"最佳模型仅有 {len(trials)} 次成功试验，至少需要 5 次才能估算参数重要性。"
        return result
    varying = [key for key in trials[0].params if len({trial.params[key] for trial in trials}) > 1]
    if not varying or len({trial.value for trial in trials}) < 2:
        result["parameter_note"] = "最佳模型的参数或验证分数没有变化，无法估算参数重要性。"
        return result
    try:
        subset = optuna.create_study(direction=study.direction)
        subset.add_trials(trials)
        evaluator = optuna.importance.FanovaImportanceEvaluator(n_trees=32, seed=seed)
        weights = evaluator.evaluate(subset, params=varying)
        total = sum(weights.values())
        if not math.isfinite(total) or total <= 0:
            raise ValueError("无有效参数贡献")
        result["parameter_importance"] = [
            {"parameter": key, "importance": float(value / total)} for key, value in weights.items()
        ]
        result["parameter_note"] = f"基于最佳模型的 {len(trials)} 次成功试验，使用 fANOVA 估算各参数对验证分数变化的相对贡献。"
    except Exception:
        # A reporting issue must not invalidate a successful search.
        logger.warning("AutoML 参数重要性估算失败", exc_info=True)
        result["parameter_note"] = "当前试验无法稳定估算参数贡献，可增加试验次数后重试。"
    return result


def evaluation_diagnostics(y_test, predictions, encoder, metrics: dict, seed: int) -> dict[str, Any]:
    """Reuse the exact held-out predictions used to compute the reported metrics."""
    n = len(y_test)
    data: dict[str, Any] = {"test_rows": n}
    if encoder is None:
        regression = regression_diagnostics(y_test, predictions, seed)
        data["residual_bins"] = regression["residual_bins"]
        data["residuals"] = [
            {"actual": actual, "predicted": predicted, "residual": actual - predicted}
            for actual, predicted in regression["points"]
        ]
        return data

    classification = classification_diagnostics(y_test, predictions, encoder)
    data["labels"] = classification["labels"]
    data["roc_total"] = classification["roc_total"]
    data["confusion_matrix"] = metrics["confusion_matrix"]
    curves = [
        {
            "label": curve["label"], "auc": curve["auc"],
            "points": [{"fpr": x, "tpr": y} for x, y in curve["points"]],
        }
        for curve in classification["roc_curves"]
    ]
    if len(encoder.classes_) == 2:
        data["roc_curve"] = curves[0]["points"] if curves else []
    else:
        data["roc_curves"] = curves
    return data
