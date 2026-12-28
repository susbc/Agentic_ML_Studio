"""Preview the manual training split using only the target column."""

import math
from typing import Any

import numpy as np
import pandas as pd

from core.automl.problem_spec import ProblemSpec, ProblemSpecError, ProblemType, validate_train_test_split


def alternate_label(label: Any) -> str | None:
    """数字目标因空值升为浮点时，保留可用于权重字典的整数别名。"""
    if isinstance(label, (float, np.floating)) and label.is_integer():
        return str(int(label))
    return None


def split_summary(
    target: pd.Series, problem_type: ProblemType, test_size: float, random_state: int, blocking_issue: str | None = None
) -> dict[str, Any]:
    valid_rows = int(target.count())
    test_rows = math.ceil(valid_rows * test_size)
    return {
        "problem_type": problem_type.value,
        "test_size": test_size,
        "random_state": random_state,
        "valid_rows": valid_rows,
        "excluded_rows": len(target) - valid_rows,
        "train_rows": valid_rows - test_rows,
        "test_rows": test_rows,
        "class_count": 0,
        "classes": [],
        "blocking_issue": blocking_issue,
    }


def preview_training_split(
    target: pd.Series, spec: ProblemSpec, test_size: float, random_state: int, *, class_offset: int = 0
) -> dict[str, Any]:
    """预检和创建任务共用校验。即便划分不可行，也保留能确定的样本分布。"""
    result = split_summary(target, spec.resolved_type, test_size, random_state)
    try:
        validate_manual_split(target, spec, test_size, random_state, preview=result, class_offset=class_offset)
    except ProblemSpecError as exc:
        result["blocking_issue"] = exc.message
    return result


def validate_manual_split(
    target: pd.Series,
    spec: ProblemSpec,
    test_size: float,
    random_state: int,
    *,
    preview: dict[str, Any] | None = None,
    class_offset: int = 0,
) -> None:
    """只处理目标列，检查共享的固定种子约束和本次训练种子。提交时不生成展示用的明细。"""
    clean = target.dropna()
    regression = spec.resolved_type == ProblemType.REGRESSION
    fixed_issue = False
    try:
        validate_train_test_split(spec, clean, test_size)
    except ProblemSpecError:
        if regression or preview is None:
            raise
        fixed_issue = True
    except (TypeError, ValueError) as exc:
        raise ProblemSpecError(
            "invalid_classification_target", "target_col", "目标列无法分层，请检查非有限值，并将类别统一为数值或文本。"
        ) from exc

    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    if regression:
        # 与 prepare_train_pipeline 保持相同的数值转换和行序，校验真实测试集而非全表方差。
        try:
            values = pd.to_numeric(clean, errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ProblemSpecError(
                "non_numeric_regression_target", "target_col", "回归任务的目标列必须是有限数值"
            ) from exc
        if not np.isfinite(values).all():
            raise ProblemSpecError("non_numeric_regression_target", "target_col", "回归任务的目标列必须是有限数值")
        _, test = train_test_split(values, test_size=test_size, random_state=random_state)
        if np.all(test == test[0]):
            raise ProblemSpecError(
                "constant_regression_test_target", "random_state",
                "测试集目标值没有方差，无法计算 R²。请调整测试集比例或随机种子。",
            )
        return

    test_rows = math.ceil(len(clean) * test_size)
    smaller_group = min(len(clean) - test_rows, test_rows)
    # 分层划分把每类的配额向上或向下取整。两组最小配额都大于 1 时，种子不会影响覆盖；
    # 种子 0 也已经过共享校验。两种情况下提交时都不需要重复生成行索引。
    if preview is None:
        if random_state == 0 or int(clean.value_counts().min()) * smaller_group > len(clean):
            return
    encoder = LabelEncoder()
    try:
        labels = encoder.fit_transform(clean)
    except (TypeError, ValueError) as exc:
        raise ProblemSpecError(
            "invalid_classification_target", "target_col", "目标列无法编码，请将类别统一为数值或文本。"
        ) from exc
    counts = np.bincount(labels)
    train_counts = test_counts = None
    minimum = int(counts.min())
    if minimum < 2:
        issue = f"有 {int((counts < 2).sum())} 个类别仅有 1 条样本。每个类别至少需要 2 条，请先补充样本。"
    elif smaller_group < len(counts):
        issue = f"训练集和测试集各至少需要 {len(counts)} 行，请调整测试集比例或增加有效样本。"
    else:
        _, test = train_test_split(labels, test_size=test_size, random_state=random_state, stratify=labels)
        test_counts = np.bincount(test, minlength=len(counts))
        train_counts = counts - test_counts
        issue = None
        if fixed_issue:
            issue = "测试集比例未通过分层划分校验，请提高测试集比例或补充少数类样本。"
        elif np.any(train_counts == 0) or np.any(test_counts == 0):
            issue = "当前划分无法覆盖全部类别，请调整测试集比例或随机种子。"

    if preview is not None:
        # 全局统计覆盖所有类别。明细每次仅返回两页，同样本量时按编码次序稳定排列。
        order = np.argsort(counts, kind="stable")[class_offset:class_offset + 200]
        preview.update(
            class_count=len(counts),
            min_class_count=minimum,
            max_class_count=int(counts.max()),
            max_class_train=int(train_counts.max()) if train_counts is not None else None,
            single_sample_split=test_counts is not None and bool(np.any(train_counts == 1) or np.any(test_counts == 1)),
            classes=[
                {
                    "label": str(encoder.classes_[i]),
                    "index": int(i),
                    **({"alternate_label": alias} if (alias := alternate_label(encoder.classes_[i])) is not None else {}),
                    "count": int(counts[i]),
                    "train": int(train_counts[i]) if train_counts is not None else None,
                    "test": int(test_counts[i]) if test_counts is not None else None,
                }
                for i in order
            ],
        )
    if issue:
        raise ProblemSpecError("insufficient_classification_split", "test_size" if fixed_issue else "random_state", issue)
