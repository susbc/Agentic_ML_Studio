"""Feature checks specific to automatic training."""

import re
from typing import Any

import numpy as np
import pandas as pd

from backend.services.datasets import TrainBundle


_CAMEL_CASE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_KEY_NAME = re.compile(
    r"(?<![a-z])(?:(?:user|account|customer|order|record|session|row|product)?id|uuid|key)(?![a-z])"
    r"|编号|序号|订单号|用户号"
)


def detect_automl_keys(df: pd.DataFrame, target: str) -> list[str]:
    """Only consider ID tokens. A substring inside width, bid or humidity is not a key."""
    return [
        name for name in df.columns
        if name != target and _KEY_NAME.search(_CAMEL_CASE.sub("_", name).lower())
        and df[name].nunique(dropna=True) > 0.85 * len(df)
    ]


def _category_problem(values: pd.Series, missing: int, group_kind: str) -> str:
    """Mirror the categorical imputer and encoder without fitting either in the preview."""
    dtype = values.dtype
    if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
        if group_kind in "Mm" or 0 < missing < len(values):
            return "日期类型不兼容"
        return ""
    if group_kind in "iuf":
        # An all-numeric Categorical block cannot accept the string imputer sentinel.
        return "填充后类型不兼容"
    kind = pd.api.types.infer_dtype(values.astype(object, copy=False), skipna=True)
    if kind in {"mixed", "mixed-integer"}:
        return "混合类型不兼容"
    # SimpleImputer fills missing categorical values with text. Non-text categories
    # combined with this sentinel cannot be sorted by the one-hot encoder.
    if missing:
        nulls = values[values.isna()].to_numpy(dtype=object)
        if any(item is pd.NA for item in nulls):
            return "缺失值类型不兼容"
        if kind not in {"string", "empty"} and any(item is not None for item in nulls):
            return "填充后类型不兼容"
    return ""


def validate_automl_features(
    bundle: TrainBundle, target: pd.Series, summary: dict[str, Any], *, preview: bool,
) -> None:
    """Inspect the selected training rows, never using the holdout to recommend exclusions."""
    features = bundle.X_train
    # prepare_train_pipeline resets the index after dropping missing targets.
    original = target.dropna().iloc[features.index].to_numpy()
    categorical = {
        name for name, dtype in features.dtypes.items() if not pd.api.types.is_numeric_dtype(dtype)
    }
    # sklearn receives the joint dtype of this block. Date columns alone yield
    # datetime64, whereas date and text columns together arrive as objects.
    group_kind = features.iloc[:1][list(categorical)].to_numpy().dtype.kind if categorical else "O"
    issues = []
    incompatible = []
    varying = False
    for name, values in features.items():
        missing = int(values.isna().sum())
        unique = int(values.nunique(dropna=True))
        flags = []
        problem = _category_problem(values, missing, group_kind) if name in categorical else ""
        if problem:
            incompatible.append(name)
            flags.append(problem)
        # Text imputation can turn missingness into its own useful category.
        count = unique
        if name in categorical and missing and unique and not values.isin(["__missing__"]).any():
            count += 1
        if count <= 1:
            flags.append("全空" if not unique else "常量")
        if missing >= len(values) / 2:
            flags.append("高缺失")
        if unique > 1 and not missing and np.array_equal(values.to_numpy(), original):
            flags.append("与目标相同，疑似泄漏")
        # All singleton categories collapse into the encoder's one infrequent bucket.
        if not problem and name in categorical and count == len(values):
            flags.append("编码后无变化")
        elif count > 1:
            varying = True
        if flags:
            issues.append({
                "name": name, "flags": flags, "missing_rate": missing / len(values), "unique_count": unique,
            })

    summary["feature_warnings"] = issues if preview else issues[:30]
    if incompatible:
        names = "、".join(incompatible[:5])
        raise ValueError(f"字段「{names}」含不兼容的日期、混合类型或缺失值，请统一转换为数值或文本，或排除相关字段。")
    if not varying:
        raise ValueError("训练集的特征全部为空、常量或编码后无变化，请保留至少一个有不同取值的有效特征。")
