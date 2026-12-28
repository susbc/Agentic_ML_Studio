"""自动重训必须以同一批留出样本上的可比指标决定是否保存模型。"""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.linear_model import LinearRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from backend.services.datasets import build_preprocessor
from backend.services.retrain_evaluation import compare_on_holdout
from core.automl.problem_spec import ProblemType, resolve_problem_spec


def _artifact(spec, X, model, *, preprocessor=None, **extra):
    return {
        "artifact_schema_version": 3,
        "problem_spec": spec.to_dict(),
        "problem_type": spec.resolved_type.value,
        "metric_directions": spec.metric_directions,
        "feature_columns": X.columns.tolist(),
        "model": model,
        "preprocessor": StandardScaler().fit(X) if preprocessor is None else preprocessor,
        "decision_threshold": 0.5,
        **extra,
    }


def _binary():
    X = pd.DataFrame({"x": [1, 2, 3, 4]}, index=[17, 42, 32, 8])
    y = pd.Series(["否", "否", "否", "是"], index=X.index, name="label")
    spec = resolve_problem_spec(y, "label")
    encoder = LabelEncoder().fit(y)
    model = DummyClassifier(strategy="prior").fit(X.to_numpy(), encoder.transform(y))
    artifact = _artifact(spec, X, model, label_encoder=encoder)
    return artifact, X, y, spec


@pytest.mark.parametrize("metric", ["accuracy", "f1", "roc_auc"])
def test_binary_comparison_uses_saved_thresholds_and_ignores_registry_scores(metric):
    old, X, y, spec = _binary()
    old.update(decision_threshold=0.25, metrics={metric: 1.0})
    new = {**old, "decision_threshold": 0.75, "metrics": {metric: 0.0}}
    result = compare_on_holdout(old, new, X, y, metric, spec)
    # 每行正类概率都是 0.25。旧阈值在相等时也判正类，新阈值判负类。AUC 则不依赖阈值。
    old_score, new_score = {
        "accuracy": (0.25, 0.75),
        "f1": (f1_score(y, ["是"] * 4, average="weighted"), f1_score(y, ["否"] * 4, average="weighted")),
        "roc_auc": (0.5, 0.5),
    }[metric]
    assert result == {
        "metric": metric,
        "direction": "maximize",
        "old_value": old_score,
        "new_value": new_score,
        "improved": metric != "roc_auc",
        "n_samples": 4,
    }


@pytest.mark.parametrize("metric", ["accuracy", "roc_auc", "f1"])
def test_multiclass_uses_each_frozen_preprocessor_selector_and_column_order(metric):
    train = pd.DataFrame({"city": ["a", "b", "c"] * 4, "constant": [1] * 12})
    labels = pd.Series(["上海", "北京", "广州"] * 4, name="residence")
    spec = resolve_problem_spec(labels, "residence")
    encoder = LabelEncoder().fit(labels)
    old_prep = build_preprocessor(train).fit(train)
    old_model = DummyClassifier(strategy="prior").fit(old_prep.transform(train), encoder.transform(labels))
    old = _artifact(spec, train, old_model, label_encoder=encoder, preprocessor=old_prep)
    reversed_train = train[["constant", "city"]]
    new_prep = build_preprocessor(reversed_train).fit(reversed_train)
    selector = VarianceThreshold().fit(new_prep.transform(reversed_train))
    matrix = selector.transform(new_prep.transform(reversed_train))
    model = DecisionTreeClassifier(random_state=42).fit(matrix, encoder.transform(labels))
    new = {
        **old,
        "feature_columns": list(reversed_train),
        "model": model,
        "feature_selector": selector,
        "preprocessor": new_prep,
    }
    # 留出集的常量字段发生变化。重拟合预处理器会改变训练期状态。
    X = pd.DataFrame({"city": ["c", "a", "b"], "constant": [2, 3, 4]})
    y = pd.Series(["广州", "上海", "北京"], name="residence")
    result = compare_on_holdout(old, new, X, y, metric, spec)
    assert result["old_value"] < result["new_value"] == 1.0
    assert result["improved"] is True
    assert new_prep.named_transformers_["num"]["scaler"].mean_.tolist() == [1]
    assert list(X) == list(train)


@pytest.mark.parametrize(
    ("metric", "direction"), [("rmse", "minimize"), ("mae", "minimize"), ("r2", "maximize")]
)
def test_regression_direction_and_raw_numeric_strings(metric, direction):
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = pd.Series(["2.0", "4.0", "6.0", "8.0"], name="price")
    spec = resolve_problem_spec(y, "price", "regression")
    scaler = StandardScaler().fit(X)
    matrix = scaler.transform(X)
    old = _artifact(spec, X, DummyRegressor().fit(matrix, y.astype(float)))
    new = _artifact(spec, X, LinearRegression().fit(matrix, y.astype(float)))
    result = compare_on_holdout(old, new, X, y, metric, spec)
    assert result["direction"] == direction
    assert result["new_value"] == pytest.approx(1 if metric == "r2" else 0)
    assert result["improved"] is True
    assert compare_on_holdout(new, old, X, y, metric, spec)["improved"] is False
    assert compare_on_holdout(old, old, X, y, metric, spec)["improved"] is False


@pytest.mark.parametrize(
    "bad",
    [
        {"metric_directions": {"accuracy": "minimize"}},
        {"artifact_schema_version": 2},
        {"problem_type": ProblemType.REGRESSION.value},
        {"feature_columns": ["other"]},
        {"feature_columns": ["x", "x"]},
        {"label_encoder": None},
        {"label_encoder": LabelEncoder().fit(["no", "yes"])},
        {"model": None},
        {"preprocessor": None},
        {"feature_selector": object()},
        {"decision_threshold": np.nan},
        {"decision_threshold": 1.5},
    ],
)
def test_rejects_incompatible_artifacts_in_either_position(bad):
    artifact, X, y, spec = _binary()
    broken = {**artifact, **bad}
    for pair in ((artifact, broken), (broken, artifact)):
        with pytest.raises(ValueError):
            compare_on_holdout(*pair, X, y, "accuracy", spec)


@pytest.mark.parametrize(
    "case", ["missing", "unknown", "one_class", "wrong_index", "wrong_name", "leak", "metric"]
)
def test_rejects_incomparable_holdouts_and_unknown_metrics(case):
    artifact, X, y, spec = _binary()
    if case == "missing":
        y.iloc[0] = None
    elif case == "unknown":
        y.iloc[0] = "未知类别"
    elif case == "one_class":
        y[:] = "是"
    elif case == "wrong_index":
        y = y[::-1]
    elif case == "wrong_name":
        y = y.rename("other")
    elif case == "leak":
        X["label"] = y
    with pytest.raises(ValueError):
        compare_on_holdout(artifact, artifact, X, y, "rmse" if case == "metric" else "accuracy", spec)


@pytest.mark.parametrize("probability", [np.nan, np.inf, 1.1, -0.1])
def test_invalid_probability_cannot_be_hidden_by_threshold(probability, monkeypatch):
    artifact, X, y, spec = _binary()
    monkeypatch.setattr(
        artifact["model"], "predict_proba", lambda matrix: np.tile([0.75, probability], (len(y), 1))
    )
    with pytest.raises(ValueError, match="预测概率无效"):
        compare_on_holdout(artifact, artifact, X, y, "accuracy", spec)


def test_probability_columns_follow_estimator_classes_and_not_position():
    old, X, y, spec = _binary()

    class ReverseOrderModel:
        classes_ = np.array([1, 0])

        def predict(self, matrix):
            return np.zeros(len(matrix), dtype=int)

        def predict_proba(self, matrix):
            positive = np.array([0.1, 0.2, 0.3, 0.4])
            return np.column_stack((positive, 1 - positive))

    new = {**old, "model": ReverseOrderModel(), "decision_threshold": 0.4}
    for metric in ("accuracy", "roc_auc"):
        result = compare_on_holdout(old, new, X, y, metric, spec)
        assert result["new_value"] == 1
        assert result["improved"]
    new["model"].classes_ = np.array([1, 2])
    with pytest.raises(ValueError, match="标签编码不匹配"):
        compare_on_holdout(old, new, X, y, "roc_auc", spec)


@pytest.mark.parametrize("case", ["target_inf", "constant_target", "prediction_nan", "different_target"])
def test_invalid_regression_comparison_cannot_promote_candidate(case, monkeypatch):
    X = pd.DataFrame({"x": [1, 2, 3]})
    y = pd.Series([0.5, 1.5, 2.5], name="price")
    spec = resolve_problem_spec(y, "price", "regression")
    model = DummyRegressor().fit(X.to_numpy(), y)
    old = _artifact(spec, X, model)
    new = old.copy()
    if case == "target_inf":
        y.iloc[0] = np.inf
    elif case == "constant_target":
        y[:] = 1.0
    elif case == "prediction_nan":
        monkeypatch.setattr(model, "predict", lambda matrix: np.full(len(matrix), np.nan))
    elif case == "different_target":
        new["problem_spec"] = resolve_problem_spec(y, "income", "regression").to_dict()
    with pytest.raises(ValueError):
        compare_on_holdout(old, new, X, y, "r2", spec)
