"""Regression behavior for the shared Agent workflow optimizer."""

import numpy as np
import pandas as pd
import pytest

from core.automl.automl_optimizer import AutoMLOptimizer
from core.llm.agent_schemas import FeatureAction, FeatureStrategy
from model_code.feature_executor import FeatureEngineeringExecutor, FeatureEngineeringTransformer


def test_feature_executor_retains_fitted_state_api():
    executor = FeatureEngineeringExecutor(target_col="target")

    assert executor.is_fitted() is False


def test_optimizer_minimizes_readable_rmse():
    """Catches negated RMSE values or a maximize study for regression."""
    X = pd.DataFrame({"x": np.linspace(0, 10, 60)})
    y = pd.Series(4.0 * X["x"] + 2.0)
    config = {
        "task_type": "regression",
        "optimization_metric": "rmse",
        "candidate_models": ["linear_regression"],
        "n_trials": 1,
        "search_spaces": {"linear_regression": {}},
    }

    optimizer = AutoMLOptimizer(X, y, config, cv_splits=3, n_jobs=1)
    study, model = optimizer.optimize(n_trials=1, show_progress=False)

    assert study.direction.name == "MINIMIZE"
    assert study.best_value >= 0
    assert model.predict([[12.0]])[0] == pytest.approx(50.0, rel=0.02)


def test_optimizer_reports_task_incompatible_model_build_failure():
    """Catches bypassing ModelFactory compatibility validation."""
    X = pd.DataFrame({"x": np.linspace(0, 10, 30)})
    y = pd.Series(np.linspace(10.0, 40.0, 30))
    config = {
        "task_type": "regression",
        "optimization_metric": "rmse",
        "candidate_models": ["logistic_regression"],
        "n_trials": 1,
        "search_spaces": {"logistic_regression": {}},
    }

    optimizer = AutoMLOptimizer(X, y, config, cv_splits=3, n_jobs=1)

    with pytest.raises(RuntimeError, match="不适用于 regression"):
        optimizer.optimize(n_trials=1, show_progress=False)


@pytest.mark.parametrize(
    "other_depth",
    [
        {"type": "categorical", "choices": [6, 8]},
        {"type": "int", "low": 6, "high": 8},
    ],
)
def test_optimizer_keeps_conflicting_model_parameters_through_refit(monkeypatch, other_depth):
    from optuna.trial import TrialState
    from sklearn.tree import DecisionTreeClassifier

    from model_code.model_factory import ModelFactory

    def build(algorithm, *, task_type, params):
        assert params["n_estimators"] in (100, 200)
        assert not any(":" in name for name in params)
        return DecisionTreeClassifier(max_depth=params["max_depth"], random_state=42)

    monkeypatch.setattr(ModelFactory, "build", staticmethod(build))
    frame = pd.DataFrame({"x": np.arange(40)})
    target = frame["x"].ge(20).astype(int)
    tree_count = {"type": "categorical", "choices": [100, 200]}
    config = {
        "task_type": "binary_classification",
        "optimization_metric": "roc_auc",
        "candidate_models": ["lightgbm", "random_forest"],
        "search_spaces": {
            "lightgbm": {
                "max_depth": {"type": "categorical", "choices": [3, 5]},
                "n_estimators": tree_count,
            },
            "random_forest": {"max_depth": other_depth, "n_estimators": tree_count},
        },
    }

    optimizer = AutoMLOptimizer(frame, target, config, cv_splits=2, n_jobs=1)
    study, model = optimizer.optimize(n_trials=8, show_progress=False)

    assert {trial.params["model_type"] for trial in study.trials} == set(config["candidate_models"])
    for trial in study.trials:
        assert trial.state == TrialState.COMPLETE
        name = trial.params["model_type"]
        assert set(trial.params) == {"model_type", f"{name}:max_depth", "n_estimators"}
        depths = (3, 5) if name == "lightgbm" else other_depth.get("choices", (6, 7, 8))
        assert trial.params[f"{name}:max_depth"] in depths

    best = study.best_params
    name = best["model_type"]
    assert optimizer.best_params == {
        "model_type": name,
        "max_depth": best[f"{name}:max_depth"],
        "n_estimators": best["n_estimators"],
    }
    assert model.max_depth == optimizer.best_params["max_depth"]


def test_optimizer_fits_stateful_feature_executor_inside_each_cv_fold(monkeypatch):
    """A validation-only statistic/category must not enter that fold's executor state."""
    fit_records: list[dict] = []
    original_fit_transform = FeatureEngineeringExecutor.fit_transform

    def audited_fit_transform(self, frame, strategy, y=None):
        transformed = original_fit_transform(self, frame, strategy, y)
        fit_records.append(
            {
                "indices": set(frame.index),
                "fill_value": float(self.state["fill_values"]["amount"]),
                "categories": set(self.state["encoders"]["segment"]["mapping"]),
            }
        )
        return transformed

    monkeypatch.setattr(FeatureEngineeringExecutor, "fit_transform", audited_fit_transform)
    rows = 60
    frame = pd.DataFrame(
        {
            "amount": [np.nan, *np.arange(1, rows, dtype=float)],
            "segment": ["validation_only", *(["common"] * (rows - 1))],
        }
    )
    target = pd.Series(3.0 * np.arange(rows, dtype=float) + 2.0)
    strategy = FeatureStrategy(
        actions=[
            FeatureAction(column="amount", action="fillna_mean", reason="fold statistic"),
            FeatureAction(column="segment", action="frequency_encode", reason="fold category"),
        ]
    )
    transformer = FeatureEngineeringTransformer(strategy=strategy, target_col="target")
    config = {
        "task_type": "regression",
        "optimization_metric": "rmse",
        "candidate_models": ["linear_regression"],
        "n_trials": 1,
        "search_spaces": {"linear_regression": {}},
    }

    optimizer = AutoMLOptimizer(
        frame,
        target,
        config,
        cv_splits=3,
        n_jobs=1,
        feature_transformer=transformer,
    )
    optimizer.optimize(n_trials=1, show_progress=False)

    fold_records = [record for record in fit_records if len(record["indices"]) == 40]
    assert len(fold_records) == 3
    sentinel_fold = next(record for record in fold_records if 0 not in record["indices"])
    assert "validation_only" not in sentinel_fold["categories"]
    expected_mean = frame.loc[list(sentinel_fold["indices"]), "amount"].mean()
    assert sentinel_fold["fill_value"] == pytest.approx(expected_mean)
    assert len(fit_records[-1]["indices"]) == rows
