import json
import threading
import uuid

import joblib
import pandas as pd

from backend.services import agent_pipeline, workflow_training
from backend.storage.workflow_artifacts import workflow_artifact_path
from core.automl.problem_spec import resolve_problem_spec
from core.llm.agent_schemas import (
    AutoMLConfig,
    EDAReport,
    FeatureAction,
    FeatureStrategy,
)
from model_code.model_factory import ModelFactory


def test_agent_roles_share_training_only_context_and_validate_handoffs(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame(
        {
            "feature": range(40),
            "holdout_signal": 0,
            "target": [i * 1.5 for i in range(40)],
        }
    )
    partition = workflow_training._build_workflow_partition(
        frame, "target", "regression"
    )
    frame.loc[partition["holdout_positions"], "holdout_signal"] = 5000
    roles = []
    handoff_reports = []

    class AgentRoles:
        def run_eda_agent(self, profile_json, scenario):
            roles.append("eda")
            profile = json.loads(profile_json)
            assert profile["rows"] == 30
            assert profile["features"]["holdout_signal"]["mean"] == 0
            return EDAReport(overview="只诊断训练分区")

        def run_feature_agent(self, profile_json, report_json):
            roles.append("features")
            handoff_reports.append(json.loads(report_json))
            return FeatureStrategy(
                actions=[
                    FeatureAction(column="target", action="drop", reason="无效建议")
                ]
            )

        def run_automl_agent(self, features_json, scenario):
            roles.append("automl")
            assert json.loads(features_json)["n_samples"] == 30
            return AutoMLConfig(
                task_type="regression",
                optimization_metric="rmse",
                candidate_models=["linear_regression"],
                n_trials=10,
                rationale="线性基线",
                search_spaces={"linear_regression": {}},
            )

    monkeypatch.setattr(agent_pipeline, "_configured_agents", AgentRoles)
    monkeypatch.setattr(agent_pipeline, "ARTIFACT_ROOT", tmp_path)
    events = []
    run_id = uuid.uuid4().hex
    result = agent_pipeline.run_agent_pipeline(
        frame=frame,
        dataset_id="uploaded-dataset",
        run_id=run_id,
        target_col="target",
        problem_type="regression",
        n_trials=1,
        cv_folds=3,
        emit=events.append,
        cancel_event=threading.Event(),
    )
    assert roles == ["eda", "features", "automl"]
    assert handoff_reports[0]["overview"] == "只诊断训练分区"
    assert result["agent_modes"] == {"eda": "llm", "features": "rules", "automl": "llm"}
    assert {action["column"] for action in result["feature_strategy"]["actions"]} == {
        "feature",
        "holdout_signal",
    }
    assert result["automl_config"]["n_trials"] == 1
    assert result["automl_config"]["search_spaces"] == {"linear_regression": {}}
    assert result["metrics_evaluation"]["rows"] == 10
    assert events[-1]["stage"] == "evaluation"
    assert agent_pipeline.recover_agent_pipeline_result(run_id) == result


def test_feature_guard_distinguishes_dates_from_categorical_names_and_codes():
    features = pd.DataFrame(
        {
            "month_name": ["Jan", "Feb", "Mar"],
            "weekday_name": ["Mon", "Tue", "Wed"],
            "native_date": pd.date_range("2025-01-01", periods=3),
            "iso_date": ["2025-01-01", "2025-02-14", None],
            "string_code": ["2023", "2024", "2025"],
            "numeric_code": [20250101, 20250214, 20250320],
            "duration": [5, 8, 13],
        }
    )
    weekday_frequency = FeatureAction(
        column="weekday_name", action="frequency_encode", reason="保留已有的编码动作"
    )
    strategy = FeatureStrategy(
        actions=[
            FeatureAction(column="month_name", action="extract_day", reason="取星期"),
            FeatureAction(column="weekday_name", action="extract_day", reason="取星期"),
            weekday_frequency,
            FeatureAction(column="native_date", action="extract_day", reason="取星期"),
            FeatureAction(column="iso_date", action="extract_month", reason="取月份"),
            FeatureAction(column="string_code", action="extract_day", reason="取星期"),
            FeatureAction(column="numeric_code", action="extract_day", reason="取星期"),
            FeatureAction(column="duration", action="drop", reason="排除泄漏列"),
        ]
    )

    checked = agent_pipeline._checked_features(strategy, features)

    assert len(checked.actions) == len(features.columns)
    assert {action.column: action.action for action in checked.actions} == {
        "month_name": "frequency_encode",
        "weekday_name": "frequency_encode",
        "native_date": "extract_day",
        "iso_date": "extract_month",
        "string_code": "frequency_encode",
        "numeric_code": "fillna_median",
        "duration": "drop",
    }
    assert [
        action for action in checked.actions if action.column == "weekday_name"
    ] == [weekday_frequency]


def test_agent_pipeline_only_checks_date_actions_against_training_rows(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame(
        {
            "month_name": ["Jan", "Feb", "Mar", "Apr"] * 10,
            "event_date": pd.date_range("2025-01-01", periods=40).strftime("%Y-%m-%d"),
            "duration": range(40),
            "target": [i * 1.5 for i in range(40)],
        }
    )
    partition = workflow_training._build_workflow_partition(
        frame, "target", "regression"
    )
    holdout_positions = partition["holdout_positions"]
    frame.loc[holdout_positions, "event_date"] = "not-a-date"
    frame.loc[holdout_positions, "month_name"] = "holdout-only"

    class AgentRoles:
        def run_eda_agent(self, profile_json, scenario):
            return EDAReport(overview="训练数据概览")

        def run_feature_agent(self, profile_json, report_json):
            return FeatureStrategy(
                actions=[
                    FeatureAction(
                        column="month_name", action="extract_day", reason="取星期"
                    ),
                    FeatureAction(
                        column="event_date", action="extract_month", reason="取月份"
                    ),
                    FeatureAction(
                        column="duration", action="drop", reason="排除泄漏列"
                    ),
                ]
            )

        def run_automl_agent(self, features_json, scenario):
            return AutoMLConfig(
                task_type="regression",
                optimization_metric="rmse",
                candidate_models=["linear_regression"],
                n_trials=10,
                rationale="线性基线",
                search_spaces={"linear_regression": {}},
            )

    monkeypatch.setattr(agent_pipeline, "_configured_agents", AgentRoles)
    monkeypatch.setattr(agent_pipeline, "ARTIFACT_ROOT", tmp_path)
    events = []
    result = agent_pipeline.run_agent_pipeline(
        frame=frame,
        dataset_id="uploaded-dataset",
        run_id=uuid.uuid4().hex,
        target_col="target",
        problem_type="regression",
        n_trials=1,
        cv_folds=3,
        emit=events.append,
        cancel_event=threading.Event(),
    )

    assert result["agent_modes"] == {"eda": "llm", "features": "llm", "automl": "llm"}
    assert result["metrics_evaluation"]["rows"] == len(holdout_positions)
    assert events[-1]["stage"] == "evaluation"
    actions = [
        (action["column"], action["action"])
        for action in result["feature_strategy"]["actions"]
    ]
    assert actions.count(("month_name", "frequency_encode")) == 1
    assert ("month_name", "extract_day") not in actions
    assert ("event_date", "extract_month") in actions
    assert ("duration", "drop") in actions

    artifact = joblib.load(workflow_artifact_path(tmp_path, result["task_id"]))
    executor = artifact["feature_executor"]
    assert artifact["feature_columns"] == ["month_name", "event_date"]
    assert "holdout-only" not in executor.state["encoders"]["month_name"]["mapping"]


def test_agent_search_space_fallback_repairs_only_unusable_candidates():
    spec = resolve_problem_spec(
        pd.Series([0, 1] * 20), "target", "binary_classification"
    )
    candidates = [
        "random_forest",
        "logistic_regression",
        "lightgbm",
        "xgboost",
        "catboost",
    ]
    learning_rate = {"type": "float", "low": 0.03, "high": 0.12}
    suggested = AutoMLConfig(
        task_type="binary_classification",
        optimization_metric="accuracy",
        candidate_models=candidates,
        n_trials=33,
        rationale="查找适合的模型",
        search_spaces={
            "logistic_regression": {},
            "lightgbm": {"num_leaves": {"type": "int", "low": 20.5, "high": 60}},
            "xgboost": {
                "n_estimators": {"type": "int", "low": 200, "high": 200},
                "max_depth": {"type": "categorical", "choices": [5, 5.0]},
            },
            "catboost": {
                "n_estimators": {"type": "int", "low": 120, "high": 240},
                "learning_rate": learning_rate,
            },
        },
    ).model_dump(exclude_none=True)
    assert type(suggested["search_spaces"]["catboost"]["n_estimators"]["low"]) is float

    config, suggested_type, corrections = workflow_training._coordinate_automl_config(
        suggested, spec, 23, fallback_to_rules=True
    )
    assert suggested_type == config["task_type"] == "binary_classification"
    assert config["optimization_metric"] == "accuracy"
    assert config["candidate_models"] == candidates
    assert config["n_trials"] == 23

    spaces = config["search_spaces"]
    fallback_parameters = {
        "random_forest": {"n_estimators", "max_depth"},
        "logistic_regression": {"C"},
        "lightgbm": {"n_estimators", "learning_rate", "num_leaves"},
        "xgboost": {"learning_rate"},
    }
    for model, parameters in fallback_parameters.items():
        factory_grid = ModelFactory.get_param_grid(model)
        for name in parameters:
            rule = spaces[model][name]
            assert rule["type"] == "categorical"
            assert len(set(rule["choices"])) > 1
            assert set(rule["choices"]).issubset(factory_grid[name])
    assert spaces["xgboost"]["n_estimators"] == {"type": "int", "low": 200, "high": 200}
    assert spaces["xgboost"]["max_depth"] == {"type": "categorical", "choices": [5, 5]}
    assert {item["field"] for item in corrections if item["field"].count(".") == 1} == {
        f"search_spaces.{model}" for model in fallback_parameters
    }
    assert spaces["catboost"] == {
        "iterations": {"type": "int", "low": 120, "high": 240},
        "learning_rate": learning_rate,
    }
    assert type(spaces["catboost"]["iterations"]["low"]) is int
    assert type(spaces["catboost"]["iterations"]["high"]) is int
    json.dumps(config, allow_nan=False)

    legacy, _, _ = workflow_training._coordinate_automl_config(suggested, spec, 23)
    for model in ["random_forest", "logistic_regression", "lightgbm"]:
        assert legacy["search_spaces"][model] == {}


def test_csv_agent_pipeline_uses_rule_search_when_agent_only_supplies_candidates(
    tmp_path, monkeypatch
):
    frame = pd.DataFrame({"signal": range(40), "target": [0, 1] * 20})

    class AgentRoles:
        def run_eda_agent(self, profile_json, scenario):
            return EDAReport(overview="训练数据概览")

        def run_feature_agent(self, profile_json, report_json):
            return FeatureStrategy(
                actions=[
                    FeatureAction(
                        column="signal", action="fillna_median", reason="填充缺失值"
                    ),
                ]
            )

        def run_automl_agent(self, features_json, scenario):
            return AutoMLConfig(
                task_type="binary_classification",
                optimization_metric="accuracy",
                candidate_models=["logistic_regression"],
                n_trials=18,
                rationale="逻辑回归基线",
                search_spaces={},
            )

    monkeypatch.setattr(agent_pipeline, "_configured_agents", AgentRoles)
    monkeypatch.setattr(agent_pipeline, "ARTIFACT_ROOT", tmp_path)
    result = agent_pipeline.run_agent_pipeline(
        frame=frame,
        dataset_id="uploaded-dataset",
        run_id=uuid.uuid4().hex,
        target_col="target",
        problem_type="binary_classification",
        n_trials=2,
        cv_folds=3,
        emit=lambda event: None,
        cancel_event=threading.Event(),
    )

    config = result["automl_config"]
    assert result["agent_modes"]["automl"] == "llm"
    assert config["candidate_models"] == ["logistic_regression"]
    assert config["optimization_metric"] == result["best_metric"] == "accuracy"
    assert config["n_trials"] == 2
    space = config["search_spaces"]["logistic_regression"]
    assert len(set(space["C"]["choices"])) > 1
    assert any(
        item["field"] == "search_spaces.logistic_regression"
        and item["resolved"] == space
        for item in result["agent_corrections"]
    )
    artifact = joblib.load(workflow_artifact_path(tmp_path, result["task_id"]))
    assert artifact["config"]["search_spaces"] == config["search_spaces"]
    assert artifact["model"].get_params()["C"] in space["C"]["choices"]
