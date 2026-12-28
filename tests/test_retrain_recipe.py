"""Saved models retain their exact raw input columns, split and estimator settings."""

import json
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.model_selection import train_test_split

from backend.api import automl, training
from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_monitoring
from backend.services.automl_search import sample_negative_rows
from backend.services.retrain_recipe import automl_config, manual_config, prepare_retrain_bundle
from core.automl.problem_spec import ProblemSpec, resolve_problem_spec
from model_code.model_factory import ModelFactory


@pytest.fixture
def client(tmp_path, monkeypatch):
    app = FastAPI()
    queue = Mock()
    queue.submit.side_effect = lambda name, worker, *args: worker(*args)
    state = RuntimeStateStore(tmp_path / "state")
    for api, folder in [(automl, "automl"), (training, "manual_training")]:
        monkeypatch.setattr(api, "runtime_state", state)
        monkeypatch.setattr(api, "PROJECT_ROOT", tmp_path)
        monkeypatch.setattr(api, "ARTIFACT_DIR", tmp_path / "saved" / folder)
        monkeypatch.setattr(api, "background_tasks", queue)
        app.include_router(api.router)
    monkeypatch.setattr(automl, "automl_jobs", {})
    monkeypatch.setattr(training, "training_jobs", {})
    monkeypatch.setattr(training, "training_datasets", {})
    monkeypatch.setattr(mlops_monitoring, "SAVED_DIR", tmp_path / "saved")
    return TestClient(app)


def upload(frame):
    return {"file": ("train.csv", frame.to_csv(index=False).encode(), "text/csv")}


def saved_and_backfilled_baseline(model_id, relative_path, state):
    path = mlops_monitoring.baseline_path(model_id)
    baseline = json.loads(path.read_text())
    path.unlink()
    record = {"model_id": model_id, "artifact_path": relative_path}
    assert mlops_monitoring.backfill_baseline(record, store=state) == path
    assert json.loads(path.read_text()) == baseline
    return baseline


@pytest.mark.parametrize("legacy", [False, True])
def test_manual_save_retains_original_weights_and_monitors_fitted_rows(client, tmp_path, legacy):
    frame = pd.DataFrame({
        "user_id": range(80), "unused": np.arange(80) % 3, "age": range(20, 100), "label": ["yes", "no"] * 40,
    })
    uploaded = client.post("/api/training/datasets", files=upload(frame), data={"target_col": "label"})
    params = {"class_weight": {"yes": 2, "no": 1}}
    response = client.post("/api/training/jobs", json={
        "dataset_id": uploaded.json()["dataset_id"], "algorithm": "logistic_regression", "params": params,
        "feature_columns": ["age"], "test_size": 0.25, "random_state": 0,
    })
    assert response.status_code == 201, response.text
    job = training.training_jobs[response.json()["job_id"]]
    assert job.status == "completed", job.error
    source = job.result["_artifact"]
    expected = source["retrain_config"]
    if legacy:
        del source["retrain_config"]
    else:
        training.training_jobs.clear()
        training.training_datasets.clear()
    saved = client.post(f"/api/training/jobs/{job.job_id}/save")
    assert saved.status_code == 200, saved.text
    path = tmp_path / saved.json()["artifact_path"]
    artifact = joblib.load(path)
    config = artifact["retrain_config"]
    assert config == expected
    assert ("retrain_config" not in source) == legacy
    assert job.params == params
    assert config["params"] == {**params, "solver": "liblinear", "max_iter": 1000}
    assert artifact["model"].class_weight == {0: 1, 1: 2}
    assert config["feature_columns"] == ["age"]
    assert config["target_col"] == "label"
    assert (config["test_size"], config["random_state"]) == (0.25, 0)
    train, _ = train_test_split(frame, test_size=0.25, random_state=0, stratify=frame.label)
    baseline = saved_and_backfilled_baseline(
        f"manual:{path.stem}", saved.json()["artifact_path"], training.runtime_state,
    )
    assert set(baseline) == {"age", "age_stats"}
    assert baseline["age"] == train.age.tolist()


@pytest.mark.parametrize("legacy", [False, True])
def test_automl_save_keeps_search_report_and_monitors_sampled_training_groups(client, tmp_path, legacy):
    frame = pd.DataFrame({
        "account_id": np.repeat(np.arange(60), 8), "sales": np.repeat(np.arange(60) * 2, 8),
        "ignored": np.arange(480) % 5, "label": np.repeat(np.arange(60) % 2, 8),
    })
    options = {
        "target_col": "label", "n_trials": 1, "candidate_models": '["logistic_regression"]',
        "excluded_columns": '["ignored"]', "cv_folds": 3, "random_state": 17, "test_size": 0.2,
        "group_column": "account_id", "optimization_metric": "accuracy", "enable_feature_selection": True,
        "enable_sampling": True, "sampling_negative_ratio": 0.7,
    }
    response = client.post("/api/automl/jobs", files=upload(frame), data=options)
    assert response.status_code == 201, response.text
    job = automl.automl_jobs[response.json()["job_id"]]
    assert job.status == "completed", job.error
    source = job.result["_artifact"]
    expected = source["retrain_config"]
    if legacy:
        del source["retrain_config"]
    else:
        automl.automl_jobs.clear()
    saved = client.post(f"/api/automl/jobs/{job.job_id}/save")
    assert saved.status_code == 200, saved.text
    path = tmp_path / saved.json()["artifact_path"]
    artifact = joblib.load(path)
    config = artifact["retrain_config"]
    assert config == expected
    assert ("retrain_config" not in source) == legacy
    assert config["feature_columns"] == ["sales"]
    for key in options.keys() - {"n_trials", "candidate_models", "excluded_columns"}:
        assert config[key] == options[key]
    assert "model_type" not in config["params"]
    assert config["algorithm"] == "logistic_regression"
    assert job.result["best_params"] == {"model_type": "logistic_regression", **config["params"]}
    spec = ProblemSpec.from_dict(artifact["problem_spec"])
    ModelFactory.build(config["algorithm"], task_type=spec.resolved_type.value, params=config["params"])
    bundle, _ = automl._training_partitions(
        frame, "label", ["ignored"], spec, 0.2, 17, 3, "accuracy", "account_id",
    )
    fitted, _, _ = sample_negative_rows(bundle.X_train, bundle.y_train, 0.7, 17)
    baseline = saved_and_backfilled_baseline(f"automl:{path.stem}", saved.json()["artifact_path"], automl.runtime_state)
    assert set(baseline) == {"sales", "sales_stats"}
    assert baseline["sales"] == fitted.sales.tolist()
    assert set(baseline["sales"]).isdisjoint(bundle.X_test.sales)


@pytest.mark.parametrize("already_saved", [True, False])
def test_old_automl_baseline_restores_split_and_sampling_from_result(client, tmp_path, already_saved):
    frame = pd.DataFrame({"sales": range(200), "label": [0, 1] * 100})
    options = {
        "target_col": "label", "candidate_models": '["logistic_regression"]', "n_trials": 1,
        "random_state": 17, "test_size": 0.2, "enable_sampling": True, "sampling_negative_ratio": 0.75,
    }
    response = client.post("/api/automl/jobs", files=upload(frame), data=options)
    assert response.status_code == 201, response.text
    job_id = response.json()["job_id"]
    job = automl.automl_jobs.pop(job_id)
    assert job.status == "completed", job.error
    expected = job.result["_artifact"].pop("retrain_config")
    # 旧版仅在最佳参数和采样结果中保留了随机种子与负采样配置。
    metadata = automl._job_metadata(job)
    for key in ("signatures", "random_state", "enable_sampling", "sampling_negative_ratio"):
        metadata.pop(key)
    metadata["decision_summary"] = {}
    job.result["decision_summary"] = {}
    job.result["_artifact"].pop("decision_summary")
    state = automl.runtime_state
    state.save_blob(automl.RESULT_BLOB_NAMESPACE, job_id, job.result)
    if already_saved:
        path, relative = automl.automl_storage.model_path(automl.ARTIFACT_DIR, tmp_path, job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(job.result["_artifact"], path)
        metadata["artifact_path"] = relative
    state.put(automl.JOB_NAMESPACE, job_id, metadata)
    if not already_saved:
        saved = client.post(f"/api/automl/jobs/{job_id}/save")
        assert saved.status_code == 200, saved.text
        relative = saved.json()["artifact_path"]
        path = tmp_path / relative
        assert joblib.load(path)["retrain_config"] == expected
    record = {"model_id": f"automl:{path.stem}", "artifact_path": relative}
    baseline = mlops_monitoring.backfill_baseline(record, store=state)
    train, _ = train_test_split(frame, test_size=0.2, random_state=17, stratify=frame.label)
    fitted, _, _ = sample_negative_rows(train, train.label, 0.75, 17)
    assert json.loads(baseline.read_text())["sales"] == fitted.sales.tolist()


def test_legacy_automl_recipe_uses_model_type_without_mutating_params_and_requires_original_columns():
    params = {"model_type": "logistic_regression", "C": 2.0}
    metadata = {"target_col": "label", "test_size": 0.25, "decision_summary": {"group_column": "group"}}
    config = automl_config(metadata, {"best_params": params, "feature_columns": ["b", "a"]})
    assert params == {"model_type": "logistic_regression", "C": 2.0}
    assert config["algorithm"] == "logistic_regression"
    assert config["params"] == {"C": 2.0, "max_iter": 1000, "random_state": 42, "solver": "liblinear"}
    data = pd.DataFrame({"a": range(40), "label": [0, 1] * 20, "extra": 3, "b": range(40), "group": range(40)})
    spec = resolve_problem_spec(data.label, "label", "auto")
    assert prepare_retrain_bundle(data, config, spec).feature_columns == ["b", "a"]
    for name in ("b", "group", "label"):
        with pytest.raises(ValueError, match=f"缺少必要字段：{name}"):
            prepare_retrain_bundle(data.drop(columns=name), config, spec)


def test_legacy_multiclass_uses_supported_solver_and_keeps_selector_and_group():
    y = pd.Series([0, 1, 2] * 6)
    spec = resolve_problem_spec(y, "class", "multiclass")
    config = automl_config(
        {"group_column": "entity", "problem_spec": spec.to_dict(), "random_state": None},
        {"best_model": "logistic_regression", "best_params": {"solver": "liblinear"},
         "decision_summary": {"random_state": 0, "cv": {"cv_folds": 4}},
         "_artifact": {"feature_selector": object(), "feature_columns": ["a"]}},
    )
    assert config["target_col"] == "class"
    assert config["test_size"] == 0.3
    assert config["random_state"] == config["params"]["random_state"] == 0
    assert config["params"]["solver"] == "lbfgs"
    assert config["group_column"] == "entity"
    assert config["cv_folds"] == 4
    assert config["enable_feature_selection"] is True
    model = ModelFactory.build(config["algorithm"], task_type=spec.resolved_type.value, params=config["params"])
    model.fit(np.arange(len(y)).reshape(-1, 1), y)


def test_legacy_linear_regression_keeps_split_seed_out_of_estimator():
    params = {"model_type": "linear_regression", "fit_intercept": False, "random_state": 16}
    config = automl_config({}, {"best_params": params})
    assert config["random_state"] == 16
    assert config["params"] == {"fit_intercept": False}
    ModelFactory.build(config["algorithm"], task_type="regression", params=config["params"])


def test_old_automl_candidate_saved_as_manual_drops_search_metadata_only_from_recipe():
    params = {"model_type": "random_forest", "n_estimators": 4}
    config = manual_config({"algorithm": "random_forest", "params": params}, {})
    assert params == {"model_type": "random_forest", "n_estimators": 4}
    assert config["params"] == {"n_estimators": 4, "n_jobs": 1}
