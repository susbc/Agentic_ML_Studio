"""自动重训链路测试：缺数据/不支持来源如实返回；完整流程重训、比指标、按结果保存。"""

import json
from concurrent.futures import Future
from unittest.mock import Mock

import joblib
import numpy as np
import pandas as pd
import pytest

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from backend.api import automl, models
from backend.api import training as training_api
from backend.runtime_state import RuntimeStateStore
from backend.services import auto_retrain
from backend.services import mlops_monitoring as monitoring
from backend.services.datasets import predict_with_artifact, prepare_train_pipeline
from backend.services.retrain_recipe import fitted_rows, manual_config, prepare_retrain_bundle
from core.automl.problem_spec import ProblemType, resolve_problem_spec

ARTIFACT_REL = "saved/manual_training/old.joblib"


def _binary_frame(rows: int = 200, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, rows)
    x2 = rng.normal(0, 1, rows)
    label = ((x1 + rng.normal(0, 0.5, rows)) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "label": label})


@pytest.fixture()
def retrain_env(tmp_path, monkeypatch):
    store = RuntimeStateStore(root=tmp_path / "state")
    (tmp_path / "saved" / "manual_training").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(training_api, "runtime_state", store)
    monkeypatch.setattr(training_api, "ARTIFACT_DIR", tmp_path / "saved" / "manual_training")
    monkeypatch.setattr(training_api, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(monitoring, "SAVED_DIR", tmp_path / "saved")
    monkeypatch.setattr(monitoring, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(monitoring, "PREDICTION_LOG_PATH", tmp_path / "logs" / "prediction_log.jsonl")
    monkeypatch.setattr(monitoring, "ONLINE_SOURCES_PATH", tmp_path / "online_sources.json")
    monkeypatch.setattr(training_api, "training_datasets", {})
    monkeypatch.setattr(training_api, "training_jobs", {})
    monkeypatch.setattr(models, "PROJECT_ROOT", tmp_path)
    return store, tmp_path


def _seed_source_job(store, frame, spec):
    store.save_blob("training_dataset_frames", "ds1", frame)
    store.put(
        "training_datasets",
        "ds1",
        {"dataset_id": "ds1", "filename": "old.csv", "target_col": "label", "fields": [], "created_at": "2026-01-01T00:00:00"},
    )
    store.put(
        "training_jobs",
        "oldjob",
        {
            "job_id": "oldjob",
            "dataset_id": "ds1",
            "algorithm": "logistic_regression",
            "params": {},
            "status": "completed",
            "progress": 100,
            "created_at": "2026-01-01T00:00:00",
            "updated_at": "2026-01-01T00:00:00",
            "artifact_path": ARTIFACT_REL,
            "test_size": 0.3,
            "random_state": 42,
            "problem_spec": spec,
            "has_result": False,
        },
    )


def _incumbent(frame, *, features=("x1", "x2"), match=False):
    spec = resolve_problem_spec(frame.label, "label")
    regression = spec.resolved_type == ProblemType.REGRESSION
    bundle = prepare_train_pipeline(frame[[*features, "label"]], "label", [], test_size=0.3, problem_spec=spec)
    model = DummyRegressor() if regression else DummyClassifier()
    if match:
        model = LogisticRegression(solver="liblinear", max_iter=1000)
    model.fit(bundle.preprocessor.fit_transform(bundle.X_train), bundle.y_train)
    return {
        "artifact_schema_version": 3, "problem_type": spec.resolved_type.value,
        "problem_spec": spec.to_dict(), "metric_directions": spec.metric_directions,
        "feature_columns": list(features), "preprocessor": bundle.preprocessor, "model": model,
        "decision_threshold": None if regression else 0.5, "label_encoder": bundle.label_encoder,
        # 历史分数刻意与留出集上的优劣相反。
        "metrics": {"rmse": 0} if regression else {"roc_auc": 0.01 if match else 1},
    }


def _manual(env, *, match=False, features=("x1", "x2")):
    store, root = env
    frame = _binary_frame()
    artifact = _incumbent(frame, features=features, match=match)
    _seed_source_job(store, frame, artifact["problem_spec"])
    joblib.dump(artifact, root / ARTIFACT_REL)
    return artifact


def _bind(monkeypatch, frame, model_id="manual:old"):
    monitoring.set_online_source(model_id, {"connection_id": "test", "table_name": "current"})
    reader = Mock(return_value=frame)
    monkeypatch.setattr(monitoring, "online_frame_from_binding", reader)
    return reader


def _saved(result):
    assert result["status"] == "retrained", result
    record = models._find_record(result["new_model_id"])
    assert record["metrics_evaluation"]["rows"] == result["comparison"]["n_samples"]
    artifact = models._load_artifact(record)
    assert artifact["retrain_evaluation"] == result["comparison"]
    return artifact


def test_auto_retrain_saves_better_model(retrain_env):
    _manual(retrain_env)
    result = auto_retrain.run_auto_retrain("manual:old")
    artifact = _saved(result)
    assert result["new_model_id"].startswith("manual:")
    assert result["comparison"]["old_value"] == 0.5
    assert result["comparison"]["new_value"] == artifact["metrics"]["roc_auc"] > 0.5
    assert result["comparison"]["n_samples"] == 60
    assert len(predict_with_artifact(artifact, [{"x1": 0.2, "x2": 0.3}])) == 1
    assert monitoring.baseline_path(result["new_model_id"]).is_file()
    assert not monitoring.PREDICTION_LOG_PATH.exists()


def test_auto_retrain_keeps_old_model_when_not_improved(retrain_env):
    _manual(retrain_env, match=True)
    result = auto_retrain.run_auto_retrain("manual:old")
    assert result["status"] == "not_improved"
    assert result["comparison"]["old_value"] == result["comparison"]["new_value"]
    assert [item["model_id"] for item in models.list_model_records()] == ["manual:old"]


@pytest.mark.parametrize("invalid_incumbent", [False, True])
def test_rejected_retrain_cannot_be_published_via_manual_api(retrain_env, invalid_incumbent):
    store, root = retrain_env
    artifact = _manual(retrain_env, match=True)
    if invalid_incumbent:
        artifact["decision_threshold"] = np.nan
        joblib.dump(artifact, root / ARTIFACT_REL)
    result = auto_retrain.run_auto_retrain("manual:old")
    assert result["status"] == ("retrain_failed" if invalid_incumbent else "not_improved")
    candidate, = [row for row in store.list(training_api.JOB_NAMESPACE) if row["job_id"] != "oldjob"]
    with pytest.raises(HTTPException) as denied:
        training_api.save_training_result(candidate["job_id"])
    assert denied.value.status_code == 410
    snapshot = store.load_blob(training_api.RESULT_BLOB_NAMESPACE, candidate["job_id"])
    assert snapshot["metrics"] and "_artifact" not in snapshot
    assert len(models.list_model_records()) == 1


@pytest.mark.parametrize("raises", [True, False])
def test_baseline_write_failure_does_not_hide_published_model(retrain_env, monkeypatch, raises):
    _manual(retrain_env)
    writer = Mock(side_effect=OSError("disk") if raises else None, return_value=None)
    monkeypatch.setattr(monitoring, "write_baseline_for_saved_model", writer)
    result = auto_retrain.run_auto_retrain("manual:old")
    _saved(result)
    assert "基线" in result["message"] and "disk" not in result["message"]
    record = models._find_record(result["new_model_id"])
    assert monitoring.backfill_baseline(record, retrain_env[0]).is_file()


def test_corrupt_binding_never_reuses_original_snapshot(retrain_env):
    _manual(retrain_env)
    monitoring.ONLINE_SOURCES_PATH.write_text("{", encoding="utf-8")
    assert auto_retrain.run_auto_retrain("manual:old")["status"] == "no_data"
    assert not training_api.training_jobs


@pytest.mark.parametrize("unbind", [True, False])
def test_retrain_rechecks_sampling_before_loading_any_data(retrain_env, monkeypatch, unbind):
    _manual(retrain_env)
    model_id = "manual:old"
    database = _bind(monkeypatch, _binary_frame())
    old_binding = monitoring.get_online_source(model_id)
    sampling = {"source": "database", "source_id": monitoring.source_id(old_binding)}
    if unbind:
        monitoring.clear_online_source(model_id)
    else:
        monitoring.set_online_source(model_id, {**old_binding, "table_name": "replacement"})
    original = Mock()
    monkeypatch.setattr(auto_retrain, "source_frame", original)
    result = auto_retrain.run_auto_retrain(model_id, expected_sampling=sampling)
    assert result["status"] == "no_data"
    assert "巡检源已变更" in result["message"]
    database.assert_not_called()
    original.assert_not_called()
    assert len(retrain_env[0].list(training_api.JOB_NAMESPACE)) == 1


@pytest.mark.parametrize("outcome", ["full", "queued", "running"])
def test_retrain_releases_cached_data_on_submission_failure_or_timeout(retrain_env, monkeypatch, outcome):
    _manual(retrain_env)
    future = Future()
    if outcome == "running":
        future.set_running_or_notify_cancel()
    queue = Mock()
    queue.submit.return_value = future
    if outcome == "full":
        queue.submit.side_effect = RuntimeError("queue full")
    monkeypatch.setattr(auto_retrain, "background_tasks", queue)
    monkeypatch.setattr(auto_retrain, "RETRAIN_TIMEOUT_SECONDS", 0)
    result = auto_retrain.run_auto_retrain("manual:old")
    assert result["status"] == "retrain_failed"
    if outcome == "running":
        job, = training_api.training_jobs.values()
        assert job.cancel_event.is_set()
        assert job.dataset_id in training_api.training_datasets
        future.set_result(None)
    elif outcome == "queued":
        assert future.cancelled()
    assert not training_api.training_datasets and not training_api.training_jobs
    assert len(models.list_model_records()) == 1


def test_auto_retrain_reports_missing_labelled_data(retrain_env):
    _manual(retrain_env)
    store, _ = retrain_env
    store.delete("training_datasets", "ds1", ("training_dataset_frames",))
    assert auto_retrain.run_auto_retrain("manual:old")["status"] == "no_data"


def test_auto_retrain_rejects_unsupported_source(retrain_env, monkeypatch):
    monkeypatch.setattr(auto_retrain, "list_model_records", lambda: [{"model_id": "workflow:model_task_x"}])
    assert auto_retrain.run_auto_retrain("workflow:model_task_x")["status"] == "unsupported"
    assert not training_api.training_jobs


@pytest.mark.parametrize("issue", ["missing", "null", "blanks", "few", "domain", "unreachable"])
def test_bad_binding_cannot_use_outdated_source_instead(retrain_env, monkeypatch, issue):
    _manual(retrain_env)
    frame = _binary_frame()
    if issue == "missing":
        frame = frame.drop(columns=["x2"])
    elif issue == "null":
        frame["label"] = None
    elif issue == "blanks":
        frame["label"] = "   "
    elif issue == "few":
        frame["label"] = frame.label.astype(float)
        frame.loc[99:, "label"] = np.inf
    elif issue == "domain":
        frame["label"] += 1
    reader = _bind(monkeypatch, frame)
    if issue == "unreachable":
        reader.side_effect = RuntimeError("sensitive connection data")
    result = auto_retrain.run_auto_retrain("manual:old")
    assert result["status"] == "no_data", result
    assert "sensitive" not in result["message"]
    assert not training_api.training_jobs


def test_rare_target_value_is_not_in_retrain_alert(retrain_env, monkeypatch):
    _manual(retrain_env)
    frame = _binary_frame().assign(label="common")
    frame.loc[0, "label"] = "private-singleton"
    _bind(monkeypatch, frame)
    result = auto_retrain.run_auto_retrain("manual:old")
    assert result["status"] == "no_data"
    assert "类别" in result["message"]
    assert "private-singleton" not in result["message"]


def test_invalid_incumbent_is_not_replaced_even_with_low_historical_score(retrain_env):
    artifact = _manual(retrain_env, match=True)
    artifact["decision_threshold"] = np.nan
    joblib.dump(artifact, retrain_env[1] / ARTIFACT_REL)
    result = auto_retrain.run_auto_retrain("manual:old")
    assert result["status"] == "retrain_failed"
    assert len(models.list_model_records()) == 1


def test_retained_config_after_history_cleanup_and_binding_projection(retrain_env, monkeypatch):
    store, root = retrain_env
    frame = _binary_frame()
    frame["label"] = frame.label.map({0: "no", 1: "yes"})
    artifact = _incumbent(frame, features=["x1"])
    artifact["retrain_config"] = manual_config({
        "algorithm": "logistic_regression", "test_size": 0.2, "random_state": 0,
        "params": {"class_weight": {"no": 1, "yes": 2}},
    }, artifact)
    joblib.dump(artifact, root / ARTIFACT_REL)
    frame.loc[0:9, "label"] = None
    frame["post_outcome"] = frame["label"]
    frame.index += 12
    _bind(monkeypatch, frame)
    result = auto_retrain.run_auto_retrain("manual:old")
    candidate = _saved(result)
    assert result["comparison"]["n_samples"] == 38
    assert result["comparison"]["data_source"] == "binding"
    assert candidate["feature_columns"] == ["x1"]
    assert candidate["model"].class_weight == {0: 1, 1: 2}
    assert candidate["retrain_config"] == artifact["retrain_config"]
    assert not training_api.training_datasets and not training_api.training_jobs
    job, = store.list(training_api.JOB_NAMESPACE)
    dataset = training_api._get_dataset(job["dataset_id"])
    assert list(dataset.df) == ["x1", "label"]
    train, _ = train_test_split(dataset.df, test_size=0.2, random_state=0, stratify=dataset.df.label)
    path = monitoring.baseline_path(result["new_model_id"])
    baseline = json.loads(path.read_text())
    assert set(baseline) == {"x1", "x1_stats"}
    assert baseline["x1"] == train.x1.tolist()
    path.unlink()
    assert monitoring.backfill_baseline(models._find_record(result["new_model_id"]), store) == path
    assert json.loads(path.read_text()) == baseline


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("regression", [True, False])
def test_automl_saved_model_retrained_and_rescored_on_grouped_data(retrain_env, monkeypatch, legacy, regression):
    """真实 AutoML 搜索、保存、冷启动、分组重训和重载。新数据的特征与标签关系反转。"""
    store, root = retrain_env
    monkeypatch.setattr(automl, "runtime_state", store)
    monkeypatch.setattr(automl, "PROJECT_ROOT", root)
    monkeypatch.setattr(automl, "ARTIFACT_DIR", root / "saved" / "automl")
    monkeypatch.setattr(automl, "automl_jobs", {})
    queue = Mock()
    queue.submit.side_effect = lambda key, worker, *args: worker(*args)
    monkeypatch.setattr(automl, "background_tasks", queue)
    app = FastAPI()
    app.include_router(automl.router)
    client = TestClient(app)
    frame = _binary_frame(480)
    frame["customer"] = np.repeat(np.arange(60), 8)
    if regression:
        frame["label"] = 3.1 * frame.x1 + 0.4 * frame.x2
    frame["post_outcome"] = frame.label
    algorithm = "linear_regression" if regression else "logistic_regression"
    metric = "mae" if regression else "f1"
    options = {
        "target_col": "label", "n_trials": 1, "candidate_models": json.dumps([algorithm]),
        "excluded_columns": '["post_outcome"]', "cv_folds": 3, "random_state": 17, "test_size": 0.2,
        "group_column": "customer", "optimization_metric": metric,
    }
    if not regression:
        options.update(enable_sampling=True, sampling_negative_ratio=0.75, enable_feature_selection=True)
    response = client.post(
        "/api/automl/jobs", files={"file": ("old.csv", frame.to_csv(index=False).encode(), "text/csv")}, data=options,
    )
    assert response.status_code == 201, response.text
    job_id = response.json()["job_id"]
    saved = client.post(f"/api/automl/jobs/{job_id}/save")
    assert saved.status_code == 200, saved.text
    path = root / saved.json()["artifact_path"]
    incumbent = joblib.load(path)
    config = incumbent["retrain_config"]
    if legacy:
        del incumbent["retrain_config"]
        joblib.dump(incumbent, path)
    else:
        store.delete("automl_jobs", job_id, ("automl_job_inputs", "automl_job_results"))
    automl.automl_jobs.clear()
    model_id = f"automl:{path.stem}"
    if legacy:
        # 原结果的最佳参数同时包含 model_type，不能将它传入 sklearn。
        assert store.load_blob("automl_job_results", job_id)["best_params"]["model_type"] == algorithm
        original = auto_retrain.run_auto_retrain(model_id)
        assert original["status"] == "not_improved", original
        assert original["comparison"]["data_source"] == "original"
    current = frame.assign(label=-frame.label if regression else 1 - frame.label, extra=42)
    _bind(monkeypatch, current, model_id)
    result = auto_retrain.run_auto_retrain(model_id)
    candidate = _saved(result)
    assert candidate["retrain_config"] == config
    assert "model_type" not in config["params"]
    assert (config["test_size"], config["random_state"]) == (0.2, 17)
    assert candidate["feature_columns"] == ["x1", "x2"]
    comparison = result["comparison"]
    assert comparison["metric"] == metric
    assert comparison["direction"] == ("minimize" if regression else "maximize")
    assert comparison["new_value"] == pytest.approx(candidate["metrics"][metric])
    spec = resolve_problem_spec(current.label, "label")
    bundle = prepare_retrain_bundle(current, config, spec)
    assert comparison["n_samples"] == len(bundle.X_test) == 96
    assert set(current.loc[bundle.X_train.index, "customer"]).isdisjoint(current.loc[bundle.X_test.index, "customer"])
    fitted, _ = fitted_rows(bundle, config)
    assert candidate["metrics_evaluation"]["train_rows"] == len(fitted)
    baseline = json.loads(monitoring.baseline_path(result["new_model_id"]).read_text())
    assert baseline["x1"] == fitted.x1.tolist()
    if not regression:
        assert candidate["feature_selector"] is not None
        assert candidate["threshold_calibration"]["metric"] == "f1"
        assert len(fitted) < len(bundle.X_train)
    assert len(predict_with_artifact(candidate, current.iloc[:3].to_dict("records"))) == 3
    # 自动重训的产物登记在手动模型目录，再次重训仍沿用原 AutoML 配置。
    next_result = auto_retrain.run_auto_retrain(result["new_model_id"])
    assert next_result["status"] == "not_improved", next_result
    assert next_result["comparison"]["metric"] == metric
    assert next_result["comparison"]["n_samples"] == 96
