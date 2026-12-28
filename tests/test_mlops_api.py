from types import SimpleNamespace

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi.testclient import TestClient

import backend.scheduler as tasks
from backend.api import mlops as mlops_api
from backend.main import app
from backend.runtime_state import RuntimeStateStore


@pytest.fixture(autouse=True)
def retrain_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks.retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))


def test_mlops_status_handles_scheduler_without_global_next_run_time():
    client = TestClient(app)

    response = client.get("/api/mlops/status")

    assert response.status_code == 200
    payload = response.json()
    assert "scheduler_running" in payload
    assert "jobs" in payload
    assert "next_run" in payload


def test_retrain_endpoint_schedules_only_one_job_for_registered_model(monkeypatch):
    scheduler = AsyncIOScheduler()
    monkeypatch.setattr(tasks, "scheduler", scheduler)
    monkeypatch.setattr(mlops_api, "list_model_records", lambda: [
        {"model_id": "manual:example", "source": "manual_training"},
    ])
    scheduler.add_job(tasks.auto_retrain_job, "date", args=["manual:example"], id="auto_retrain_manual:example")
    client = TestClient(app)
    params = {"model_version": "manual:example", "force": True}
    response = client.post("/api/mlops/retrain", params=params)

    assert response.status_code == 200
    job_id = response.json()["job_id"]
    assert job_id == "manual_retrain_manual_example"
    assert scheduler.get_job(job_id).args == ("manual:example",)
    assert scheduler.get_job("auto_retrain_manual:example") is None
    assert client.post("/api/mlops/retrain", params=params).status_code == 409
    assert len(scheduler.get_jobs()) == 1
    assert client.get("/api/mlops/status").json()["next_run"] is None
    scheduler.remove_job(job_id)
    monkeypatch.setattr(tasks, "is_retraining", lambda model_id: True)
    assert client.post("/api/mlops/retrain", params=params).status_code == 409
    assert scheduler.get_jobs() == []


def test_retrain_endpoint_rejects_unknown_or_unsupported_models_before_queueing(monkeypatch):
    monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
    monkeypatch.setattr(mlops_api, "list_model_records", lambda: [
        {"model_id": "workflow:example", "source": "agent_workflow"},
    ])
    client = TestClient(app)
    for model_id, status in [("default", 404), ("manual:ghost", 404), ("workflow:example", 400)]:
        response = client.post("/api/mlops/retrain", params={"model_version": model_id, "force": True})
        assert response.status_code == status
    assert tasks.scheduler.get_jobs() == []


def test_health_explains_unsupported_retraining_without_reading_task_files(monkeypatch):
    monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
    monkeypatch.setattr(mlops_api, "runtime_state", object())
    monkeypatch.setattr(mlops_api.monitoring, "list_online_sources", lambda: {"automl:d": {"connection_id": "test", "table_name": "online"}})
    monkeypatch.setattr(mlops_api, "list_model_records", lambda: [
        {"model_id": "workflow:a", "source": "agent_workflow", "has_retrain_config": False},
        {"model_id": "manual:b", "source": "manual_training", "legacy": True, "has_retrain_config": False},
        {"model_id": "automl:c", "source": "automl", "metadata_error": {"details": "private"}},
        {"model_id": "automl:d", "source": "automl", "has_retrain_config": True},
        {"model_id": "manual:e", "source": "manual_training"},
    ])
    client = TestClient(app)
    rows = client.get("/api/mlops/health").json()["models"]
    reasons = {row["模型"]: row["重训不可用原因"] for row in rows}
    assert "仅手动训练和 AutoML" in reasons["workflow:a"]
    assert "旧版模型" in reasons["manual:b"]
    assert "模型任务信息无效" in reasons["automl:c"]
    assert "private" not in reasons["automl:c"]
    assert reasons["automl:d"] is None
    assert reasons["manual:e"] is None
    for model_id in ("workflow:a", "manual:b", "automl:c"):
        response = client.post("/api/mlops/retrain", params={"model_version": model_id, "force": True})
        assert response.status_code == 400
        assert response.json()["detail"] == reasons[model_id]
    assert tasks.scheduler.get_jobs() == []


def test_retained_config_requires_a_binding_when_history_expired(monkeypatch):
    monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
    monkeypatch.setattr(mlops_api, "runtime_state", SimpleNamespace(list=lambda _: []))
    monkeypatch.setattr(mlops_api, "list_model_records", lambda: [{
        "model_id": "automl:a", "source": "automl", "artifact_path": "a.joblib", "has_retrain_config": True,
    }])
    bindings = {}
    monkeypatch.setattr(mlops_api.monitoring, "list_online_sources", lambda: bindings)
    client = TestClient(app)
    reason = client.get("/api/mlops/health").json()["models"][0]["重训不可用原因"]
    assert "请绑定" in reason
    params = {"model_version": "automl:a"}
    assert client.post("/api/mlops/retrain", params=params).json()["detail"] == reason
    bindings["automl:a"] = {"connection_id": "test", "table_name": "labelled"}
    assert client.get("/api/mlops/health").json()["models"][0]["重训不可用原因"] is None
    assert client.post("/api/mlops/retrain", params=params).status_code == 200


def test_health_checks_job_metadata_once_and_retrain_rechecks_after_task_deletion(monkeypatch):
    monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
    records = [
        {"model_id": "manual:a", "source": "manual_training", "artifact_path": "a.joblib"},
        {"model_id": "automl:b", "source": "automl", "artifact_path": "b.joblib"},
        {"model_id": "automl:c", "source": "automl", "artifact_path": "c.joblib"},
    ]
    monkeypatch.setattr(mlops_api, "list_model_records", lambda: [
        {**record, "has_retrain_config": False} for record in records
    ])
    jobs = {
        "training_jobs": [{"artifact_path": "a.joblib"}],
        "automl_jobs": [{"artifact_path": "b.joblib"}, {"job_id": "unfinished"}],
    }
    scans = []

    def list_jobs(namespace):
        scans.append(namespace)
        return jobs[namespace]

    monkeypatch.setattr(mlops_api, "runtime_state", SimpleNamespace(list=list_jobs))
    client = TestClient(app)
    rows = client.get("/api/mlops/health").json()["models"]
    assert scans == ["training_jobs", "automl_jobs"]
    assert rows[0]["重训不可用原因"] is None
    assert rows[1]["重训不可用原因"] is None
    missing = rows[2]["重训不可用原因"]
    assert "未保存重训配置" in missing

    jobs["automl_jobs"].clear()
    response = client.post("/api/mlops/retrain", params={"model_version": "automl:b", "force": True})
    assert response.status_code == 400
    assert response.json()["detail"] == missing
    assert tasks.scheduler.get_jobs() == []
    assert client.get("/api/mlops/health").json()["models"][1]["重训不可用原因"] == missing
    assert client.post("/api/mlops/retrain", params={"model_version": "manual:a"}).status_code == 200
