"""外部候选任务的状态、取消和登记修复必须与持久化记录一致。"""

from datetime import datetime, timezone

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import training
from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_retrains as retrains
from backend.services.manual_training_results import file_signature


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    reader = RuntimeStateStore(tmp_path / "state")
    owner = RuntimeStateStore(reader.root)
    monkeypatch.setattr(training, "training_jobs", {})
    monkeypatch.setattr(training, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(training, "ARTIFACT_DIR", tmp_path / "saved" / "manual_training")
    monkeypatch.setattr(training, "runtime_state", reader)
    monkeypatch.setattr(retrains, "runtime_state", reader)
    attempt = retrains.queued("manual:old", "manual", datetime.now(timezone.utc))
    retrains.save(attempt)
    assert retrains.claim(attempt)
    job = training.TrainingJob(
        job_id="a" * 32, dataset_id="b" * 32, algorithm="linear_regression", params={},
        status="running", progress=75, created_at=training._now(), updated_at=training._now(),
    )
    retrains.attach_candidate(attempt["job_id"], attempt["model_id"], job.job_id, job.dataset_id)
    owner.put(training.JOB_NAMESPACE, job.job_id, training._job_metadata(job))
    app = FastAPI()
    app.include_router(training.router)
    return TestClient(app), f"/api/training/jobs/{job.job_id}", owner, job, attempt


def test_reader_cannot_overwrite_completion_by_cancelling_an_old_snapshot(candidate):
    client, url, owner, job, _ = candidate
    assert client.get(url).json()["status"] == "running"
    job.status = "completed"
    job.artifact_path = training._manual_artifact_path(job.job_id)[1]
    saved = training._job_metadata(job)
    owner.put(training.JOB_NAMESPACE, job.job_id, saved)
    assert client.post(f"{url}/cancel").json()["status"] == "completed"
    assert client.get(url).json()["artifact_path"] == job.artifact_path
    assert owner.get(training.JOB_NAMESPACE, job.job_id) == saved


def test_cancel_cannot_write_back_a_foreign_snapshot_even_if_completion_races_read(candidate, monkeypatch):
    client, url, owner, job, _ = candidate
    restore = training._restore_job

    def finish_after_read(*args, **kwargs):
        stale = restore(*args, **kwargs)
        job.status = "completed"
        job.artifact_path = training._manual_artifact_path(job.job_id)[1]
        owner.put(training.JOB_NAMESPACE, job.job_id, training._job_metadata(job))
        return stale

    monkeypatch.setattr(training, "_restore_job", finish_after_read)
    assert client.post(f"{url}/cancel").status_code == 409
    assert owner.get(training.JOB_NAMESPACE, job.job_id) == training._job_metadata(job)


def test_loading_candidate_result_cannot_hide_repaired_model_registration(candidate):
    client, url, owner, job, attempt = candidate
    job.status = "completed"
    job.result = {"metrics": {"rmse": 0.2}}
    owner.save_blob(training.RESULT_BLOB_NAMESPACE, job.job_id, job.result)
    owner.put(training.JOB_NAMESPACE, job.job_id, training._job_metadata(job))
    assert client.get(f"{url}/result").json()["metrics"] == job.result["metrics"]
    path, relative = training._manual_artifact_path(job.job_id)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"published candidate")
    comparison = {
        "old_model_id": attempt["model_id"], "direction": "minimize", "metric": "rmse",
        "old_value": 0.5, "new_value": 0.2, "n_samples": 100, "improved": True, "data_source": "original",
    }
    retrains.record_evaluation(
        attempt["job_id"], job.job_id, comparison, artifact_path=relative, signature=file_signature(path),
    )
    retrains.reconcile_running([owner.get("mlops_retrains", attempt["job_id"])])
    assert owner.get(training.JOB_NAMESPACE, job.job_id)["artifact_path"] == relative
    assert client.get(url).json()["artifact_path"] == relative


def test_local_candidate_uses_its_own_cancellation_event(candidate):
    client, url, owner, job, _ = candidate
    training.training_jobs[job.job_id] = job
    assert training._get_job(job.job_id) is job
    assert client.post(f"{url}/cancel").json()["status"] == "cancelling"
    assert job.cancel_event.is_set()
    assert owner.get(training.JOB_NAMESPACE, job.job_id)["status"] == "cancelling"
