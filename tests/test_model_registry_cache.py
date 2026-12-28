"""Registry polling can reuse metadata without caching any fitted models."""

import gc
import os
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import joblib
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sklearn.linear_model import LinearRegression

from backend.api import models
from backend.storage.workflow_artifacts import (
    workflow_artifact_path, workflow_journal_path, workflow_state_path, write_json_atomic,
)
from core.automl.problem_spec import resolve_problem_spec


@pytest.fixture()
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "PROJECT_ROOT", tmp_path)
    (tmp_path / "saved" / "manual_training").mkdir(parents=True)
    models._cached_metadata.cache_clear()
    yield tmp_path
    models._cached_metadata.cache_clear()


def _manual(root):
    path = root / "saved" / "manual_training" / "demo.joblib"
    joblib.dump({"metrics": {"score": 0.1}}, path)
    return path


def _score():
    record, = models.list_model_records()
    return record["metrics"].get("score")


def test_overlapping_legacy_globs_register_one_model_per_source(root):
    legacy = root / "model_code" / "saved"
    legacy.mkdir(parents=True)
    name = "model_team_model_v1"
    for directory in (legacy, root / "saved" / "manual_training"):
        joblib.dump({}, directory / f"{name}.joblib")
    assert sorted(r["model_id"] for r in models.list_model_records()) == [f"legacy:{name}", f"manual:{name}"]


def test_registry_skips_external_links_without_opening_them(root, monkeypatch):
    project = root / "project"
    (project / "saved" / "manual_training").mkdir(parents=True)
    monkeypatch.setattr(models, "PROJECT_ROOT", project)
    valid = _manual(project)
    external = root / "external.joblib"
    joblib.dump({"metrics": {"score": 0.9}}, external)
    (valid.parent / "link.joblib").symlink_to(external)
    workflow_artifact_path(project, "task_12345678").symlink_to(external)
    load = Mock(wraps=joblib.load)
    monkeypatch.setattr(joblib, "load", load)
    assert _score() == 0.1
    load.assert_called_once_with(valid)


@pytest.mark.parametrize("journal", [
    {"schema_version": []},
    {"new_run_id": "bad/id"},
    {"schema_version": 1, "stage": []},
    {"old_artifact_identity": {"kind": []}},
    {"previous_completed_state": {"status": "completed", "run_id": "old", "task_id": "task_99999999"}},
])
def test_malformed_workflow_journal_does_not_block_other_models_or_trigger_recovery(root, journal):
    _manual(root)
    task = "task_12345678"
    path = workflow_artifact_path(root, task)
    joblib.dump({"run_id": "first"}, path)
    pending = workflow_journal_path(path)
    write_json_atomic(pending, {
        "schema_version": 2, "task_id": task, "new_run_id": "first", "stage": "published",
        "artifact_name": path.name, "staged_name": f".{path.name}.first.staged",
        "backup_name": f".{path.name}.first.backup", "old_artifact_identity": {"kind": "absent"},
        **journal,
    })
    assert _score() == 0.1
    assert pending.exists() and path.exists()
    assert not workflow_state_path(root, task).exists()


def test_registry_and_monitoring_reject_completed_state_from_another_task(root):
    task = "task_12345678"
    joblib.dump({"run_id": "first"}, workflow_artifact_path(root, task))
    write_json_atomic(workflow_state_path(root, task),
                      {"status": "completed", "task_id": "task_99999999", "run_id": "first"})
    assert not models.list_model_records()


def test_nonfinite_metric_does_not_break_model_inventory(root):
    path = _manual(root)
    joblib.dump({"metrics": {"score": float("nan"), "count": 8},
                 "metrics_evaluation": {"loss": float("inf")}}, path)
    app = FastAPI()
    app.include_router(models.router)
    response = TestClient(app, raise_server_exceptions=False).get("/api/models")
    assert response.status_code == 200
    record, = response.json()["models"]
    assert record["metrics"] == {"score": None, "count": 8}
    assert record["metrics_evaluation"] == {"loss": None}


def test_polling_shares_only_detached_metadata_and_real_reads_always_load(root, monkeypatch):
    spec = resolve_problem_spec(pd.Series([1.0, 2.0, 3.0]), "price", "regression")
    model = LinearRegression().fit([[0], [1], [2]], [1.0, 2.0, 3.0])
    path = _manual(root)
    joblib.dump({
        "artifact_schema_version": 3, "problem_spec": spec.to_dict(), "problem_type": spec.resolved_type.value,
        "metric_directions": spec.metric_directions, "metrics": {"score": 0.1},
        "retrain_config": {"algorithm": "linear_regression"}, "model": model,
    }, path)
    real_load = joblib.load
    estimators = []

    def read(file):
        artifact = real_load(file)
        estimators.append(weakref.ref(artifact["model"]))
        return artifact

    monkeypatch.setattr(joblib, "load", read)
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: models.list_model_records()[0], range(8)))
    gc.collect()
    assert len(estimators) == 1
    assert estimators[0]() is None
    results[0]["metrics"].clear()
    results[0]["problem_spec"]["capabilities"]["metrics"].clear()
    record = models._find_record("manual:demo")
    assert record["has_retrain_config"]
    assert record["metrics"] == results[1]["metrics"] == {"score": 0.1}
    assert record["problem_spec"] == spec.to_dict()
    assert len(estimators) == 1
    first = models._load_artifact(record)
    second = models._load_artifact(record)
    assert len(estimators) == 3 and first["model"] is not second["model"]


def test_replace_repair_and_delete_are_visible_even_with_same_size_and_mtime(root):
    path = _manual(root)
    assert _score() == 0.1
    before = path.stat()
    replacement = path.with_suffix(".tmp")
    joblib.dump({"metrics": {"score": 0.2}}, replacement)
    os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert replacement.stat().st_size == before.st_size
    replacement.replace(path)
    assert _score() == 0.2
    path.write_bytes(b"broken")
    assert _score() is None
    joblib.dump({"metrics": {"score": 0.3}}, path)
    assert _score() == 0.3
    path.unlink()
    assert models.list_model_records() == []
    joblib.dump({"metrics": {"score": 0.4}}, path)
    assert _score() == 0.4


def test_temporary_error_does_not_cache_a_legacy_record(root, monkeypatch):
    _manual(root)
    read = Mock(side_effect=[OSError("resource unavailable"), {"metrics": {"score": 0.1}}])
    monkeypatch.setattr(joblib, "load", read)
    assert _score() is None
    assert _score() == _score() == 0.1
    assert read.call_count == 2


def test_replace_or_delete_during_deserialization_does_not_publish_stale_metadata(root, monkeypatch):
    path = _manual(root)
    real_load = joblib.load

    def replace_during_read(file):
        value = real_load(file)
        if value["metrics"]["score"] == 0.1:
            tmp = path.with_suffix(".tmp")
            joblib.dump({"metrics": {"score": 0.2}}, tmp)
            tmp.replace(path)
        return value

    monkeypatch.setattr(joblib, "load", replace_during_read)
    assert _score() == 0.2

    def delete_during_read(file):
        value = real_load(file)
        file.unlink()
        return value

    joblib.dump({"metrics": {"score": 0.3}}, path)
    monkeypatch.setattr(joblib, "load", delete_during_read)
    assert models.list_model_records() == []


def test_workflow_checks_current_state_on_each_scan_but_reuses_unchanged_identity(root, monkeypatch):
    task = "task_12345678"
    path = workflow_artifact_path(root, task)
    state = workflow_state_path(root, task)
    previous = {"status": "completed", "run_id": "first"}
    write_json_atomic(state, previous)
    joblib.dump({"run_id": "first", "metrics": {"score": 0.1}}, path)
    load = Mock(wraps=joblib.load)
    monkeypatch.setattr(joblib, "load", load)
    assert _score() == _score() == 0.1
    write_json_atomic(state, {"status": "running", "run_id": "second", "committed_artifact_state": previous})
    assert _score() == 0.1
    write_json_atomic(state, {"status": "completed", "run_id": "second"})
    assert not models.list_model_records()
    assert load.call_count == 1
    joblib.dump({"run_id": "second", "metrics": {"score": 0.2}}, path)
    assert _score() == _score() == 0.2
    assert load.call_count == 2
    state.unlink()
    assert not models.list_model_records()


def test_registry_cache_is_bounded(root, monkeypatch):
    path = _manual(root)
    monkeypatch.setattr(joblib, "load", lambda _: {"metrics": {"score": 0.1}})
    capacity = models._cached_metadata.cache_info().maxsize
    assert 0 < capacity <= 1024
    for index in range(capacity + 1):
        # Change just the file version. Simulate repeated replacement of the same model.
        os.utime(path, (index, index))
        assert _score() == 0.1
    assert models._cached_metadata.cache_info().currsize == capacity
