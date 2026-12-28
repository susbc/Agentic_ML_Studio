"""重训发布证据、并发恢复与文件异常。所有写入均使用隔离目录。"""

import asyncio
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend import scheduler
from backend.api import training
from backend.services import auto_retrain
from backend.services import mlops_retrains as retrains
from backend.services import retrain_publication as publication
from backend.services.manual_training_results import file_signature
from tests.test_auto_retrain import _manual, retrain_env as retrain_env

MODEL = "automl:old"
JOB = "a" * 32
DATASET = "b" * 32
COMPARISON = {
    "old_model_id": MODEL, "data_source": "original", "metric": "rmse", "direction": "minimize",
    "old_value": 0.5, "new_value": 0.3, "n_samples": 30, "improved": True,
}


@pytest.fixture
def queue(retrain_env, monkeypatch):
    store, _ = retrain_env
    monkeypatch.setattr(retrains, "runtime_state", store)
    monkeypatch.setattr(scheduler, "scheduler", AsyncIOScheduler())
    monkeypatch.setattr(scheduler, "send_alert", AsyncMock())
    return store


@pytest.fixture
def saved(queue):
    attempt = retrains.queued(MODEL, "manual", datetime.now(timezone.utc))
    retrains.save(attempt)
    running = retrains.claim(attempt)
    retrains.attach_candidate(running["job_id"], MODEL, JOB, DATASET)
    path, relative = training._manual_artifact_path(JOB)
    path.write_bytes(b"candidate bytes")
    queue.put(training.JOB_NAMESPACE, JOB, {
        "job_id": JOB, "dataset_id": DATASET, "status": "completed", "artifact_path": None,
    })
    retrains.record_evaluation(
        running["job_id"], JOB, COMPARISON, artifact_path=relative, signature=file_signature(path),
    )
    return queue.get("mlops_retrains", running["job_id"]), path


@pytest.mark.parametrize("problem", [
    "missing", "corrupt", "symlink", "wrong_attempt", "wrong_model", "wrong_job", "wrong_dataset",
    "wrong_path", "wrong_direction", "wrong_metric", "overflow", "unexpected_file",
    "conflicting_registration", "unrelated_experiment", "incomplete_job",
])
def test_recovery_rejects_unverified_files_and_other_jobs(queue, saved, problem):
    row, path = saved
    evidence = row["_evaluation"]
    job = queue.get(training.JOB_NAMESPACE, JOB)
    if problem == "missing":
        path.unlink()
    elif problem == "corrupt":
        # 即使大小、修改时间与原文件相同，也必须逐字节核实摘要。
        info = path.stat()
        path.write_bytes(b"x" * info.st_size)
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns))
    elif problem == "symlink":
        alternate = path.rename(path.with_suffix(".other"))
        path.symlink_to(alternate)
    elif problem == "wrong_attempt":
        evidence["attempt_id"] = "other"
    elif problem == "wrong_model":
        evidence["comparison"]["old_model_id"] = "manual:other"
    elif problem == "wrong_job":
        evidence["training_job_id"] = "c" * 32
    elif problem == "wrong_dataset":
        job["dataset_id"] = "c" * 32
    elif problem == "wrong_path":
        evidence["artifact_path"] = "../unrelated.joblib"
    elif problem == "wrong_direction":
        evidence["comparison"]["direction"] = "maximize"
    elif problem == "wrong_metric":
        evidence["comparison"]["metric"] = "accuracy"
    elif problem == "overflow":
        evidence["comparison"]["old_value"] = 10 ** 400
    elif problem == "unexpected_file":
        evidence["comparison"].update(new_value=0.7, improved=False)
        for key in ("artifact_path", "size", "sha256"):
            del evidence[key]
    elif problem == "conflicting_registration":
        job["artifact_path"] = "saved/manual_training/other.joblib"
    elif problem == "unrelated_experiment":
        job["experiment"] = {"name": "手动实验"}
    elif problem == "incomplete_job":
        job["status"] = "running"
    queue.put("mlops_retrains", row["job_id"], row)
    queue.put(training.JOB_NAMESPACE, JOB, job)
    for _ in range(2):
        scheduler.restore_retrains()
        result, = retrains.snapshot([])
        assert result["status"] == "interrupted" and "new_model_id" not in result
        assert queue.get(training.JOB_NAMESPACE, JOB) == job
        assert not scheduler.scheduler.get_jobs()


def test_repair_rollback_and_temporary_read_error_only_retry_verification(queue, saved, monkeypatch):
    row, path = saved
    # 同时存在损坏的旧回执，仍能从候选文件恢复。
    receipt = retrains._receipt(row["job_id"])
    receipt.parent.mkdir()
    receipt.write_text("{")
    with monkeypatch.context() as broken:
        broken.setattr(publication, "file_signature", Mock(side_effect=PermissionError("busy")))
        scheduler.restore_retrains()
    assert queue.get("mlops_retrains", row["job_id"]) == row
    with monkeypatch.context() as broken:
        broken.setattr(retrains, "_write", Mock(side_effect=sqlite3.OperationalError("busy")))
        scheduler.restore_retrains()
    assert queue.get(training.JOB_NAMESPACE, JOB)["artifact_path"] is None
    assert queue.get("mlops_retrains", row["job_id"]) == row
    scheduler.restore_retrains()
    result, = retrains.snapshot([])
    assert result["status"] == "retrained" and result["comparison"] == COMPARISON
    assert result["new_model_id"] == f"manual:{path.stem}"
    assert queue.get(training.JOB_NAMESPACE, JOB)["artifact_path"] == row["_evaluation"]["artifact_path"]


def test_deleted_training_history_is_not_recreated(queue, saved):
    row, path = saved
    queue.delete(training.JOB_NAMESPACE, JOB)
    scheduler.restore_retrains()
    result, = retrains.snapshot([])
    assert result["status"] == "retrained" and result["new_model_id"] == f"manual:{path.stem}"
    assert result["training_job_id"] == row["training_job_id"]
    assert queue.get(training.JOB_NAMESPACE, JOB) is None


def test_verification_serializes_one_model_without_blocking_other_models(queue, saved, monkeypatch):
    row, _ = saved
    started, release = Event(), Event()

    def read(path):
        started.set()
        assert release.wait(timeout=8)
        return file_signature(path)

    verify = Mock(side_effect=read)
    monkeypatch.setattr(publication, "file_signature", verify)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(scheduler.restore_retrains)
        try:
            assert started.wait(timeout=5)
            pool.submit(scheduler.restore_retrains).result(timeout=3)
            assert not asyncio.run(scheduler.schedule_manual_retrain(MODEL, None, {}))
            assert asyncio.run(scheduler.schedule_manual_retrain("manual:other", None, {}))
            assert queue.get("mlops_retrains", row["job_id"]) == row
        finally:
            release.set()
        first.result(timeout=5)
    verify.assert_called_once()
    assert queue.get("mlops_retrains", row["job_id"])["status"] == "retrained"


def test_cannot_replace_an_existing_candidate_or_evaluation(queue, saved):
    row, _ = saved
    with pytest.raises(ValueError):
        retrains.attach_candidate(row["job_id"], MODEL, "c" * 32, DATASET)
    with pytest.raises(ValueError):
        retrains.record_evaluation(row["job_id"], JOB, COMPARISON)
    assert queue.get("mlops_retrains", row["job_id"]) == row


def test_exception_after_successful_publication_reports_the_actual_saved_model(queue, retrain_env, monkeypatch):
    _manual(retrain_env)
    publish = auto_retrain._publish

    def published(*args, **kwargs):
        publish(*args, **kwargs)
        raise OSError("cleanup failed")

    monkeypatch.setattr(auto_retrain, "_publish", published)
    row = asyncio.run(scheduler.schedule_manual_retrain("manual:old", None, {"source": "prediction_log"}))
    job, = scheduler.scheduler.get_jobs()
    scheduler.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    result = queue.get("mlops_retrains", row["job_id"])
    assert result["status"] == "retrained"
    assert result["new_model_id"] == f"manual:manual_training_{result['training_job_id']}"
    assert scheduler.send_alert.await_args.kwargs["level"] == "info"


@pytest.mark.parametrize("failure", ["checkpoint", "registration"])
def test_publication_fails_closed_when_checkpoint_or_registration_fails(queue, retrain_env, monkeypatch, failure):
    _manual(retrain_env)
    if failure == "checkpoint":
        monkeypatch.setattr(retrains, "record_evaluation", Mock(side_effect=sqlite3.OperationalError("locked")))
    else:
        persist = training._persist_job

        def fail_registration(job, **options):
            if job.artifact_path:
                raise sqlite3.OperationalError("locked")
            persist(job, **options)

        monkeypatch.setattr(training, "_persist_job", fail_registration)
    row = asyncio.run(scheduler.schedule_manual_retrain("manual:old", None, {"source": "prediction_log"}))
    job, = scheduler.scheduler.get_jobs()
    scheduler.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    scheduler.restore_retrains()
    assert queue.get("mlops_retrains", row["job_id"])["status"] == "retrain_failed"
    assert [path.name for path in training.ARTIFACT_DIR.iterdir()] == ["old.joblib"]
    assert not scheduler.scheduler.get_jobs()
    assert scheduler.send_alert.await_args.kwargs["level"] == "error"


def test_checkpointed_publication_never_overwrites_a_preexisting_file(tmp_path):
    path = tmp_path / "model.joblib"
    path.write_bytes(b"previous")
    checkpoint = Mock()
    with pytest.raises(FileExistsError):
        with training.publish_model(path, {"model": "new"}, before_replace=checkpoint):
            pytest.fail("不应登记冲突的模型")
    assert path.read_bytes() == b"previous"


def test_two_publishers_cannot_both_create_the_same_model(tmp_path, monkeypatch):
    from pathlib import Path
    from threading import Barrier

    target = tmp_path / "model.joblib"
    at_publish = Barrier(2)
    replace, link = Path.replace, Path.hardlink_to

    def replace_together(src, dst):
        if dst == target:
            at_publish.wait(5)
        return replace(src, dst)

    def link_together(dst, src):
        if dst == target:
            at_publish.wait(5)
        return link(dst, src)

    monkeypatch.setattr(Path, "replace", replace_together)
    monkeypatch.setattr(Path, "hardlink_to", link_together)

    def publish(i):
        try:
            with training.publish_model(target, {"version": i}, before_replace=lambda _: None) as signature:
                return signature["sha256"]
        except FileExistsError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [digest for digest in pool.map(publish, (1, 2)) if digest]
    assert winners == [file_signature(target)["sha256"]]


def test_publication_rollback_cannot_remove_a_different_file(tmp_path):
    target = tmp_path / "model.joblib"
    other = tmp_path / "other"
    other.write_bytes(b"other model")
    with pytest.raises(OSError, match="registration failed"):
        with training.publish_model(target, {"name": "candidate"}, before_replace=lambda _: None):
            other.replace(target)
            raise OSError("registration failed")
    assert target.read_bytes() == b"other model"


@pytest.mark.parametrize("change", ["delete", "overwrite"])
def test_normal_completion_cannot_confirm_a_lost_model(queue, retrain_env, monkeypatch, change):
    _manual(retrain_env)

    def change_before_finish(new_id, *args):
        path = training.ARTIFACT_DIR / (new_id.split(":", 1)[1] + ".joblib")
        if change == "delete":
            path.unlink()
        else:
            path.write_bytes(bytes(path.stat().st_size))

    monkeypatch.setattr(auto_retrain.monitoring, "write_baseline_for_saved_model", change_before_finish)
    attempt = asyncio.run(scheduler.schedule_manual_retrain("manual:old", None, {"source": "prediction_log"}))
    job, = scheduler.scheduler.get_jobs()
    scheduler.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    scheduler.restore_retrains()
    result = queue.get("mlops_retrains", attempt["job_id"])
    assert result["status"] == "interrupted" and "new_model_id" not in result
    assert scheduler.send_alert.await_args.kwargs["level"] != "info"


def test_file_removed_between_hash_and_repair_is_not_registered(queue, saved, monkeypatch):
    row, path = saved
    verify = publication.verify

    def removed_during_commit(item):
        checked = verify(item)
        path.unlink()
        return checked

    monkeypatch.setattr(publication, "verify", removed_during_commit)
    scheduler.restore_retrains()
    assert queue.get("mlops_retrains", row["job_id"])["status"] == "interrupted"
    assert queue.get(training.JOB_NAMESPACE, JOB)["artifact_path"] is None


@pytest.mark.parametrize(("outcome", "other"), [
    ("retrained", True), ("not_improved", True), ("retrain_failed", True),
    ("retrained", False), ("not_improved", False),
])
def test_receipt_cannot_substitute_for_missing_evaluation(queue, saved, outcome, other):
    row, path = saved
    row.pop("_evaluation")
    path.unlink()
    queue.put("mlops_retrains", row["job_id"], row)
    receipt = retrains.changed(row, outcome, "未核实的结果")
    if other:
        receipt.update(training_job_id="c" * 32, inspection_id="other")
    retrains.write_json_atomic(retrains._receipt(row["job_id"]), receipt)
    scheduler.restore_retrains()
    result, = retrains.snapshot([])
    assert result["status"] == "interrupted"
    assert result["training_job_id"] == JOB and result["inspection_id"] == row["inspection_id"]


def test_delete_api_must_wait_until_retrain_registration_commits(queue, retrain_env, monkeypatch):
    from fastapi import HTTPException
    from backend.api import models

    _manual(retrain_env)
    statuses = []

    def delete_during_publication(new_id, *args):
        try:
            asyncio.run(models.delete_model(new_id))
        except HTTPException as exc:
            statuses.append(exc.status_code)

    monkeypatch.setattr(auto_retrain.monitoring, "write_baseline_for_saved_model", delete_during_publication)
    attempt = asyncio.run(scheduler.schedule_manual_retrain("manual:old", None, {"source": "prediction_log"}))
    job, = scheduler.scheduler.get_jobs()
    scheduler.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    assert statuses == [409]
    result = queue.get("mlops_retrains", attempt["job_id"])
    assert result["status"] == "retrained"
    assert asyncio.run(models.delete_model(result["new_model_id"]))["status"] == "deleted"
