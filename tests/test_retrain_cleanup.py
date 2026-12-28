"""持久化发布工作区的执行锁、清理顺序和故障重试。"""

import multiprocessing
from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend import scheduler
from backend.api import training
from backend.services import mlops_retrains as retrains
from backend.services import retrain_cleanup as cleanup
from backend.services.manual_training_results import file_signature
from backend.storage import isolated_delete
from tests.test_auto_retrain import retrain_env as retrain_env
from tests.test_retrain_publication import COMPARISON, DATASET, JOB, MODEL, queue as queue


@pytest.fixture
def running(queue):
    request = retrains.queued(MODEL, "manual", datetime.now(timezone.utc))
    retrains.save(request)
    attempt = retrains.claim(request)["job_id"]
    retrains.attach_candidate(attempt, MODEL, JOB, DATASET)
    return attempt


@pytest.fixture
def workspace(queue, running):
    target, relative = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    source = work.serialize(target, {"artifact": b"x" * 2048})
    retrains.record_evaluation(running, JOB, COMPARISON, artifact_path=relative, signature=file_signature(source))
    with target.open("xb", buffering=0) as writer:
        writer.write(b"\x00" + work.marker)
        work.reserve_copy(writer)
        writer.write(source.read_bytes()[writer.tell():100])
    return source, target


def _held_cleanup(root, target, entered, resume):
    assert training.PROJECT_ROOT == root and retrains.runtime_state.root == root / "state"
    move = isolated_delete._move

    def pause(path, *args, **kwargs):
        if path == target:
            entered.set()
            assert resume.wait(20)
        return move(path, *args, **kwargs)

    isolated_delete._move = pause
    retrains.cleanup_publications()


def test_cleaners_exclude_live_writer_and_each_other(queue, running, workspace, monkeypatch):
    source, target = workspace
    with retrains.worker_lock(MODEL):
        scheduler.restore_retrains()
        assert source.is_file() and target.is_file()
        assert queue.get("mlops_retrains", running)["status"] == "running"
    retrains.reconcile_running([queue.get("mlops_retrains", running)])
    assert queue.get("mlops_retrains", running)["status"] == "interrupted"
    root = training.PROJECT_ROOT
    for key, value in {
        "ML_ARTIFACT_ROOT": root, "ML_RUNTIME_STATE_DIR": queue.root,
        "DATABASE_CONNECTIONS_PATH": root / "connections.json",
        "FEISHU_WEBHOOK": "", "ALERT_EMAIL": "", "UPDATE_CHECK_ENABLED": "false",
    }.items():
        monkeypatch.setenv(key, str(value))
    ctx = multiprocessing.get_context("spawn")
    entered, resume = ctx.Event(), ctx.Event()
    process = ctx.Process(target=_held_cleanup, args=(root, target, entered, resume))
    process.start()
    try:
        assert entered.wait(20)
        scheduler.restore_retrains()
        assert source.is_file() and target.is_file()
        assert queue.get(cleanup.NAMESPACE, running)
        resume.set()
        process.join(20)
        assert process.exitcode == 0
    finally:
        resume.set()
        if process.is_alive():
            process.kill()
            process.join(5)
        process.close()
    assert not source.parent.exists() and not target.exists()
    assert queue.get(cleanup.NAMESPACE, running) is None


@pytest.mark.parametrize("blocked", ["fragment", "source", "folder"])
def test_cleanup_retries_only_unfinished_operations(queue, running, workspace, monkeypatch, blocked):
    source, target = workspace
    failed = {"fragment": target, "source": source, "folder": source.parent}[blocked]
    owner, operation = (Path, "rmdir") if blocked == "folder" else (isolated_delete, "_move")
    remove = getattr(owner, operation)

    def busy(path, *args, **kwargs):
        if path == failed:
            raise PermissionError("in use")
        return remove(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(owner, operation, busy)
        scheduler.restore_retrains()
    assert queue.get(cleanup.NAMESPACE, running)
    assert failed.exists() and source.exists() == (blocked != "folder")
    assert target.exists() == (blocked == "fragment")
    if not target.exists():
        target.write_bytes(b"new owner")
    for _ in range(3):
        scheduler.restore_retrains()
        assert not source.parent.exists()
        assert queue.get(cleanup.NAMESPACE, running) is None
        if blocked == "fragment":
            assert not target.exists()
        else:
            assert target.read_bytes() == b"new owner"


@pytest.mark.parametrize("conflict", ["replaced", "overwritten", "extra", "registered", "wrong_owner", "invalid_token"])
def test_exclusive_cleanup_never_recurses_or_uses_conflicting_evidence(queue, running, workspace, conflict):
    source, target = workspace
    original = target.read_bytes()
    extra = source.with_name("previous")
    if conflict == "extra":
        extra.write_bytes(b"backup")
    elif conflict == "registered":
        queue.put(training.JOB_NAMESPACE, JOB, {
            "job_id": JOB, "dataset_id": DATASET, "status": "completed",
            "artifact_path": training._manual_artifact_path(JOB)[1],
        })
    elif conflict == "replaced":
        extra.write_bytes(source.read_bytes())
        extra.replace(source)
    elif conflict == "overwritten":
        with source.open("r+b") as file:
            file.write(b"another model")
    else:
        record = queue.get(cleanup.NAMESPACE, running)
        record.update({"job": "c" * 32} if conflict == "wrong_owner" else {"token": "../elsewhere"})
        queue.put(cleanup.NAMESPACE, running, record)
    expected = source.read_bytes()
    for _ in range(2):
        scheduler.restore_retrains()
        if conflict == "extra":
            assert not source.exists() and not target.exists()
            assert extra.read_bytes() == b"backup"
        else:
            assert target.read_bytes() == original
            if conflict != "registered":
                assert source.read_bytes() == expected


def test_duplicate_workspace_cannot_steal_ownership(queue, running):
    target, _ = training._manual_artifact_path(JOB)
    first = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    source = first.serialize(target, {"one": True})
    duplicate = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    with pytest.raises(ValueError, match="工作区"):
        duplicate.serialize(target, {"two": True})
    assert queue.get(cleanup.NAMESPACE, running) == first.record
    scheduler.restore_retrains()
    assert not source.parent.exists() and not target.exists()
    assert not list(target.parent.glob(".retrain-*"))


@pytest.mark.parametrize("phase", ["marker_only", "before_first_byte", "committed"])
def test_copy_cleanup_observes_exact_commit_boundary(queue, running, workspace, phase):
    source, target = workspace
    contents = source.read_bytes()
    with target.open("r+b") as writer:
        if phase == "marker_only":
            writer.truncate(17)
        elif phase == "before_first_byte":
            # 随机标记已还原，实际提交首字节之前退出。
            writer.write(b"\x00" + contents[1:])
        else:
            writer.write(contents)
    for _ in range(3):
        scheduler.restore_retrains()
        assert not source.parent.exists()
        assert queue.get(cleanup.NAMESPACE, running) is None
        if phase == "committed":
            assert target.read_bytes() == contents
            assert queue.get("mlops_retrains", running)["status"] == "retrained"
        else:
            assert not target.exists()
            assert queue.get("mlops_retrains", running)["status"] == "interrupted"
