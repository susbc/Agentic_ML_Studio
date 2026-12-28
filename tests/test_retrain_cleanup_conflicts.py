"""候选路径被其他任务占用或清理过程中被改写时，不能沿用旧的删除依据。"""

import asyncio
import errno
import os
from contextlib import nullcontext

import pytest

from backend import scheduler
from backend.api import models, training
from backend.services import mlops_retrains as retrains
from backend.services import retrain_cleanup as cleanup
from tests.test_auto_retrain import retrain_env as retrain_env
from tests.test_retrain_cleanup import running as running, workspace as workspace
from tests.test_retrain_publication import COMPARISON, DATASET, JOB, MODEL, queue as queue


@pytest.mark.parametrize("conflict", ["training", "retrain", "registered_path", "case_alias"])
def test_another_job_using_candidate_defers_cleanup_until_released(queue, running, workspace, conflict):
    source, target = workspace
    retrains.reconcile_running([queue.get("mlops_retrains", running)])
    terminal = queue.get("mlops_retrains", running)
    assert terminal["status"] == "interrupted"
    before = source.read_bytes(), target.read_bytes()
    owner = queue.get(cleanup.NAMESPACE, running)
    namespace, other = training.JOB_NAMESPACE, "c" * 32
    lock = nullcontext()
    if conflict == "training":
        other = JOB
        payload = {"job_id": JOB, "dataset_id": DATASET, "status": "running", "artifact_path": None}
    elif conflict == "retrain":
        namespace = "mlops_retrains"
        payload = {**terminal, "job_id": other, "model_id": "manual:other", "status": "running"}
        # 其他模型持有另一把锁，单靠原模型的锁无法判断这个候选是否仍在使用。
        lock = retrains.worker_lock(payload["model_id"])
    else:
        payload = {
            "job_id": other, "dataset_id": DATASET, "status": "completed",
            "artifact_path": training._manual_artifact_path(JOB)[1],
        }
        if conflict == "case_alias":
            payload["artifact_path"] = payload["artifact_path"].upper().replace("/", "\\")
    with lock:
        queue.put(namespace, other, payload)
        for _ in range(2):
            scheduler.restore_retrains()
            assert queue.get(namespace, other) == payload
            assert queue.get(cleanup.NAMESPACE, running) == owner
            assert (source.read_bytes(), target.read_bytes()) == before
        queue.delete(namespace, other)
    for _ in range(2):
        scheduler.restore_retrains()
        assert not source.parent.exists() and not target.exists()
        assert queue.get(cleanup.NAMESPACE, running) is None
        assert queue.get("mlops_retrains", running) == terminal


@pytest.mark.parametrize("changed", ["source", "fragment"])
def test_equal_length_mutation_after_prefix_check_prevents_deletion(queue, workspace, monkeypatch, changed):
    source, target = workspace
    path = source if changed == "source" else target
    previous = path.stat()
    original = path.read_bytes()
    altered = original[:-1] + bytes([original[-1] ^ 1])
    check = cleanup._matches_prefix
    rewritten = False

    def rewrite_after_match(*args, **kwargs):
        nonlocal rewritten
        matched = check(*args, **kwargs)
        if matched and not rewritten:
            with path.open("r+b") as stream:
                stream.write(altered)
            os.utime(path, ns=(previous.st_atime_ns, previous.st_mtime_ns))
            assert os.path.samestat(previous, path.stat())
            rewritten = True
        return matched

    # 模拟 FAT 卷一个时间刻度内发生的原地改写，元数据仍和首次比对时一致。
    monkeypatch.setattr(cleanup, "same_version", lambda a, b: os.path.samestat(a, b) and a.st_size == b.st_size)
    monkeypatch.setattr(cleanup, "_matches_prefix", rewrite_after_match)
    for _ in range(3):
        scheduler.restore_retrains()
        assert rewritten and path.read_bytes() == altered


def test_sealed_source_cannot_be_deleted_using_marker_alone(queue, running):
    target, _ = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    source = work.serialize(target, {"model": b"x" * 256})
    # 完整摘要已登记，即使重新出现任务标记，也不应跳过对其余内容的检查。
    original = source.stat()
    replacement = work.marker + b"z" * (original.st_size - len(work.marker))
    with source.open("r+b") as stream:
        stream.write(replacement)
    os.utime(source, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert os.path.samestat(original, source.stat())
    for _ in range(3):
        scheduler.restore_retrains()
        assert source.read_bytes() == replacement


def test_api_delete_during_hardlink_cleanup_does_not_orphan_temporary_model(queue, running, monkeypatch):
    target, relative = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    source = work.serialize(target, {"model": b"x" * 256})
    retrains.record_evaluation(
        running, JOB, COMPARISON, artifact_path=relative, signature=cleanup.file_signature(source),
    )
    try:
        target.hardlink_to(source)
    except OSError as exc:
        if exc.errno in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM):
            pytest.skip("当前卷不支持硬链接")
        raise
    retrains.reconcile_running([queue.get("mlops_retrains", running)])
    result = queue.get("mlops_retrains", running)
    assert result["status"] == "retrained" and source.stat().st_nlink == 2
    signature = cleanup.file_signature
    deleted = []

    def delete_after_digest(path):
        digest = signature(path)
        if path == source and not deleted:
            # 终态已提交，用户现在可正常删除正式模型。清理中的临时源链接数随之改变。
            deleted.append(asyncio.run(models.delete_model(result["new_model_id"]))["status"])
            assert source.stat().st_nlink == 1
        return digest

    monkeypatch.setattr(cleanup, "file_signature", delete_after_digest)
    retrains.cleanup_publications()
    assert deleted == ["deleted"] and not target.exists()
    if source.exists():
        assert queue.get(cleanup.NAMESPACE, running) is not None
    for _ in range(2):
        scheduler.restore_retrains()
        assert not source.parent.exists() and not target.exists()
        assert queue.get(cleanup.NAMESPACE, running) is None
        assert queue.get("mlops_retrains", running) == result
