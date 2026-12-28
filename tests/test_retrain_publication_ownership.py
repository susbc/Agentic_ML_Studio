"""无硬链接的候选文件在创建、登记、清理和恢复之间被替换或原地改写。"""

import errno
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest

from backend import scheduler
from backend.api import training
from backend.services import manual_training_results as files
from backend.services import mlops_retrains as retrains
from backend.services import retrain_publication as publication
from tests.test_auto_retrain import retrain_env as retrain_env
from tests.test_retrain_publication import JOB, queue as queue, saved as saved


def _fallback(monkeypatch, method):
    unsupported = OSError(errno.ENOTSUP, "unsupported")
    monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=unsupported))
    if method == "copy":
        monkeypatch.setattr(files, "_rename_noreplace", Mock(side_effect=unsupported))


def _rewrite(path, data):
    before = path.stat()
    assert len(data) == before.st_size
    with path.open("r+b") as writer:
        writer.write(data)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert os.path.samestat(before, path.stat())


@pytest.mark.parametrize("method", ["rename", "copy"])
@pytest.mark.parametrize("change", ["same_bytes_replacement", "modified_body", "pending_header"])
def test_creation_alone_cannot_prove_ownership_at_registration(tmp_path, monkeypatch, method, change):
    _fallback(monkeypatch, method)
    target = tmp_path / "manual_training_candidate.joblib"
    create = files._create_candidate
    preserved = []

    def swap(*args):
        result = create(*args)
        data = target.read_bytes()
        if change == "same_bytes_replacement":
            other = target.with_suffix(".other")
            other.write_bytes(data)
            other.replace(target)
        else:
            data = b"\x00" + data[1:] if change == "pending_header" else data[:-1] + b"!"
            _rewrite(target, data)
        preserved.append(data)
        return result

    monkeypatch.setattr(files, "_create_candidate", swap)
    with pytest.raises(OSError, match="替换|凭据"):
        with files.publish_model(target, {"version": 1}, before_replace=Mock()):
            pytest.fail("被替换的模型不可登记或回滚")
    assert target.read_bytes() == preserved[0]


@pytest.mark.parametrize("kind", ["rewritten", "truncated"])
def test_failed_copy_never_removes_someone_elses_pending_bytes(tmp_path, monkeypatch, kind):
    _fallback(monkeypatch, "copy")
    target = tmp_path / "manual_training_candidate.joblib"
    replacement = b"\x00" + b"z" * 8 if kind == "rewritten" else b""

    def fail_after_other_writer(reader, writer, **kwargs):
        writer.write(reader.read(8))
        writer.flush()
        if replacement:
            _rewrite(target, replacement)
        else:
            target.write_bytes(b"")
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(files.shutil, "copyfileobj", fail_after_other_writer)
    with pytest.raises(OSError, match="disk full"):
        with files.publish_model(target, {"candidate": True}, before_replace=Mock()):
            pytest.fail("复制失败不应登记")
    assert target.read_bytes() == replacement


def test_recovery_cannot_accept_pending_header_even_with_matching_digest(queue, saved):
    row, path = saved
    data = path.read_bytes()
    _rewrite(path, b"\x00" + data[1:])
    # 即使队列里留有与残片完全匹配的摘要，未提交的副本也不具备发布资格。
    row["_evaluation"]["sha256"] = files.file_signature(path)["sha256"]
    queue.put("mlops_retrains", row["job_id"], row)
    for _ in range(3):
        scheduler.restore_retrains()
        assert queue.get("mlops_retrains", row["job_id"])["status"] == "interrupted"
        assert queue.get(training.JOB_NAMESPACE, JOB)["artifact_path"] is None
        assert path.read_bytes() == b"\x00" + data[1:]


@pytest.mark.parametrize("change", ["pending_header", "modified_body"])
def test_commit_rechecks_bytes_on_coarse_filesystems(queue, saved, monkeypatch, change):
    row, path = saved
    data = path.read_bytes()
    altered = b"\x00" + data[1:] if change == "pending_header" else data[:-1] + b"!"
    verify = publication.verify

    def change_after_digest(item):
        checked = verify(item)
        assert checked is not None
        _rewrite(path, altered)
        return checked

    # 模拟 FAT 同一时钟刻度的改写，文件号、大小、mtime 和 ctime 都无法判别。
    monkeypatch.setattr(publication, "same_version", lambda a, b: os.path.samestat(a, b) and a.st_size == b.st_size)
    monkeypatch.setattr(publication, "verify", change_after_digest)
    for _ in range(3):
        scheduler.restore_retrains()
        assert queue.get("mlops_retrains", row["job_id"])["status"] == "interrupted"
        assert queue.get(training.JOB_NAMESPACE, JOB)["artifact_path"] is None
        assert path.read_bytes() == altered


def test_slow_final_check_does_not_block_another_model_or_republish(queue, saved, monkeypatch):
    row, path = saved
    check = publication.VerifiedEvaluation.still_matches
    started, release = Event(), Event()

    def wait_during_check(self):
        started.set()
        assert release.wait(8)
        return check(self)

    publish = Mock(side_effect=AssertionError("核实时不得再次发布"))
    monkeypatch.setattr(training, "publish_model", publish)
    monkeypatch.setattr(publication.VerifiedEvaluation, "still_matches", wait_during_check)
    other = retrains.queued("manual:other", "manual", datetime.now(timezone.utc))
    with ThreadPoolExecutor(max_workers=2) as workers:
        recovering = workers.submit(retrains.reconcile_running, [row])
        try:
            assert started.wait(5)
            assert workers.submit(retrains.save, other).result(timeout=3)
        finally:
            release.set()
        recovering.result(timeout=5)
    # 另一任务更新了 WAL，旧快照不得提交半份登记，后续核验应能直接补齐。
    retrains.reconcile_running([row])
    result = queue.get("mlops_retrains", row["job_id"])
    assert result["status"] == "retrained" and result["new_model_id"] == f"manual:{path.stem}"
    assert queue.get(training.JOB_NAMESPACE, JOB)["artifact_path"] == row["_evaluation"]["artifact_path"]
    assert queue.get("mlops_retrains", other["job_id"]) == other
    publish.assert_not_called()
