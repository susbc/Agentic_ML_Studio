"""只有能证明仍归原重训任务所有的残片才可以清理。"""

import errno
import os
from io import BytesIO

import joblib
import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend import scheduler
from backend.api import training
from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_retrains as retrains
from tests.test_auto_retrain import retrain_env as retrain_env
from tests.test_mlops_publish_recovery import _interrupted_job


def _interrupted_candidate(retrain_env, monkeypatch, phase):
    store, _ = retrain_env
    original = _interrupted_job(retrain_env, monkeypatch, phase, method="copy")
    attempt = original.kwargs["attempt"]["job_id"]
    row = store.get("mlops_retrains", attempt)
    assert row["status"] == "running"
    path, _ = training._manual_artifact_path(row["training_job_id"])
    return attempt, path


def _restore(monkeypatch):
    reopened = RuntimeStateStore(root=retrains.runtime_state.root)
    monkeypatch.setattr(training, "runtime_state", reopened)
    monkeypatch.setattr(retrains, "runtime_state", reopened)
    monkeypatch.setattr(scheduler, "scheduler", AsyncIOScheduler())
    scheduler.restore_retrains()
    assert not scheduler.scheduler.get_jobs()


@pytest.mark.parametrize("change", [
    "identical_replacement", "same_size_rewrite", "truncated_marker", "committed", "symlink", "hardlink",
])
def test_cleanup_keeps_unowned_or_shared_copy_after_restart(retrain_env, monkeypatch, change):
    store, root = retrain_env
    attempt, target = _interrupted_candidate(retrain_env, monkeypatch, "during_copy")
    fragment = target.read_bytes()
    before = target.stat()
    assert fragment.startswith(b"\x00") and len(fragment) > 1
    other = root / "other-task.tmp"
    expected = fragment
    if change == "identical_replacement":
        # 字节乃至修改时间相同，也不能把另一任务创建的文件当作原残片。
        other.write_bytes(fragment)
        os.utime(other, ns=(before.st_atime_ns, before.st_mtime_ns))
        other.replace(target)
        assert not os.path.samestat(before, target.stat())
    elif change == "truncated_marker":
        # 原地截短保留了文件编号和零首字节，但任务标记已不存在。
        expected = b"\x00"
        with target.open("r+b") as writer:
            writer.truncate(1)
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert os.path.samestat(before, target.stat())
    elif change in ("same_size_rewrite", "committed"):
        if change == "same_size_rewrite":
            expected = fragment[:-1] + bytes([fragment[-1] ^ 1])
        else:
            buffer = BytesIO()
            joblib.dump({"owner": "another task"}, buffer)
            expected = buffer.getvalue()
        with target.open("r+b") as writer:
            writer.write(expected)
            writer.truncate()
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        if change == "same_size_rewrite":
            assert os.path.samestat(before, target.stat())
            assert target.stat().st_size == before.st_size
    else:
        try:
            if change == "symlink":
                # 链接指向原文件，跟随链接检查时文件编号和摘要均能匹配。
                target.rename(other)
                target.symlink_to(other)
            else:
                other.hardlink_to(target)
        except OSError as exc:
            if exc.errno in {errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM}:
                pytest.skip("当前测试卷不支持创建该链接")
            raise

    retained = target.lstat()
    for _ in range(3):
        _restore(monkeypatch)
        assert store.get("mlops_retrains", attempt)["status"] == "interrupted"
        assert target.read_bytes() == expected
        assert os.path.samestat(retained, target.lstat())
        if change in ("symlink", "hardlink"):
            assert target.samefile(other) and other.read_bytes() == fragment


def test_no_cleanup_rights_before_exclusive_create(retrain_env, monkeypatch):
    store, _ = retrain_env
    attempt, target = _interrupted_candidate(retrain_env, monkeypatch, "before_replace")
    assert not target.exists()
    # 已有目标路径和发布摘要，但崩溃进程尚未成功独占创建这个文件。
    target.write_bytes(b"\x00")
    for _ in range(3):
        _restore(monkeypatch)
        assert store.get("mlops_retrains", attempt)["status"] == "interrupted"
        assert target.read_bytes() == b"\x00"


def test_cleanup_cannot_be_replayed_after_path_is_reused(retrain_env, monkeypatch):
    store, _ = retrain_env
    attempt, target = _interrupted_candidate(retrain_env, monkeypatch, "during_copy")
    original = target.stat()
    fragment = target.read_bytes()
    _restore(monkeypatch)
    assert not target.exists()
    result = store.get("mlops_retrains", attempt)
    assert result["status"] == "interrupted"

    # FAT 卷可能复用同一文件编号。旧任务的清理依据必须在成功后失效。
    with target.open("xb") as writer:
        writer.write(fragment)
    os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
    for _ in range(3):
        _restore(monkeypatch)
        assert store.get("mlops_retrains", attempt) == result
        assert target.read_bytes() == fragment


def test_cleanup_retries_when_original_model_directory_returns(retrain_env, monkeypatch):
    store, _ = retrain_env
    attempt, target = _interrupted_candidate(retrain_env, monkeypatch, "during_copy")
    directory = target.parent
    detached = directory.with_name("detached")
    replacement = directory.with_name("replacement")
    fragment = target.read_bytes()
    old = (directory / "old.joblib").read_bytes()
    directory.rename(detached)

    # 挂载点暂时消失，随后出现一个目录名相同但属于其他任务的卷。
    _restore(monkeypatch)
    directory.mkdir()
    target.write_bytes(fragment)
    _restore(monkeypatch)
    assert target.read_bytes() == fragment
    assert (detached / target.name).read_bytes() == fragment

    directory.rename(replacement)
    detached.rename(directory)
    for _ in range(3):
        _restore(monkeypatch)
        assert store.get("mlops_retrains", attempt)["status"] == "interrupted"
        assert not target.exists()
        assert (directory / "old.joblib").read_bytes() == old
        assert (replacement / target.name).read_bytes() == fragment


def test_cleanup_does_not_guess_ownership_from_age_name_or_header(retrain_env, monkeypatch):
    store, _ = retrain_env
    monkeypatch.setattr(retrains, "runtime_state", store)
    directory = training.ARTIFACT_DIR
    manual = directory / ".manual-8p37x0az"
    manual.mkdir()
    files = {
        manual / "model.tmp": b"another training job",
        manual / "previous": b"original model backup",
        directory / f"manual_training_{'a' * 32}.joblib": b"\x00unowned",
        directory / f"manual_training_{'b' * 32}.joblib": b"",
    }
    old = 946684800
    for path, payload in files.items():
        path.write_bytes(payload)
        os.utime(path, (old, old))
    os.utime(manual, (old, old))
    for _ in range(3):
        _restore(monkeypatch)
        assert {path: path.read_bytes() for path in files} == files
