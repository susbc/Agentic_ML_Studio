"""模型发布的能力识别、回退边界和核验。"""

import asyncio
import errno
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import joblib
import pytest

from backend import scheduler
from backend.api import models, training
from backend.services import manual_training_results as files
from backend.services import mlops_retrains as retrains
from backend.storage import exclusive_rename
from tests.test_auto_retrain import _manual, retrain_env as retrain_env
from tests.test_retrain_publication import queue as queue


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_native_rename_uses_exclusion_flag_and_preserves_conflict(tmp_path, monkeypatch, platform):
    source, target = tmp_path / "临时", tmp_path / "候选"
    src, dst = os.fsencode(source), os.fsencode(target)
    rename = Mock(return_value=-1)
    libc = SimpleNamespace(renamex_np=rename) if platform == "darwin" else SimpleNamespace(renameat2=rename)
    posix = SimpleNamespace(name="posix", fsencode=os.fsencode, strerror=os.strerror)
    monkeypatch.setattr(exclusive_rename, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(exclusive_rename, "os", posix)
    monkeypatch.setattr(exclusive_rename.ctypes, "CDLL", Mock(return_value=libc))
    monkeypatch.setattr(exclusive_rename.ctypes, "get_errno", lambda: errno.EEXIST)
    with pytest.raises(FileExistsError):
        exclusive_rename.rename_noreplace(source, target)
    if platform == "darwin":
        rename.assert_called_once_with(src, dst, 0x4)
    else:
        rename.assert_called_once_with(-100, src, -100, dst, 1)


def test_windows_rename_propagates_conflict_without_replace(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    rename = Mock(side_effect=FileExistsError())
    monkeypatch.setattr(exclusive_rename, "os", SimpleNamespace(name="nt", rename=rename))
    with pytest.raises(FileExistsError):
        exclusive_rename.rename_noreplace(source, target)
    rename.assert_called_once_with(source, target)


@pytest.mark.parametrize("error", [
    NotImplementedError(), OSError(errno.ENOSYS, "no syscall"), OSError(errno.EPERM, "not permitted"),
    OSError(errno.EXDEV, "no links here"), OSError(errno.EMLINK, "link count exceeded"),
    PermissionError(errno.EACCES, "link denied"),
])
def test_fallback_uses_the_same_serialization_and_checkpoint(tmp_path, monkeypatch, error):
    path = tmp_path / "候选 文件.joblib"
    monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=error))
    checkpoint = Mock()
    dump = Mock(wraps=joblib.dump)
    monkeypatch.setattr(joblib, "dump", dump)
    with files.publish_model(path, {"data": b"x" * 100}, before_replace=checkpoint) as signature:
        assert signature["sha256"] == files.file_signature(path)["sha256"]
    checkpoint.assert_called_once()
    dump.assert_called_once()
    assert signature["sha256"] == checkpoint.call_args.args[0]["sha256"]
    assert joblib.load(path) == {"data": b"x" * 100}


@pytest.mark.parametrize("stage", ["link", "rename"])
@pytest.mark.parametrize("code", [errno.EEXIST, errno.EIO, errno.ENOSPC, errno.EROFS])
def test_storage_or_name_conflict_does_not_retry_publication(tmp_path, monkeypatch, stage, code):
    target = tmp_path / "candidate.joblib"
    failure = OSError(code, "storage failure")
    link_error = failure if stage == "link" else OSError(errno.EOPNOTSUPP, "unsupported")
    monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=link_error))
    rename = Mock(side_effect=failure)
    copy = Mock(side_effect=AssertionError("unexpected copy"))
    monkeypatch.setattr(files, "_rename_noreplace", rename)
    monkeypatch.setattr(files, "_copy_exclusive", copy)
    with pytest.raises(OSError) as error:
        with files.publish_model(target, {"data": "new"}, before_replace=Mock()):
            pytest.fail("不得登记未提交的文件")
    assert error.value.errno == code
    assert rename.call_count == int(stage == "rename")
    copy.assert_not_called()
    assert not target.exists()


def _copy_only(monkeypatch):
    monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=OSError(errno.EOPNOTSUPP, "no links")))
    monkeypatch.setattr(files, "_rename_noreplace", Mock(side_effect=OSError(errno.EINVAL, "no exclusive rename")))


def test_registry_ignores_appledouble_sidecars_before_loading(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "PROJECT_ROOT", tmp_path)
    directory = tmp_path / "saved" / "manual_training"
    directory.mkdir(parents=True)
    for name in ("._old.joblib", "._manual_training_abc.joblib"):
        (directory / name).write_bytes(b"AppleDouble")
    load = Mock(side_effect=AssertionError("元数据文件不能作为模型加载"))
    monkeypatch.setattr(joblib, "load", load)
    assert models.list_model_records() == []
    load.assert_not_called()


def test_copy_is_hidden_until_verified_even_with_complete_length(tmp_path, monkeypatch):
    _copy_only(monkeypatch)
    monkeypatch.setattr(models, "PROJECT_ROOT", tmp_path)
    target = tmp_path / "saved" / "manual_training" / "manual_training_abc.joblib"
    copy = files.shutil.copyfileobj
    original = {"metrics": {"score": 0.42}, "payload": b"x" * (2 * 1024 * 1024)}

    def observe(reader, writer, **options):
        copy(reader, writer, **options)
        writer.flush()
        assert target.stat().st_size == os.fstat(reader.fileno()).st_size
        assert models.list_model_records() == []

    monkeypatch.setattr(files.shutil, "copyfileobj", observe)
    with files.publish_model(target, original, before_replace=Mock()):
        assert joblib.load(target) == original
        record, = models.list_model_records()
        assert record["model_id"] == "manual:manual_training_abc"


@pytest.mark.parametrize("fault", ["short", "wrong_bytes"])
def test_bad_copy_never_commits_a_header(tmp_path, monkeypatch, fault):
    _copy_only(monkeypatch)
    target = tmp_path / "manual_training_model.joblib"

    def bad_copy(reader, writer, **kwargs):
        data = reader.read()
        writer.write(data[:-1] if fault == "short" else bytes(len(data)))

    monkeypatch.setattr(files.shutil, "copyfileobj", bad_copy)
    with pytest.raises(OSError, match="复制"):
        with files.publish_model(target, {"data": 42}, before_replace=Mock()):
            pytest.fail("不得登记损坏的副本")
    assert not target.exists()


@pytest.mark.parametrize("committed", [False, True])
def test_failed_copy_sync_cleans_only_uncommitted_file(tmp_path, monkeypatch, committed):
    _copy_only(monkeypatch)
    target = tmp_path / "manual_training_abc.joblib"
    sync = os.fsync
    artifact = {"model": "candidate"}
    checkpoint = Mock()

    def fail_sync(fd):
        if target.exists() and os.path.samestat(os.fstat(fd), target.stat()):
            if files.incomplete_candidate(target) != committed:
                raise OSError(errno.EIO, "sync failed")
        return sync(fd)

    monkeypatch.setattr(os, "fsync", fail_sync)
    with pytest.raises(OSError, match="sync failed"):
        with files.publish_model(target, artifact, before_replace=checkpoint):
            pytest.fail("同步异常不能直接登记")
    assert target.exists() == committed
    if committed:
        assert files.file_signature(target)["sha256"] == checkpoint.call_args.args[0]["sha256"]
        assert joblib.load(target) == artifact


@pytest.mark.skipif(os.name == "nt", reason="Windows 不允许替换已打开的文件")
def test_copy_cleanup_preserves_another_writers_incomplete_file(tmp_path, monkeypatch):
    _copy_only(monkeypatch)
    target = tmp_path / "manual_training_abc.joblib"
    replacement = tmp_path / "unrelated.tmp"
    replacement.write_bytes(b"\x00other")

    def fail_copy(*args, **kwargs):
        replacement.replace(target)
        raise OSError(errno.ENOSPC, "disk full")

    monkeypatch.setattr(files.shutil, "copyfileobj", fail_copy)
    with pytest.raises(OSError, match="disk full"):
        with files.publish_model(target, {"model": "new"}, before_replace=Mock()):
            pytest.fail("不得登记其他进程的文件")
    assert target.read_bytes() == b"\x00other"


@pytest.mark.parametrize("method", ["rename", "copy"])
def test_uncertain_publish_result_is_verified_without_second_write(queue, retrain_env, monkeypatch, method):
    _manual(retrain_env)
    monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=OSError(errno.EOPNOTSUPP, "no links")))
    if method == "copy":
        _copy_only(monkeypatch)
    name = "_rename_noreplace" if method == "rename" else "_copy_exclusive"
    publish = getattr(files, name)

    def error_after_publish(*args):
        publish(*args)
        raise OSError(errno.EIO, "acknowledgment lost")

    attempted = Mock(side_effect=error_after_publish)
    monkeypatch.setattr(files, name, attempted)
    attempt = asyncio.run(scheduler.schedule_manual_retrain("manual:old", None, {"source": "prediction_log"}))
    job, = scheduler.scheduler.get_jobs()
    scheduler.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    for _ in range(3):
        scheduler.restore_retrains()
        asyncio.run(job.func(*job.args, **job.kwargs))
    result, = retrains.snapshot([])
    assert result["status"] == "retrained" and result["job_id"] == attempt["job_id"]
    path, relative = training._manual_artifact_path(result["training_job_id"])
    assert result["new_model_id"] == f"manual:{path.stem}"
    assert queue.get(training.JOB_NAMESPACE, result["training_job_id"])["artifact_path"] == relative
    assert joblib.load(path)["retrain_attempt_id"] == attempt["job_id"]
    assert len(list(training.ARTIFACT_DIR.glob("[!.]*.joblib"))) == 2
    attempted.assert_called_once()
