"""创建文件与持久化其身份之间退出时，清理只能使用该阶段已提交的凭据。"""

import errno

import pytest

from backend.api import training
from backend.services import mlops_retrains as retrains
from backend.services import retrain_cleanup as cleanup
from backend.services.manual_training_results import file_signature
from tests.test_auto_retrain import retrain_env as retrain_env
from tests.test_retrain_cleanup import running as running
from tests.test_retrain_cleanup_safety import _restore
from tests.test_retrain_publication import COMPARISON, DATASET, JOB, MODEL, queue as queue


@pytest.mark.parametrize("phase", ["empty_directory", "marker", "marker_with_backup"])
def test_cleanup_before_staging_identity_is_recorded(queue, running, monkeypatch, phase):
    target, _ = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    work._claim(target)
    directory = target.parent / (".retrain-" + work.record["token"])
    directory.mkdir()
    source = directory / "model.tmp"
    backup = directory / "previous"
    if phase != "empty_directory":
        source.write_bytes(work.marker)
    if phase == "marker_with_backup":
        backup.write_bytes(b"other task")
    # 此时还未记录文件编号，也绝无权删除正式路径。
    target.write_bytes(b"existing model")
    for _ in range(3):
        _restore(monkeypatch)
        assert queue.get("mlops_retrains", running)["status"] == "interrupted"
        assert queue.get(cleanup.NAMESPACE, running) is None
        assert target.read_bytes() == b"existing model"
        assert not source.exists()
        if phase == "marker_with_backup":
            assert backup.read_bytes() == b"other task"
        else:
            assert not directory.exists()


@pytest.mark.parametrize("change", ["empty", "wrong_marker", "extra_bytes"])
def test_early_cleanup_preserves_unidentified_staging_file(queue, running, monkeypatch, change):
    target, _ = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    work._claim(target)
    directory = target.parent / (".retrain-" + work.record["token"])
    directory.mkdir()
    source = directory / "model.tmp"
    # 文件身份尚未登记时，序列化不可能已经写入正文。
    data = {"empty": b"", "wrong_marker": bytes(16), "extra_bytes": work.marker + b"unrelated"}[change]
    source.write_bytes(data)
    for _ in range(3):
        _restore(monkeypatch)
        assert source.read_bytes() == data and not target.exists()


@pytest.mark.parametrize("phase", [
    "marker", "empty", "wrong_marker", "extra_bytes", "registered", "no_intent",
])
def test_cleanup_before_copy_identity_is_recorded(queue, running, monkeypatch, phase):
    target, relative = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    source = work.serialize(target, {"data": b"x" * 2048})
    retrains.record_evaluation(running, JOB, COMPARISON, artifact_path=relative, signature=file_signature(source))
    if phase == "no_intent":
        # 仅有序列化凭据，不能把同名文件视作本次复制的残片。
        data = b"\x00" + work.marker
    else:
        data = work.prepare_copy()
        assert data.startswith(b"\x00") and len(data) == 17
        if phase == "empty":
            data = b""
        elif phase == "wrong_marker":
            data = data[:-1] + bytes([data[-1] ^ 1])
        elif phase == "extra_bytes":
            data += source.read_bytes()[len(data):64]
        elif phase == "registered":
            queue.put(training.JOB_NAMESPACE, JOB, {
                "job_id": JOB, "dataset_id": DATASET, "status": "completed", "artifact_path": relative,
            })
    target.write_bytes(data)
    # reserve_copy 尚未发生。即便内容匹配，超出初始标记的文件也不能回收。
    for _ in range(3):
        _restore(monkeypatch)
        assert queue.get("mlops_retrains", running)["status"] == "interrupted"
        assert not source.parent.exists()
        if phase == "marker":
            assert not target.exists()
            assert queue.get(cleanup.NAMESPACE, running) is None
        else:
            assert target.read_bytes() == data


@pytest.mark.parametrize("stage", ["staging", "copy"])
@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_marker_alone_cannot_authorize_unlinking_shared_files(queue, running, monkeypatch, stage, kind):
    target, relative = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    if stage == "staging":
        work._claim(target)
        directory = target.parent / (".retrain-" + work.record["token"])
        directory.mkdir()
        path, data = directory / "model.tmp", work.marker
    else:
        source = work.serialize(target, {"data": b"x" * 2048})
        retrains.record_evaluation(running, JOB, COMPARISON, artifact_path=relative, signature=file_signature(source))
        path, data = target, work.prepare_copy()
    other = target.with_suffix(".other")
    other.write_bytes(data)
    try:
        if kind == "symlink":
            path.symlink_to(other)
        else:
            path.hardlink_to(other)
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP):
            pytest.skip("当前卷不允许创建该链接")
        raise
    for _ in range(3):
        _restore(monkeypatch)
        assert path.samefile(other) and other.read_bytes() == data
        assert path.is_symlink() == (kind == "symlink")
