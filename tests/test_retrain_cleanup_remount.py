"""卷未返回时不能确认中断；重挂后只能清理原工作区。"""

import os
from unittest.mock import Mock

import pytest

from backend import scheduler
from backend.api import training
from backend.services import mlops_retrains as retrains
from backend.services import retrain_cleanup as cleanup
from backend.services import retrain_publication as publication
from backend.storage import isolated_delete
from tests.test_auto_retrain import retrain_env as retrain_env
from tests.test_retrain_cleanup import running as running, workspace as workspace
from tests.test_retrain_publication import DATASET, JOB, queue as queue


@pytest.mark.parametrize("published", [True, False])
@pytest.mark.parametrize("phase", ["offline", "wrong_volume", "during_verify", "during_commit"])
def test_unavailable_volume_preserves_evaluation_until_original_returns(
    queue, running, workspace, monkeypatch, phase, published,
):
    source, target = workspace
    if published:
        with target.open("r+b") as writer:
            writer.write(source.read_bytes())
    data = target.read_bytes()
    before = queue.get("mlops_retrains", running)
    training_job = {"job_id": JOB, "dataset_id": DATASET, "status": "completed", "artifact_path": None}
    queue.put(training.JOB_NAMESPACE, JOB, training_job)
    evidence = queue.get(cleanup.NAMESPACE, running)
    evidence["volume"] = "disk-a"
    queue.put(cleanup.NAMESPACE, running, evidence)
    current = Mock(return_value="disk-a")
    monkeypatch.setattr(cleanup, "volume_id", current)
    if phase in ("during_verify", "during_commit"):
        name = "verify" if phase == "during_verify" else "reconcile_job"
        if not published and phase == "during_commit":
            # 未提交的残片不会补登记，先完成核验再模拟切换卷。
            name = "verify"
        operation = getattr(publication, name)

        def detach(*args):
            result = operation(*args)
            current.return_value = "disk-b"
            return result

        with monkeypatch.context() as patch:
            patch.setattr(publication, name, detach)
            scheduler.restore_retrains()
    else:
        current.return_value = None if phase == "offline" else "disk-b"

    for _ in range(2):
        scheduler.restore_retrains()
        assert queue.get("mlops_retrains", running) == before
        assert queue.get(cleanup.NAMESPACE, running) == evidence
        assert queue.get(training.JOB_NAMESPACE, JOB) == training_job
        assert source.is_file() and target.read_bytes() == data

    current.return_value = "disk-a"
    for _ in range(3):
        scheduler.restore_retrains()
        assert not source.parent.exists() and queue.get(cleanup.NAMESPACE, running) is None
        if published:
            assert target.read_bytes() == data
            assert queue.get("mlops_retrains", running)["status"] == "retrained"
            assert queue.get(training.JOB_NAMESPACE, JOB)["artifact_path"] == before["_evaluation"]["artifact_path"]
        else:
            assert queue.get("mlops_retrains", running)["status"] == "interrupted"
            assert not target.exists()


@pytest.mark.parametrize("legacy", [False, True])
def test_changed_device_number_reclaims_only_verified_workspace(queue, running, workspace, monkeypatch, legacy):
    source, target = workspace
    record = queue.get(cleanup.NAMESPACE, running)
    if legacy:
        record.pop("volume", None)
    else:
        record["volume"] = "disk-a"
    for name in ("parent", "directory", "source", "copy"):
        record[name][0] += 1
    queue.put(cleanup.NAMESPACE, running, record)
    monkeypatch.setattr(cleanup, "volume_id", lambda _: "disk-a")
    scheduler.restore_retrains()
    assert not target.exists() and not source.parent.exists()
    assert queue.get(cleanup.NAMESPACE, running) is None


def test_swap_after_terminal_commit_preserves_the_foreign_volume(queue, running, workspace, monkeypatch):
    source, target = workspace
    retrains.reconcile_running([queue.get("mlops_retrains", running)])
    row = queue.get("mlops_retrains", running)
    assert row["status"] == "interrupted"
    record = queue.get(cleanup.NAMESPACE, running)
    record["volume"] = "disk-a"
    queue.put(cleanup.NAMESPACE, running, record)
    volume = Mock(return_value="disk-b")
    monkeypatch.setattr(cleanup, "volume_id", volume)
    before = source.read_bytes(), target.read_bytes()
    scheduler.restore_retrains()
    assert queue.get(cleanup.NAMESPACE, running) == record
    assert (source.read_bytes(), target.read_bytes()) == before
    volume.return_value = "disk-a"
    scheduler.restore_retrains()
    assert not source.parent.exists() and not target.exists()


def test_late_model_registration_stops_fragment_deletion(queue, running, workspace, monkeypatch):
    source, target = workspace
    check = cleanup._matches_prefix
    original = target.read_bytes()

    def register(*args):
        match = check(*args)
        queue.put(training.JOB_NAMESPACE, JOB, {
            "job_id": JOB, "dataset_id": DATASET, "status": "completed",
            "artifact_path": os.path.relpath(target, training.PROJECT_ROOT),
        })
        return match

    monkeypatch.setattr(cleanup, "_matches_prefix", register)
    for _ in range(3):
        scheduler.restore_retrains()
        assert target.read_bytes() == original
    assert not source.parent.exists() and queue.get(cleanup.NAMESPACE, running) is None


@pytest.mark.parametrize("change", ["moved_folder", "moved_source", "shared_copy"])
def test_temporary_loss_of_cleanup_evidence_does_not_orphan_copy(queue, workspace, running, change):
    source, target = workspace
    holding = target.parent / "holding"
    entries = {"moved_folder": source.parent, "moved_source": source, "shared_copy": target}
    entry = entries[change]
    if change == "shared_copy":
        try:
            holding.hardlink_to(target)
        except (OSError, NotImplementedError):
            pytest.skip("当前卷不支持创建额外的硬链接")
    else:
        entry.rename(holding)
    for _ in range(2):
        scheduler.restore_retrains()
        assert target.exists() and holding.exists()
        assert queue.get(cleanup.NAMESPACE, running)
    if change == "shared_copy":
        holding.unlink()
    else:
        holding.rename(entry)
    scheduler.restore_retrains()
    assert not source.parent.exists() and not target.exists()
    assert queue.get(cleanup.NAMESPACE, running) is None


def test_exit_after_digest_before_restoring_staging_header(queue, running, monkeypatch):
    target, _ = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, "automl:old")
    monkeypatch.setattr(cleanup._StagingWriter, "commit", Mock(side_effect=OSError("before commit")))
    with pytest.raises(OSError, match="before commit"):
        work.serialize(target, {"model": b"A" * 4096})
    source = target.parent / (".retrain-" + work.record["token"]) / "model.tmp"
    assert source.read_bytes().startswith(work.marker)
    assert queue.get(cleanup.NAMESPACE, running)["size"] == source.stat().st_size
    scheduler.restore_retrains()
    assert not source.parent.exists() and not target.exists()
    assert queue.get(cleanup.NAMESPACE, running) is None


def test_swapping_volume_after_checkpoint_prevents_publication(queue, running, monkeypatch):
    target, _ = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, "automl:old")
    volume = Mock(return_value="original")
    monkeypatch.setattr(cleanup, "volume_id", volume)

    def change_volume(signature):
        assert signature["sha256"] == work.record["sha256"]
        volume.return_value = "unrelated"

    with pytest.raises(OSError, match="模型卷"):
        with training.publish_model(target, {"model": "new"}, before_replace=change_volume, workspace=work):
            pytest.fail("卷已被替换时不得发布")
    assert not target.exists()
    volume.return_value = "original"
    scheduler.restore_retrains()
    assert not list(target.parent.glob(".retrain-*"))


@pytest.mark.parametrize("failure", ["source", "directory"])
def test_completed_cleanup_step_never_replays_on_reused_file_number(
    queue, running, workspace, monkeypatch, failure,
):
    source, target = workspace
    blocked = source if failure == "source" else source.parent
    reused = target if failure == "source" else source
    data = reused.read_bytes()
    owner, method = (isolated_delete, "_move") if failure == "source" else (type(blocked), "rmdir")
    operation = getattr(owner, method)

    def busy(path, *args, **kwargs):
        if path == blocked:
            raise PermissionError("in use")
        return operation(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(owner, method, busy)
        scheduler.restore_retrains()
    assert not reused.exists()
    record = queue.get(cleanup.NAMESPACE, running)
    assert record["cleanup_step"] == failure
    # 即便 FAT 重用了相同簇号，且新文件与原文件字节相同，已完成步骤也不能重放。
    reused.write_bytes(data)
    record["copy" if failure == "source" else "source"] = cleanup._identity(reused.stat())
    queue.put(cleanup.NAMESPACE, running, record)
    for _ in range(3):
        scheduler.restore_retrains()
        assert reused.read_bytes() == data
        assert queue.get(cleanup.NAMESPACE, running) is None
