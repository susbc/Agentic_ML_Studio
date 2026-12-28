"""回执和模型文件分别核验。重启不能从同名异物推断成功或顺手将其删除。"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_retrains as retrains


@pytest.fixture
def running(tmp_path, monkeypatch):
    store = RuntimeStateStore(tmp_path / "state")
    monkeypatch.setattr(retrains, "runtime_state", store)
    request = retrains.queued("manual:old", "manual", datetime.now(timezone.utc), "report")
    retrains.save(request)
    return retrains.claim(request)


def _restore():
    pending, unresolved = retrains.recovery_plan(datetime.now(timezone.utc), set())
    assert not pending
    retrains.reconcile_running(unresolved)
    retrains.cleanup_committed_receipts()
    result, = retrains.snapshot([])
    return result


@pytest.mark.parametrize("conflict", ["wrong_job", "wrong_model", "wrong_report", "truncated", "wrong_training"])
def test_foreign_or_partial_receipt_cannot_confirm_or_be_deleted(running, conflict):
    path = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "retrained", "成功", new_model_id="manual:new")
    if conflict == "wrong_job":
        result["job_id"] = "other"
    elif conflict == "wrong_model":
        result["model_id"] = "manual:other"
    elif conflict == "wrong_report":
        result["inspection_id"] = "other"
    elif conflict == "wrong_training":
        result["training_job_id"] = "other"
    content = json.dumps(result).encode()
    if conflict == "truncated":
        content = content[:-1]
    path.parent.mkdir()
    path.write_bytes(content)
    for _ in range(3):
        outcome = _restore()
        assert outcome["status"] == "interrupted" and "new_model_id" not in outcome
        assert path.read_bytes() == content


@pytest.mark.parametrize("link", ["file", "directory", "hardlink"])
def test_linked_receipt_is_not_used_or_removed(running, tmp_path, link):
    path = retrains._receipt(running["job_id"])
    external = tmp_path / "unrelated" / path.name
    external.parent.mkdir()
    content = json.dumps(retrains.changed(running, "retrained", "成功", new_model_id="manual:new"))
    external.write_text(content)
    if link == "directory":
        path.parent.symlink_to(external.parent, target_is_directory=True)
    else:
        path.parent.mkdir()
        if link == "file":
            path.symlink_to(external)
        else:
            path.hardlink_to(external)
    for _ in range(3):
        assert _restore()["status"] == "interrupted"
        assert path.samefile(external) and external.read_text() == content


@pytest.mark.parametrize("conflict", ["file", "directory_link"])
def test_finish_never_replaces_other_files(running, tmp_path, conflict):
    path = retrains._receipt(running["job_id"])
    if conflict == "directory_link":
        directory = tmp_path / "external"
        directory.mkdir()
        path.parent.symlink_to(directory, target_is_directory=True)
    else:
        path.parent.mkdir()
    path.write_bytes(b"foreign file")
    result = retrains.changed(running, "no_data", "无样本")
    assert retrains.finish(result) == result
    for _ in range(3):
        assert _restore() == result
        assert path.read_bytes() == b"foreign file"


@pytest.mark.parametrize("change", ["in_place", "replace", "identical_replacement"])
def test_cleanup_rechecks_file_after_database_lookup(running, monkeypatch, change):
    result = retrains.changed(running, "no_data", "无样本")
    retrains.save(result)
    path = retrains._receipt(running["job_id"])
    retrains.write_json_atomic(path, result)
    original = path.read_bytes()
    replacement = original if change == "identical_replacement" else b"X" * len(original)
    check = retrains._receipt_result

    def swap(*args):
        outcome = check(*args)
        if change == "in_place":
            stat = path.stat()
            with path.open("r+b") as writer:
                writer.write(replacement)
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        else:
            new = path.with_suffix(".other")
            new.write_bytes(replacement)
            new.replace(path)
        return outcome

    with monkeypatch.context() as fault:
        fault.setattr(retrains, "_receipt_result", swap)
        retrains.cleanup_committed_receipts()
    for _ in range(3):
        assert _restore() == result
        assert path.read_bytes() == replacement


def test_replaced_receipt_during_recovery_retries_only_verification(running, monkeypatch):
    path = retrains._receipt(running["job_id"])
    retrains.write_json_atomic(path, retrains.changed(running, "retrained", "成功", new_model_id="manual:new"))
    check = retrains._receipt_result

    def swap(*args):
        outcome = check(*args)
        path.write_bytes(b"unrelated")
        return outcome

    with monkeypatch.context() as broken:
        broken.setattr(retrains, "_receipt_result", swap)
        assert _restore() == running
    for _ in range(3):
        assert _restore()["status"] == "interrupted"
        assert path.read_bytes() == b"unrelated"


@pytest.mark.parametrize("phase", ["finish", "recover", "after_commit"])
def test_only_matching_committed_receipt_is_removed(running, phase):
    path = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "no_data", "无样本")
    if phase == "finish":
        assert retrains.finish(result) == result
        assert not path.exists()
    else:
        retrains.write_json_atomic(path, result)
        if phase == "after_commit":
            retrains.save(result)
    for _ in range(3):
        assert _restore() == result
        assert not path.exists()


@pytest.mark.parametrize("when", ["move", "discard", "interrupted"])
@pytest.mark.parametrize("identical", [True, False])
def test_receipt_cleanup_isolates_before_deletion(running, monkeypatch, when, identical):
    from backend.storage import isolated_delete as isolation

    path = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "no_data", "无样本")
    retrains.save(result)
    retrains.write_json_atomic(path, result)
    move, discard = isolation._move, isolation._discard
    replacement = path.read_bytes() if identical else b"other receipt"
    held = []

    def replace_at_move(current, slot, *args):
        assert current == path
        other = path.with_suffix(".other")
        other.write_bytes(replacement)
        other.replace(path)
        held.append(slot)
        return move(current, slot, *args)

    def reuse_at_discard(slot, *args):
        if not held:
            held.append(slot)
            with path.open("xb") as stream:
                stream.write(replacement)
        if when == "interrupted":
            raise PermissionError("in use")
        discard(slot, *args)

    with monkeypatch.context() as fault:
        if when == "move":
            fault.setattr(isolation, "_move", replace_at_move)
        else:
            fault.setattr(isolation, "_discard", reuse_at_discard)
        retrains.cleanup_committed_receipts()

    (slot,) = held
    if when == "interrupted":
        assert slot.is_file() and retrains.runtime_state.list(retrains._RECEIPT_CLEANUP)
    for _ in range(3):
        assert _restore() == result
        if when == "move" and not path.exists():
            assert slot.read_bytes() == replacement
        else:
            assert path.read_bytes() == replacement
            assert not slot.parent.exists()
            assert retrains.runtime_state.get(retrains._RECEIPT_CLEANUP, path.stem) == {"retired": True}


@pytest.mark.parametrize("phase", ["before_scan", "before_move", "after_cleanup", "occupied_at_finish"])
def test_same_json_does_not_authorize_a_different_receipt_after_restart(running, monkeypatch, phase):
    path = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "no_data", "无样本")
    if phase == "occupied_at_finish":
        path.parent.mkdir()
        data = json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()
        path.write_bytes(data)
        assert retrains.finish(result) == result
    else:
        retrains.save(result)
        retrains.write_json_atomic(path, result)
        data = path.read_bytes()
        if phase == "before_move":
            fail = Mock(side_effect=PermissionError("移动前终止"))
            with monkeypatch.context() as fault:
                fault.setattr(retrains.isolated_delete, "_move", fail)
                retrains._remove_receipt(path)
            fail.assert_called_once()
        elif phase == "after_cleanup":
            retrains.cleanup_committed_receipts()
            assert not path.exists()
        other = path.with_suffix(".other")
        other.write_bytes(data)
        other.replace(path)
    owner = path.lstat()
    for _ in range(3):
        monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(retrains.runtime_state.root))
        assert _restore() == result
        assert os.path.samestat(path.lstat(), owner) and path.read_bytes() == data


@pytest.mark.parametrize("fault", ["busy", "before_move"])
def test_receipt_retry_still_reclaims_the_original_file(running, monkeypatch, fault):
    path = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "no_data", "无样本")
    retrains.save(result)
    retrains.write_json_atomic(path, result)
    if fault == "busy":
        with retrains.worker_lock(running["model_id"]):
            retrains.cleanup_committed_receipts()
    else:
        with monkeypatch.context() as broken:
            broken.setattr(retrains.isolated_delete, "_move", Mock(side_effect=PermissionError("移动前终止")))
            retrains._remove_receipt(path)
    assert path.is_file()
    assert _restore() == result
    assert not path.exists() and not list(path.parent.glob(".purge-*"))


@pytest.mark.parametrize("phase", ["running", "committed"])
def test_receipt_checks_the_original_volume_even_if_file_numbers_match(running, monkeypatch, phase):
    path = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "no_data", "无样本")
    if phase == "committed":
        retrains.save(result)
    volume = Mock(return_value="disk-a")
    monkeypatch.setattr(retrains.retrain_cleanup, "volume_id", volume)
    retrains.write_json_atomic(path, result)
    data = path.read_bytes()
    volume.return_value = "disk-b"
    for _ in range(2):
        assert _restore() == (result if phase == "committed" else running)
        assert path.read_bytes() == data
    volume.return_value = "disk-a"
    assert _restore() == result
    assert not path.exists()


def test_receipt_remains_a_fallback_if_sqlite_is_unavailable(running, monkeypatch):
    path = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "no_data", "无样本")
    with monkeypatch.context() as fault:
        fault.setattr(sqlite3, "connect", Mock(side_effect=sqlite3.OperationalError("locked")))
        retrains.write_json_atomic(path, result)
    assert path.is_file()
    assert _restore() == result
    assert not path.exists()


def test_temporarily_detached_receipt_directory_does_not_finalize_a_running_job(running):
    path = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "no_data", "无样本")
    retrains.write_json_atomic(path, result)
    detached = path.parent.rename(path.parent.with_name("detached"))
    for _ in range(2):
        assert _restore() == running
        assert (detached / path.name).is_file()
    detached.rename(path.parent)
    assert _restore() == result
    assert not path.exists()
