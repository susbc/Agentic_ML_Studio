"""隔离目录、原路径及卷的可见性会在两次恢复之间变化。"""

import errno
import os
from unittest.mock import Mock

import pytest

from backend import scheduler
from backend.services import retrain_cleanup as cleanup
from backend.storage import isolated_delete as isolation
from tests.test_auto_retrain import retrain_env as retrain_env
from tests.test_retrain_cleanup import running as running, workspace as workspace
from tests.test_retrain_publication import queue as queue


def _slot(parent, record):
    ticket = record["isolation"]
    return parent / (".purge-" + ticket["token"]) / ticket["leaf"]


def _restart():
    scheduler.restore_retrains()


def test_file_put_in_quarantine_after_move_cannot_be_restored(queue, running, workspace, monkeypatch):
    _, target = workspace
    move = isolation._move
    backup = target.with_suffix(".backup")
    original = target.read_bytes()

    def replace_slot(path, slot, *fds):
        result = move(path, slot, *fds)
        slot.rename(backup)
        slot.write_bytes(b"not a model")
        return result

    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_move", replace_slot)
        _restart()
    for _ in range(3):
        _restart()
        assert not target.exists() and backup.read_bytes() == original
        record = queue.get(cleanup.NAMESPACE, running)
        assert _slot(target.parent, record).read_bytes() == b"not a model"


@pytest.mark.parametrize("phase", ["after_move", "before_unlink", "after_unlink"])
@pytest.mark.parametrize("entry", ["source", "fragment"])
def test_missing_quarantine_does_not_reopen_public_path(queue, running, workspace, monkeypatch, phase, entry):
    source, target = workspace
    victim = source if entry == "source" else target
    before = victim.read_bytes()
    move, discard = isolation._move, isolation._discard

    def interrupt_move(path, *args):
        info = move(path, *args)
        if path == victim and phase == "after_move":
            raise OSError("lost move acknowledgement")
        return info

    def interrupt_delete(slot, *args):
        if slot.parent.parent == victim.parent and phase == "before_unlink":
            raise PermissionError("in use")
        discard(slot, *args)
        if slot.parent.parent == victim.parent and phase == "after_unlink":
            raise OSError("lost delete acknowledgement")

    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_move", interrupt_move)
        fault.setattr(isolation, "_discard", interrupt_delete)
        _restart()
    record = queue.get(cleanup.NAMESPACE, running)
    slot = _slot(victim.parent, record)
    assert slot.exists() == (phase != "after_unlink")
    detached = slot.parent.rename(victim.parent / "temporarily-offline")
    victim.write_bytes(before)
    # 新 owner 恰好复用了旧簇号。不得在隔离凭据失联期间退回公开路径。
    record["source" if entry == "source" else "copy"] = cleanup._identity(victim.stat())
    queue.put(cleanup.NAMESPACE, running, record)
    for _ in range(2):
        _restart()
        assert queue.get(cleanup.NAMESPACE, running) == record
        assert victim.read_bytes() == before
    detached.rename(slot.parent)
    for _ in range(2):
        _restart()
        assert not slot.parent.exists()
        assert victim.read_bytes() == before
        assert queue.get(cleanup.NAMESPACE, running) is None


@pytest.mark.parametrize("when", ["move", "restart"])
def test_temporary_shared_isolation_retries_after_last_reader_releases(queue, running, workspace, monkeypatch, when):
    source, target = workspace
    other = target.with_suffix(".held")
    move = isolation._move
    original = target.read_bytes()

    def acquire_link(path, slot, *args):
        info = move(path, slot, *args)
        try:
            other.hardlink_to(slot)
        except OSError as exc:
            if exc.errno in (errno.ENOTSUP, errno.EPERM, errno.EOPNOTSUPP):
                pytest.skip("当前卷不支持硬链接")
            raise
        if when == "restart":
            raise OSError("interrupted")
        return info

    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_move", acquire_link)
        _restart()
    for _ in range(2):
        _restart()
        assert source.exists() and other.read_bytes() == original
        assert _slot(target.parent, queue.get(cleanup.NAMESPACE, running)).samefile(other)
    other.unlink()
    for _ in range(2):
        _restart()
        assert not target.exists() and not source.parent.exists()
        assert not list(target.parent.glob(".purge-*"))
        assert queue.get(cleanup.NAMESPACE, running) is None


def test_interrupted_directory_registration_leaves_no_orphan(queue, running, workspace, monkeypatch):
    source, target = workspace
    put = queue.put

    def fail_registration(namespace, key, value):
        if namespace == cleanup.NAMESPACE and value.get("isolation", {}).get("directory"):
            raise OSError("directory created, identity not recorded")
        put(namespace, key, value)

    with monkeypatch.context() as fault:
        fault.setattr(queue, "put", fail_registration)
        _restart()
    assert target.is_file() and source.is_file()
    slot = _slot(target.parent, queue.get(cleanup.NAMESPACE, running))
    assert slot.parent.is_dir() and not slot.exists()
    _restart()
    assert not slot.parent.exists() and not source.parent.exists() and not target.exists()


def test_before_move_can_recover_again_after_empty_folder_removal(queue, running, workspace, monkeypatch):
    source, target = workspace
    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_move", Mock(side_effect=PermissionError("busy")))
        _restart()
    slot = _slot(target.parent, queue.get(cleanup.NAMESPACE, running))
    remove = isolation._remove_empty

    def interrupt(*args):
        remove(*args)
        raise OSError("before resetting cleanup step")

    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_remove_empty", interrupt)
        _restart()
    assert not slot.parent.exists() and target.is_file()
    _restart()
    assert queue.get(cleanup.NAMESPACE, running) is None
    assert not target.exists() and not source.parent.exists()


def test_disposed_ticket_never_reclaims_reused_slot(queue, running, workspace, monkeypatch):
    _, target = workspace
    data = target.read_bytes()
    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_remove_empty", Mock(side_effect=PermissionError("in use")))
        _restart()
    record = queue.get(cleanup.NAMESPACE, running)
    slot = _slot(target.parent, record)
    assert not slot.exists()
    slot.write_bytes(data)
    record["isolation"]["inode"] = slot.stat().st_ino
    queue.put(cleanup.NAMESPACE, running, record)
    for _ in range(2):
        _restart()
        assert slot.read_bytes() == data and not target.exists()
        assert queue.get(cleanup.NAMESPACE, running) is None


def test_ticket_volume_is_checked_independently_of_reused_directory_numbers(tmp_path, monkeypatch):
    path = tmp_path / "model.tmp"
    path.write_bytes(b"owned")
    ticket = {}
    volume = Mock(return_value="volume-a")
    monkeypatch.setattr(isolation, "volume_id", volume)
    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_discard", Mock(side_effect=PermissionError("busy")))
        with pytest.raises(PermissionError):
            isolation.remove_verified(path, path.stat(), cleanup.file_signature(path)["sha256"], save=ticket.update)
    slot = _slot(tmp_path, {"isolation": ticket})
    volume.return_value = "volume-b"
    for _ in range(2):
        with pytest.raises(OSError):
            isolation.resume(path, ticket, ticket.update)
        assert slot.read_bytes() == b"owned"
    volume.return_value = "volume-a"
    ticket["device"] += 1
    assert isolation.resume(path, ticket, ticket.update)
    assert not slot.parent.exists()


def test_moving_a_symlink_into_isolation_never_follows_it(queue, running, workspace, monkeypatch):
    if os.name == "nt":
        pytest.skip("需要创建符号链接")
    _, target = workspace
    backup = target.with_suffix(".backup")
    original = target.read_bytes()
    move = isolation._move

    def replace_with_link(path, slot, *fds):
        path.rename(backup)
        try:
            path.symlink_to(backup)
        except OSError as exc:
            if exc.errno in (errno.ENOTSUP, errno.EPERM, errno.EOPNOTSUPP):
                pytest.skip("当前卷不支持符号链接")
            raise
        return move(path, slot, *fds)

    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_move", replace_with_link)
        _restart()
    for _ in range(2):
        _restart()
        slot = _slot(target.parent, queue.get(cleanup.NAMESPACE, running))
        assert slot.is_symlink() and not target.is_symlink()
        assert backup.read_bytes() == original
