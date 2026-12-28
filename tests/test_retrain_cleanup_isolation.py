"""外部进程绕过模型锁，在最后一次核验和实际文件操作之间换入新文件。"""

import errno
import os
import subprocess
import sys
from unittest.mock import Mock

import pytest

from backend import scheduler
from backend.api import training
from backend.services import mlops_retrains as retrains
from backend.services import retrain_cleanup as cleanup
from backend.storage import isolated_delete as isolation
from tests.test_auto_retrain import retrain_env as retrain_env
from tests.test_mlops_publish_recovery import CRASH, _run_until_crash
from tests.test_retrain_cleanup import running as running, workspace as workspace
from tests.test_retrain_publication import JOB, MODEL, queue as queue


def _replace(path, data):
    replacement = path.with_suffix(".incoming")
    replacement.write_bytes(data)
    owner = replacement.lstat()
    # 独立进程既没有模型执行锁，也不会遵守服务的工作区约定。
    subprocess.run([sys.executable, "-c", "import os,sys; os.replace(*sys.argv[1:])", replacement, path],
                   check=True, timeout=10)
    return owner


def _assert_retained(path, slot, owner, data):
    preserved = path if path.exists() else slot
    assert os.path.samestat(owner, preserved.lstat())
    assert preserved.read_bytes() == data
    if preserved == slot:
        # 卷不支持排他还原时只能保留实物，不能用普通 rename 覆盖公共名称。
        probe = path.with_suffix(".probe")
        probe.write_bytes(b"probe")
        with pytest.raises(OSError) as failure:
            isolation.rename_noreplace(probe, probe.with_suffix(".renamed"))
        assert failure.value.errno in isolation._UNSUPPORTED


@pytest.mark.parametrize("entry", ["source", "fragment"])
@pytest.mark.parametrize("change", ["identical", "different", "in_place"])
def test_external_swap_at_final_move_is_not_deleted(queue, running, workspace, monkeypatch, entry, change):
    source, target = workspace
    victim = source if entry == "source" else target
    before = victim.read_bytes()
    data = before if change == "identical" else before[:-1] + bytes([before[-1] ^ 1])
    move = isolation._move
    captured = []

    def race(path, slot, *args):
        if path == victim:
            if change == "in_place":
                owner = victim.stat()
                with victim.open("r+b") as f:
                    f.write(data)
                os.utime(victim, ns=(owner.st_atime_ns, owner.st_mtime_ns))
            else:
                owner = _replace(path, data)
            captured.append((slot, owner))
        return move(path, slot, *args)

    monkeypatch.setattr(isolation, "_move", race)
    for _ in range(3):
        scheduler.restore_retrains()
    (slot, owner), = captured
    _assert_retained(victim, slot, owner, data)
    assert queue.get("mlops_retrains", running)["status"] == "interrupted"


@pytest.mark.parametrize("entry", ["source", "fragment"])
def test_final_unlink_can_only_affect_isolated_object(queue, running, workspace, monkeypatch, entry):
    source, target = workspace
    victim = source if entry == "source" else target
    unlink = os.unlink
    held = []

    def replace_before_syscall(name, *args, **kwargs):
        if not victim.exists() and not held:
            if os.name != "nt":
                assert kwargs["dir_fd"] is not None
            assert name != victim and name != victim.name
            held.append(_replace(victim, b"new owner"))
        return unlink(name, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(os, "unlink", replace_before_syscall)
        scheduler.restore_retrains()
    (owner,) = held
    for _ in range(3):
        scheduler.restore_retrains()
        assert victim.read_bytes() == b"new owner" and os.path.samestat(victim.stat(), owner)
        assert queue.get(cleanup.NAMESPACE, running) is None
        assert not list(target.parent.rglob(".purge-*"))


@pytest.mark.parametrize("exclusive", [True, False])
def test_conflicting_restore_never_clobbers_a_later_owner(queue, running, workspace, monkeypatch, exclusive):
    source, target = workspace
    move = isolation._move
    held = []
    if not exclusive:
        if os.name == "nt":
            pytest.skip("Windows 使用系统排他改名")
        monkeypatch.setattr(isolation, "rename_noreplace", Mock(side_effect=OSError(errno.ENOTSUP, "unsupported")))

    def race(path, slot, *args):
        if path != target:
            return move(path, slot, *args)
        owner = _replace(target, b"other model")
        move(path, slot, *args)
        held.append((owner, slot, _replace(target, b"latest model")))

    monkeypatch.setattr(isolation, "_move", race)
    for _ in range(3):
        scheduler.restore_retrains()
        (first, slot, second), = held
        assert os.path.samestat(slot.stat(), first) and slot.read_bytes() == b"other model"
        assert os.path.samestat(target.stat(), second) and target.read_bytes() == b"latest model"
        assert queue.get(cleanup.NAMESPACE, running)["isolation"]["conflict"]
    # 之后移走公开文件，也不能把隔离目录内被改换的文件擅自发布到原名。
    target.rename(target.with_suffix(".saved"))
    _replace(slot, b"untrusted")
    for _ in range(2):
        scheduler.restore_retrains()
        assert not target.exists() and slot.read_bytes() == b"untrusted"


def _exit_cleanup(root, victim, stage):
    assert training.PROJECT_ROOT == root and retrains.runtime_state.root == root / "state"
    move, discard = isolation._move, isolation._discard

    def move_then_exit(path, slot, *args):
        if path == victim and stage == "before_move":
            os._exit(CRASH)
        move(path, slot, *args)
        if path == victim and stage == "after_move":
            os._exit(CRASH)

    def discard_then_exit(slot, *args):
        if not victim.exists() and stage == "before_delete":
            os._exit(CRASH)
        discard(slot, *args)
        if not victim.exists() and stage == "after_delete":
            os._exit(CRASH)

    isolation._move, isolation._discard = move_then_exit, discard_then_exit
    scheduler.restore_retrains()
    raise AssertionError("没有到达清理断点")


@pytest.mark.parametrize("entry", ["source", "fragment"])
@pytest.mark.parametrize("stage", ["before_move", "after_move", "before_delete", "after_delete"])
def test_crash_recovery_does_not_replay_a_public_name(queue, running, workspace, monkeypatch, entry, stage):
    source, target = workspace
    victim = source if entry == "source" else target
    data = victim.read_bytes()
    root = training.PROJECT_ROOT
    for key, value in {
        "ML_ARTIFACT_ROOT": root, "ML_RUNTIME_STATE_DIR": queue.root,
        "DATABASE_CONNECTIONS_PATH": root / "connections.json",
        "FEISHU_WEBHOOK": "", "ALERT_EMAIL": "", "UPDATE_CHECK_ENABLED": "false",
    }.items():
        monkeypatch.setenv(key, str(value))
    _run_until_crash(_exit_cleanup, root, victim, stage)
    record = queue.get(cleanup.NAMESPACE, running)
    ticket = record["isolation"]
    slot = victim.parent / (".purge-" + ticket["token"]) / ticket["leaf"]
    assert ticket["kind"] == entry
    assert victim.exists() == (stage == "before_move")
    assert slot.exists() == (stage in ("after_move", "before_delete"))
    if stage != "before_move":
        # 模拟重启时文件号已复用，且新文件内容恰好相同。
        victim.write_bytes(data)
        record["source" if entry == "source" else "copy"] = cleanup._identity(victim.stat())
        queue.put(cleanup.NAMESPACE, running, record)
    for _ in range(3):
        scheduler.restore_retrains()
        assert not slot.parent.exists()
        assert queue.get(cleanup.NAMESPACE, running) is None
        assert queue.get("mlops_retrains", running)["status"] == "interrupted"
        if stage == "before_move":
            assert not victim.exists()
        else:
            assert victim.read_bytes() == data


def test_rollback_crash_can_reclaim_its_isolated_candidate(queue, running, monkeypatch):
    target, _ = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    move = isolation._move
    held = []

    def lost_ack(path, slot, *args):
        move(path, slot, *args)
        held.append(slot)
        raise OSError("lost acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(isolation, "_move", lost_ack)
        with pytest.raises(RuntimeError, match="registration failed"):
            with training.publish_model(target, {"model": "ours"}, before_replace=lambda _: None, workspace=work):
                raise RuntimeError("registration failed")
    (slot,) = held
    assert slot.is_file() and not target.exists()
    target.write_bytes(b"unrelated")
    for _ in range(3):
        scheduler.restore_retrains()
        assert not slot.parent.exists()
        assert target.read_bytes() == b"unrelated"
        assert queue.get(cleanup.NAMESPACE, running) is None


@pytest.mark.parametrize("when", ["move", "restart"])
def test_last_hardlink_can_disappear_during_source_isolation(queue, running, monkeypatch, when):
    target, _ = training._manual_artifact_path(JOB)
    work = cleanup.PublicationWorkspace(queue, running, JOB, MODEL)
    source = work.serialize(target, {"model": "ours"})
    try:
        target.hardlink_to(source)
    except OSError as exc:
        if exc.errno in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP):
            pytest.skip("当前卷不支持硬链接")
        raise
    move = isolation._move

    def delete_published_name(path, slot, *args):
        assert path == source and target.samefile(source)
        if when == "move":
            target.unlink()
        move(path, slot, *args)
        if when == "restart":
            target.unlink()
            raise PermissionError("interrupted")

    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_move", delete_published_name)
        scheduler.restore_retrains()
    assert not target.exists()
    for _ in range(3):
        scheduler.restore_retrains()
        assert not target.exists() and not source.parent.exists()
        assert queue.get(cleanup.NAMESPACE, running) is None


@pytest.mark.parametrize("change", ["file", "directory", "invalid_ticket"])
def test_replaced_isolation_is_not_authorized_by_old_ticket(queue, running, workspace, monkeypatch, change):
    source, target = workspace
    held = []

    def stop_before_unlink(slot, *args):
        held.append(slot)
        raise PermissionError("in use")

    with monkeypatch.context() as fault:
        fault.setattr(isolation, "_discard", stop_before_unlink)
        scheduler.restore_retrains()
    (slot,) = held
    assert source.is_file() and not target.exists()
    if change == "directory":
        folder = slot.parent
        folder.rename(folder.with_name("moved"))
        folder.mkdir(mode=0o700)
        slot.write_bytes(b"other file")
    elif change == "file":
        _replace(slot, slot.read_bytes())
    else:
        record = queue.get(cleanup.NAMESPACE, running)
        record["isolation"]["leaf"] = "../model.tmp"
        queue.put(cleanup.NAMESPACE, running, record)
    before = slot.read_bytes()
    for _ in range(3):
        scheduler.restore_retrains()
        assert not target.exists() and slot.read_bytes() == before
        assert queue.get(cleanup.NAMESPACE, running)


@pytest.mark.skipif(os.name == "nt", reason="POSIX 目录句柄")
def test_directory_handle_blocks_redirection_at_unlink(queue, running, workspace, monkeypatch):
    source, target = workspace
    discard = isolation._discard
    foreign = []

    def replace_private_directory(slot, *args):
        if not foreign:
            box = slot.parent
            box.rename(box.with_name("previous"))
            box.mkdir(mode=0o700)
            slot.write_bytes(b"foreign")
            foreign.append(slot)
        discard(slot, *args)

    monkeypatch.setattr(isolation, "_discard", replace_private_directory)
    for _ in range(2):
        scheduler.restore_retrains()
    (slot,) = foreign
    assert slot.read_bytes() == b"foreign"
    assert not source.parent.exists() and not target.exists()
