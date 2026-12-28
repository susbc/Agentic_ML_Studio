"""未使用持久工作区时，复制失败和登记失败也只能撤回自己发布的对象。"""

import errno
import os
from pathlib import Path
from unittest.mock import Mock

import pytest

from backend.services import manual_training_results as files
from backend.storage import isolated_delete
from backend.storage.exclusive_rename import rename_noreplace


@pytest.fixture(params=["failed_copy", "register_link", "register_rename", "register_copy"])
def failed_publication(tmp_path, monkeypatch, request):
    target = tmp_path / "manual_training_candidate.joblib"
    stage = request.param
    unsupported = OSError(errno.ENOTSUP, "unsupported")
    if stage == "register_link":
        monkeypatch.setattr(files, "_rename_noreplace", lambda *_: pytest.skip("当前卷不支持硬链接"))
    else:
        monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=unsupported))
        if stage == "register_rename":
            monkeypatch.setattr(files, "_copy_exclusive", lambda *_: pytest.skip("当前卷不支持排他改名"))
        else:
            monkeypatch.setattr(files, "_rename_noreplace", Mock(side_effect=unsupported))

    if stage == "failed_copy":
        def fail_copy(reader, writer, **kwargs):
            writer.write(reader.read(8))
            raise OSError(errno.ENOSPC, "copy failed")

        monkeypatch.setattr(files.shutil, "copyfileobj", fail_copy)

    def publish():
        error = "copy failed" if stage == "failed_copy" else "registration failed"
        with pytest.raises(OSError, match=error):
            with files.publish_model(target, {"model": "candidate"}, before_replace=Mock()):
                raise OSError("registration failed")

    return target, publish


@pytest.mark.parametrize("identical", [True, False])
def test_replacement_at_rollback_move_is_preserved(failed_publication, monkeypatch, identical):
    target, publish = failed_publication
    move = isolated_delete._move
    replaced = []

    def replace_before_move(path, slot, *args, **kwargs):
        if path != target:
            return move(path, slot, *args, **kwargs)
        data = target.read_bytes() if identical else b"another process"
        other = target.with_suffix(".other")
        other.write_bytes(data)
        other.replace(target)
        replaced.append((target.lstat(), data, slot))
        return move(path, slot, *args, **kwargs)

    monkeypatch.setattr(isolated_delete, "_move", replace_before_move)
    publish()
    (owner, data, slot), = replaced
    # 支持排他还原时原名仍属于替换者。否则也必须完整保留被移走的文件。
    if not target.exists():
        probe = target.with_suffix(".probe")
        probe.write_bytes(b"probe")
        with pytest.raises(OSError) as exc:
            rename_noreplace(probe, probe.with_suffix(".renamed"))
        assert exc.value.errno in (errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL)
        assert slot.read_bytes() == data
    else:
        assert os.path.samestat(target.lstat(), owner)
        assert target.read_bytes() == data
        assert not slot.exists()


def test_rollback_discard_leaves_reused_name_alone(failed_publication, monkeypatch):
    target, publish = failed_publication
    discard = isolated_delete._discard
    reused = []

    def reuse_before_discard(slot, *args, **kwargs):
        if slot.parent.parent != target.parent:
            return discard(slot, *args, **kwargs)
        assert slot != target and slot.is_file()
        with target.open("xb") as stream:
            stream.write(b"new owner")
        reused.append((target.lstat(), slot))
        return discard(slot, *args, **kwargs)

    monkeypatch.setattr(isolated_delete, "_discard", reuse_before_discard)
    publish()
    (owner, slot), = reused
    assert not slot.exists()
    assert os.path.samestat(target.lstat(), owner)
    assert target.read_bytes() == b"new owner"


def test_rollback_restore_cannot_overwrite_second_replacement(failed_publication, monkeypatch):
    target, publish = failed_publication
    move = isolated_delete._move
    isolated = []

    def change_twice(path, slot, *args, **kwargs):
        if path != target:
            return move(path, slot, *args, **kwargs)
        other = target.with_suffix(".other")
        other.write_bytes(b"first owner")
        other.replace(target)
        result = move(path, slot, *args, **kwargs)
        with target.open("xb") as stream:
            stream.write(b"second owner")
        isolated.append(slot)
        return result

    monkeypatch.setattr(isolated_delete, "_move", change_twice)
    publish()
    slot, = isolated
    # 外层临时目录退出后，未能还原的文件也必须保留。
    assert slot.read_bytes() == b"first owner"
    assert target.read_bytes() == b"second owner"


def test_standalone_cleanup_preserves_replaced_source_and_other_files(tmp_path, monkeypatch):
    target = tmp_path / "manual_training_candidate.joblib"
    unsupported = OSError(errno.ENOTSUP, "unsupported")
    monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=unsupported))
    monkeypatch.setattr(files, "_rename_noreplace", Mock(side_effect=unsupported))
    with files.publish_model(target, {"model": "ours"}, before_replace=Mock()):
        source, = tmp_path.glob(".manual-*/model.tmp")
        backup = source.with_name("backup")
        backup.write_bytes(b"another task")
        new = source.with_name("incoming")
        new.write_bytes(source.read_bytes())
        other = new.stat()
        new.replace(source)
    assert os.path.samestat(source.stat(), other)
    assert backup.read_bytes() == b"another task" and target.is_file()
