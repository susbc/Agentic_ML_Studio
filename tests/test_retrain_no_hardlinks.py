"""不支持硬链接的模型目录也必须原子发布，且只能撤回自身写入的文件。"""

import errno
import multiprocessing
import os
from contextlib import contextmanager
from unittest.mock import patch

import joblib
import pytest

from backend.services.manual_training_results import file_signature, publish_model

pytestmark = pytest.mark.parametrize("fallback", ["exclusive_rename", "exclusive_copy"])


@contextmanager
def _no_links(fallback):
    with patch("os.link", side_effect=OSError(errno.EOPNOTSUPP, "hard links unavailable")):
        if fallback == "exclusive_copy":
            with patch(
                "backend.services.manual_training_results._rename_noreplace",
                side_effect=OSError(errno.EOPNOTSUPP, "exclusive rename unavailable"),
            ):
                yield
        else:
            yield


def _compete(target, version, ready, fallback):
    def checkpoint(_):
        # 所有进程均已完成序列化，再同时尝试创建目标。
        ready.wait(timeout=20)

    with _no_links(fallback):
        try:
            with publish_model(target, {"version": version}, before_replace=checkpoint) as signature:
                target.with_suffix(f".winner-{version}").write_text(signature["sha256"])
        except FileExistsError:
            return


def test_no_hardlinks_only_one_process_can_publish(tmp_path, fallback):
    target = tmp_path / "model.joblib"
    ctx = multiprocessing.get_context("spawn")
    ready = ctx.Barrier(3)
    workers = [ctx.Process(target=_compete, args=(target, i, ready, fallback)) for i in range(3)]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=30)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)
            worker.close()
    winner, = tmp_path.glob("model.winner-*")
    assert winner.read_text() == file_signature(target)["sha256"]
    assert winner == target.with_suffix(f".winner-{joblib.load(target)['version']}")


@pytest.mark.parametrize("existing", ["file", "dangling_link", "late_writer"])
def test_no_hardlinks_cannot_replace_an_occupied_name(tmp_path, existing, fallback):
    target = tmp_path / "model.joblib"
    if existing == "file":
        target.write_bytes(b"existing")
    elif existing == "dangling_link":
        target.symlink_to("missing")

    def checkpoint(_):
        if existing == "late_writer":
            target.write_bytes(b"existing")

    with _no_links(fallback), pytest.raises(FileExistsError):
        with publish_model(target, {"version": 1}, before_replace=checkpoint):
            pytest.fail("不得登记已被其他文件占用的路径")
    if existing == "dangling_link":
        assert target.is_symlink() and str(target.readlink()) == "missing"
        assert not (tmp_path / "missing").exists()
    else:
        assert target.read_bytes() == b"existing"


@pytest.mark.parametrize("change", ["none", "replace", "in_place", "same_size_and_mtime"])
def test_no_hardlinks_registration_failure_only_removes_owned_file(tmp_path, change, fallback):
    target = tmp_path / "model.joblib"
    expected = b"replacement"
    with _no_links(fallback), pytest.raises(RuntimeError, match="registration failed"):
        with publish_model(target, {"version": 1}, before_replace=lambda _: None):
            if change == "replace":
                other = tmp_path / "other"
                other.write_bytes(expected)
                other.replace(target)
            elif change == "in_place":
                target.write_bytes(expected)
            elif change == "same_size_and_mtime":
                original = target.stat()
                expected = b"x" * original.st_size
                # 截断至零可能导致 FAT 系列文件系统重新分配文件编号。
                with target.open("r+b") as stream:
                    stream.write(expected)
                os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
                current = target.stat()
                assert os.path.samestat(original, current)
                assert (current.st_size, current.st_mtime_ns) == (original.st_size, original.st_mtime_ns)
            raise RuntimeError("registration failed")
    if change == "none":
        assert not target.exists()
    else:
        assert target.read_bytes() == expected
