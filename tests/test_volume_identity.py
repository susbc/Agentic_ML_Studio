"""重新挂载后需识别原卷，不能信任复用的设备号。"""

import os
import stat
import struct
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from backend.storage import volume_identity as volumes

VOL = UUID("b511a517-0a1f-4beb-88de-a19dccbd788d")


def test_directory_must_exist_and_be_a_directory(tmp_path):
    path = tmp_path / "candidate"
    assert volumes.volume_id(path) is None
    path.touch()
    assert volumes.volume_id(path) is None


def test_darwin_looks_up_volume_again_on_each_mount(tmp_path, monkeypatch):
    monkeypatch.setattr(volumes, "sys", SimpleNamespace(platform="darwin"))
    directory = tmp_path / "模型"
    directory.mkdir()
    mounts = iter([VOL, UUID(int=1), VOL])

    def query(path, attrs, result, length, flags):
        assert path == os.fsencode(directory) and length == 20 and flags == 0
        assert struct.unpack("=HHIIIII", attrs) == (5, 0, 0, 0x80040000, 0, 0, 0)
        result.raw = struct.pack("=I16s", length, next(mounts).bytes)
        return 0

    libc = SimpleNamespace(getattrlist=Mock(side_effect=query))
    monkeypatch.setattr(volumes.ctypes, "CDLL", Mock(return_value=libc))
    original, other, returned = (volumes.volume_id(directory) for _ in range(3))
    assert original == returned == f"darwin:{VOL.hex}"
    assert other and other != original


@pytest.mark.parametrize("failure", ["unsupported", "short", "zero"])
def test_darwin_rejects_invalid_volume_info(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(volumes, "sys", SimpleNamespace(platform="darwin"))

    def query(path, attrs, result, length, flags):
        result.raw = struct.pack("=I16s", 4 if failure == "short" else length,
                                 bytes(16) if failure == "zero" else VOL.bytes)
        return -1 if failure == "unsupported" else 0

    libc = SimpleNamespace(getattrlist=Mock(side_effect=query))
    monkeypatch.setattr(volumes.ctypes, "CDLL", Mock(return_value=libc))
    assert volumes.volume_id(tmp_path) is None


@pytest.mark.parametrize("available", [True, False])
def test_windows_resolves_mounted_directory_before_looking_up_guid(tmp_path, monkeypatch, available):
    monkeypatch.setattr(volumes, "sys", SimpleNamespace(platform="win32"))

    def root(path, output, length):
        assert path == str(tmp_path.absolute())
        output.value = "C:\\models\\"
        return 1

    def guid(path, output, length):
        assert path.value == "C:\\models\\"
        output.value = "\\\\?\\Volume{" + str(VOL) + "}\\"
        return int(available)

    dll = SimpleNamespace(
        GetVolumePathNameW=Mock(side_effect=root), GetVolumeNameForVolumeMountPointW=Mock(side_effect=guid),
    )
    monkeypatch.setattr(volumes.ctypes, "WinDLL", Mock(return_value=dll), raising=False)
    assert volumes.volume_id(tmp_path) == (f"windows:{VOL.hex}" if available else None)


def test_linux_uses_only_block_device_uuid_and_tracks_remounts(monkeypatch):
    monkeypatch.setattr(volumes, "sys", SimpleNamespace(platform="linux"))
    monkeypatch.setattr(volumes, "os", SimpleNamespace(major=lambda dev: dev // 256))
    directory = Mock()
    directory.stat.return_value = SimpleNamespace(st_mode=stat.S_IFDIR, st_dev=2049)
    ordinary, disk = Mock(), Mock()
    ordinary.name, disk.name = "DEAD-BEEF", "CAFE-1234"
    ordinary.stat.return_value = SimpleNamespace(st_mode=stat.S_IFREG, st_rdev=2049)
    disk.stat.return_value = SimpleNamespace(st_mode=stat.S_IFBLK, st_rdev=2049)
    monkeypatch.setattr(volumes, "_BY_UUID", SimpleNamespace(iterdir=lambda: [ordinary, disk]))
    assert volumes.volume_id(directory) == "linux:cafe-1234"
    directory.stat.return_value.st_dev = 2051
    assert volumes.volume_id(directory) is None
    disk.stat.return_value.st_rdev = 2051
    assert volumes.volume_id(directory) == "linux:cafe-1234"
    directory.stat.return_value.st_dev = disk.stat.return_value.st_rdev = 2
    assert volumes.volume_id(directory) is None
