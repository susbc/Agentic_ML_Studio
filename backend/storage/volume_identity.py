"""读取持久卷标识。设备号可能在重新挂载时改变，也可能被另一块盘复用。"""

import ctypes
import os
import re
import stat
import struct
import sys
from pathlib import Path
from uuid import UUID

_BY_UUID = Path("/dev/disk/by-uuid")


def _darwin(directory: Path) -> str | None:
    # getattrlist 的 attrlist 结构包含 5 组位图，只请求 ATTR_VOL_INFO | ATTR_VOL_UUID。
    query = ctypes.CDLL(None).getattrlist
    query.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint]
    query.restype = ctypes.c_int
    attrs = struct.pack("=HHIIIII", 5, 0, 0, 0x80000000 | 0x00040000, 0, 0, 0)
    result = ctypes.create_string_buffer(20)  # uint32 长度和 16 字节 UUID
    if query(os.fsencode(directory), attrs, result, len(result), 0) != 0:
        return None
    length, raw = struct.unpack("=I16s", result.raw)
    value = UUID(bytes=raw)
    return f"darwin:{value.hex}" if length == len(result) and value.int else None


def _windows(directory: Path) -> str | None:
    kernel = ctypes.WinDLL("kernel32")
    root = ctypes.create_unicode_buffer(32768)
    name = ctypes.create_unicode_buffer(64)
    for query, source, output in (
        (kernel.GetVolumePathNameW, str(directory), root),
        (kernel.GetVolumeNameForVolumeMountPointW, root, name),
    ):
        query.argtypes = [ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint32]
        query.restype = ctypes.c_int
        if not query(source, output, len(output)):
            return None
    value = UUID(name.value.removeprefix("\\\\?\\Volume{").removesuffix("}\\"))
    return f"windows:{value.hex}" if value.int else None


def _linux(device: int) -> str | None:
    # 仅使用本地块设备的文件系统 UUID。容器、网络卷可能没有 by-uuid 映射。
    if os.major(device) == 0:
        return None
    for link in _BY_UUID.iterdir():
        try:
            info = link.stat()
        except FileNotFoundError:
            continue
        if stat.S_ISBLK(info.st_mode) and info.st_rdev == device:
            value = link.name.lower()
            if re.fullmatch(r"[a-f0-9-]{8,36}", value) and int(value.replace("-", ""), 16):
                return f"linux:{value}"
    return None


def volume_id(directory: Path) -> str | None:
    """无法确认卷身份时返回 None。不能仅凭卷标识认定文件归属。"""
    try:
        info = directory.stat()
        if not stat.S_ISDIR(info.st_mode):
            return None
        if sys.platform == "darwin":
            return _darwin(directory)
        if sys.platform == "win32":
            return _windows(directory.absolute())
        if sys.platform == "linux":
            return _linux(info.st_dev)
    except (AttributeError, OSError, ValueError):
        return None
    return None
