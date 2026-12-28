"""在同一文件系统内原子移动文件，目标名称已被占用时绝不替换。"""

import ctypes
import errno
import os
import sys
from pathlib import Path


def rename_noreplace(
    source: Path, destination: Path, *, src_dir_fd: int | None = None, dst_dir_fd: int | None = None,
) -> None:
    anchored = src_dir_fd is not None or dst_dir_fd is not None
    if anchored and (src_dir_fd is None or dst_dir_fd is None or os.name == "nt"
                     or source.name != str(source) or destination.name != str(destination)):
        raise ValueError("相对改名需要两个目录句柄和独立文件名")
    if os.name == "nt":
        # Windows 的 rename 不替换已有目标。POSIX 的普通 rename 会覆盖，不能用作回退。
        os.rename(source, destination)
        return

    src, dst = os.fsencode(source), os.fsencode(destination)
    if b"\0" in src or b"\0" in dst:
        raise ValueError("文件路径不能包含空字符")
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin" and not anchored and hasattr(libc, "renamex_np"):
        rename = libc.renamex_np
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(src, dst, 0x4)  # RENAME_EXCL
    elif ((sys.platform == "linux" and hasattr(libc, "renameat2"))
          or (sys.platform == "darwin" and anchored and hasattr(libc, "renameatx_np"))):
        darwin = sys.platform == "darwin"
        rename = libc.renameatx_np if darwin else libc.renameat2
        rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        at_fdcwd = -100
        result = rename(src_dir_fd if anchored else at_fdcwd, src, dst_dir_fd if anchored else at_fdcwd,
                        dst, 0x4 if darwin else 1)  # RENAME_EXCL / RENAME_NOREPLACE
    else:
        raise OSError(errno.ENOTSUP, "系统不支持排他重命名", destination)
    if result != 0:
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), destination)
