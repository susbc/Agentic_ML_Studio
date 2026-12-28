"""本机后台任务的非阻塞文件锁，进程退出后由操作系统释放。"""

import os
from pathlib import Path


def try_file_lock(path: Path):
    # A per-attempt lock is released by the OS even on a crash. Unlike an
    # in-memory list of futures this also works across multiple local API workers.
    handle = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle
