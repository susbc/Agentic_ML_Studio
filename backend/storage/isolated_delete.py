"""先把可能被替换的名称移出，再核实移到私有目录的实物。绝不 unlink 原名。"""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import re
import stat
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

from backend.storage.exclusive_rename import rename_noreplace
from backend.storage.volume_identity import volume_id

logger = logging.getLogger(__name__)
_UNSUPPORTED = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS, errno.EINVAL}


class RetainedConflict(OSError):
    """已记录冲突位置，等待人工核实。重复扫描不再尝试还原或删除。"""


def _entry(path: Path, parent_fd: int | None) -> os.stat_result:
    return os.stat(path if parent_fd is None else path.name, dir_fd=parent_fd, follow_symlinks=False)


def _directory(stack: ExitStack, path: Path, identity: os.stat_result, parent_fd=None) -> int | None:
    if not stat.S_ISDIR(identity.st_mode):
        raise NotADirectoryError(path)
    if os.name == "nt":
        return None
    fd = os.open(path if parent_fd is None else path.name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                 dir_fd=parent_fd)
    stack.callback(os.close, fd)
    if not os.path.samestat(identity, os.fstat(fd)):
        raise OSError("清理目录已被替换")
    return fd


def _private_directory(stack, box, folder, parent_fd):
    if os.name != "nt" and (folder.st_uid != os.geteuid() or folder.st_mode & 0o022):
        raise PermissionError("隔离目录允许其他用户写入，暂停清理")
    return _directory(stack, box, folder, parent_fd)


def _remove_empty(box, folder, parent_fd):
    # 绝不递归清理。目录被换走或混入其他文件时保留现场。
    try:
        if os.path.samestat(folder, _entry(box, parent_fd)):
            os.rmdir(box if parent_fd is None else box.name, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.EEXIST):
            raise


def _exclusive(src, dst, src_fd, dst_fd):
    if src_fd is None:
        rename_noreplace(src, dst)
    else:
        rename_noreplace(Path(src.name), Path(dst.name), src_dir_fd=src_fd, dst_dir_fd=dst_fd)


def _move(path: Path, slot: Path, parent_fd, box_fd) -> os.stat_result:
    try:
        _exclusive(path, slot, parent_fd, box_fd)
    except OSError as exc:
        if exc.errno not in _UNSUPPORTED or box_fd is None:
            raise
        # exFAT 不支持排他改名。仅在本次独占创建的私有目录内使用全新随机名。
        # 恢复时不再向此目录搬入文件，也不能用普通改名还原到共享目录。
        if os.listdir(box_fd):
            raise FileExistsError(slot)
        os.rename(path.name, slot.name, src_dir_fd=parent_fd, dst_dir_fd=box_fd)
    # 还原的依据必须来自本次移动，后续在隔离区发现的陌生文件没有还原授权。
    return _entry(slot, box_fd)


def _discard(slot: Path, box_fd, verified: os.stat_result) -> None:
    current = _entry(slot, box_fd)
    if not _same(verified, current):
        raise OSError("隔离文件已被替换")
    os.unlink(slot if box_fd is None else slot.name, dir_fd=box_fd)


def _same(a, b):
    return (stat.S_ISREG(b.st_mode) and os.path.samestat(a, b) and a.st_size == b.st_size
            and a.st_nlink == b.st_nlink and a.st_mtime_ns == b.st_mtime_ns and a.st_ctime_ns == b.st_ctime_ns)


def _matches(slot, box_fd, info, ticket):
    # 改名本身会改变 ctime，比较改名前的身份、链接数和完整内容，再检查读取期间的版本。
    # 正式模型在终态后可被用户删除，此时原临时源只剩自身这一个链接。
    detached = ticket.get("linked_source") is True and ticket["links"] == 2 and info.st_nlink == 1
    if (not stat.S_ISREG(info.st_mode) or info.st_ino != ticket["inode"]
            or info.st_size != ticket["size"] or (info.st_nlink != ticket["links"] and not detached)):
        return False
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(slot if box_fd is None else slot.name, flags, dir_fd=box_fd)
    with os.fdopen(fd, "rb") as reader:
        return (_same(info, os.fstat(fd)) and hashlib.file_digest(reader, "sha256").hexdigest() == ticket["sha256"]
                and _same(info, os.fstat(fd)))


def _check_parent(path, parent, ticket):
    volume = ticket.get("volume")
    if (parent.st_ino != ticket["parent"] or not os.path.samestat(parent, path.parent.lstat())
            or (volume and volume_id(path.parent) != volume)
            or (not volume and ticket.get("device", parent.st_dev) != parent.st_dev)):
        raise OSError("原清理目录或存储卷不可用")


def _finish(path, slot, parent_fd, box_fd, ticket, save, *, moved_info=None):
    """只处理已经移入的实物。恢复进程没有本次移动的快照，不能主动还原异物。"""
    if ticket.get("conflict"):
        raise RetainedConflict(slot)
    ticket = dict(ticket, moved=True)
    save(ticket)
    info = _entry(slot, box_fd)
    if info.st_ino == ticket["inode"] and stat.S_ISREG(info.st_mode) and info.st_nlink > ticket["links"]:
        # 临时增加的硬链接只表示正在共享，释放后仍可核验原实物。
        raise BlockingIOError("隔离文件暂时被共享")
    if not _matches(slot, box_fd, info, ticket):
        save(dict(ticket, conflict=True))
        try:
            if (moved_info is None or not _same(moved_info, info)
                    or not _same(info, _entry(slot, box_fd))):
                raise OSError("无法核实隔离文件的来源")
            _exclusive(slot, path, box_fd, parent_fd)
        except OSError:
            logger.warning("无法排他还原，已保留隔离文件 original=%s isolated=%s", path, slot)
            raise
    else:
        _discard(slot, box_fd, info)
    # 先确认处置，再清空目录。即使目录内的文件号随后复用，也不能再次删除或还原。
    save(dict(ticket, disposed=True))


def remove_verified(path: Path, verified: os.stat_result, digest: str, *, save=None,
                    linked_source: bool = False) -> None:
    """持久化创建意图、目录身份、移动和处置进度。未绑定任务时只做本次同步回滚。"""
    if not verified.st_ino or not stat.S_ISREG(verified.st_mode):
        raise OSError("无法核实文件身份")
    parent = path.parent.lstat()
    token = uuid4().hex
    box = path.parent / (".purge-" + token)
    slot = box / uuid4().hex
    checkpoint = save or (lambda _: None)
    ticket = dict(token=token, leaf=slot.name, directory=None, parent=parent.st_ino,
                  inode=verified.st_ino, size=verified.st_size, links=verified.st_nlink, sha256=digest,
                  linked_source=linked_source, device=parent.st_dev, volume=volume_id(path.parent),
                  version=2)
    with ExitStack() as stack:
        parent_fd = _directory(stack, path.parent, parent)
        if parent_fd is not None:
            # 保持原文件打开，防止核验后删除重建时复用同一个 inode。
            pin = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent_fd)
            stack.callback(os.close, pin)
            if not _same(verified, os.fstat(pin)):
                raise OSError("待清理文件已被替换")
        checkpoint(ticket)
        os.mkdir(box if parent_fd is None else box.name, 0o700, dir_fd=parent_fd)
        folder = _entry(box, parent_fd)
        complete = False
        try:
            box_fd = _private_directory(stack, box, folder, parent_fd)
            if (folder.st_dev != parent.st_dev or parent.st_dev != verified.st_dev
                    or not folder.st_ino or not parent.st_ino):
                raise OSError("隔离目录不在原卷")
            ticket = dict(ticket, directory=folder.st_ino)
            checkpoint(ticket)
            _check_parent(path, parent, ticket)
            if not _same(verified, _entry(path, parent_fd)):
                raise OSError("待清理文件已被替换")
            moved = _move(path, slot, parent_fd, box_fd)
            _finish(path, slot, parent_fd, box_fd, ticket, checkpoint, moved_info=moved)
            complete = True
        finally:
            # 进程异常或持久化失败时留下目录，区分暂时失联和已经处置。
            if complete or save is None:
                _remove_empty(box, folder, parent_fd)


def _validate(ticket):
    version = ticket.get("version", 1)
    directory = ticket.get("directory")
    if (version not in (1, 2)
            or not all(isinstance(ticket.get(k), str) and re.fullmatch("[0-9a-f]{32}", ticket[k])
                       for k in ("token", "leaf"))
            or not all(type(ticket.get(k)) is int and ticket[k] > 0 for k in ("inode", "size", "links", "parent"))
            or not all(isinstance(ticket.get(k, False), bool)
                       for k in ("moved", "conflict", "disposed", "linked_source", "retry"))
            or ticket.get("retry") and ticket.get("moved")
            or (ticket.get("disposed") or ticket.get("conflict")) and not ticket.get("moved")
            or not isinstance(ticket.get("sha256"), str) or not re.fullmatch("[0-9a-f]{64}", ticket["sha256"])
            or (version == 2 and (type(ticket.get("device")) is not int
                                  or "volume" not in ticket or "directory" not in ticket))
            or not ((version == 2 and directory is None and not ticket.get("moved"))
                    or (type(directory) is int and directory > 0))):
        raise ValueError("隔离文件凭据无效")


def _original_changed(path, parent_fd, ticket):
    # 移动前中断，只有原件仍在才允许上层重新核验。仅凭随机标记不能认领新文件。
    info = _entry(path, parent_fd)
    if not stat.S_ISREG(info.st_mode) or info.st_ino != ticket["inode"] or info.st_size != ticket["size"]:
        return True
    if info.st_nlink != ticket["links"] and not (
            ticket.get("linked_source") and ticket["links"] == 2 and info.st_nlink == 1):
        raise BlockingIOError("原文件链接数已改变")
    return not _matches(path, parent_fd, info, ticket)


def resume(path: Path, ticket: dict, save) -> bool:
    """返回 False 表示未移走的原件仍需上层核验。确认移出后不再处理原名。"""
    _validate(ticket)
    box = path.parent / (".purge-" + ticket["token"])
    slot = box / ticket["leaf"]
    parent = path.parent.lstat()
    _check_parent(path, parent, ticket)
    with ExitStack() as stack:
        parent_fd = _directory(stack, path.parent, parent)
        try:
            folder = _entry(box, parent_fd)
        except FileNotFoundError:
            if ticket.get("disposed") or ticket.get("version", 1) == 1 and ticket.get("moved"):
                return True
            if ticket["directory"] is None or ticket.get("retry") or ticket.get("version", 1) == 1:
                return _original_changed(path, parent_fd, ticket)
            # 新凭据只有在写入 disposed 后才会移除已登记的目录。
            raise OSError("隔离目录暂不可见，保留凭据") from None
        if folder.st_dev != parent.st_dev or ticket["directory"] not in (None, folder.st_ino):
            raise OSError("隔离目录已改变")
        box_fd = _private_directory(stack, box, folder, parent_fd)
        if ticket.get("disposed"):
            _remove_empty(box, folder, parent_fd)
            return True
        try:
            _entry(slot, box_fd)
        except FileNotFoundError:
            # 删除完成至写回处置结果之间强退，原目录还在且槽已空。
            done = ticket.get("moved", False) or _original_changed(path, parent_fd, ticket)
            if done:
                save(dict(ticket, moved=True, disposed=True, retry=False, conflict=False, directory=folder.st_ino))
            else:
                # 若移除空目录后、上层撤销本次凭据前退出，下次仍可重新核验原件。
                save(dict(ticket, retry=True))
            _remove_empty(box, folder, parent_fd)
            return done
        if ticket["directory"] is None or ticket.get("retry"):
            raise OSError("尚未登记的目录中出现文件")
        _finish(path, slot, parent_fd, box_fd, ticket, save)
        _remove_empty(box, folder, parent_fd)
        return True
