"""Small JSON reports and integrity checks for manual training files."""

import errno
import hashlib
import io
import json
import os
import shutil
import stat
import tempfile
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, Callable, Iterator

import joblib

from backend.storage.exclusive_rename import rename_noreplace as _rename_noreplace
from backend.storage.isolated_delete import remove_verified

if TYPE_CHECKING:
    from backend.services.retrain_cleanup import PublicationWorkspace


_UNSUPPORTED = {errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS}
_LINK_UNAVAILABLE = _UNSUPPORTED | {errno.EPERM, errno.EACCES, errno.EXDEV, errno.EMLINK}
_PENDING_HEADER = b"\x00"
_COPY_CHUNK = 1024 * 1024


def _stream_signature(stream: BinaryIO, info: os.stat_result) -> dict[str, Any]:
    return {
        "size": info.st_size,
        "mtime_ns": info.st_mtime_ns,
        "ctime_ns": info.st_ctime_ns,
        "sha256": hashlib.file_digest(stream, "sha256").hexdigest(),
    }


def file_signature(path: Path) -> dict[str, Any]:
    """Record a digest at publication, without loading the model into memory."""
    with path.open("rb") as stream:
        info = os.fstat(stream.fileno())
        if not info.st_size:
            raise OSError("训练文件为空")
        return _stream_signature(stream, info)


def file_status(path: Path, signature: dict[str, Any] | None, *, legacy_size: int | None = None) -> str:
    """Fast stat for unchanged files. Recheck bytes after replacement, even at equal size."""
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or not info.st_size:
            return "damaged"
        size = (signature or {}).get("size", legacy_size)
        if size is not None and info.st_size != size:
            return "damaged"
        if not signature or not signature.get("sha256"):
            return "unknown"
        if info.st_mtime_ns != signature.get("mtime_ns") or info.st_ctime_ns != signature.get("ctime_ns"):
            if file_signature(path)["sha256"] != signature["sha256"]:
                return "damaged"
        return "available"
    except FileNotFoundError:
        return "missing"
    except OSError:
        return "unknown"


def write_report(path: Path, result: dict[str, Any]) -> dict[str, Any]:
    """Publish a JSON response alongside the full result before committing job metadata."""
    report = {key: value for key, value in result.items() if key != "_artifact"}
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".report-") as directory:
        temporary = Path(directory) / "report.json"
        with temporary.open("w", encoding="utf-8") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
        return file_signature(path)


def incomplete_stream(stream: BinaryIO) -> bool:
    """检查注册表实际要读取的句柄，避免检查与反序列化之间换成另一个文件。"""
    header = stream.read(1)
    stream.seek(0)
    return header in (b"", _PENDING_HEADER)


def incomplete_candidate(path: Path) -> bool:
    """首字节尚未提交的文件不得进入 joblib.load 或模型列表。"""
    with path.open("rb") as stream:
        return incomplete_stream(stream)


def same_version(before: os.stat_result, after: os.stat_result) -> bool:
    return (
        stat.S_ISREG(after.st_mode) and os.path.samestat(before, after)
        and before.st_size == after.st_size and before.st_ctime_ns == after.st_ctime_ns
        and before.st_mtime_ns == after.st_mtime_ns
    )


def is_candidate_path(path: Path) -> bool:
    return path.name.casefold().startswith("manual_training_")


@contextmanager
def model_source(path: Path, info: os.stat_result | None = None) -> Iterator[Path | BinaryIO]:
    if not is_candidate_path(path):
        yield path
        return
    # FAT 卷可能复用同一文件编号和时间戳。每次检查提交字节，包括缓存命中及实际预测。
    # 校验与反序列化使用同一个句柄，避免在两个 open 之间读到新出现的残片。
    current = info or path.lstat()
    if not stat.S_ISREG(current.st_mode):
        raise InterruptedError("候选模型已被替换")
    with path.open("rb") as stream:
        if not os.path.samestat(os.fstat(stream.fileno()), current) or incomplete_stream(stream):
            raise InterruptedError("候选模型尚未提交或已被替换")
        yield stream


class _CopyFile(io.FileIO):
    """记录本次独占写入的实际字节。复制失败时不能仅凭首字节删除同名残片。"""

    def __init__(self, path: Path):
        super().__init__(path, "x+")
        self.written = hashlib.sha256()

    def write(self, data: bytes) -> int:
        size = super().write(data)
        if size != len(data):
            raise OSError("候选模型复制不完整")
        self.written.update(data)
        return size


@contextmanager
def _exclusive_writer(path: Path, workspace=None) -> Iterator[_CopyFile]:
    """失败时只清理本次独占创建、尚未写入提交字节的文件。"""
    with _CopyFile(path) as writer:
        try:
            yield writer
        except Exception:
            # FAT 系列文件系统在首次写入分配簇后才有稳定的文件编号。
            with suppress(OSError):
                owned = os.fstat(writer.fileno())
                if os.name == "nt":
                    writer.close()  # Windows 不允许删除仍打开的文件。
                # 最后一次同步报错时文件可能已经完整，保留它供重训恢复核验。
                current = path.lstat()
                if (owned.st_ino and owned.st_size and owned.st_nlink == current.st_nlink == 1
                        and same_version(owned, current)
                        and incomplete_candidate(path)
                        and file_signature(path)["sha256"] == writer.written.hexdigest()
                        and same_version(current, path.lstat())):
                    if workspace is None:
                        remove_verified(path, current, writer.written.hexdigest())
                    else:
                        workspace.rollback(path, current, writer.written.hexdigest())
            raise


def _copy_exclusive(source: Path, destination: Path, signature: dict, workspace=None) -> os.stat_result:
    """exFAT 等卷可能也没有排他改名。独占创建并最后写入 joblib 首字节作为提交点。"""
    with source.open("rb") as reader:
        pending = workspace.prepare_copy() if workspace else _PENDING_HEADER
        header = reader.read(len(pending))
        if len(header) != len(pending) or header.startswith(_PENDING_HEADER):
            raise ValueError("无效的候选模型文件头")
        with _exclusive_writer(destination, workspace) as writer:
            writer.write(pending)
            if workspace is not None:
                workspace.reserve_copy(writer)
            shutil.copyfileobj(reader, writer, length=_COPY_CHUNK)
            writer.flush()
            if writer.tell() != signature["size"]:
                raise OSError("候选模型复制不完整")
            os.fsync(writer.fileno())
            # 先用真实首字节还原摘要，校验成功后才允许注册表读取。
            writer.seek(0)
            digest = hashlib.sha256(header)
            if writer.read(len(pending)) != pending:
                raise OSError("候选文件已被修改")
            for chunk in iter(lambda: writer.read(_COPY_CHUNK), b""):
                digest.update(chunk)
            if digest.hexdigest() != signature["sha256"]:
                raise OSError("候选模型复制校验失败")
            if len(header) > 1:
                writer.seek(1)
                writer.write(header[1:])
                os.fsync(writer.fileno())
            writer.seek(0)
            writer.write(header[:1])
            writer.flush()
            os.fsync(writer.fileno())
            return os.fstat(writer.fileno())


def _create_candidate(temporary: Path, path: Path, signature: dict, workspace=None) -> os.stat_result | None:
    """由文件系统在创建目标的同时判断重名，不能先检查存在性再替换。"""
    try:
        path.hardlink_to(temporary)
        return None
    except NotImplementedError:
        pass
    except OSError as exc:
        # 部分 Windows 卷只提供 ERROR_INVALID_FUNCTION / NOT_SUPPORTED / PRIVILEGE_NOT_HELD。
        if exc.errno not in _LINK_UNAVAILABLE and getattr(exc, "winerror", None) not in (1, 50, 1314):
            raise
    try:
        _rename_noreplace(temporary, path)
        return None
    except OSError as exc:
        # Linux 上不支持 RENAME_NOREPLACE 的卷也可能返回 EINVAL。
        if exc.errno not in _UNSUPPORTED and exc.errno != errno.EINVAL:
            raise
    return _copy_exclusive(temporary, path, signature, workspace)


def _matches_candidate(path: Path, published: os.stat_result, signature: dict) -> bool:
    """同簇、同长度的原地改写在 FAT 卷上可能连时间戳都不变。"""
    if not same_version(published, path.lstat()) or published.st_size != signature["size"]:
        return False
    return file_signature(path)["sha256"] == signature["sha256"] and same_version(published, path.lstat())


def _rollback_candidate(path: Path, published: os.stat_result, signature: dict, workspace=None) -> None:
    """不能确认文件归属时保留现场，避免撤回其他发布者写入的文件。"""
    with suppress(OSError):
        if published.st_ino and _matches_candidate(path, published, signature):
            if workspace is None:
                remove_verified(path, published, signature["sha256"])
            else:
                workspace.rollback(path, published, signature["sha256"])


@contextmanager
def _publish_candidate(temporary: Path, path: Path, checkpoint: Callable[[dict], None],
                       workspace=None, *, signature=None) -> Iterator[dict]:
    if signature is None:
        signature = file_signature(temporary)
    if workspace is not None and signature["sha256"] != workspace.record["sha256"]:
        raise OSError("临时模型文件内容已改变")
    checkpoint(signature.copy())
    if workspace is not None:
        workspace.check_source(temporary)
    # 改名后临时路径消失。POSIX 保持文件句柄至登记完成，避免 inode 被复用。
    # Windows 打开的普通文件会阻止重命名，使用发布前的文件快照。
    with ExitStack() as stack:
        source = stack.enter_context(temporary.open("rb")) if os.name != "nt" else None
        original = temporary.stat()
        copied = _create_candidate(temporary, path, signature, workspace)
        published = path.lstat()
        # 有些卷改名后文件编号也改变，取仍打开的源句柄在改名后的编号。
        owner = copied or (os.fstat(source.fileno()) if source else original)
        if not stat.S_ISREG(published.st_mode) or not os.path.samestat(owner, published):
            raise OSError("候选文件已被替换")
        if copied is not None and os.name != "nt":
            pinned = stack.enter_context(path.open("rb"))
            if not os.path.samestat(copied, os.fstat(pinned.fileno())):
                raise OSError("候选文件已被替换")
        if not _matches_candidate(path, published, signature):
            raise OSError("候选文件内容与发布凭据不符")
        signature.update(mtime_ns=published.st_mtime_ns, ctime_ns=published.st_ctime_ns)
        try:
            yield signature.copy()
        except Exception:
            _rollback_candidate(path, published, signature, workspace)
            raise


@contextmanager
def _standalone_candidate(path: Path, artifact: dict, checkpoint) -> Iterator[dict]:
    """未绑定持久任务的重训也不递归清空临时目录，保留被替换的源和其他文件。"""
    directory = Path(tempfile.mkdtemp(dir=path.parent, prefix=".manual-"))
    folder = directory.lstat()
    temporary = directory / "model.tmp"
    original = signature = None
    try:
        with temporary.open("x+b") as stream:
            try:
                joblib.dump(artifact, stream)
                stream.flush()
                os.fsync(stream.fileno())
            finally:
                stream.seek(0)
                original = os.fstat(stream.fileno())
                signature = _stream_signature(stream, original)
        if not same_version(original, temporary.lstat()) or not original.st_size:
            raise OSError("临时模型为空或已被替换")
        with _publish_candidate(temporary, path, checkpoint, signature=signature) as published:
            yield published
    finally:
        with suppress(OSError):
            current = temporary.lstat()
            if (signature and stat.S_ISREG(current.st_mode) and os.path.samestat(original, current)
                    and (current.st_nlink == 1 or (current.st_nlink == 2 and os.path.samestat(current, path.lstat())))):
                remove_verified(temporary, current, signature["sha256"], linked_source=current.st_nlink == 2)
        with suppress(OSError):
            if os.path.samestat(folder, directory.lstat()):
                directory.rmdir()


@contextmanager
def publish_model(
    path: Path, artifact: dict[str, Any], *, before_replace: Callable[[dict], None] | None = None,
    workspace: "PublicationWorkspace | None" = None,
) -> Iterator[dict[str, Any]]:
    """重训只创建新模型。普通手动保存允许修复已有文件，登记失败时还原。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    if workspace is not None:
        if before_replace is None:
            raise ValueError("重训工作区缺少发布检查点")
        temporary = workspace.serialize(path, artifact)
        with _publish_candidate(temporary, path, before_replace, workspace) as signature:
            yield signature
        return
    if before_replace is not None:
        with _standalone_candidate(path, artifact, before_replace) as signature:
            yield signature
        return
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".manual-") as directory:
        temporary = Path(directory) / "model.tmp"
        previous = Path(directory) / "previous"
        with temporary.open("wb") as stream:
            joblib.dump(artifact, stream)
            stream.flush()
            os.fsync(stream.fileno())
        if path.is_file():
            previous.hardlink_to(path)
        temporary.replace(path)
        try:
            yield file_signature(path)
        except Exception:
            if previous.exists():
                previous.replace(path)
            else:
                path.unlink(missing_ok=True)
            raise


def read_report(path: Path, job_id: str, dataset_id: str) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        report = json.load(stream)
    if (not isinstance(report, dict) or report.get("job_id") != job_id or report.get("dataset_id") != dataset_id
            or not isinstance(report.get("metrics"), dict) or "_artifact" in report):
        raise ValueError("实验报告与任务不匹配或内容不完整")
    return report
