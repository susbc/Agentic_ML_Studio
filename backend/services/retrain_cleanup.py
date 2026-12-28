"""重训发布工作区。只有持有原模型执行锁的进程才能创建、回收或撤销清理凭据。"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import logging
import os
import re
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import joblib

from backend.runtime_state import RuntimeStateStore
from backend.services.manual_training_results import file_signature, same_version
from backend.storage import isolated_delete
from backend.storage.volume_identity import volume_id

logger = logging.getLogger(__name__)
NAMESPACE = "retrain_publications"
_ID = re.compile(r"[0-9a-f]{32}")
_CHUNK = 1024 * 1024


def _identity(info: os.stat_result) -> list[int]:
    # FAT 在首次分配簇时才确定文件号。创建时必须先写入标记再取编号。
    return [info.st_dev, info.st_ino]


def _owns(info: os.stat_result, key) -> bool:
    return bool(info.st_ino and key == _identity(info))


class _StagingWriter(io.BufferedWriter):
    """序列化期间保留随机文件头，记录完整摘要后才还原真实文件头。"""

    def __init__(self, path: Path, marker: bytes):
        super().__init__(path.open("xb", buffering=0))
        self.header = bytearray()
        self.digest = hashlib.sha256()
        self.marker = marker
        super().write(marker)
        self.seek(0)

    def write(self, data):
        self.digest.update(data)
        # 保留原始偏移，避免改变 joblib 的数组对齐。
        skipped = min(len(data), len(self.marker) - len(self.header))
        if skipped:
            self.header.extend(data[:skipped])
            self.seek(skipped, os.SEEK_CUR)
        return skipped + super().write(memoryview(data)[skipped:])

    def commit(self):
        size = self.tell()
        self.seek(0)
        super().write(self.header)
        self.truncate(size)
        self.flush()
        os.fsync(self.fileno())


class PublicationWorkspace:
    def __init__(self, store: RuntimeStateStore, attempt_id: str, job_id: str, model_id: str):
        self.store = store
        self.attempt_id = attempt_id
        self.record = {
            "attempt": attempt_id, "job": job_id, "model": model_id, "token": uuid4().hex,
        }

    @property
    def marker(self) -> bytes:
        return bytes.fromhex(self.record["token"])

    def _save(self, **fields) -> None:
        self.record.update(fields)
        self.store.put(NAMESPACE, self.attempt_id, self.record)

    def _claim(self, target: Path) -> None:
        job = self.record["job"]
        if not _ID.fullmatch(job) or target.name != f"manual_training_{job}.joblib":
            raise ValueError("无效的重训发布路径")
        self.record["parent"] = _identity(target.parent.stat())
        self.record["volume"] = volume_id(target.parent)
        # 迟到的调用不得覆盖原有工作区的清理凭据。
        with closing(sqlite3.connect(self.store.db_path, timeout=5)) as db, db:
            claimed = db.execute(
                "INSERT OR IGNORE INTO runtime_state(namespace, entity_id, payload) "
                "SELECT ?, entity_id, ? FROM runtime_state WHERE namespace='mlops_retrains' AND entity_id=? "
                "AND json_extract(payload, '$.status')='running' AND json_extract(payload, '$.job_id')=entity_id "
                "AND json_extract(payload, '$.training_job_id')=? AND json_extract(payload, '$.model_id')=? "
                "AND json_type(payload, '$._evaluation') IS NULL",
                (NAMESPACE, json.dumps(self.record), self.attempt_id, job, self.record["model"]),
            )
            if claimed.rowcount != 1:
                raise ValueError("重训任务已失效或已有发布工作区")

    def serialize(self, target: Path, artifact: dict) -> Path:
        self._claim(target)
        checked_parent(target.parent, self.record)
        directory = target.parent / (".retrain-" + self.record["token"])
        directory.mkdir(mode=0o700)
        path = directory / "model.tmp"
        with _StagingWriter(path, self.marker) as stream:
            # 登记之前只写十六字节，不允许没有清理依据的大文件进入工作区。
            self._save(directory=_identity(directory.lstat()), source=_identity(os.fstat(stream.fileno())))
            joblib.dump(artifact, stream)
            # 摘要可能先于首部还原落盘。强退后仍能按原始首部核对标记之后的正文。
            stream.flush()
            self._save(size=stream.tell(), sha256=stream.digest.hexdigest(), header=stream.header.hex())
            stream.commit()
        return path

    def check_source(self, source: Path) -> None:
        """登记清理凭据后若目录被换卷，不能在替换卷上继续发布。"""
        parent = checked_parent(source.parent.parent, self.record)
        current = _on_current_volume(parent, self.record)
        if (not _owns(source.parent.lstat(), current["directory"])
                or not _owns(source.lstat(), current["source"])):
            raise OSError("重训临时源已被替换")

    def rollback(self, path: Path, published: os.stat_result, digest: str) -> None:
        """撤回登记失败的候选。若进程中断，终态清理只接手已经移入隔离区的实物。"""
        def save(ticket):
            checked_parent(path.parent, self.record)
            if self.store.get(NAMESPACE, self.attempt_id) != self.record:
                raise OSError("重训发布凭据已变化")
            self._save(isolation=dict(ticket, kind="rollback"))

        try:
            isolated_delete.remove_verified(path, published, digest, save=save)
        except sqlite3.Error as exc:
            raise OSError("重训撤回进度暂时无法保存") from exc

    def prepare_copy(self) -> bytes:
        # 单独的随机值，不能从临时目录名猜出。此阶段只可能存在标记本身。
        self._save(copy_marker=uuid4().hex)
        return b"\x00" + bytes.fromhex(self.record["copy_marker"])

    def reserve_copy(self, writer) -> None:
        # 只有 x+b 排他创建成功才有权清理目标；仅有拟发布路径不足以证明归属。
        self._save(copy=_identity(os.fstat(writer.fileno())))


def _stat(path: Path):
    try:
        return path.lstat()
    except FileNotFoundError:
        return None


def _unchanged(path: Path, previous: os.stat_result) -> bool:
    current = path.lstat()
    return same_version(previous, current) and current.st_nlink == previous.st_nlink


def _matches_prefix(source: Path, target: Path, original, fragment, marker: bytes) -> str | None:
    """只读比对未提交副本。零首字节、相同长度或相同文件编号都不能单独作为删除依据。"""
    if not len(marker) + 1 <= fragment.st_size <= original.st_size:
        return None
    with source.open("rb") as src, target.open("rb") as dst:
        if not (same_version(original, os.fstat(src.fileno())) and same_version(fragment, os.fstat(dst.fileno()))):
            return None
        if dst.read(1) != b"\x00" or src.read(1) in (b"", b"\x00"):
            return None
        saved, pending = src.read(len(marker)), dst.read(len(marker))
        # 写回真实文件头后、提交首字节前退出，此时必须具备完整正文。
        if pending != marker and (fragment.st_size != original.st_size or pending != saved):
            return None
        digest = hashlib.sha256(b"\x00" + pending)
        compared = 1 + len(marker)
        while chunk := dst.read(_CHUNK):
            if chunk != src.read(len(chunk)):
                return None
            digest.update(chunk)
            compared += len(chunk)
        return digest.hexdigest() if compared == fragment.st_size else None


def checked_parent(parent: Path, record: dict, *, verifying: bool = False) -> Path:
    """挂回原卷可以获得新的设备号，其他卷也可能复用旧设备号和相同的文件编号。"""
    try:
        parent = parent.resolve(strict=True)
    except RuntimeError as exc:
        raise OSError("模型目录不可用") from exc
    info = parent.stat()
    key = record.get("parent") if isinstance(record, dict) else None
    if not (isinstance(key, list) and len(key) == 2 and key[1] and key[1] == info.st_ino):
        raise OSError("原模型目录尚不可用")
    volume = record.get("volume")
    if volume:
        if volume_id(parent) != volume:
            raise OSError("模型卷不匹配或尚未挂载")
    elif info.st_dev != key[0] or (verifying and "directory" in record):
        # 没有稳定卷号的旧凭据不能只凭 inode 跨设备认领。要求随机工作区仍在原位。
        token = record.get("token")
        if not isinstance(token, str) or not _ID.fullmatch(token):
            raise OSError("重训工作区凭据无效")
        folder = (parent / (".retrain-" + token)).lstat()
        if (not stat.S_ISDIR(folder.st_mode) or folder.st_dev != info.st_dev
                or record.get("directory") != [key[0], folder.st_ino]):
            raise OSError("无法核实重新挂载的模型卷")
    return parent


def _on_current_volume(parent: Path, record: dict) -> dict:
    """只在核实卷身份后映射本次挂载的设备号，不改变持久化凭据。"""
    old, new = record["parent"][0], parent.stat().st_dev
    if old == new:
        return record
    mapped = record.copy()
    for field in ("parent", "directory", "source", "copy"):
        key = record.get(field)
        if key is not None:
            if not isinstance(key, list) or len(key) != 2 or key[0] != old:
                raise OSError("工作区文件不属于原模型卷")
            mapped[field] = [new, key[1]]
    return mapped


def _valid_source(source: Path, original, record: dict) -> str | None:
    """返回实物的摘要。暂存首部与正式首部不同时，额外核对已登记的模型摘要。"""
    marker = bytes.fromhex(record["token"])
    if not stat.S_ISREG(original.st_mode):
        return None
    if "source" not in record:
        if (original.st_nlink == 1 and original.st_size == len(marker)
                and source.read_bytes() == marker and "size" not in record):
            return hashlib.sha256(marker).hexdigest()
        return None
    if not _owns(original, record["source"]):
        return None
    with source.open("rb") as stream:
        if not same_version(original, os.fstat(stream.fileno())):
            return None
        staging = stream.read(len(marker)) == marker
        if "size" not in record:
            if not staging or "sha256" in record or "copy" in record:
                return None
            stream.seek(0)
            return hashlib.file_digest(stream, "sha256").hexdigest()
        if original.st_size != record["size"] or not original.st_size:
            return None
        if staging:
            header = record.get("header")
            if "copy" in record or not isinstance(header, str) or not _ID.fullmatch(header):
                return None
            digest = hashlib.sha256(bytes.fromhex(header))
            actual = hashlib.sha256(marker)
            while chunk := stream.read(_CHUNK):
                digest.update(chunk)
                actual.update(chunk)
            return actual.hexdigest() if digest.hexdigest() == record.get("sha256") else None
    digest = file_signature(source)["sha256"]
    return digest if digest == record.get("sha256") else None


def _owned_fragment(source, target, original, fragment, record) -> str | None:
    if not stat.S_ISREG(fragment.st_mode) or fragment.st_nlink != 1:
        return None
    # 兼容旧版直接使用工作区标记的副本，旧标记必须同时有独占创建的文件编号。
    token = record.get("copy_marker", record["token"])
    if not isinstance(token, str) or not _ID.fullmatch(token):
        return None
    marker = bytes.fromhex(token)
    if "copy" not in record:
        data = b"\x00" + marker
        if "copy_marker" in record and fragment.st_size == len(data) and target.read_bytes() == data:
            return hashlib.sha256(data).hexdigest()
        return None
    if _owns(fragment, record["copy"]):
        return _matches_prefix(source, target, original, fragment, marker)
    return None


def _busy(store: RuntimeStateStore, row: dict, target: Path) -> bool:
    """原模型锁无法排除其他模型或手动训练引用同一候选。冲突解除前保留源和凭据。"""
    job = row["training_job_id"]
    relative = (Path("saved") / "manual_training" / target.name).as_posix()
    with closing(sqlite3.connect(store.db_path, timeout=5)) as db:
        return db.execute(
            "SELECT 1 FROM runtime_state WHERE namespace IN ('mlops_retrains','training_jobs') "
            "AND json_valid(payload) AND ("
            "(namespace='mlops_retrains' AND entity_id<>? AND json_extract(payload,'$.status')='running' "
            "AND json_extract(payload,'$.training_job_id')=? COLLATE NOCASE) OR "
            "(namespace='training_jobs' AND ((entity_id=? COLLATE NOCASE AND json_extract(payload,'$.status') IN "
            "('queued','running','cancelling')) OR (entity_id<>? AND "
            "replace(json_extract(payload,'$.artifact_path'),char(92),'/') COLLATE NOCASE IN (?,?))))) LIMIT 1",
            (row["job_id"], job, job, job, relative, target.as_posix()),
        ).fetchone() is not None


def _clean_files(parent: Path, record: dict, allow_fragment: bool, busy, advance, save) -> bool:
    """返回 True 才可注销清理凭据。暂时占用、挂载变化或检查中被替换均留待重试。"""
    directory = parent / (".retrain-" + record["token"])
    target = parent / ("manual_training_" + record["job"] + ".joblib")
    fragment = _stat(target) if allow_fragment else None
    folder = _stat(directory)
    if folder is None:
        # 挂载切换或外部移动可能暂时隐藏用于比对的源，不能丢弃待核验副本的凭据。
        return fragment is None
    if (not stat.S_ISDIR(folder.st_mode) or folder.st_dev != parent.stat().st_dev
            or ("directory" in record and not _owns(folder, record["directory"]))):
        return False
    source = directory / "model.tmp"
    # 删除完成后即放弃对旧路径的清理权。重试移除空目录时不再检查或删除其中的新文件。
    original = None if record.get("cleanup_step") == "directory" else _stat(source)
    if fragment and stat.S_ISREG(fragment.st_mode) and _owns(fragment, record.get("copy")):
        if original is None or fragment.st_nlink != 1:
            return False
    if original is not None:
        if original.st_nlink != 1:
            linked = _stat(target)
            if (original.st_nlink != 2 or not linked or not stat.S_ISREG(linked.st_mode)
                    or not os.path.samestat(original, linked)):
                return False
        if fragment is not None:
            if not _valid_source(source, original, record):
                return False
            digest = _owned_fragment(source, target, original, fragment, record)
            if digest:
                # 同簇的等长改写可能保持时间戳，实际删除前再次比对两份内容。
                if (not _unchanged(source, original) or not _unchanged(target, fragment)
                        or not _valid_source(source, original, record)
                        or _owned_fragment(source, target, original, fragment, record) != digest
                        or busy()):
                    return False
                checked_parent(parent, record)
                if not _unchanged(source, original) or not _unchanged(target, fragment):
                    return False
                isolated_delete.remove_verified(target, fragment, digest, save=lambda t: save("fragment", t))
        if allow_fragment:
            advance("source")
        if not _unchanged(source, original):
            return False
        digest = _valid_source(source, original, record)
        if not digest or busy():
            return False
        checked_parent(parent, record)
        if not _unchanged(source, original):
            return False
        isolated_delete.remove_verified(source, original, digest, save=lambda t: save("source", t),
                                        linked_source=original.st_nlink == 2)
    # 不递归删除。目录可能已被替换，或混入了备份、链接及其他任务的文件。
    if record.get("cleanup_step") != "directory":
        advance("directory")
    checked_parent(parent, record)
    if not os.path.samestat(folder, directory.lstat()):
        return False
    try:
        directory.rmdir()
    except OSError as exc:
        if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise
    return True


def clean_one(store: RuntimeStateStore, parent: Path, row: dict) -> None:
    """调用方持有模型锁。只在终态已提交后清理。I/O 失败时保留清理记录和必要的临时源。"""
    attempt = row.get("job_id")
    job = row.get("training_job_id")
    if not job or row.get("status") not in ("interrupted", "retrain_failed", "retrained"):
        return
    try:
        record = store.get(NAMESPACE, attempt)
        if (not isinstance(record, dict) or record.get("attempt") != attempt
                or record.get("job") != job or record.get("model") != row.get("model_id")
                or not all(isinstance(v, str) and _ID.fullmatch(v) for v in (job, record.get("token")))):
            return
        step = record.get("cleanup_step")
        if step not in (None, "source", "directory"):
            return
        parent = checked_parent(parent, record, verifying=step != "directory")
        current = _on_current_volume(parent, record)
        target = parent / ("manual_training_" + job + ".joblib")
        training = None
        allow_fragment = (step is None and row["status"] != "retrained" and not row.get("new_model_id")
                          and ("copy" in record or "copy_marker" in record))
        if allow_fragment:
            training = store.get("training_jobs", job)
            if training is not None:
                allow_fragment = (
                    isinstance(training, dict) and training.get("job_id") == job
                    and training.get("dataset_id") == row.get("training_dataset_id")
                    and training.get("artifact_path") is None
                )

        def busy():
            return (_busy(store, row, target)
                    or (allow_fragment and store.get("training_jobs", job) != training)
                    or store.get(NAMESPACE, attempt) != record)

        def save(kind, ticket):
            checked_parent(parent, record)
            if busy():
                raise OSError("重训工作区占用或清理凭据已变化")
            record["isolation"] = dict(ticket, kind=kind)
            store.put(NAMESPACE, attempt, record)

        def advance(next_step: str | None) -> None:
            if store.get(NAMESPACE, attempt) != record:
                raise OSError("清理凭据已变化")
            record.pop("isolation", None)
            record["cleanup_step"] = next_step
            store.put(NAMESPACE, attempt, record)

        if busy():
            return
        if "isolation" in record:
            ticket = record["isolation"]
            if not isinstance(ticket, dict):
                return
            kind = ticket.get("kind")
            if kind == "source" and step in (None, "source"):
                path = parent / (".retrain-" + record["token"]) / "model.tmp"
                next_step = "directory"
            elif kind in ("fragment", "rollback") and step is None:
                path = target
                next_step = "source"
            else:
                return
            done = isolated_delete.resume(path, ticket, lambda t: save(kind, t))
            advance(next_step if done else step)
            if done:
                allow_fragment = False
            current = _on_current_volume(parent, record)

        if not busy() and _clean_files(parent, current, allow_fragment, busy, advance, save):
            checked_parent(parent, current)
            if store.get(NAMESPACE, attempt) == record:
                store.delete(NAMESPACE, attempt)
    except isolated_delete.RetainedConflict:
        return
    except (OSError, ValueError, RuntimeError, sqlite3.Error):
        logger.warning("重训发布工作区暂时无法清理，下次核对时重试 job=%s", attempt, exc_info=True)
