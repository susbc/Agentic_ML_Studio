"""预测日志快照与分组。巡检期间追加的记录留给下一批，轮转不覆盖新的写入。"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import tempfile
import uuid
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from backend.services.workflow_monitoring import LEGACY

logger = logging.getLogger(__name__)
# 限制跨模型同时保留的原始字节和已解码行数，超过预算的记录按模型暂存到临时数据库。
BUFFER_BYTES = 20 * 1024 * 1024
BUFFER_ROWS = 200_000
MAX_LINE_BYTES = 20 * 1024 * 1024


def parse_time(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        stamp = datetime.fromisoformat(value)
        return stamp.astimezone().replace(tzinfo=None) if stamp.tzinfo else stamp
    except (ValueError, OverflowError, OSError):
        return None


def _lines(stream, remaining):
    while remaining:
        line = stream.readline(min(remaining, MAX_LINE_BYTES + 1))
        if not line:
            break
        remaining -= len(line)
        if len(line) > MAX_LINE_BYTES:
            # 跳过超长损坏行，包括下一块内的尾部，不能当作另一条预测。
            while remaining and line and not line.endswith(b"\n"):
                line = stream.readline(min(remaining, MAX_LINE_BYTES))
                remaining -= len(line)
            yield None
        else:
            yield line


@dataclass
class Rotation:
    cutoff: datetime
    max_bytes: int
    kept: deque = field(default_factory=deque)
    size: int = 0
    removed: int = 0

    def retain(self, line):
        self.kept.append(line)
        self.size += len(line)
        if self.size > self.max_bytes:
            while self.size > self.max_bytes // 2 and len(self.kept) > 1:
                self.size -= len(self.kept.popleft())
                self.removed += 1

    def publish(self, path, snapshot, lock):
        if not self.removed:
            return
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
                temp = Path(output.name)
                output.writelines(self.kept)
            with lock:
                current = path.stat()
                if (not os.path.samestat(current, snapshot) or current.st_size != snapshot.st_size
                        or current.st_mtime_ns != snapshot.st_mtime_ns):
                    # 存在并发追加或替换，下一次再清理。
                    self.removed = 0
                    return
                os.replace(temp, path)
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)


def entries(path: Path, lock, rotation: Rotation | None = None):
    """锁内固定文件描述符和长度，锁外解析。损坏的一行不能中止其他模型的巡检。"""
    with lock:
        try:
            stream = path.open("rb")
        except FileNotFoundError:
            return
        snapshot = os.fstat(stream.fileno())
    with stream:
        for line in _lines(stream, snapshot.st_size):
            try:
                entry = json.loads(line) if line else None
            except (ValueError, RecursionError):
                entry = None
            stamp = parse_time(entry.get("ts")) if isinstance(entry, dict) else None
            if (stamp is None or not isinstance(entry.get("model_id"), str)
                    or not isinstance(entry.get("features"), dict)):
                if rotation:
                    rotation.removed += 1
                continue
            if rotation:
                if stamp < rotation.cutoff:
                    rotation.removed += 1
                    continue
                rotation.retain(line)
            yield entry, stamp, line
    if rotation:
        try:
            rotation.publish(path, snapshot, lock)
        except OSError:
            rotation.removed = 0
            logger.warning("日志轮转失败，继续使用已读取的巡检快照", exc_info=True)


def source_id(binding: dict) -> str:
    """报告只存可比较的绑定标识，避免在历史和告警中暴露连接信息。"""
    fields = [binding["connection_id"], binding["table_name"], binding.get("time_column") or None,
              binding.get("limit", 5000), binding.get("_target_id")]
    return uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(fields)).hex


def sampling_info(binding: dict | None, days: int, end: datetime, count: int) -> dict:
    timed = binding is None or bool(binding.get("time_column"))
    info = {
        "source": "prediction_log" if binding is None else "database",
        "days": days if timed else None,
        "start": (end - timedelta(days=days)).isoformat() if timed else None,
        "end": end.isoformat() if timed else None,
        "rows": count,
    }
    if binding is not None:
        info.update(table_name=binding.get("table_name"), time_column=binding.get("time_column") or None,
                    limit=binding.get("limit", 5000), source_id=source_id(binding))
    return info


@dataclass
class SampleWindow:
    days: int
    end: datetime
    runs: dict[str, str | None]
    bindings: dict[str, dict]
    thresholds: tuple[float, float] | None = None
    rows: dict[str, list] = field(default_factory=dict)
    spill: sqlite3.Connection | None = None
    unreadable: bool = False

    def scan(self, path: Path, lock, rotation: Rotation | None = None):
        requested = self.runs.keys() - self.bindings.keys()
        if not requested and rotation is None:
            return
        start = self.end - timedelta(days=self.days)
        size = count = 0
        try:
            for entry, stamp, line in entries(path, lock, rotation):
                key = entry["model_id"]
                if key not in requested or not start <= stamp <= self.end:
                    continue
                run = self.runs[key]
                if run and entry.get("workflow_run_id", LEGACY) != run:
                    continue
                size += len(line)
                count += 1
                if count <= BUFFER_ROWS and size <= BUFFER_BYTES:
                    self.rows.setdefault(key, []).append(entry["features"])
                    continue
                if self.spill is None:
                    # 空文件名让 SQLite 管理临时文件。各工作线程串行消费同一个快照。
                    self.spill = sqlite3.connect("", check_same_thread=False)
                    self.spill.execute("CREATE TABLE samples (model TEXT, line BLOB)")
                    self.spill.execute("CREATE INDEX by_model ON samples(model)")
                self.spill.execute("INSERT INTO samples VALUES (?, ?)", (key, line))
        except (OSError, sqlite3.Error):
            self.unreadable = True
            logger.exception("巡检日志快照读取失败，仍将继续巡检已绑定数据库的模型")

    def take(self, model_id: str) -> pd.DataFrame:
        if self.unreadable:
            raise OSError("预测日志无法读取")
        rows = self.rows.pop(model_id, [])
        if self.spill is not None:
            cursor = self.spill.execute("SELECT line FROM samples WHERE model=? ORDER BY rowid", (model_id,))
            rows.extend(json.loads(line)["features"] for (line,) in cursor)
        return pd.DataFrame(rows)

    def close(self):
        if self.spill is not None:
            self.spill.close()
