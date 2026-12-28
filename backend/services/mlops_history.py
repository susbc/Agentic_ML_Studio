"""按巡检发生时间索引不可变的报告和失败记录，兼容旧版每日一份的 JSON。"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path

from backend.services.mlops_samples import parse_time
from backend.storage.workflow_artifacts import write_json_atomic

logger = logging.getLogger(__name__)
_CURRENT_FILE = re.compile(r"drift_report_(.+)_(\d{8}_\d{12})_[a-f0-9]{32}\.json")


def _parse_float(value: str) -> float | None:
    number = float(value)
    return number if math.isfinite(number) else None


def save(directory: Path, slug: str, item: dict) -> Path:
    now = datetime.now()
    item.update(timestamp=now.isoformat(timespec="microseconds"), inspection_id=uuid.uuid4().hex)
    prefix = "drift_report" if item["status"] == "ok" else "inspection_event"
    path = directory / f"{prefix}_{slug}_{now:%Y%m%d_%H%M%S%f}_{item['inspection_id']}.json"
    write_json_atomic(path, item)
    return path


def _valid_report(item: dict) -> bool:
    """新报告须有齐全、可读的特征判定，防止残缺明细触发过时的重训建议。"""
    features = item.get("features", {})
    if not features or len(features) != item["summary"].get("total_features"):
        return False
    for feature in features.values():
        psi = feature.get("psi")
        if type(psi) not in (int, float) or not 0 <= psi < math.inf:
            return False
        if feature.get("severity") not in ("normal", "warning", "critical"):
            return False
    return True


def read(path: Path) -> dict | None:
    try:
        item = json.loads(path.read_text(encoding="utf-8"), parse_constant=lambda _: None, parse_float=_parse_float)
        if (
            not isinstance(item, dict) or not isinstance(item.get("model_id"), str)
            or parse_time(item.get("timestamp")) is None
            or not isinstance(item.get("status", "ok"), str)
            or not isinstance(item.get("workflow_run_id", ""), str)
            or not all(isinstance(item.get(key, {}), dict) for key in ("summary", "features", "thresholds", "skipped_features"))
            or (item.get("sampling") is not None and not isinstance(item["sampling"], dict))
            or not all(isinstance(value, dict) for key in ("features", "skipped_features")
                       for value in item.get(key, {}).values())
        ):
            return None
        if path.name.startswith("drift_report_"):
            if "summary" not in item or item.get("status", "ok") != "ok":
                return None
            if _CURRENT_FILE.fullmatch(path.name) and not _valid_report(item):
                return None
            item.setdefault("status", "ok")
        elif item.get("status", "ok") == "ok":
            return None
        if path.name.startswith("inspection_problem_"):
            return item
        # 旧文件保持只读，按原文件名派生稳定的查询编号。
        if "inspection_id" not in item:
            item["inspection_id"] = "legacy_" + uuid.uuid5(uuid.NAMESPACE_URL, path.name).hex
        return item if isinstance(item["inspection_id"], str) else None
    except (OSError, ValueError, RecursionError):
        logger.warning("巡检报告不可读：%s", path.name)
        return None


@dataclass(frozen=True)
class Entry:
    timestamp: datetime
    inspection_id: str
    model_id: str
    run_id: str | None
    path: Path

    def load(self) -> dict | None:
        item = read(self.path)
        if (item and item["inspection_id"] == self.inspection_id
                and item["model_id"] == self.model_id and item.get("workflow_run_id") == self.run_id):
            return item
        return None


def _load_header(path: Path, signature: tuple) -> Entry | None:
    # 只缓存时间、版本和编号，不把所有特征明细常驻内存。原子替换或修复后重新读取。
    item = read(path)
    if item is None:
        return None
    return Entry(parse_time(item["timestamp"]), item["inspection_id"], item["model_id"],
                 item.get("workflow_run_id"), path)


_header = lru_cache(maxsize=8192)(_load_header)


class History:
    """一次请求只遍历一遍目录，按模型和运行版本定位当前报告。"""

    def __init__(self, directory: Path, *, include_events: bool = False):
        self.reports = defaultdict(list)
        self.latest_events = {}
        self.all = []
        self.damaged = {}
        if not directory.is_dir():
            return
        prefixes = ("drift_report_", "inspection_event_") if include_events else ("drift_report_",)
        # 同序顺扫超过 LRU 容量时会循环淘汰下一条即将访问的记录。超出部分只读不挤占缓存。
        remaining = _header.cache_parameters()["maxsize"]
        with os.scandir(directory) as files:
            for file in files:
                if not file.name.startswith(prefixes) or not file.name.endswith(".json"):
                    continue
                try:
                    if not file.is_file(follow_symlinks=False):
                        continue
                    stat = file.stat()
                except OSError:
                    continue
                reader = _header if remaining > 0 else _load_header
                remaining -= 1
                entry = reader(Path(file.path), (stat.st_dev, stat.st_ino, stat.st_size,
                                                 stat.st_mtime_ns, stat.st_ctime_ns))
                if entry:
                    self.all.append(entry)
                elif match := _CURRENT_FILE.fullmatch(file.name):
                    # 日志列表跳过损坏文件，但当前状态不能因此恢复到早先的重训建议。
                    slug, raw = match.groups()
                    try:
                        stamp = datetime.strptime(raw, "%Y%m%d_%H%M%S%f")
                    except ValueError:
                        continue
                    self.damaged[slug] = max(self.damaged.get(slug, datetime.min), stamp)
        self.all.sort(key=lambda e: (e.timestamp, e.inspection_id), reverse=True)
        for entry in self.all:
            if entry.path.name.startswith("drift_report_"):
                self.reports[entry.model_id, entry.run_id].append(entry)
            else:
                self.latest_events.setdefault((entry.model_id, entry.run_id), entry)

    def find(self, model_id: str, inspection_id: str) -> dict | None:
        # 不使用外部传入的模型 ID 或巡检编号拼接路径。
        for entry in self.all:
            if entry.model_id == model_id and entry.inspection_id == inspection_id:
                return entry.load()
        return None
