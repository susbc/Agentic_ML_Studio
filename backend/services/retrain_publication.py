"""按重训复评时保存的证据确认发布结果。恢复时不反序列化或改写模型。"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException

from backend.api import training
from backend.services.manual_training_results import file_signature, incomplete_candidate, incomplete_stream, same_version
from core.automl.problem_spec import METRIC_DIRECTION


@dataclass(frozen=True)
class VerifiedEvaluation:
    outcome: dict
    path: Path
    identity: os.stat_result | None
    sha256: str | None = None

    def still_matches(self) -> bool:
        before = self.identity
        try:
            current = self.path.lstat()
            if before is None or not same_version(before, current):
                return False
            # FAT/exFAT 同簇等长改写后，文件编号和两个时间戳都可能不变。
            # 在实际登记前，使用同一个句柄核实提交字节和内容，再核对路径。
            with self.path.open("rb") as stream:
                if not same_version(current, os.fstat(stream.fileno())) or incomplete_stream(stream):
                    return False
                return (
                    hashlib.file_digest(stream, "sha256").hexdigest() == self.sha256
                    and same_version(current, self.path.lstat())
                )
        except FileNotFoundError:
            return before is None


def _finite_score(value) -> bool:
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def _valid_comparison(comparison: dict, model_id: str) -> bool:
    old, new = comparison.get("old_value"), comparison.get("new_value")
    direction = comparison.get("direction")
    if (comparison.get("old_model_id") != model_id or direction not in ("maximize", "minimize")
            or not isinstance(comparison.get("metric"), str) or METRIC_DIRECTION.get(comparison["metric"]) != direction
            or type(comparison.get("n_samples")) is not int or comparison["n_samples"] <= 0
            or not _finite_score(old) or not _finite_score(new)):
        return False
    return comparison.get("improved") is (new > old if direction == "maximize" else new < old)


def verify(row: dict) -> VerifiedEvaluation | None:
    """只检查绑定任务的规范路径。缺失或不匹配时拒绝确认，其他 I/O 错误交给调度器重试。"""
    evidence = row.get("_evaluation")
    job_id = row.get("training_job_id")
    if (not isinstance(evidence, dict) or evidence.get("attempt_id") != row["job_id"]
            or not isinstance(job_id, str) or not re.fullmatch(r"[0-9a-f]{32}", job_id)
            or evidence.get("training_job_id") != job_id
            or not isinstance(row.get("training_dataset_id"), str)
            or evidence.get("dataset_id") != row["training_dataset_id"]):
        return None
    comparison = evidence.get("comparison")
    if not isinstance(comparison, dict) or not _valid_comparison(comparison, row["model_id"]):
        return None
    try:
        path, relative = training._manual_artifact_path(job_id)
        if not comparison["improved"]:
            if any(key in evidence for key in ("artifact_path", "size", "sha256")):
                return None
            return VerifiedEvaluation({
                "status": "not_improved", "comparison": comparison, "message": "已核实复评结果，新模型未超越旧模型",
            }, path, None)
        if (evidence.get("artifact_path") != relative or type(evidence.get("size")) is not int
                or evidence["size"] <= 0):
            return None
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_size != evidence["size"] or incomplete_candidate(path):
            return None
        signature = file_signature(path)
    except (FileNotFoundError, HTTPException):
        return None
    if signature["size"] != evidence["size"] or signature["sha256"] != evidence.get("sha256"):
        return None
    new_id = f"manual:{path.stem}"
    return VerifiedEvaluation({
        "status": "retrained", "new_model_id": new_id, "comparison": comparison,
        "message": f"已核实新模型 {new_id} 保存成功，无需重复训练或发布",
    }, path, before, signature["sha256"])


def reconcile_job(db, row: dict, verified: VerifiedEvaluation) -> bool:
    """与重训终态共用事务。只补全同一候选任务的空路径，不覆盖冲突记录或复活已清理的任务。"""
    # 先核实文件再写入，避免占用 SQLite 写锁读取大模型。
    if not verified.still_matches():
        return False
    job_id = row["training_job_id"]
    key = (training.JOB_NAMESPACE, job_id)
    record = db.execute("SELECT payload FROM runtime_state WHERE namespace=? AND entity_id=?", key).fetchone()
    if record is None:
        return True
    try:
        job = json.loads(record[0])
    except (ValueError, RecursionError):
        return False
    relative = row["_evaluation"].get("artifact_path")
    if (not isinstance(job, dict) or job.get("job_id") != job_id or job.get("status") != "completed"
            or job.get("dataset_id") != row["training_dataset_id"] or job.get("experiment") is not None
            or job.get("artifact_path") not in (None, relative)):
        return False
    if relative and job.get("artifact_path") is None:
        db.execute(
            "UPDATE runtime_state SET payload=json_set(payload, '$.artifact_path', ?, '$.updated_at', ?), "
            "updated_at=CURRENT_TIMESTAMP WHERE namespace=? AND entity_id=?",
            (relative, training._now(), *key),
        )
    return True
