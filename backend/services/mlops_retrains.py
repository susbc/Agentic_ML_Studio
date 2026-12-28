"""重训记录与巡检报告分开保存。每次排队拥有独立编号，即使调度器复用了任务名。"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import stat
from contextlib import closing, contextmanager, nullcontext
from datetime import datetime, timezone
from functools import cached_property
from pathlib import Path
from uuid import NAMESPACE_URL, uuid4, uuid5

from backend.runtime_state import RuntimeStateStore, runtime_state
from backend.services import retrain_cleanup, retrain_publication
from backend.services.retrain_source import iter_jobs
from backend.storage import isolated_delete
from backend.storage.file_lock import try_file_lock
from backend.storage.workflow_artifacts import _fsync_directory

logger = logging.getLogger(__name__)
_NAMESPACE = "mlops_retrains"
_REVIEWS = "mlops_auto_reviews"
_RECEIPT_CLEANUP = "retrain_receipt_cleanup"
_HISTORY_LIMIT = 30
_ACTIVE_FILTER = (
    f"namespace='{_NAMESPACE}' AND json_valid(payload) "
    "AND json_extract(payload, '$.status') IN ('queued','running')"
)


class RetrainEligibility:
    """每次健康查询或批量巡检共用一次任务索引，执行前仍要校验实际模型和数据。"""

    def __init__(self, store: RuntimeStateStore):
        self.store = store

    @cached_property
    def job_paths(self) -> set[str]:
        return {payload["artifact_path"] for _, payload in iter_jobs(self.store)}

    def disabled_reason(self, record: dict, bound: bool) -> str | None:
        if record.get("source") not in {"manual_training", "automl"}:
            return "仅手动训练和 AutoML 模型支持重训"
        if record.get("metadata_error") is not None:
            return "模型任务信息无效，请重新训练并保存模型"
        if record.get("legacy"):
            return "旧版模型缺少评估所需的任务信息，请重新训练并保存模型"
        embedded = record.get("has_retrain_config")
        if embedded is None or (embedded and bound):
            return None
        if record.get("artifact_path") in self.job_paths:
            return None
        if embedded:
            return "原训练任务已不存在，请绑定包含原特征和目标列的标注数据表"
        return "模型未保存重训配置且原任务已不存在，请重新训练并保存模型"


def _stamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _review_key(model_id: str, inspection_id: str) -> str:
    return uuid5(NAMESPACE_URL, json.dumps([model_id, inspection_id])).hex


def was_consumed(model_id: str, inspection_id: str) -> bool:
    return runtime_state.get(_REVIEWS, _review_key(model_id, inspection_id)) is not None


def _claim_inspection(db, model_id: str, inspection_id: str, job_id: str) -> bool:
    cursor = db.execute(
        "INSERT OR IGNORE INTO runtime_state(namespace, entity_id, payload) VALUES (?, ?, ?)",
        (_REVIEWS, _review_key(model_id, inspection_id), json.dumps({"job_id": job_id})),
    )
    return cursor.rowcount == 1


def claim_inspection(model_id: str, inspection_id: str, job_id: str) -> bool:
    with _transaction() as db:
        return _claim_inspection(db, model_id, inspection_id, job_id)


def queued(model_id: str, kind: str, next_run: datetime, inspection_id: str | None = None) -> dict:
    return {
        "job_id": uuid4().hex, "model_id": model_id, "kind": kind, "status": "queued", "queue_version": 1,
        "inspection_id": inspection_id, "next_run": next_run.isoformat(), "updated_at": _stamp(),
        "message": "等待复核最新巡检结论" if kind == "auto" else "等待手动重训",
    }


def changed(previous: dict, status: str, message: str, **details) -> dict:
    return {
        **previous, **details, "status": status, "message": message,
        "updated_at": _stamp(), "next_run": None,
    }


@contextmanager
def _transaction(*, deferred: bool = False):
    """让不同线程或 SQLite 连接的检查与写入串行化，锁只覆盖短暂的状态变更。"""
    with closing(sqlite3.connect(runtime_state.db_path, timeout=5)) as db, db:
        db.execute("BEGIN" if deferred else "BEGIN IMMEDIATE")
        yield db


def _write(db, row: dict) -> None:
    db.execute(
        "INSERT INTO runtime_state(namespace, entity_id, payload) VALUES (?, ?, ?) "
        "ON CONFLICT(namespace, entity_id) DO UPDATE SET payload=excluded.payload, updated_at=CURRENT_TIMESTAMP",
        (_NAMESPACE, row["job_id"], json.dumps(row, ensure_ascii=False, allow_nan=False)),
    )


def _read(db, job_id: str) -> dict | None:
    record = db.execute(
        "SELECT payload FROM runtime_state WHERE namespace=? AND entity_id=?", (_NAMESPACE, job_id),
    ).fetchone()
    return json.loads(record[0]) if record else None


def _active(db, model_id: str | None = None) -> list[dict]:
    # 历史条数限制只适用于展示。恢复、撤销和排队冲突检查都要看到全部未结束记录。
    sql = (
        f"SELECT payload FROM runtime_state WHERE {_ACTIVE_FILTER} "
        "AND json_extract(payload, '$.job_id')=entity_id "
        "AND json_type(payload, '$.model_id')='text' "
    )
    args = []
    if model_id is not None:
        sql += " AND json_extract(payload, '$.model_id')=?"
        args.append(model_id)
    return [json.loads(payload) for (payload,) in db.execute(sql, args)]


def active_candidates(db) -> dict[str, str]:
    """启动时让训练任务恢复流程识别仍由重训工作进程持有的候选。"""
    return {
        row["training_job_id"]: row["model_id"] for row in _active(db)
        if row["status"] == "running" and isinstance(row.get("training_job_id"), str) and row["training_job_id"]
    }


def is_publishing(training_job_id: str) -> bool:
    """文件对注册表可见时，候选所属的重训请求可能尚未写回最终结果。"""
    with closing(sqlite3.connect(runtime_state.db_path, timeout=5)) as db:
        return training_job_id in active_candidates(db)


def _already_reviewed(db, row: dict) -> bool:
    if row["kind"] != "auto" or not row.get("inspection_id"):
        return False
    return db.execute(
        "SELECT 1 FROM runtime_state WHERE namespace=? AND entity_id=?",
        (_REVIEWS, _review_key(row["model_id"], row["inspection_id"])),
    ).fetchone() is not None


def _has_attempt(db, row: dict, inspection_id: str | None) -> bool:
    """补投不能恢复已被手动取代、已撤销或已结束的请求，包括超过展示上限的历史。"""
    if row["kind"] != "auto" or not inspection_id:
        return False
    return db.execute(
        "SELECT 1 FROM runtime_state WHERE namespace=? AND entity_id<>? AND json_valid(payload) "
        "AND json_extract(payload, '$.model_id')=? "
        "AND ? IN (json_extract(payload, '$.inspection_id'), json_extract(payload, '$.review_inspection_id')) LIMIT 1",
        (_NAMESPACE, row["job_id"], row["model_id"], inspection_id),
    ).fetchone() is not None


@contextmanager
def reserve(row: dict):
    """登记与手动替代自动任务同一事务提交。内存任务注册抛错时两者一起回滚。"""
    with _transaction() as db:
        active = _active(db, row["model_id"])
        linked = _already_reviewed(db, row) or _has_attempt(db, row, row.get("inspection_id"))
        if _read(db, row["job_id"]) or linked or any(
            item["status"] == "running" or item.get("kind") != "auto" or row["kind"] == "auto"
            for item in active
        ):
            yield False
            return
        for item in active:
            _write(db, changed(item, "cancelled", "已有手动请求，撤销自动复核"))
        _write(db, row)
        yield True


def cancel_queued_auto(model_id: str) -> None:
    with _transaction() as db:
        for item in _active(db, model_id):
            if item["status"] == "queued" and item.get("kind") == "auto":
                _write(db, changed(item, "cancelled", "无需自动重训，复核任务已撤销"))


def worker_lock(model_id: str):
    """同一模型共用一个稳定的锁文件。不要删除锁文件，避免不同进程锁住不同的 inode。"""
    key = uuid5(NAMESPACE_URL, model_id).hex
    return try_file_lock(runtime_state.root / f"retrain-{key}.lock")


def _matches(row: dict | None, attempt: dict) -> bool:
    return bool(row and row.get("status") == "queued" and all(
        row.get(key) == attempt.get(key) for key in ("job_id", "model_id", "kind")
    ))


def pending(attempt: dict) -> dict | None:
    """复核使用持久化的请求，忽略已经撤销或完成的旧触发器。"""
    row = runtime_state.get(_NAMESPACE, attempt["job_id"])
    return row if _matches(row, attempt) else None


def _priority(row: dict) -> tuple:
    return row["kind"] == "manual", row["updated_at"], row["job_id"]


def claim(attempt: dict, *, direct: bool = False, skip: str | None = None) -> dict | None:
    """复核期间保留待执行状态；执行前在同一事务领取任务、报告并保存复核依据。"""
    with _transaction() as db:
        row = _read(db, attempt["job_id"])
        if not direct and not _matches(row, attempt):
            return None
        model_id = attempt["model_id"]
        active = _active(db, model_id)
        if direct:
            if row or active:
                return None
            row = attempt
        elif any(other["status"] == "running" for other in active):
            return None
        elif len(active) > 1:
            winner = max(active, key=_priority)
            for other in active:
                if other != winner:
                    _write(db, changed(other, "cancelled", "已有优先级更高的重训请求"))
            if row != winner:
                return None
        auto = row["kind"] == "auto"
        if auto:
            for key in ("review_inspection_id", "review_sampling"):
                if key in attempt:
                    row[key] = attempt[key]
            review = row.get("review_inspection_id") or row.get("inspection_id")
            if not skip:
                # 只对复核时切换的新报告补查历史。同一报告的重复排队已在恢复时裁决。
                linked = review != row.get("inspection_id") and _has_attempt(db, row, review)
                if linked or _already_reviewed(db, row) or (
                    review and not _claim_inspection(db, model_id, review, row["job_id"])
                ):
                    skip = "该巡检报告已触发过重训"
            if not skip and row.get("inspection_id") and row["inspection_id"] != review:
                _claim_inspection(db, model_id, row["inspection_id"], row["job_id"])
        if skip:
            _write(db, changed(row, "skipped", skip))
            return None
        running = changed(row, "running", "复核通过，正在重训" if auto else "正在重训")
        _write(db, running)
        return running


def attach_candidate(attempt_id: str, model_id: str, training_job_id: str, dataset_id: str) -> None:
    """启动拟合前将重训请求和唯一的候选训练任务绑定，禁止同一请求创建第二个候选。"""
    with _transaction() as db:
        row = _read(db, attempt_id)
        if (not row or row["status"] != "running" or row["model_id"] != model_id
                or "training_job_id" in row):
            raise ValueError("重训请求已失效或已有候选任务")
        row.update(training_job_id=training_job_id, training_dataset_id=dataset_id, updated_at=_stamp())
        _write(db, row)


def record_evaluation(
    attempt_id: str, training_job_id: str, comparison: dict, *,
    artifact_path: str | None = None, signature: dict | None = None,
) -> None:
    """不发布时保存复评结论，发布时必须先提交文件摘要。凭据只能写入一次。"""
    with _transaction() as db:
        row = _read(db, attempt_id)
        if (not row or row["status"] != "running" or row.get("training_job_id") != training_job_id
                or row["model_id"] != comparison["old_model_id"] or "_evaluation" in row):
            raise ValueError("重训请求与候选任务不匹配或已完成复评")
        evidence = {
            "attempt_id": attempt_id, "training_job_id": training_job_id,
            "dataset_id": row["training_dataset_id"], "comparison": comparison,
        }
        if signature is not None:
            evidence.update(artifact_path=artifact_path, size=signature["size"], sha256=signature["sha256"])
        row.update(_evaluation=evidence, updated_at=_stamp())
        _write(db, row)


def save(row: dict) -> bool:
    """终态不可回退，迟到的回调不得覆盖已经保存的执行结果。"""
    with _transaction() as db:
        existing = _read(db, row["job_id"])
        if existing and (row["status"] == "queued" or existing["status"] not in ("queued", "running")):
            return False
        _write(db, row)
    return True


def _receipt(job_id: str) -> Path:
    return runtime_state.root / "retrain_results" / f"{uuid5(NAMESPACE_URL, job_id).hex}.json"


def _receipt_owner(path: Path, snapshot: tuple[bytes, int, int]) -> dict:
    data, device, inode = snapshot
    parent = path.parent.lstat()
    if not stat.S_ISDIR(parent.st_mode) or parent.st_dev != device:
        raise OSError("回执目录已被替换")
    return {
        "parent": [device, parent.st_ino], "volume": retrain_cleanup.volume_id(path.parent),
        "inode": inode, "sha256": hashlib.sha256(data).hexdigest(),
    }


def _remember_receipt(path: Path, evidence: dict) -> None:
    # 回执本身是数据库暂不可写时的恢复依据。登记失败不能妨碍写入或覆盖早先的清理进度。
    try:
        with closing(sqlite3.connect(runtime_state.db_path, timeout=0)) as db, db:
            db.execute(
                "INSERT OR IGNORE INTO runtime_state(namespace, entity_id, payload) VALUES (?, ?, ?)",
                (_RECEIPT_CLEANUP, path.stem, json.dumps(evidence)),
            )
    except sqlite3.Error:
        logger.warning("回执归属暂时无法登记 file=%s", path.name)


def write_json_atomic(path: Path, payload: dict) -> None:
    """回执只写一次。写入与恢复共用模型锁，退出后只接受完整闭合的 JSON 对象。"""
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(exist_ok=True)
    if not stat.S_ISDIR(path.parent.lstat().st_mode):
        raise NotADirectoryError("回执目录不能是链接")
    try:
        stream = path.open("xb")
    except FileExistsError:
        # 本次写入从未取得原名。即使已有文件内容相同，也不能在提交任务后认领它。
        _remember_receipt(path, {"retired": True})
        raise
    with stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        info = os.fstat(stream.fileno())
        owner = _receipt_owner(path, (data, info.st_dev, info.st_ino))
    if os.name != "nt":
        _fsync_directory(path.parent)
    _remember_receipt(path, {"receipt": owner})


def finish(row: dict) -> dict | None:
    """训练线程独立提交结果。SQLite 暂不可写时，保留已落盘的回执供下次恢复。"""
    path = _receipt(row["job_id"])
    # 登记结果待核实时只依赖发布前写入的凭据，不能留下与核验结论矛盾的失败回执。
    if row["status"] != "interrupted":
        try:
            write_json_atomic(path, row)
        except (OSError, ValueError, TypeError):
            logger.exception("重训结果回执写入失败 job=%s", row["job_id"])
    # 训练线程返回时可能已发生文件替换、删除或登记失败，与重启恢复共用核实逻辑。
    current = runtime_state.get(_NAMESPACE, row["job_id"])
    if not current or current.get("status") != "running":
        return None
    result = _commit_checked(current, row)
    if result:
        _remove_receipt(path)
        _clean_publication(result)
    return result


def _clean_publication(row: dict) -> None:
    from backend.api import training

    retrain_cleanup.clean_one(runtime_state, training.ARTIFACT_DIR, row)


def cleanup_publications() -> None:
    """仅遍历仍有工作区凭据的任务。终态提交和清理之间再次退出也能继续。"""
    try:
        with closing(sqlite3.connect(runtime_state.db_path, timeout=5)) as db:
            candidates = db.execute(
                "SELECT task.entity_id, json_extract(task.payload, '$.model_id') "
                "FROM runtime_state AS work JOIN runtime_state AS task ON work.entity_id=task.entity_id "
                "WHERE work.namespace=? AND task.namespace=? AND json_valid(task.payload) "
                "AND json_extract(task.payload, '$.status') IN ('interrupted','retrain_failed','retrained')",
                (retrain_cleanup.NAMESPACE, _NAMESPACE),
            ).fetchall()
    except sqlite3.Error:
        logger.exception("暂时无法读取重训工作区清理记录")
        return
    for attempt, model in candidates:
        if not isinstance(model, str) or not model:
            continue
        try:
            lock = worker_lock(model)
            if lock is not None:
                with lock:
                    row = runtime_state.get(_NAMESPACE, attempt)
                    if isinstance(row, dict) and row.get("job_id") == attempt and row.get("model_id") == model:
                        _clean_publication(row)
        except (OSError, sqlite3.Error, ValueError):
            logger.warning("重训工作区暂时无法核对 job=%s", attempt, exc_info=True)


def _receipt_snapshot(path: Path) -> tuple[bytes, int, int] | None:
    """只读回执目录内的独立普通文件，连同原始内容保留文件身份以复核替换和原地改写。"""
    try:
        if not stat.S_ISDIR(path.parent.lstat().st_mode):
            return None
        before = path.lstat()
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1:
            return None
        with path.open("rb") as stream:
            opened = os.fstat(stream.fileno())
            if not os.path.samestat(before, opened):
                raise OSError("回执在读取时被替换")
            data = stream.read()
        return data, opened.st_dev, opened.st_ino
    except FileNotFoundError:
        return None


def _parse_receipt(data: bytes) -> dict | None:
    result = json.loads(data.decode("utf-8"))
    # json.loads 接受 NaN 和会溢出为 Infinity 的数字，不能让坏回执回滚整批恢复。
    json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return result if isinstance(result, dict) else None


def _receipt_result(row: dict, result: dict) -> dict | None:
    """回执仅提供结果。任务归属、来源和巡检关联始终以持久队列为准。"""
    if (not isinstance(result, dict) or not isinstance(result.get("message"), str)
            or result.get("status") not in (
                "retrained", "not_improved", "no_data", "unsupported", "model_missing", "retrain_failed",
            ) or row.get("kind") not in ("manual", "auto")
            or any(result.get(k) != row.get(k) for k in ("job_id", "model_id", "kind"))
            or any(k in result and result[k] != row.get(k) for k in (
                "training_job_id", "training_dataset_id", "inspection_id", "review_inspection_id",
            ))):
        return None
    outcome = changed(row, result["status"], result["message"])
    if isinstance(result.get("updated_at"), str):
        outcome["updated_at"] = result["updated_at"]
    if result["status"] == "retrained" and isinstance(result.get("new_model_id"), str):
        outcome["new_model_id"] = result["new_model_id"]
    if result["status"] in ("retrained", "not_improved") and isinstance(result.get("comparison"), dict):
        outcome["comparison"] = result["comparison"]
    return outcome


def _matches_receipt(path: Path, snapshot, evidence: dict) -> bool:
    owner = evidence.get("receipt") if isinstance(evidence, dict) else None
    if not isinstance(owner, dict) or "job_id" in evidence:
        return False
    retrain_cleanup.checked_parent(path.parent, owner)
    return (snapshot is not None and snapshot[2] == owner.get("inode")
            and hashlib.sha256(snapshot[0]).hexdigest() == owner.get("sha256"))


def _completed(row: dict) -> dict | None:
    path = _receipt(row["job_id"])
    snapshot = _receipt_snapshot(path)
    evidence = runtime_state.get(_RECEIPT_CLEANUP, path.stem)
    if evidence is not None and not _matches_receipt(path, snapshot, evidence):
        return None
    if snapshot is None:
        return None
    try:
        result = _parse_receipt(snapshot[0])
    except (ValueError, RecursionError):
        logger.warning("重训结果回执损坏 job=%s", row["job_id"])
        return None
    outcome = _receipt_result(row, result) if result else None
    if outcome:
        if _receipt_snapshot(path) != snapshot:
            raise OSError("回执在核实时被替换")
        if evidence is None:
            # 兼容升级前或状态库暂不可写时留下的完整回执。
            _remember_receipt(path, {"receipt": _receipt_owner(path, snapshot)})
    return outcome


def _same_outcome(row: dict, receipt: dict) -> bool:
    return all(row.get(k) == receipt.get(k) for k in ("status", "new_model_id", "comparison"))


def _save_receipt_cleanup(job_id: str, ticket: dict, owner: dict | None) -> None:
    path = _receipt(job_id)
    if owner is not None:
        retrain_cleanup.checked_parent(path.parent, owner)
    runtime_state.put(_RECEIPT_CLEANUP, path.stem, dict(ticket, job_id=job_id, receipt=owner))


def _retire_receipt(path: Path) -> None:
    # 清理权只使用一次。之后才出现的同名同内容文件也不能在下次扫描时认领。
    runtime_state.put(_RECEIPT_CLEANUP, path.stem, {"retired": True})


def _remove_receipt(path: Path, *, db=None) -> None:
    """正常完成、重启恢复和残留清理均需核对已提交的终态，不能仅凭文件名删除。"""
    try:
        snapshot = _receipt_snapshot(path)
        if snapshot is None:
            return
        payload = _parse_receipt(snapshot[0])
        job_id = payload.get("job_id") if payload else None
        if not isinstance(job_id, str) or _receipt(job_id) != path:
            return
        row = _read(db, job_id) if db is not None else runtime_state.get(_NAMESPACE, job_id)
        if not (isinstance(row, dict) and isinstance(row.get("model_id"), str)
                and _same_outcome(row, payload) and _receipt_result(row, payload)):
            return
        # finish 和运行中任务的恢复已经持锁，启动时的独立扫描需要自行取得模型锁。
        lock = worker_lock(row["model_id"]) if db is not None else nullcontext()
        if lock is None:
            return
        with lock:
            evidence = runtime_state.get(_RECEIPT_CLEANUP, path.stem)
            if evidence is None:
                _remember_receipt(path, {"receipt": _receipt_owner(path, snapshot)})
                evidence = runtime_state.get(_RECEIPT_CLEANUP, path.stem)
            if not _matches_receipt(path, snapshot, evidence) or _receipt_snapshot(path) != snapshot:
                return
            info = path.lstat()
            if (info.st_dev, info.st_ino) != snapshot[1:] or info.st_nlink != 1:
                return
            owner = evidence["receipt"]
            isolated_delete.remove_verified(path, info, owner["sha256"],
                                            save=lambda t: _save_receipt_cleanup(job_id, t, owner))
            _retire_receipt(path)
    except (OSError, sqlite3.Error, ValueError, RecursionError):
        logger.warning("无法核对或清理重训回执 file=%s", path.name)


def _resume_receipt(db, ticket: dict) -> None:
    job_id = ticket["job_id"]
    path = _receipt(job_id)
    try:
        row = _read(db, job_id)
        if not isinstance(row, dict) or not isinstance(row.get("model_id"), str):
            return
        lock = worker_lock(row["model_id"])
        if lock is None:
            return
        with lock:
            if runtime_state.get(_RECEIPT_CLEANUP, path.stem) != ticket:
                return
            owner = ticket.get("receipt")
            if owner is not None:
                retrain_cleanup.checked_parent(path.parent, owner)
            if isolated_delete.resume(path, ticket, lambda t: _save_receipt_cleanup(job_id, t, owner)):
                _retire_receipt(path)
            else:
                # 移动前中断也不能丢掉已验证的原件身份，否则重扫时会认领同名替换件。
                if owner is None:
                    snapshot = _receipt_snapshot(path)
                    if (not snapshot or snapshot[2] != ticket.get("inode")
                            or hashlib.sha256(snapshot[0]).hexdigest() != ticket.get("sha256")):
                        return
                    owner = _receipt_owner(path, snapshot)
                runtime_state.put(_RECEIPT_CLEANUP, path.stem, {"receipt": owner})
    except isolated_delete.RetainedConflict:
        return
    except (OSError, ValueError, sqlite3.Error):
        logger.warning("已保留待核实的隔离回执 job=%s", job_id)


def cleanup_committed_receipts() -> None:
    """服务可能在提交终态后、清理回执前退出。只清理与已提交任务相符的残留文件。"""
    directory = runtime_state.root / "retrain_results"
    try:
        if not directory.is_dir() or directory.is_symlink():
            return
        with closing(sqlite3.connect(runtime_state.db_path, timeout=5)) as db:
            # 先恢复未完成的隔离，再扫描原名。只读取有在途操作的凭据。
            pending = db.execute(
                "SELECT payload FROM runtime_state WHERE namespace=? AND json_valid(payload) "
                "AND json_type(payload, '$.job_id')='text'", (_RECEIPT_CLEANUP,),
            ).fetchall()
            for (payload,) in pending:
                _resume_receipt(db, json.loads(payload))
            for path in directory.glob("*.json"):
                if not path.name.startswith("._"):
                    _remove_receipt(path, db=db)
    except (OSError, sqlite3.Error):
        logger.exception("暂时无法清理已提交的重训回执")


def _run_time(row: dict) -> datetime:
    if (row.get("kind") not in ("manual", "auto") or not row["model_id"].strip()
            or row.get("queue_version", 1) != 1 or not isinstance(row.get("updated_at"), str)
            or not isinstance(row.get("next_run"), str)
            or (row.get("inspection_id") is not None and not isinstance(row["inspection_id"], str))
            or ("review_sampling" in row and not isinstance(row["review_sampling"], dict))):
        raise ValueError("任务字段无效")
    when = datetime.fromisoformat(row["next_run"])
    if when.tzinfo is None:
        raise ValueError("计划时间缺少时区")
    return when.astimezone(timezone.utc)


def recovery_plan(now: datetime, running_ids: set[str]) -> tuple[list[tuple[dict, datetime]], list[dict]]:
    """仅投递尚未领取的任务。执行中的请求要在事务外单独核实文件。"""
    now = now.astimezone(timezone.utc)
    pending = {}
    unresolved = []
    with _transaction() as db:
        # 批量巡检会按模型查询或撤销队列，避免为每个模型扫描一次全部历史。
        db.execute(
            "CREATE INDEX IF NOT EXISTS mlops_active_retrains "
            f"ON runtime_state(json_extract(payload, '$.model_id')) WHERE {_ACTIVE_FILTER}"
        )
        db.execute(
            "CREATE INDEX IF NOT EXISTS mlops_retrains_by_model "
            "ON runtime_state(json_extract(payload, '$.model_id')) "
            f"WHERE namespace='{_NAMESPACE}' AND json_valid(payload)"
        )
        for row in _active(db):
            if row["status"] == "running":
                if row["job_id"] not in running_ids:
                    unresolved.append(row)
                continue
            try:
                when = _run_time(row)
            except (ValueError, OverflowError):
                _write(db, changed(row, "interrupted", "任务记录或计划时间无效，无法恢复"))
                continue
            if _already_reviewed(db, row):
                _write(db, changed(row, "skipped", "该巡检报告已触发过重训"))
                continue
            # 旧版本从未承诺持久排队，可能遗留多个月前前端已显示中断的记录。
            if "queue_version" not in row and (now - when).total_seconds() > (600 if row["kind"] == "manual" else 3600):
                _write(db, changed(row, "interrupted", "旧版任务超过原调度宽限期，未自动执行"))
                continue
            model = row["model_id"]
            # 兼容旧版非原子排队时留下的重复记录，手动优先，同类取最近一次。
            priority = _priority(row)
            if model in pending:
                previous, _, weight = pending[model]
                if weight >= priority:
                    _write(db, changed(row, "cancelled", "已有优先级更高的重训请求"))
                    continue
                _write(db, changed(previous, "cancelled", "已有优先级更高的重训请求"))
            pending[model] = (row, when, priority)
    return [(row, when) for row, when, _ in pending.values()], unresolved


def _commit_checked(row: dict, receipt: dict | None = None) -> dict | None:
    """调用方持有模型锁。先核实文件，再将候选登记与重训终态一起提交。"""
    from backend.api import training

    # 卷缺失不能等价为候选文件缺失，否则会永久清掉复评依据。
    workspace = runtime_state.get(retrain_cleanup.NAMESPACE, row["job_id"]) if "_evaluation" in row else None
    if workspace is not None:
        retrain_cleanup.checked_parent(training.ARTIFACT_DIR, workspace, verifying=True)
    verified = retrain_publication.verify(row) if "_evaluation" in row else None
    if receipt is not None:
        receipt = _receipt_result(row, receipt)
    elif not verified:
        receipt = _completed(row)
    # 复核大文件时只持有 WAL 读快照。并发提交使快照失效时由下轮核验重试。
    with _transaction(deferred=verified is not None) as db:
        if _read(db, row["job_id"]) != row:
            return None
        result = None
        if verified:
            if retrain_publication.reconcile_job(db, row, verified):
                result = changed(row, **verified.outcome)
                if receipt and _same_outcome(result, receipt):
                    result["message"] = receipt["message"]
        elif receipt and (
            ("_evaluation" not in row and "training_job_id" not in row) or receipt["status"] == "retrain_failed"
        ):
            # 只允许旧版无候选关联的任务凭回执确认成功。新任务的成功必须由复评和文件证实。
            result = receipt
        if result is None:
            result = changed(row, "interrupted", "上次执行中断，无法确认模型已保存，请核实后再决定是否重训")
        if workspace is not None:
            # 文件核验期间卷也可能被卸载或替换。此时必须一起回滚候选登记。
            retrain_cleanup.checked_parent(training.ARTIFACT_DIR, workspace, verifying=True)
        result.pop("_evaluation", None)
        _write(db, result)
    return result


def _resolve_running(row: dict) -> None:
    # 模型锁覆盖文件核验和写回。读取大模型时不占用 SQLite 写锁，其他模型仍可排队或提交。
    lock = worker_lock(row["model_id"])
    if lock is None:
        return
    with lock:
        job_id = row["job_id"]
        if runtime_state.get(_NAMESPACE, job_id) != row:
            return
        if _commit_checked(row):
            _remove_receipt(_receipt(job_id))


def reconcile_running(rows: list[dict]) -> None:
    for row in rows:
        try:
            _resolve_running(row)
        except (OSError, sqlite3.Error, ValueError, OverflowError):
            logger.exception("暂时无法核实执行结果，稍后重试 job=%s", row["job_id"])


def snapshot(active: list[dict]) -> list[dict]:
    """展示所有持久化的待执行、执行中任务和最近 30 条历史，队列不可读时才使用内存状态。"""
    live = {row["job_id"]: row for row in active}
    recent = []
    try:
        with closing(sqlite3.connect(runtime_state.db_path, timeout=5)) as db, db:
            db.execute("BEGIN")
            pending = _active(db)
            rows = db.execute(
                "SELECT payload FROM runtime_state WHERE namespace = ? AND json_valid(payload) "
                "AND json_extract(payload, '$.job_id') = entity_id AND json_type(payload, '$.model_id') = 'text' "
                "AND json_type(payload, '$.status') = 'text' "
                "AND json_extract(payload, '$.status') NOT IN ('queued','running') "
                "ORDER BY json_extract(payload, '$.updated_at') DESC LIMIT ?",
                (_NAMESPACE, _HISTORY_LIMIT),
            )
            recent = [json.loads(payload) for (payload,) in rows]
            live = {row["job_id"]: row for row in pending}
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
        logger.exception("重训历史读取失败")
    rows = sorted(live.values(), key=lambda row: str(row.get("updated_at", "")), reverse=True) + recent
    return [{k: v for k, v in row.items() if k != "_evaluation"} for row in rows]
