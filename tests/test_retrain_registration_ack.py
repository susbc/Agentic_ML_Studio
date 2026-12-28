"""重训模型已经登记，但写入方没有收到 SQLite 提交成功的确认。"""

import asyncio
import errno
import sqlite3
from pathlib import Path
from unittest.mock import Mock

import joblib
import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend import scheduler
from backend.api import training
from backend.runtime_state import RuntimeStateStore
from backend.services import manual_training_results as files
from backend.services import mlops_retrains as retrains
from tests.test_auto_retrain import _manual, retrain_env as retrain_env
from tests.test_retrain_publication import queue as queue


@pytest.mark.parametrize("method", ["rename", "copy"])
@pytest.mark.parametrize("recovery", ["read_back", "finish", "restart"])
def test_lost_registration_ack_preserves_committed_model(queue, retrain_env, monkeypatch, method, recovery):
    _manual(retrain_env)
    old = training.ARTIFACT_DIR / "old.joblib"
    old_signature = files.file_signature(old)
    attempt = asyncio.run(scheduler.schedule_manual_retrain("manual:old", None, {"source": "prediction_log"}))
    original, = scheduler.scheduler.get_jobs()
    scheduler.scheduler.remove_job(original.id)

    unsupported = OSError(errno.EOPNOTSUPP, "不支持硬链接")
    monkeypatch.setattr(Path, "hardlink_to", Mock(side_effect=unsupported))
    if method == "copy":
        monkeypatch.setattr(files, "_rename_noreplace", Mock(side_effect=OSError(errno.ENOTSUP, "不支持排他改名")))
    operation = "_copy_exclusive" if method == "copy" else "_rename_noreplace"
    create = Mock(wraps=getattr(files, operation))
    monkeypatch.setattr(files, operation, create)
    publish = Mock(wraps=training.publish_model)
    monkeypatch.setattr(training, "publish_model", publish)
    get, put = queue.get, queue.put
    committed = []
    failed_reads = []

    def lose_ack(namespace, entity_id, payload):
        put(namespace, entity_id, payload)
        if namespace == training.JOB_NAMESPACE and payload.get("artifact_path"):
            # 用另一个连接读到已提交的登记，再让调用方收到写入异常。
            path, _ = training._manual_artifact_path(entity_id)
            committed.append((get(namespace, entity_id), files.file_signature(path)))
            raise sqlite3.OperationalError("提交后连接断开")

    def read_back(namespace, entity_id):
        # 可在登记回读、终态核验或服务重启时恢复对数据库的访问。
        if committed and (recovery == "restart" or (recovery == "finish" and not failed_reads)):
            failed_reads.append((namespace, entity_id))
            raise sqlite3.OperationalError("数据库暂不可读")
        return get(namespace, entity_id)

    with monkeypatch.context() as fault:
        fault.setattr(queue, "put", lose_ack)
        fault.setattr(queue, "get", read_back)
        asyncio.run(original.func(*original.args, **original.kwargs))

    (registered, signature), = committed
    job_id = registered["job_id"]
    path, relative = training._manual_artifact_path(job_id)
    assert registered["artifact_path"] == relative
    assert path.is_file() and files.file_signature(path) == signature
    assert joblib.load(path)["retrain_attempt_id"] == attempt["job_id"]
    row = queue.get("mlops_retrains", attempt["job_id"])
    if recovery != "read_back":
        assert failed_reads[0] == (training.JOB_NAMESPACE, job_id)
    if recovery == "restart":
        assert row["status"] == "running" and row["_evaluation"]["sha256"] == signature["sha256"]
        scheduler.send_alert.assert_not_awaited()
    else:
        assert row["status"] == "retrained"
        scheduler.send_alert.assert_awaited_once()
        assert scheduler.send_alert.await_args.kwargs["level"] == "info"

    retrain = Mock(side_effect=AssertionError("已登记的候选任务不可重新训练"))
    monkeypatch.setattr(scheduler, "run_auto_retrain", retrain)
    monkeypatch.setattr(joblib, "load", Mock(side_effect=AssertionError("恢复不应反序列化模型")))
    scheduler.send_alert.reset_mock()
    for _ in range(3):
        store = RuntimeStateStore(root=queue.root)
        monkeypatch.setattr(training, "runtime_state", store)
        monkeypatch.setattr(retrains, "runtime_state", store)
        monkeypatch.setattr(scheduler, "scheduler", AsyncIOScheduler())
        training.recover_interrupted_training_jobs()
        scheduler.setup_scheduler()
        asyncio.run(original.func(*original.args, **original.kwargs))
        assert not scheduler.active_retrains(scheduler.scheduler.get_jobs())
        result, = store.list("mlops_retrains")
        assert result["job_id"] == attempt["job_id"] and result["status"] == "retrained"
        assert result["training_job_id"] == job_id and result["new_model_id"] == f"manual:{path.stem}"
        assert not retrains._receipt(attempt["job_id"]).exists()
        assert store.get(training.JOB_NAMESPACE, job_id) == registered
        assert files.file_signature(path) == signature and files.file_signature(old) == old_signature
    publish.assert_called_once()
    create.assert_called_once()
    retrain.assert_not_called()
    joblib.load.assert_not_called()
    scheduler.send_alert.assert_not_awaited()
