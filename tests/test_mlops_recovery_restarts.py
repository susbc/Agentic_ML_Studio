"""重训恢复期间数据库修复、残片清理或回执清理再次遇到进程异常退出。"""

import asyncio
import json
import os
from unittest.mock import AsyncMock, Mock

import joblib
import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend import scheduler as tasks
from backend.api import training
from backend.services import mlops_retrains as retrains
from backend.services.manual_training_results import file_signature
from backend.storage import isolated_delete
from tests import test_mlops_publish_recovery as publish
from tests.test_auto_retrain import retrain_env as retrain_env


def _crash_during_repair(root):
    assert training.PROJECT_ROOT == root and retrains.runtime_state.root == root / "state"

    def before_result(db, result):
        # 先在当前事务内确认训练记录确实已经补全，再强制退出，跳过 SQLite 的正常提交。
        assert db.in_transaction and result["status"] == "retrained"
        job_id = result["training_job_id"]
        _, relative = training._manual_artifact_path(job_id)
        registration = db.execute(
            "SELECT json_extract(payload, '$.artifact_path') FROM runtime_state WHERE namespace=? AND entity_id=?",
            (training.JOB_NAMESPACE, job_id),
        ).fetchone()
        assert registration == (relative,)
        os._exit(publish.CRASH)

    retrains._write = before_result
    training.recover_interrupted_training_jobs()
    tasks.restore_retrains()
    raise AssertionError("未到达重训结果写回前的中断点")


def _crash_before_receipt_cleanup(root, phase, method):
    def before_cleanup(path):
        receipt = json.loads(path.read_text(encoding="utf-8"))
        # 用独立 SQLite 连接验证终态已经提交，回执还存在。
        committed = retrains.runtime_state.get("mlops_retrains", receipt["job_id"])
        assert committed["status"] == receipt["status"] == "retrained"
        assert committed["new_model_id"] == receipt["new_model_id"]
        os._exit(publish.CRASH)

    retrains._remove_receipt = before_cleanup
    publish._publish_and_crash(root, phase, method)


def _crash_after_removing_fragment(root, fragment):
    assert training.PROJECT_ROOT == root and retrains.runtime_state.root == root / "state"
    discard = isolated_delete._discard

    def remove(slot, *args, **kwargs):
        assert not fragment.exists() and slot.parent.parent == fragment.parent
        discard(slot, *args, **kwargs)
        if not slot.exists():
            os._exit(publish.CRASH)

    isolated_delete._discard = remove
    training.recover_interrupted_training_jobs()
    tasks.restore_retrains()
    raise AssertionError("未到达残片清理后的中断点")


@pytest.mark.parametrize("phase", ["during_copy", "before_header_commit"])
def test_copy_cleanup_resumes_when_process_dies_after_removing_fragment(retrain_env, monkeypatch, phase):
    store, root = retrain_env
    original = publish._interrupted_job(retrain_env, monkeypatch, phase, method="copy")
    job_id = original.kwargs["attempt"]["job_id"]
    running = store.get("mlops_retrains", job_id)
    candidate = store.get(training.JOB_NAMESPACE, running["training_job_id"])
    fragment, _ = training._manual_artifact_path(candidate["job_id"])
    temporary, = training.ARTIFACT_DIR.glob(".retrain-*/model.tmp")
    old = training.ARTIFACT_DIR / "old.joblib"
    old_signature = file_signature(old)
    assert fragment.is_file() and temporary.is_file()
    publish._run_until_crash(_crash_after_removing_fragment, root, fragment)
    assert not fragment.exists() and temporary.is_file()
    committed = store.get("mlops_retrains", job_id)
    assert committed["status"] == "interrupted" and not committed.get("new_model_id")

    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(side_effect=AssertionError("重复训练")))
    monkeypatch.setattr(training, "publish_model", Mock(side_effect=AssertionError("重复发布")))
    monkeypatch.setattr(joblib, "load", Mock(side_effect=AssertionError("清理不可加载模型")))
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    for _ in range(3):
        monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
        training.recover_interrupted_training_jobs()
        tasks.setup_scheduler()
        asyncio.run(original.func(*original.args, **original.kwargs))
        assert not tasks.active_retrains(tasks.scheduler.get_jobs())
        assert not fragment.exists() and not temporary.parent.exists()
        assert file_signature(old) == old_signature
        assert store.get("mlops_retrains", job_id) == committed
        assert store.get(training.JOB_NAMESPACE, candidate["job_id"]) == candidate
    tasks.run_auto_retrain.assert_not_called()
    training.publish_model.assert_not_called()
    joblib.load.assert_not_called()
    tasks.send_alert.assert_not_awaited()


@pytest.mark.parametrize("phase", ["during_repair", "before_receipt_cleanup"])
@pytest.mark.parametrize("method", ["hardlink", "rename", "copy"])
def test_repeated_crashes_keep_one_committed_publication(retrain_env, monkeypatch, phase, method):
    store, root = retrain_env
    if phase == "before_receipt_cleanup":
        # spawn 会在子进程重新导入原来的发布助手，只替换父进程启动的目标函数。
        monkeypatch.setattr(publish, "_publish_and_crash", _crash_before_receipt_cleanup)
    original = publish._interrupted_job(
        retrain_env, monkeypatch, phase if phase == "before_receipt_cleanup" else "after_replace",
        method=method,
    )
    attempt = original.kwargs["attempt"]
    current = store.get("mlops_retrains", attempt["job_id"])
    candidate = store.get(training.JOB_NAMESPACE, current["training_job_id"])
    path, relative = training._manual_artifact_path(candidate["job_id"])
    signatures = publish._model_snapshot()
    assert len(signatures) == 2 and path in signatures
    receipt = retrains._receipt(attempt["job_id"])
    unrelated = retrains._receipt("other_job")
    if phase == "during_repair":
        assert current["status"] == "running" and candidate["artifact_path"] is None
        assert not receipt.exists()
        publish._run_until_crash(_crash_during_repair, root)
        # 事务内补齐的路径必须一起回滚，后续仍需保留完整的核实依据。
        assert store.get(training.JOB_NAMESPACE, candidate["job_id"]) == candidate
        assert store.get("mlops_retrains", attempt["job_id"]) == current
    else:
        assert current["status"] == "retrained" and candidate["artifact_path"] == relative
        assert receipt.is_file()
        # 文件名对应另一个任务，内部记录却引用已提交的任务。不能采信或清除这种无关文件。
        mismatch = json.dumps({**current, "message": "归属不符的旧回执"})
        unrelated.write_text(mismatch, encoding="utf-8")

    monkeypatch.setattr(joblib, "load", Mock(side_effect=AssertionError("恢复不得加载模型")))
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(side_effect=AssertionError("重复训练")))
    monkeypatch.setattr(training, "publish_model", Mock(side_effect=AssertionError("重复发布")))
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    committed = current if current["status"] == "retrained" else None
    registration = candidate if committed is not None else None
    for _ in range(3):
        monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
        training.recover_interrupted_training_jobs()
        tasks.setup_scheduler()
        publish._assert_models_preserved(signatures)
        assert not tasks.active_retrains(tasks.scheduler.get_jobs())
        assert not receipt.exists()
        if phase == "before_receipt_cleanup":
            assert unrelated.read_text(encoding="utf-8") == mismatch
        asyncio.run(original.func(*original.args, **original.kwargs))
        result, = store.list("mlops_retrains")
        assert result["job_id"] == attempt["job_id"] and result["status"] == "retrained"
        assert result["model_id"] == publish.MODEL and result["new_model_id"] == f"manual:{path.stem}"
        assert result["training_job_id"] == candidate["job_id"]
        assert result["comparison"]["old_model_id"] == publish.MODEL and result["comparison"]["improved"] is True
        registered, = [job for job in store.list(training.JOB_NAMESPACE) if job["job_id"] != "oldjob"]
        assert registered["job_id"] == candidate["job_id"] and registered["artifact_path"] == relative
        assert registered["status"] == "completed"
        if committed is not None:
            assert result == committed and registered == registration
        committed, registration = result, registered
    joblib.load.assert_not_called()
    tasks.run_auto_retrain.assert_not_called()
    training.publish_model.assert_not_called()
    tasks.send_alert.assert_not_awaited()
