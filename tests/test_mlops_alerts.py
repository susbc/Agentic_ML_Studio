"""巡检建议、实际调度和重训结果必须能够独立核实。所有通知均由测试替身接收。"""

import asyncio
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import AsyncMock, Mock

import pytest
import requests
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi.testclient import TestClient

from backend import scheduler as tasks
from backend.api import mlops as api
from backend.main import app
from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_retrains as retrains
from backend.services.mlops_alerts import alert_details, describe_report


@pytest.fixture
def queue(monkeypatch, tmp_path):
    monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler(timezone=timezone.utc))
    monkeypatch.setattr(tasks, "ALERT_CONFIG", {})
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(return_value={"status": "no_data", "message": "无可用数据"}))
    monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))
    return tasks.scheduler


def _report():
    return {
        "inspection_id": "id-1", "model_id": "manual:x", "timestamp": "2026-12-01T01:02:03.654321",
        "thresholds": {"low": 0.17, "high": 0.39},
        "features": {"city": {"psi": 0.42, "severity": "critical"}, "age": {"psi": 0.39, "severity": "warning"}},
        "summary": {"total_features": 2, "drifted_features": 2, "critical_features": 1, "needs_retrain": True},
    }


@pytest.mark.parametrize("partial", [True, False])
def test_log_and_notice_share_the_same_frozen_decision(queue, monkeypatch, partial):
    report = _report()
    monkeypatch.setattr(tasks.monitoring, "get_psi_thresholds", Mock(side_effect=AssertionError("现有阈值不得影响历史报告")))
    monkeypatch.setattr(requests, "post", Mock())
    monkeypatch.setitem(tasks.ALERT_CONFIG, "feishu_webhook", "https://example.invalid/hook")
    if partial:
        report["skipped_features"] = {"address": {"reason": "missing_column"}}
        # 旧报告不一定保存严重漂移计数，且对部分可评估的报告可能仍给出重训建议。
        del report["summary"]["critical_features"]
    decision = describe_report(report)
    asyncio.run(tasks._handle_report("manual:x", report))
    assert decision["level"] == "critical"
    assert decision["critical"] == 1
    assert decision["needs_retrain"] is not partial
    requests.post.assert_called_once()
    body = requests.post.call_args.kwargs["json"]["content"]["text"]
    assert decision["detail"] in body
    assert "PSI ≥ 0.39" in body and "PSI ≥ 0.17" in body
    assert "age  PSI=0.3900（轻微漂移）" in body
    assert "严重 1" in body
    assert report["inspection_id"] in body and report["timestamp"] in body
    if partial:
        assert decision["result"] == "部分可评估"
        assert "不触发自动重训" in body and "已安排" not in body
        assert not queue.get_jobs()
    else:
        assert decision["result"] == "建议重训"
        assert "已安排" in body
        assert len(queue.get_jobs()) == 1


def test_legacy_alert_grades_missing_severity_using_saved_thresholds_and_ignores_invalid_psi():
    report = {
        "thresholds": {"low": 0.31, "high": 0.6}, "summary": {},
        "features": {"age": {"psi": 0.42}, "city": {"psi": None}, "weight": {"psi": 0.21}},
    }
    decision = describe_report(report)
    assert decision["level"] == "warning"
    assert decision["grades"] == {"age": "warning", "city": "unknown", "weight": "normal"}
    assert not decision["needs_retrain"]
    text = alert_details(report)
    assert "PSI=0.4200（轻微漂移）" in text
    assert "city" not in text and "weight" not in text
    del report["thresholds"]
    assert describe_report(report)["level"] == "critical"


def test_summary_flag_alone_cannot_override_an_explicit_noncritical_result(queue, monkeypatch):
    report = {
        "thresholds": {"low": 0.1, "high": 0.39},
        "summary": {"needs_retrain": True},
        "features": {"age": {"psi": 0.39, "severity": "warning"}},
        "sampling": {"source": "database", "time_column": None, "rows": 413},
    }
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    asyncio.run(tasks._handle_report("manual:x", report))
    assert not queue.get_jobs()
    assert tasks.send_alert.await_args.kwargs["level"] == "warning"
    assert "不限时间，采样 413 行" in alert_details(report)


def _status():
    return asyncio.run(api.get_mlops_status())


def _take_job(queue):
    (job,) = queue.get_jobs()
    # 模拟 APScheduler 触发 date 任务时将其从待执行列表中移除。
    queue.remove_job(job.id)
    return job


def test_auto_retrain_records_original_and_review_inspection_and_final_comparison(queue, monkeypatch):
    result = {
        "status": "not_improved", "message": "保留原模型",
        "comparison": {"metric": "mae", "old_value": 1.0, "new_value": 1.2},
    }
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    monkeypatch.setattr(tasks.monitoring, "health_status", lambda key: ("需重训", {**_report(), "inspection_id": "id-2"}))
    started, finish = Event(), Event()

    def run_one(_, *, attempt_id):
        started.set()
        finish.wait(5)
        return result

    tasks.run_auto_retrain.side_effect = run_one
    asyncio.run(tasks._handle_report("manual:x", _report()))
    before = _status()
    assert before["next_run"] is None
    (queued,) = before["retrain_jobs"]
    assert queued["kind"] == "auto" and queued["status"] == "queued"
    assert queued["inspection_id"] == "id-1"
    assert datetime.fromisoformat(queued["next_run"]).hour == 4
    job = _take_job(queue)

    async def execute():
        task = asyncio.create_task(job.func(*job.args, **job.kwargs))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            running, = (await api.get_mlops_status())["retrain_jobs"]
            assert running["status"] == "running" and running["job_id"] == queued["job_id"]
        finally:
            finish.set()
            await task

    asyncio.run(execute())
    tasks.run_auto_retrain.assert_called_once_with("manual:x", attempt_id=queued["job_id"])
    # 只恢复持久化存储，无调度器队列也可以查看真实结果。
    monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(retrains.runtime_state.root))
    settled, = _status()["retrain_jobs"]
    assert settled["status"] == "not_improved"
    assert settled["next_run"] is None
    assert settled["job_id"] == queued["job_id"]
    assert settled["inspection_id"] == "id-1" and settled["review_inspection_id"] == "id-2"
    assert settled["comparison"] == result["comparison"]


@pytest.mark.parametrize("current", [None, _report()])
def test_manual_retrain_links_only_current_report_and_cancels_auto(queue, monkeypatch, current):
    monkeypatch.setattr(api, "list_model_records", lambda: [{"model_id": "manual:x", "source": "manual_training"}])
    monkeypatch.setattr(tasks.monitoring, "health_status", lambda _: ("待巡检", current))
    asyncio.run(tasks.schedule_auto_retrain("manual:x", inspection_id="prior"))
    params = {"model_version": "manual:x"}
    response = TestClient(app).post("/api/mlops/retrain", params=params)
    assert response.status_code == 200, response.text
    manual, auto = _status()["retrain_jobs"]
    assert auto["kind"] == "auto" and auto["status"] == "cancelled"
    assert auto["inspection_id"] == "prior" and auto["next_run"] is None
    assert manual["kind"] == "manual" and manual["status"] == "queued"
    assert manual["job_id"] == response.json()["attempt_id"]
    assert manual["inspection_id"] == ("id-1" if current else None)
    job = _take_job(queue)
    asyncio.run(job.func(*job.args, **job.kwargs))
    completed, _ = _status()["retrain_jobs"]
    assert completed["status"] == "no_data"
    assert completed["job_id"] == manual["job_id"]


def test_losing_in_memory_triggers_preserves_only_queued_jobs(queue, monkeypatch):
    monkeypatch.setattr(tasks.monitoring, "health_status", lambda _: ("健康", None))
    asyncio.run(tasks.schedule_auto_retrain("manual:x"))
    job = _take_job(queue)
    asyncio.run(job.func(*job.args, **job.kwargs))
    tasks.run_auto_retrain.assert_not_called()
    asyncio.run(tasks.schedule_auto_retrain("manual:x"))
    queue.remove_all_jobs()
    pending, skipped = _status()["retrain_jobs"]
    assert pending["status"] == "queued"
    assert skipped["status"] == "skipped"
    assert pending["job_id"] != skipped["job_id"]
    assert pending["next_run"] and not skipped["next_run"]
    tasks.restore_retrains()
    restored, = queue.get_jobs()
    assert restored.kwargs["attempt"]["job_id"] == pending["job_id"]


def test_manual_success_includes_new_model_and_declares_manual_trigger(queue, monkeypatch):
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    tasks.run_auto_retrain.return_value = {
        "status": "retrained", "message": "自动重训完成", "new_model_id": "manual:new",
    }
    asyncio.run(tasks.auto_retrain_job("manual:x"))
    task, = _status()["retrain_jobs"]
    assert task["kind"] == "manual"
    assert task["new_model_id"] == "manual:new"
    assert task["message"] == "手动重训完成"
    assert "手动重训" in tasks.send_alert.await_args.args[0]
    assert task["job_id"] in tasks.send_alert.await_args.args[1]


def test_late_enqueue_cannot_overwrite_cancellation(queue):
    queued = retrains.queued("manual:x", "auto", datetime.now(timezone.utc))
    retrains.save(retrains.changed(queued, "cancelled", "撤销"))
    retrains.save(queued)
    assert _status()["retrain_jobs"][0]["status"] == "cancelled"


def test_inspection_schedule_excludes_earlier_retrain_and_retains_bounded_history(queue):
    now = datetime.now(timezone.utc)
    for i in range(32):
        item = retrains.queued(f"manual:{i}", "auto", now)
        retrains.save(retrains.changed(item, "skipped", "复核已恢复"))
    asyncio.run(tasks.schedule_auto_retrain("manual:x"))
    job, = queue.get_jobs()
    job.next_run_time = now + timedelta(minutes=1)
    inspection = queue.add_job(tasks.check_data_drift_job, "date", id="daily_drift_check")
    inspection.next_run_time = now + timedelta(hours=1)
    status = _status()
    assert status["next_run"] == str(inspection.next_run_time)
    assert len(status["retrain_jobs"]) == 31
    assert status["retrain_jobs"][0]["model_id"] == "manual:x"
    assert status["retrain_jobs"][1]["model_id"] == "manual:31"
