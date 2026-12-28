"""定时巡检的单模型隔离、单次重训和执行前复核。"""

import asyncio
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import ANY, AsyncMock, Mock

import pandas as pd
import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.date import DateTrigger

from backend import scheduler as tasks
from backend.runtime_state import RuntimeStateStore


@pytest.fixture
def scheduler(monkeypatch, tmp_path):
    # 只检查排队内容，绝不启动真实调度器、训练或发送外部通知。
    queue = AsyncIOScheduler(timezone=timezone(timedelta(hours=8)))
    monkeypatch.setattr(tasks, "scheduler", queue)
    monkeypatch.setattr(tasks.retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(return_value={"status": "no_data", "message": "无数据"}))
    monkeypatch.setattr(tasks.monitoring, "prune_prediction_log", Mock())
    return queue


def _report(*, critical=True, partial=False):
    return {
        "thresholds": {"low": 0.35, "high": 0.68},
        "features": {"age": {"severity": "critical" if critical else "warning", "psi": 0.71 if critical else 0.4}},
        "summary": {
            "total_features": 1,
            "drifted_features": 1,
            "critical_features": int(critical),
            "needs_retrain": critical and not partial,
        },
        "skipped_features": {"city": {"reason": "missing_column"}} if partial else {},
    }


@pytest.mark.parametrize(("hour", "day"), [(3, 15), (4, 16), (19, 16)])
def test_one_shot_retrain_at_next_local_four(monkeypatch, scheduler, hour, day):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 1, 15, hour, tzinfo=tz)

    monkeypatch.setattr(tasks, "datetime", Clock)
    assert asyncio.run(tasks.schedule_auto_retrain("manual:a"))
    assert not asyncio.run(tasks.schedule_auto_retrain("manual:a"))
    (job,) = scheduler.get_jobs()
    assert isinstance(job.trigger, DateTrigger)
    first = job.trigger.get_next_fire_time(None, Clock.now(scheduler.timezone))
    assert first == datetime(2026, 1, day, 4, tzinfo=scheduler.timezone)
    assert job.trigger.get_next_fire_time(first, first + timedelta(seconds=1)) is None


@pytest.mark.parametrize(
    ("health", "should_run"),
    [
        (("需重训", _report()), True),
        (("健康", None), False),
        (("数据源异常", _report()), False),
        (("需重训", _report(critical=False)), False),
        (("需重训", _report(partial=True)), False),
        (("需重训", None), False),
        (OSError("report unreadable"), False),
    ],
)
def test_automatic_job_rechecks_current_health(monkeypatch, scheduler, health, should_run):
    asyncio.run(tasks.schedule_auto_retrain("manual:a"))
    (job,) = scheduler.get_jobs()
    status = Mock(side_effect=[health])
    monkeypatch.setattr(tasks.monitoring, "health_status", status)
    asyncio.run(job.func(*job.args, **job.kwargs))
    status.assert_called_once_with("manual:a")
    assert tasks.run_auto_retrain.call_count == int(should_run)


def test_catchup_and_daily_use_same_thresholds_and_actions(monkeypatch, scheduler):
    def inspect(record, days, source, **kwargs):
        assert days == 7
        key = record["model_id"]
        report = _report(critical=key != "warning", partial=key == "partial")
        if key == "partial":
            del report["summary"]["critical_features"]
        return {"model_id": key, "status": "ok", "report": report}

    models = ["existing", "critical", "partial", "warning"]
    monkeypatch.setattr(tasks, "list_model_records", lambda: [{"model_id": key} for key in models])
    monkeypatch.setattr(tasks.monitoring, "today_report", lambda key, **kwargs: {} if key == "existing" else None)
    inspect_record = Mock(side_effect=inspect)
    monkeypatch.setattr(tasks.monitoring, "inspect_record", inspect_record)
    for run, source, expected in (
        (tasks.catchup_inspection_job, "补跑巡检", models[1:]),
        (tasks.check_data_drift_job, "每日巡检", models),
    ):
        inspect_record.reset_mock()
        tasks.send_alert.reset_mock()
        asyncio.run(run())
        assert [(c.args[0]["model_id"], c.kwargs["source"]) for c in inspect_record.call_args_list] == [
            (key, source) for key in expected
        ]
        assert tasks.send_alert.await_count == len(expected)
        critical, partial, warning = tasks.send_alert.await_args_list[-3:]
        assert critical.kwargs["level"] == partial.kwargs["level"] == "critical"
        assert "PSI ≥ 0.68" in critical.args[1]
        assert "严重漂移" in partial.args[1] and "不触发自动重训" in partial.args[1]
        assert warning.kwargs["level"] == "warning" and "PSI ≥ 0.35" in warning.args[1]
        assert sorted(j.args[0] for j in scheduler.get_jobs()) == sorted(expected[:-2])


def test_real_catchup_is_idempotent_and_failed_recheck_blocks_old_report(monkeypatch, scheduler, tmp_path):
    monitoring = tasks.monitoring
    monkeypatch.setattr(monitoring, "SAVED_DIR", tmp_path / "saved")
    monkeypatch.setattr(monitoring, "LOGS_DIR", tmp_path / "logs")
    monkeypatch.setattr(monitoring, "PREDICTION_LOG_PATH", tmp_path / "logs" / "prediction_log.jsonl")
    record = {"model_id": "manual:catchup"}
    monkeypatch.setattr(tasks, "list_model_records", lambda: [record])
    model_id = record["model_id"]
    monitoring.write_baseline(model_id, pd.DataFrame({"x": range(1000)}), ["x"])
    monitoring.append_predictions(model_id, [{"x": i + 2000} for i in range(200)])
    asyncio.run(tasks.catchup_inspection_job())
    asyncio.run(tasks.catchup_inspection_job())
    assert tasks.send_alert.await_count == 1
    assert monitoring.latest_report(model_id)["summary"]["needs_retrain"] is True
    (job,) = scheduler.get_jobs()

    monkeypatch.setattr(monitoring, "online_frame", Mock(side_effect=OSError("offline")))
    assert monitoring.inspect_record(record, 7, "手动巡检")["status"] == "online_source_error"
    asyncio.run(job.func(*job.args, **job.kwargs))
    tasks.run_auto_retrain.assert_not_called()


def test_failures_are_isolated_across_models_and_notification_channels(monkeypatch, scheduler):
    models = ["notify_failed", "bad_data", "schedule_failed", "last"]
    monkeypatch.setattr(tasks, "list_model_records", lambda: [{"model_id": key} for key in models])
    tasks.monitoring.prune_prediction_log.side_effect = OSError("log rotation")
    tasks.send_alert.side_effect = [RuntimeError("offline"), None, None]
    original_schedule = tasks.schedule_auto_retrain

    async def schedule(model_id):
        if model_id == "schedule_failed":
            raise RuntimeError("queue unavailable")
        return await original_schedule(model_id)

    prior_alerts = []

    def inspect(record, days, source, **kwargs):
        if record["model_id"] == "bad_data":
            prior_alerts.append(tasks.send_alert.await_count)
            raise ValueError("bad data")
        return {"status": "ok", "report": _report()}

    monkeypatch.setattr(tasks, "schedule_auto_retrain", schedule)
    monkeypatch.setattr(tasks.monitoring, "inspect_record", inspect)
    asyncio.run(tasks.check_data_drift_job())

    assert prior_alerts == [1]
    assert [job.args[0] for job in scheduler.get_jobs()] == ["notify_failed", "last"]
    assert tasks.send_alert.await_count == 3
    assert "自动重训调度失败" in tasks.send_alert.await_args_list[1].args[1]


def test_recovery_or_unavailable_data_cancels_pending_job(monkeypatch, scheduler):
    models = ["recovered", "source_error", "partial"]
    for key in models:
        asyncio.run(tasks.schedule_auto_retrain(key))
    monkeypatch.setattr(tasks, "list_model_records", lambda: [{"model_id": key} for key in models])
    normal = {"summary": {"critical_features": 0, "drifted_features": 0, "needs_retrain": False}}
    results = [
        {"status": "ok", "report": normal},
        {"status": "online_source_error", "message": "数据库断连"},
        {"status": "ok", "report": _report(partial=True)},
    ]
    monkeypatch.setattr(tasks.monitoring, "inspect_record", Mock(side_effect=results))
    asyncio.run(tasks.check_data_drift_job())
    assert not scheduler.get_jobs()


def test_pending_manual_job_takes_priority_and_does_not_need_drift(monkeypatch, scheduler):
    key = "manual:demo"
    asyncio.run(tasks.schedule_auto_retrain(key))
    (auto,) = scheduler.get_jobs()
    manual = scheduler.add_job(tasks.auto_retrain_job, "date", args=[key], id=tasks.manual_retrain_job_id(key))
    monkeypatch.setattr(tasks.monitoring, "health_status", Mock(return_value=("需重训", _report())))
    asyncio.run(auto.func(*auto.args, **auto.kwargs))
    tasks.run_auto_retrain.assert_not_called()

    tasks.cancel_auto_retrain(key)
    assert not asyncio.run(tasks.schedule_auto_retrain(key))
    assert scheduler.get_jobs() == [manual]
    monkeypatch.setattr(tasks.monitoring, "health_status", Mock(return_value=("健康", None)))
    asyncio.run(manual.func(*manual.args))
    tasks.run_auto_retrain.assert_called_once_with(key, attempt_id=ANY)


def test_same_model_cannot_retrain_concurrently_and_unlocks_after_failure(scheduler):
    started, finish = Event(), Event()
    key = "manual:one"

    def retrain(model_id, *, attempt_id):
        started.set()
        finish.wait(timeout=5)
        raise RuntimeError("training failed")

    tasks.run_auto_retrain.side_effect = retrain

    async def run():
        first = asyncio.create_task(tasks.auto_retrain_job(key))
        try:
            assert await asyncio.to_thread(started.wait, 3)
            assert tasks.is_retraining(key)
            assert not await tasks.schedule_auto_retrain(key)
            await tasks.auto_retrain_job(key)
        finally:
            finish.set()
            await first

    asyncio.run(run())
    tasks.run_auto_retrain.assert_called_once_with(key, attempt_id=ANY)
    assert not tasks.is_retraining(key)
    assert tasks.send_alert.await_args.kwargs["level"] == "error"


@pytest.mark.parametrize("model_id", ["workflow:model_task_demo", "legacy:model_demo"])
def test_drift_alert_does_not_schedule_unsupported_retraining(scheduler, model_id):
    asyncio.run(tasks._handle_report(model_id, _report()))
    assert not scheduler.get_jobs()
    tasks.send_alert.assert_awaited_once()
    assert "不支持自动重训" in tasks.send_alert.await_args.args[1]
    assert tasks.send_alert.await_args.kwargs["level"] == "critical"
