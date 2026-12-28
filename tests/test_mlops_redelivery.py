"""使用真实调度器验证连续启停、巡检落盘后宕机及实例上限拒绝时的任务补投。"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from apscheduler.events import (
    EVENT_JOB_EXECUTED, EVENT_JOB_MAX_INSTANCES, EVENT_JOB_SUBMITTED, EVENT_SCHEDULER_SHUTDOWN, EVENT_SCHEDULER_STARTED,
)
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend import scheduler as tasks
from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_monitoring as monitor
from backend.services import mlops_retrains as retrains

MODEL = "manual:unfinished_delivery"


@pytest.mark.parametrize("via_lifespan", [True, False], ids=["fastapi-lifespan", "scheduler"])
def test_immediate_stop_and_restart_twice_keeps_one_pending_request(tmp_path, monkeypatch, via_lifespan):
    from backend import main

    @asynccontextmanager
    async def no_mcp(_app):
        yield

    @asynccontextmanager
    async def scheduler_only(_app):
        tasks.start_scheduler()
        try:
            yield
        finally:
            tasks.stop_scheduler()

    queue = AsyncIOScheduler(timezone=timezone.utc)
    monkeypatch.setattr(tasks, "scheduler", queue)
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock())
    monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))
    monkeypatch.setattr(main, "_runtime_recovery_done", True)
    monkeypatch.setattr(main, "agent_mcp_lifespan", no_mcp)
    monkeypatch.setattr(main, "start_update_checker", Mock())
    attempt = retrains.queued(MODEL, "manual", datetime.now(timezone.utc) + timedelta(days=1))
    retrains.save(attempt)
    boot = main.app.router.lifespan_context if via_lifespan else scheduler_only

    async def run():
        started, stopped = asyncio.Event(), asyncio.Event()

        def on_start(_event):
            queue.pause_job("daily_drift_check")
            queue.pause_job("startup_catchup_inspection")
            started.set()

        queue.add_listener(on_start, EVENT_SCHEDULER_STARTED)
        queue.add_listener(lambda _: stopped.set(), EVENT_SCHEDULER_SHUTDOWN)
        for _ in range(3):
            started.clear()
            # 两轮之间故意不等待旧调度器的 shutdown 回调。
            async with boot(main.app):
                await asyncio.wait_for(started.wait(), 3)
                stopped.clear()
                assert queue.running
                active, = tasks.active_retrains(queue.get_jobs())
                assert active["job_id"] == attempt["job_id"]
                assert len(queue.get_jobs()) == 4
        await asyncio.wait_for(stopped.wait(), 3)
        assert not queue.running
        tasks.run_auto_retrain.assert_not_called()

    asyncio.run(run())


@pytest.fixture
def reports(tmp_path, monkeypatch):
    for name, path in {
        "SAVED_DIR": "saved", "LOGS_DIR": "logs", "PREDICTION_LOG_PATH": "logs/predictions.jsonl",
        "ONLINE_SOURCES_PATH": "sources.json", "MLOPS_SETTINGS_PATH": "settings.json",
    }.items():
        monkeypatch.setattr(monitor, name, tmp_path / path)
    monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))
    monkeypatch.setattr(tasks, "list_model_records", lambda: [{"model_id": MODEL, "source": "manual_training"}])
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(return_value={"status": "no_data", "message": "无数据"}))
    monitor.write_baseline(MODEL, pd.DataFrame({"x": range(150)}), ["x"])
    monitor.append_predictions(MODEL, [{"x": i + 500} for i in range(150)])

    def restart(*, tz=timezone.utc):
        queue = AsyncIOScheduler(timezone=tz)
        monkeypatch.setattr(tasks, "scheduler", queue)
        monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))
        tasks.setup_scheduler()
        asyncio.run(tasks.catchup_inspection_job())
        return tasks.active_retrains(queue.get_jobs())

    return restart


@pytest.mark.parametrize("source", ["每日巡检", "补跑巡检"])
def test_catchup_recovers_saved_automatic_report_only_once(reports, source):
    # 模拟巡检结果提交后、_handle_report 接手前宕机。
    report = monitor.inspect_model(MODEL, 7, source)["report"]
    assert report["summary"]["needs_retrain"]
    pending, = reports()
    assert pending["kind"] == "auto" and pending["inspection_id"] == report["inspection_id"]
    restored, = reports()
    assert restored["job_id"] == pending["job_id"]
    assert len(monitor.report_paths(MODEL)) == 1
    assert tasks.send_alert.await_count <= 1
    tasks.run_auto_retrain.assert_not_called()


def test_overdue_report_keeps_original_four_am_deadline_and_is_due_immediately(reports, monkeypatch):
    class Clock(datetime):
        current = datetime.now().replace(hour=3, minute=0, second=0, microsecond=0).astimezone()

        @classmethod
        def now(cls, tz=None):
            return cls.current.astimezone(tz) if tz else cls.current.replace(tzinfo=None)

    monkeypatch.setattr(monitor.mlops_history, "datetime", Clock)
    monkeypatch.setattr(tasks, "datetime", Clock)
    report = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    deadline = Clock.current.replace(hour=4)
    Clock.current = Clock.current.replace(hour=5)
    pending, = reports(tz=Clock.current.tzinfo)
    assert pending["inspection_id"] == report["inspection_id"]
    assert datetime.fromisoformat(pending["next_run"]) == deadline
    job = tasks.scheduler.get_job(f"auto_retrain_{MODEL}")
    assert job.trigger.run_date == Clock.current


def test_immediate_dispatch_waits_for_sqlite_commit_before_reading_the_request(reports, monkeypatch):
    report = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    queue = AsyncIOScheduler(timezone=timezone.utc)
    monkeypatch.setattr(tasks, "scheduler", queue)
    submitted, finished = Event(), Event()
    install = tasks._install

    def delay_commit(row, run_date):
        install(row, run_date)
        # 模拟 SQLite 慢提交。旧实现会在另一连接读到空记录并提前结束，
        # 正确的回调应等待提交，因此这里只短暂让出执行机会，不能无限等它结束。
        assert submitted.wait(5)
        finished.wait(0.2)

    def observe(event):
        if event.job_id == f"auto_retrain_{MODEL}":
            (submitted if event.code == EVENT_JOB_SUBMITTED else finished).set()

    monkeypatch.setattr(tasks, "_install", delay_commit)
    queue.add_listener(observe, EVENT_JOB_SUBMITTED | EVENT_JOB_EXECUTED)

    async def run():
        stopped = asyncio.Event()
        queue.add_listener(lambda _: stopped.set(), EVENT_SCHEDULER_SHUTDOWN)
        tasks.start_scheduler()
        try:
            queue.pause_job("daily_drift_check")
            queue.pause_job("startup_catchup_inspection")
            assert await tasks.schedule_auto_retrain(
                MODEL, inspection_id=report["inspection_id"],
                inspected_at=datetime.now(timezone.utc) - timedelta(days=2),
            )
            assert await asyncio.to_thread(finished.wait, 5)
            result, = retrains.snapshot([])
            assert result["status"] == "no_data"
            tasks.run_auto_retrain.assert_called_once_with(
                MODEL, attempt_id=result["job_id"], expected_sampling=report["sampling"],
            )
            tasks.restore_retrains()
            assert queue.get_job(f"auto_retrain_{MODEL}") is None
        finally:
            tasks.stop_scheduler()
            await asyncio.wait_for(stopped.wait(), 5)

    asyncio.run(run())


@pytest.mark.parametrize("latest", ["manual", "healthy"])
def test_catchup_does_not_replay_superseded_severe_report(reports, latest):
    assert monitor.inspect_model(MODEL, 7, "每日巡检")["report"]["summary"]["needs_retrain"]
    if latest == "healthy":
        monitor.PREDICTION_LOG_PATH.unlink()
        monitor.append_predictions(MODEL, [{"x": i} for i in range(150)])
    current = monitor.inspect_model(MODEL, 7, "手动巡检" if latest == "manual" else "补跑巡检")["report"]
    assert current["summary"]["needs_retrain"] == (latest == "manual")
    assert reports() == []
    assert len(monitor.report_paths(MODEL)) == 2
    tasks.send_alert.assert_not_awaited()


def test_yesterday_report_is_replaced_by_today_inspection_not_redelivered(reports, monkeypatch):
    class Yesterday(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.now(tz) - timedelta(days=1)

    with monkeypatch.context() as clock:
        clock.setattr(monitor.mlops_history, "datetime", Yesterday)
        prior = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    monitor.PREDICTION_LOG_PATH.unlink()
    monitor.append_predictions(MODEL, [{"x": i} for i in range(150)])
    assert reports() == []
    latest = monitor.latest_report(MODEL)
    assert latest["inspection_id"] != prior["inspection_id"] and not latest["summary"]["needs_retrain"]
    assert not retrains.runtime_state.list("mlops_retrains")
    tasks.send_alert.assert_not_awaited()


@pytest.mark.parametrize(("kind", "state", "link"), [
    ("manual", "no_data", "inspection_id"),
    ("auto", "cancelled", "inspection_id"),
    ("auto", "interrupted", "inspection_id"),
    ("auto", "skipped", "review_inspection_id"),
])
def test_catchup_never_revives_a_report_linked_to_earlier_attempts(reports, kind, state, link):
    report = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    row = retrains.queued(MODEL, kind, datetime.now(timezone.utc), "older")
    row[link] = report["inspection_id"]
    retrains.save(retrains.changed(row, state, "已处理"))
    # 关联必须追溯所有记录，不能被页面最近 30 条历史的展示上限截断。
    for i in range(31):
        other = retrains.queued(f"manual:other{i}", "manual", datetime.now(timezone.utc) + timedelta(seconds=5))
        retrains.save(retrains.changed(other, "no_data", "无样本"))
    assert reports() == []
    assert len(retrains.runtime_state.list("mlops_retrains")) == 32
    tasks.send_alert.assert_not_awaited()


def test_next_request_is_redelivered_when_previous_alert_blocks_the_date_trigger(tmp_path, monkeypatch):
    model = "manual:slow_alert"
    key = tasks.manual_retrain_job_id(model)
    queue = AsyncIOScheduler(timezone=timezone.utc)
    monkeypatch.setattr(tasks, "scheduler", queue)
    monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))
    monkeypatch.setattr(tasks.monitoring, "ONLINE_SOURCES_PATH", tmp_path / "sources.json")
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(return_value={"status": "no_data", "message": "无数据"}))

    async def run():
        sending, release, blocked, recovered, stopped = (asyncio.Event() for _ in range(5))
        finished = asyncio.Queue()
        messages = []

        async def notify(_title, message, **kwargs):
            messages.append(message)
            sending.set()
            await release.wait()

        def observe(event):
            if event.code == EVENT_SCHEDULER_SHUTDOWN:
                stopped.set()
            elif event.job_id == key:
                if event.code == EVENT_JOB_MAX_INSTANCES:
                    blocked.set()
                elif event.code == EVENT_JOB_EXECUTED:
                    finished.put_nowait(event)
            elif event.job_id == tasks._RECOVERY_JOB:
                if event.code == EVENT_JOB_SUBMITTED:
                    # 恢复完成后先核实原编号，避免机器暂停期间计划时刻已到。
                    queue.pause()
                elif event.code == EVENT_JOB_EXECUTED:
                    recovered.set()

        def dispatch(job_id):
            queue.reschedule_job(job_id, trigger="date", run_date=datetime.now(queue.timezone))
            queue.resume()

        monkeypatch.setattr(tasks, "send_alert", notify)
        queue.add_listener(
            observe, EVENT_JOB_MAX_INSTANCES | EVENT_JOB_EXECUTED | EVENT_JOB_SUBMITTED | EVENT_SCHEDULER_SHUTDOWN,
        )
        tasks.start_scheduler()
        try:
            queue.pause()
            queue.pause_job("daily_drift_check")
            queue.pause_job("startup_catchup_inspection")
            first = await tasks.schedule_manual_retrain(model, None, {"source": "prediction_log"})
            dispatch(key)
            await asyncio.wait_for(sending.wait(), 5)
            # 第一次训练已结束，但发送通知的协程仍占用同一个调度器作业编号。
            queue.pause()
            second = await tasks.schedule_manual_retrain(model, None, {"source": "prediction_log"})
            assert first and second and first["job_id"] != second["job_id"]
            dispatch(key)
            await asyncio.wait_for(blocked.wait(), 5)
            assert queue.get_job(key) is None
            assert queue.get_job(tasks._RECOVERY_JOB) is not None
            release.set()
            await asyncio.wait_for(finished.get(), 5)
            dispatch(tasks._RECOVERY_JOB)
            await asyncio.wait_for(recovered.wait(), 5)
            assert queue.get_job(key).kwargs["attempt"]["job_id"] == second["job_id"]
            dispatch(key)
            await asyncio.wait_for(finished.get(), 5)
            assert tasks.run_auto_retrain.call_count == len(messages) == 2
            assert first["job_id"] in messages[0] and second["job_id"] in messages[1]
            assert {row["job_id"]: row["status"] for row in retrains.snapshot([])} == {
                first["job_id"]: "no_data", second["job_id"]: "no_data",
            }
            tasks.restore_retrains()
            assert queue.get_job(key) is None
        finally:
            release.set()
            tasks.stop_scheduler()
            await asyncio.wait_for(stopped.wait(), 5)

    asyncio.run(run())
