"""重建调度器并重开 SQLite，验证 HTTP 请求、恢复和真实 date 触发器的衔接。"""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from threading import Event
from unittest.mock import AsyncMock, Mock

import httpx
import pandas as pd
import pytest
from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED, EVENT_JOB_MISSED, EVENT_SCHEDULER_SHUTDOWN
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI

from backend import scheduler as tasks
from backend.api import database, mlops
from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_monitoring as monitor
from backend.services import mlops_retrains as retrains

MODEL = "manual:restart"
PARAMS = {"model_version": MODEL}


@pytest.fixture
def service(tmp_path, monkeypatch):
    for name, path in {
        "SAVED_DIR": "saved", "LOGS_DIR": "logs", "PREDICTION_LOG_PATH": "logs/predictions.jsonl",
        "ONLINE_SOURCES_PATH": "sources.json", "MLOPS_SETTINGS_PATH": "settings.json",
    }.items():
        monkeypatch.setattr(monitor, name, tmp_path / path)
    for module in (tasks, mlops):
        monkeypatch.setattr(module, "list_model_records", lambda: [{"model_id": MODEL, "source": "manual_training"}])
    monkeypatch.setattr(database, "connection_target_ids", lambda: {})
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(return_value={"status": "not_improved", "message": "保留原模型"}))
    monitor.write_baseline(MODEL, pd.DataFrame({"x": range(150)}), ["x"])
    monitor.append_predictions(MODEL, [{"x": i + 500} for i in range(150)])
    app = FastAPI()
    app.include_router(mlops.router)

    @asynccontextmanager
    async def boot():
        store = RuntimeStateStore(tmp_path / "state")
        monkeypatch.setattr(retrains, "runtime_state", store)
        monkeypatch.setattr(mlops, "runtime_state", store)
        queue = AsyncIOScheduler(timezone=timezone(timedelta(hours=8)))
        monkeypatch.setattr(tasks, "scheduler", queue)
        stopped = asyncio.Event()
        queue.add_listener(lambda _: stopped.set(), EVENT_SCHEDULER_SHUTDOWN)
        tasks.start_scheduler()
        try:
            # 只让本次要验证的 date 任务运行，不依赖测试启动时恰好是几点。
            queue.pause()
            queue.pause_job("daily_drift_check")
            queue.pause_job("startup_catchup_inspection")
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                yield client
        finally:
            tasks.stop_scheduler()
            await asyncio.wait_for(stopped.wait(), timeout=5)

    return boot


async def _history(client):
    response = await client.get("/api/mlops/status")
    response.raise_for_status()
    return response.json()["retrain_jobs"]


def _fire(job_id):
    queue = tasks.scheduler
    queue.reschedule_job(job_id, trigger="date", run_date=datetime.now(queue.timezone))
    queue.resume()


async def _dispatch(job_id):
    """提前触发恢复的任务并等待 APScheduler 的完成事件，不等待实际的 04:00。"""
    queue = tasks.scheduler
    done = asyncio.get_running_loop().create_future()

    def completed(event):
        if event.job_id == job_id and not done.done():
            done.set_result(event)

    queue.add_listener(completed, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR | EVENT_JOB_MISSED)
    _fire(job_id)
    event = await asyncio.wait_for(done, timeout=5)
    assert event.code == EVENT_JOB_EXECUTED, event.exception
    assert queue.get_job(job_id) is None


def test_http_manual_request_survives_restart_with_original_identity_and_runs_once(service):
    async def run():
        async with service() as client:
            report = monitor.inspect_model(MODEL, 7, "手动巡检")["report"]
            submitted = await client.post("/api/mlops/retrain", params=PARAMS)
            submitted.raise_for_status()
            data = submitted.json()
            original = tasks.scheduler.get_job(data["job_id"])
        async with service() as client:
            tasks.start_scheduler()
            pending, = await _history(client)
            assert pending["status"] == "queued" and pending["kind"] == "manual"
            assert pending["job_id"] == data["attempt_id"]
            assert pending["inspection_id"] == report["inspection_id"]
            assert pending["next_run"] == data["scheduled_time"]
            recovered = tasks.scheduler.get_job(data["job_id"])
            scheduled = datetime.fromisoformat(data["scheduled_time"])
            # 测试进程也可能在两次启动间暂停超过 5 秒，逾期应当已经可执行。
            assert scheduled <= recovered.next_run_time <= max(scheduled, datetime.now(timezone.utc))
            assert (await client.post("/api/mlops/retrain", params=PARAMS)).status_code == 409
            await _dispatch(data["job_id"])
            # 模拟重启前已投递的旧回调延迟到达，不能再训练或覆盖完成状态。
            await original.func(*original.args, **original.kwargs)
        async with service() as client:
            assert tasks.scheduler.get_job(data["job_id"]) is None
            settled, = await _history(client)
            assert settled["status"] == "not_improved" and settled["job_id"] == data["attempt_id"]
            tasks.run_auto_retrain.assert_called_once_with(
                MODEL, attempt_id=data["attempt_id"], expected_sampling={"source": "prediction_log"},
            )
            tasks.send_alert.assert_awaited_once()

    asyncio.run(run())


def test_restored_manual_request_still_enforces_original_sampling(service):
    async def run():
        async with service() as client:
            submitted = await client.post("/api/mlops/retrain", params=PARAMS)
            submitted.raise_for_status()
        async with service() as client:
            monitor.set_online_source(MODEL, {"connection_id": "changed", "table_name": "labels"})
            await _dispatch(submitted.json()["job_id"])
            skipped, = await _history(client)
            assert skipped["status"] == "skipped" and "巡检源" in skipped["message"]
            tasks.run_auto_retrain.assert_not_called()

    asyncio.run(run())


def test_shutdown_after_worker_started_never_replays_the_attempt(service):
    started, release = Event(), Event()

    def train(*args, **kwargs):
        started.set()
        release.wait(timeout=5)
        return {"status": "not_improved", "message": "保留原模型"}

    tasks.run_auto_retrain.side_effect = train

    async def stop_during_training():
        try:
            async with service() as client:
                submitted = await client.post("/api/mlops/retrain", params=PARAMS)
                submitted.raise_for_status()
                original = tasks.scheduler.get_job(submitted.json()["job_id"])
                _fire(original.id)
                assert await asyncio.to_thread(started.wait, 5)
                running, = await _history(client)
                assert running["status"] == "running"
                return original
        finally:
            # 调度协程被 shutdown 取消时，线程池中的训练可能仍在继续。
            release.set()

    async def restart(original):
        async with service() as client:
            assert tasks.scheduler.get_job(original.id) is None
            await original.func(*original.args, **original.kwargs)
            tasks.run_auto_retrain.assert_called_once()
            row, = await _history(client)
            # 取消调度协程不能丢掉仍在执行的工作线程返回的真实结果。
            assert row["status"] == "not_improved"

    old_job = asyncio.run(stop_during_training())
    asyncio.run(restart(old_job))


@pytest.mark.parametrize("recovered_health", [True, False])
def test_restored_auto_job_rechecks_latest_report_before_training(service, recovered_health):
    async def run():
        async with service() as client:
            await tasks.check_data_drift_job()
            original, = await _history(client)
            assert original["kind"] == "auto" and original["inspection_id"]
        async with service() as client:
            pending, = await _history(client)
            assert pending["status"] == "queued" and pending["job_id"] == original["job_id"]
            if recovered_health:
                monitor.PREDICTION_LOG_PATH.unlink()
                monitor.append_predictions(MODEL, [{"x": i} for i in range(150)])
            latest = monitor.inspect_model(MODEL, 7, "手动巡检")["report"]
            assert latest["inspection_id"] != original["inspection_id"]
            await _dispatch(f"auto_retrain_{MODEL}")
            settled, = await _history(client)
            assert settled["inspection_id"] == original["inspection_id"]
            assert settled["review_inspection_id"] == latest["inspection_id"]
            if recovered_health:
                assert settled["status"] == "skipped"
                tasks.run_auto_retrain.assert_not_called()
            else:
                assert settled["status"] == "not_improved"
                tasks.run_auto_retrain.assert_called_once_with(
                    MODEL, attempt_id=original["job_id"], expected_sampling=latest["sampling"],
                )

    asyncio.run(run())


def test_manual_override_of_restored_auto_job_survives_another_restart(service):
    async def run():
        async with service() as client:
            await tasks.check_data_drift_job()
            auto, = await _history(client)
        async with service() as client:
            assert tasks.scheduler.get_job(f"auto_retrain_{MODEL}") is not None
            submitted = await client.post("/api/mlops/retrain", params=PARAMS)
            submitted.raise_for_status()
            manual = submitted.json()
        async with service() as client:
            assert tasks.scheduler.get_job(f"auto_retrain_{MODEL}") is None
            await _dispatch(manual["job_id"])
            history = {job["job_id"]: job["status"] for job in await _history(client)}
            assert history == {auto["job_id"]: "cancelled", manual["attempt_id"]: "not_improved"}
            tasks.run_auto_retrain.assert_called_once()

    asyncio.run(run())
