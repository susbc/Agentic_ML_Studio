"""用独立解释器和真实 SQLite 检查重训进程退出边界。所有训练和通知均使用替身。"""

import asyncio
import multiprocessing
import os
from unittest.mock import AsyncMock, Mock

import pytest

MODEL = "manual:process"
REPORT = "process-report"
SAMPLING = {"source": "prediction_log"}
CRASH = 73


def _worker(root, phase, ready, release):
    # spawn 继承隔离目录，重新导入运行时。os._exit 不会执行 finally 或正常停服钩子。
    from backend import scheduler as tasks

    def train(model_id, **kwargs):
        with (root / "calls").open("a", encoding="utf-8") as log:
            log.write(model_id + "\n")
        if phase == "during_training":
            ready.set()
            assert release.wait(30)
            os._exit(CRASH)
        return {"status": "not_improved", "message": "保留原模型", "comparison": {"metric": "accuracy"}}

    async def notify(*args, **kwargs):
        if phase == "after_result":
            os._exit(CRASH)

    async def run():
        tasks.run_auto_retrain = train
        tasks.send_alert = notify
        tasks.restore_retrains()
        if phase == "after_submit":
            assert await tasks.schedule_manual_retrain(MODEL, REPORT, SAMPLING)
            os._exit(CRASH)
        if phase == "before_commit":
            # 手动请求替代自动任务时，SQLite 写入和触发器注册应当一起回滚。
            tasks.scheduler.add_job = lambda *args, **kwargs: os._exit(CRASH)
            await tasks.schedule_manual_retrain(MODEL, REPORT, SAMPLING)
        job, = tasks.scheduler.get_jobs()
        tasks.scheduler.remove_job(job.id)
        if phase == "after_dispatch":
            os._exit(CRASH)
        if phase == "during_source_check":
            tasks.monitoring.get_online_source = lambda *_: os._exit(CRASH)
        if phase == "during_review":
            tasks.monitoring.health_status = lambda *_: os._exit(CRASH)
        if phase == "after_receipt":
            write = tasks.retrains.write_json_atomic

            def exit_after_write(path, payload):
                write(path, payload)
                if payload.get("status") == "not_improved":
                    os._exit(CRASH)

            tasks.retrains.write_json_atomic = exit_after_write
        await job.func(*job.args, **job.kwargs)
        raise AssertionError(f"没有到达预期的中断位置 {phase}")

    asyncio.run(run())


def _crash(root, phase, while_training=None):
    ctx = multiprocessing.get_context("spawn")
    ready, release = ctx.Event(), ctx.Event()
    child = ctx.Process(target=_worker, args=(root, phase, ready, release))
    child.start()
    try:
        if phase == "during_training":
            assert ready.wait(30), "训练线程未启动"
            while_training()
    finally:
        release.set()
        child.join(timeout=30)
        if child.is_alive():
            child.kill()
            child.join(timeout=5)
        code = child.exitcode
        child.close()
        assert code == CRASH, f"子进程未在 {phase} 位置退出"


@pytest.fixture
def service(tmp_path, monkeypatch):
    from apscheduler.schedulers.asyncio import AsyncIOScheduler

    from backend import scheduler as tasks
    from backend.runtime_state import RuntimeStateStore
    from backend.services import mlops_retrains as retrains

    for name, value in {
        "ML_ARTIFACT_ROOT": tmp_path, "ML_RUNTIME_STATE_DIR": tmp_path / "state",
        "DATABASE_CONNECTIONS_PATH": tmp_path / "connections.json",
        "FEISHU_WEBHOOK": "", "ALERT_EMAIL": "", "UPDATE_CHECK_ENABLED": "false",
    }.items():
        monkeypatch.setenv(name, str(value))
    monkeypatch.setattr(tasks.monitoring, "ONLINE_SOURCES_PATH", tmp_path / "config" / "mlops_online_sources.json")
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(return_value={"status": "no_data", "message": "无样本"}))
    monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
    monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))
    return tasks


def _old_callback(tasks, attempt):
    asyncio.run(tasks.auto_retrain_job(MODEL, attempt=attempt))


def _compete(root, barrier):
    from backend import scheduler as tasks

    def train(*args, **kwargs):
        with (root / "calls").open("a", encoding="utf-8") as log:
            log.write(MODEL + "\n")
        return {"status": "no_data", "message": "无样本"}

    tasks.run_auto_retrain = train
    tasks.send_alert = AsyncMock()
    barrier.wait(timeout=30)
    row = asyncio.run(tasks.schedule_manual_retrain(MODEL, REPORT, SAMPLING))
    if row:
        (root / row["job_id"]).touch()
    barrier.wait(timeout=30)
    tasks.scheduler.remove_all_jobs()
    tasks.restore_retrains()
    job, = tasks.scheduler.get_jobs()
    barrier.wait(timeout=30)
    asyncio.run(job.func(*job.args, **job.kwargs))


def test_two_processes_submit_restore_and_dispatch_one_request(service, tmp_path):
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    workers = [ctx.Process(target=_compete, args=(tmp_path, barrier)) for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        for worker in workers:
            worker.join(timeout=45)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join(timeout=5)
            worker.close()
    service.restore_retrains()
    row, = service.retrains.snapshot([])
    assert (tmp_path / row["job_id"]).exists()
    assert row["status"] == "no_data"
    assert (tmp_path / "calls").read_text(encoding="utf-8").splitlines() == [MODEL]
    assert not service.scheduler.get_jobs()


def test_committed_manual_job_survives_repeated_crashes_before_training(service, tmp_path):
    _crash(tmp_path, "after_submit")
    row, = service.retrains.snapshot([])
    assert row["status"] == "queued" and row["inspection_id"] == REPORT
    for phase in ("after_dispatch", "during_source_check"):
        _crash(tmp_path, phase)
    assert not (tmp_path / "calls").exists()
    service.restore_retrains()
    job, = service.scheduler.get_jobs()
    assert job.kwargs["attempt"]["job_id"] == row["job_id"]
    service.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    _old_callback(service, row)
    service.restore_retrains()
    assert not service.active_retrains(service.scheduler.get_jobs())
    service.run_auto_retrain.assert_called_once_with(MODEL, attempt_id=row["job_id"], expected_sampling=SAMPLING)
    service.send_alert.assert_awaited_once()
    assert service.retrains.snapshot([])[0]["status"] == "no_data"


def test_process_exit_during_manual_override_preserves_auto_review(service, tmp_path):
    assert asyncio.run(service.schedule_auto_retrain(MODEL, inspection_id=REPORT))
    auto, = service.retrains.snapshot([])
    service.scheduler.remove_all_jobs()
    _crash(tmp_path, "before_commit")
    service.restore_retrains()
    job, = service.scheduler.get_jobs()
    assert job.kwargs["attempt"]["job_id"] == auto["job_id"]
    assert service.retrains.snapshot([]) == [auto]


def test_crash_while_reviewing_drift_does_not_consume_inspection(service, tmp_path, monkeypatch):
    assert asyncio.run(service.schedule_auto_retrain(MODEL, inspection_id=REPORT))
    original, = service.scheduler.get_jobs()
    service.scheduler.remove_job(original.id)
    _crash(tmp_path, "during_review")
    assert not service.retrains.was_consumed(MODEL, REPORT)
    service.restore_retrains()
    job, = service.scheduler.get_jobs()
    assert job.kwargs["attempt"]["job_id"] == original.kwargs["attempt"]["job_id"]
    report = {
        "inspection_id": REPORT, "sampling": SAMPLING,
        "features": {"x": {"psi": 0.9, "severity": "critical"}},
        "summary": {"total_features": 1, "needs_retrain": True},
    }
    monkeypatch.setattr(service.monitoring, "health_status", lambda *_: ("需重训", report))
    service.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    asyncio.run(original.func(*original.args, **original.kwargs))
    service.run_auto_retrain.assert_called_once_with(
        MODEL, attempt_id=original.kwargs["attempt"]["job_id"], expected_sampling=SAMPLING,
    )
    assert service.retrains.was_consumed(MODEL, REPORT)
    assert not asyncio.run(service.schedule_auto_retrain(MODEL, inspection_id=REPORT))


@pytest.mark.parametrize(("phase", "status"), [
    ("during_training", "interrupted"),
    ("after_receipt", "not_improved"),
    ("after_result", "not_improved"),
])
def test_overlapping_process_then_crash_never_replays_started_job(service, tmp_path, phase, status):
    row = asyncio.run(service.schedule_manual_retrain(MODEL, REPORT, SAMPLING))
    service.scheduler.remove_all_jobs()

    def check_other_scheduler():
        # 工作进程仍在训练，另一个启动中的调度器不能把它标为中断或接受同模型的重复请求。
        service.restore_retrains()
        assert service.retrains.snapshot([])[0]["status"] == "running"
        assert asyncio.run(service.schedule_manual_retrain(MODEL, REPORT, SAMPLING)) is None
        _old_callback(service, row)

    _crash(tmp_path, phase, while_training=check_other_scheduler)
    for _ in range(2):
        service.restore_retrains()
        _old_callback(service, row)
        assert not service.active_retrains(service.scheduler.get_jobs())
    last, = service.retrains.snapshot([])
    assert last["job_id"] == row["job_id"] and last["status"] == status
    if status == "not_improved":
        assert last["comparison"] == {"metric": "accuracy"}
        assert not list((tmp_path / "state" / "retrain_results").glob("*.json"))
    assert (tmp_path / "calls").read_text(encoding="utf-8").splitlines() == [MODEL]
    service.run_auto_retrain.assert_not_called()
    service.send_alert.assert_not_awaited()
