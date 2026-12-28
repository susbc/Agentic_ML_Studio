"""持久队列恢复、竞争领取、异常与旧记录兼容。"""

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import scheduler as tasks
from backend.api import mlops
from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_retrains as retrains

MODEL = "manual:recover"
UTC = timezone.utc


@pytest.fixture
def store(tmp_path, monkeypatch):
    storage = RuntimeStateStore(tmp_path / "state")
    monkeypatch.setattr(retrains, "runtime_state", storage)
    monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler(timezone=UTC))
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(return_value={"status": "no_data", "message": "无样本"}))
    monkeypatch.setattr(mlops, "list_model_records", lambda: [{"model_id": MODEL, "source": "manual_training"}])
    monkeypatch.setattr(mlops.monitoring, "ONLINE_SOURCES_PATH", tmp_path / "sources.json")
    monkeypatch.setattr(mlops.monitoring, "LOGS_DIR", tmp_path / "logs")
    return storage


def _row(model=MODEL, kind="manual", delay=120):
    return retrains.queued(model, kind, datetime.now(UTC) + timedelta(seconds=delay), "origin")


def _stored(store, row):
    return store.get("mlops_retrains", row["job_id"])


def _pending():
    return tasks.active_retrains(tasks.scheduler.get_jobs())


def _submit():
    app = FastAPI()
    app.include_router(mlops.router)
    return TestClient(app).post("/api/mlops/retrain", params={"model_version": MODEL})


def test_recovery_keeps_both_model_ids_with_the_same_file_slug(store):
    rows = [_row("manual:a:b"), _row("manual:a_b")]
    for row in rows:
        retrains.save(row)
    for _ in range(2):
        tasks.restore_retrains()
        assert {r["job_id"] for r in _pending()} == {r["job_id"] for r in rows}


def test_recovery_uses_all_queued_even_outside_history_and_is_idempotent(store):
    zone = timezone(timedelta(hours=-7))
    rows = [_row(f"manual:m{i}") for i in range(35)]
    for row in rows:
        row["next_run"] = datetime.fromisoformat(row["next_run"]).astimezone(zone).isoformat()
        retrains.save(row)
    for i in range(32):
        retrains.save(retrains.changed(_row(), "cancelled", "已撤销"))
    for _ in range(2):
        tasks.setup_scheduler()
    assert len(tasks.scheduler.get_jobs()) == 35 + 3
    assert {r["job_id"] for r in _pending()} == {r["job_id"] for r in rows}
    assert len(retrains.snapshot(_pending())) == 35 + 30
    for row in rows:
        job = tasks.scheduler.get_job(tasks.manual_retrain_job_id(row["model_id"]))
        assert job.trigger.run_date == datetime.fromisoformat(row["next_run"])
        assert job.kwargs["attempt"]["inspection_id"] == "origin"


def test_restart_handles_overdue_pending_running_and_terminal_states(store):
    overdue = _row(delay=-5)
    running = retrains.changed(_row("manual:started"), "running", "正在训练")
    retrains.save(overdue)
    retrains.save(running)
    for state in ("retrained", "no_data", "cancelled", "interrupted", "skipped", "retrain_failed"):
        retrains.save(retrains.changed(_row(f"manual:{state}"), state, state))
    tasks.setup_scheduler()
    assert [r["job_id"] for r in _pending()] == [overdue["job_id"]]
    assert _stored(store, running)["status"] == "interrupted"
    job = tasks.scheduler.get_job(tasks.manual_retrain_job_id(MODEL))
    assert job.trigger.run_date <= datetime.now(UTC) + timedelta(seconds=1)
    asyncio.run(job.func(*job.args, **job.kwargs))
    asyncio.run(job.func(*job.args, **job.kwargs))
    tasks.run_auto_retrain.assert_called_once()
    tasks.send_alert.assert_awaited_once()
    assert _stored(store, overdue)["status"] == "no_data"


def test_recovery_isolates_invalid_rows_and_prefers_latest_manual_request(store):
    invalid = [
        {**_row("manual:broken"), "next_run": "not a time"},
        {**_row("manual:bad"), "kind": "unknown"},
        {**_row("manual:wrong"), "review_sampling": []},
    ]
    for row in invalid:
        retrains.save(row)
    store.put("mlops_retrains", "mismatch", _row("manual:duplicate"))
    old, keep, auto = _row(), _row(), _row(kind="auto")
    for row in (old, keep, auto):
        retrains.save(row)
    tasks.setup_scheduler()
    assert [r["job_id"] for r in _pending()] == [keep["job_id"]]
    assert all(_stored(store, row)["status"] == "interrupted" for row in invalid)
    assert all(_stored(store, row)["status"] == "cancelled" for row in (old, auto))


def test_replayed_callback_cannot_overwrite_cancelled_or_replace_newer_attempt(store):
    assert asyncio.run(tasks.schedule_auto_retrain(MODEL))
    old, = tasks.scheduler.get_jobs()
    tasks.scheduler.remove_all_jobs()
    tasks.cancel_auto_retrain(MODEL)
    assert _stored(store, old.kwargs["attempt"])["status"] == "cancelled"
    assert asyncio.run(tasks.schedule_auto_retrain(MODEL))
    new, = tasks.scheduler.get_jobs()
    asyncio.run(old.func(*old.args, **old.kwargs))
    assert _stored(store, old.kwargs["attempt"])["status"] == "cancelled"
    assert _stored(store, new.kwargs["attempt"])["status"] == "queued"
    tasks.run_auto_retrain.assert_not_called()
    tasks.send_alert.assert_not_awaited()


def test_atomic_claim_and_stale_writes_across_connections(store):
    row = _row()
    retrains.save(row)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: retrains.claim(row), range(20)))
    assert sum(result is not None for result in results) == 1
    assert _stored(store, row)["status"] == "running"
    retrains.save(retrains.changed(row, "retrained", "完成"))
    retrains.save(retrains.changed(row, "skipped", "迟到"))
    retrains.save(row)
    assert retrains.claim(row) is None
    assert _stored(store, row)["status"] == "retrained"


def test_rollback_leaves_original_auto_job_on_manual_registration_failure(store, monkeypatch):
    asyncio.run(tasks.schedule_auto_retrain(MODEL))
    original, = _pending()
    monkeypatch.setattr(tasks.scheduler, "add_job", Mock(side_effect=RuntimeError("private error")))
    response = _submit()
    assert response.status_code == 503 and "private error" not in response.text
    assert _pending() == [original]
    assert store.list("mlops_retrains") == [original]


def test_cannot_accept_manual_retrain_without_durable_storage(store, monkeypatch, tmp_path):
    monkeypatch.setattr(store, "db_path", tmp_path / "missing" / "db.sqlite")
    response = _submit()
    assert response.status_code == 503
    assert not _pending()


def test_old_queue_limits_apply_only_to_records_from_before_the_upgrade(store):
    legacy_recent = _row("manual:recent", delay=-30)
    expired = _row("manual:expired", delay=-700)
    overdue = _row("manual:overnight", delay=-86400)
    for item in (legacy_recent, expired):
        item.pop("queue_version")
    for item in (legacy_recent, expired, overdue):
        retrains.save(item)
    tasks.setup_scheduler()
    assert {row["job_id"] for row in _pending()} == {legacy_recent["job_id"], overdue["job_id"]}
    assert _stored(store, expired)["status"] == "interrupted"
    assert _stored(store, overdue)["next_run"] == overdue["next_run"]


def test_consumed_auto_report_is_not_recovered_or_resubmitted(store):
    row = _row(kind="auto")
    retrains.save(row)
    assert retrains.claim_inspection(MODEL, row["inspection_id"], "prior")
    tasks.setup_scheduler()
    assert not _pending()
    assert _stored(store, row)["status"] == "skipped"
    assert not asyncio.run(tasks.schedule_auto_retrain(MODEL, inspection_id=row["inspection_id"]))
    assert asyncio.run(tasks.schedule_auto_retrain(MODEL, inspection_id="another"))


def test_restore_retries_temporary_read_failure_and_does_not_break_daily_checks(store, tmp_path, monkeypatch):
    row = _row()
    retrains.save(row)
    with monkeypatch.context() as broken:
        broken.setattr(store, "db_path", tmp_path / "missing" / "db.sqlite")
        tasks.setup_scheduler()
        assert tasks.scheduler.get_job("daily_drift_check")
        retry = tasks.scheduler.get_job("recover_pending_retrains")
        assert retry and not _pending()
    tasks.scheduler.remove_job(retry.id)
    retry.func(*retry.args, **retry.kwargs)
    assert [r["job_id"] for r in _pending()] == [row["job_id"]]


def test_bad_trigger_registration_does_not_block_rest_of_queue(store, monkeypatch):
    first, second = _row("manual:first"), _row("manual:second")
    for row in (first, second):
        retrains.save(row)
    register = tasks.scheduler.add_job

    def add_job(*args, **kwargs):
        if kwargs.get("id") == tasks.manual_retrain_job_id(first["model_id"]):
            raise RuntimeError("queue unavailable")
        return register(*args, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(tasks.scheduler, "add_job", add_job)
        tasks.setup_scheduler()
    assert [r["job_id"] for r in _pending()] == [second["job_id"]]
    assert _stored(store, first)["status"] == "queued"
    tasks.restore_retrains()
    assert {r["job_id"] for r in _pending()} == {first["job_id"], second["job_id"]}


def test_stale_callback_arriving_with_valid_callback_does_not_swallow_valid_job(store):
    old = _row(kind="auto")
    retrains.save(retrains.changed(old, "cancelled", "已由手动任务替代"))
    current = _row()
    retrains.save(current)

    async def dispatch_both():
        await asyncio.gather(
            tasks.auto_retrain_job(MODEL, attempt=old, recheck=True),
            tasks.auto_retrain_job(MODEL, attempt=current),
        )

    asyncio.run(dispatch_both())
    assert _stored(store, old)["status"] == "cancelled"
    assert _stored(store, current)["status"] == "no_data"
    tasks.run_auto_retrain.assert_called_once()


def test_duplicate_registrations_and_callbacks_have_one_winner(store):
    async def submit():
        rows = await asyncio.gather(*(
            tasks.schedule_manual_retrain(MODEL, "same", {"source": "prediction_log"}) for _ in range(12)
        ))
        assert sum(row is not None for row in rows) == 1
        job, = tasks.scheduler.get_jobs()
        tasks.scheduler.remove_job(job.id)
        await asyncio.gather(*(job.func(*job.args, **job.kwargs) for _ in range(12)))
        return job.kwargs["attempt"]

    row = asyncio.run(submit())
    assert _stored(store, row)["status"] == "no_data"
    tasks.run_auto_retrain.assert_called_once()
    tasks.send_alert.assert_awaited_once()


def test_durable_outcome_survives_failed_final_sqlite_write(store, monkeypatch):
    row = _row()
    retrains.save(row)
    real_write = retrains._write

    def unavailable(db, item):
        if item["status"] == "retrained":
            import sqlite3
            raise sqlite3.OperationalError("database is locked")
        real_write(db, item)

    tasks.run_auto_retrain.return_value = {
        "status": "retrained", "message": "成功", "new_model_id": "manual:new", "comparison": {"n_samples": 56},
    }
    with monkeypatch.context() as broken:
        broken.setattr(retrains, "_write", unavailable)
        asyncio.run(tasks.auto_retrain_job(MODEL, attempt=row))
    tasks.scheduler.remove_all_jobs()
    monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(store.root))
    for _ in range(3):
        tasks.restore_retrains()
        asyncio.run(tasks.auto_retrain_job(MODEL, attempt=row))
    final = _stored(store, row)
    assert final["status"] == "retrained"
    assert final["new_model_id"] == "manual:new" and final["comparison"] == {"n_samples": 56}
    assert not _pending()
    tasks.run_auto_retrain.assert_called_once()


def test_damaged_receipt_does_not_block_unrelated_pending_requests(store):
    running = retrains.changed(_row(), "running", "执行中")
    other = _row("manual:other")
    retrains.save(running)
    retrains.save(other)
    receipt = retrains._receipt(running["job_id"])
    receipt.parent.mkdir()
    receipt.write_text(json.dumps(retrains.changed(running, "retrained", "完成", score=float("nan"))))
    for _ in range(2):
        tasks.restore_retrains()
        assert _pending() == [other]
        assert _stored(store, running)["status"] == "interrupted"
    tasks.run_auto_retrain.assert_not_called()


def test_receipt_read_failure_retries_without_replaying_training(store, monkeypatch):
    running = retrains.changed(_row(), "running", "执行中")
    retrains.save(running)
    receipt = retrains._receipt(running["job_id"])
    result = retrains.changed(running, "retrained", "完成")
    retrains.write_json_atomic(receipt, result)
    with monkeypatch.context() as broken:
        broken.setattr(retrains, "_completed", Mock(side_effect=OSError("暂不可读")))
        tasks.setup_scheduler()
    assert _stored(store, running)["status"] == "running"
    retry = tasks.scheduler.get_job(tasks._RECOVERY_JOB)
    retry.func()
    assert _stored(store, running) == result
    assert not receipt.exists()
    assert not _pending()
    tasks.run_auto_retrain.assert_not_called()


def test_stale_manual_trigger_does_not_cancel_new_auto_review(store, monkeypatch):
    manual = _row()
    retrains.save(retrains.changed(manual, "no_data", "已由另一进程完成"))
    tasks._install(manual, datetime.now(UTC))
    row = _row(kind="auto")
    row["inspection_id"] = "new"
    retrains.save(row)
    report = {"inspection_id": "new", "summary": {"critical_features": 1, "needs_retrain": True}}
    monkeypatch.setattr(tasks.monitoring, "health_status", lambda _: ("需重训", report))
    asyncio.run(tasks.auto_retrain_job(MODEL, attempt=row, recheck=True))
    assert _stored(store, row)["status"] == "no_data"
    tasks.run_auto_retrain.assert_called_once()


def test_review_and_claim_are_atomic_and_can_retry_database_fault(store, monkeypatch):
    import sqlite3

    row = _row(kind="auto")
    retrains.save(row)
    report = {"inspection_id": "latest", "summary": {"critical_features": 1, "needs_retrain": True}}
    monkeypatch.setattr(tasks.monitoring, "health_status", lambda _: ("需重训", report))
    real_write = retrains._write

    def fail_review(db, state):
        if state.get("review_inspection_id") == "latest":
            raise sqlite3.OperationalError("database unavailable")
        real_write(db, state)

    with monkeypatch.context() as broken:
        broken.setattr(retrains, "_write", fail_review)
        asyncio.run(tasks.auto_retrain_job(MODEL, attempt=row, recheck=True))
    tasks.run_auto_retrain.assert_not_called()
    assert not retrains.was_consumed(MODEL, "latest")
    assert _stored(store, row)["status"] == "queued"
    tasks.restore_retrains()
    job = tasks.scheduler.get_job(f"auto_retrain_{MODEL}")
    asyncio.run(job.func(*job.args, **job.kwargs))
    assert retrains.was_consumed(MODEL, "latest")
    assert _stored(store, row)["review_inspection_id"] == "latest"
    tasks.run_auto_retrain.assert_called_once()


def test_duplicate_queued_rows_cannot_claim_same_model_concurrently(store):
    first, second = _row(), _row()
    retrains.save(first)
    retrains.save(second)
    with ThreadPoolExecutor(max_workers=2) as pool:
        claimed = list(pool.map(retrains.claim, (first, second)))
    assert sum(c is not None for c in claimed) == 1


def test_stale_trigger_cannot_block_replacement(store):
    first = asyncio.run(tasks.schedule_manual_retrain(MODEL, "old", {"source": "prediction_log"}))
    stale, = tasks.scheduler.get_jobs()
    # 另一个进程已完成任务，本进程仍有过期的内存触发器。
    retrains.save(retrains.changed(first, "no_data", "完成"))
    second = asyncio.run(tasks.schedule_manual_retrain(MODEL, "current", {"source": "prediction_log"}))
    assert second and second["job_id"] != first["job_id"]
    current, = tasks.scheduler.get_jobs()
    assert current.kwargs["attempt"] == second
    asyncio.run(stale.func(*stale.args, **stale.kwargs))
    asyncio.run(current.func(*current.args, **current.kwargs))
    tasks.run_auto_retrain.assert_called_once()


def test_memory_trigger_cannot_hide_another_workers_running_status(store):
    row = _row()
    retrains.save(row)
    tasks.restore_retrains()
    with retrains.worker_lock(MODEL):
        claimed = retrains.claim(row)
        assert retrains.snapshot(_pending()) == [claimed]


def test_surviving_scheduler_recovers_requests_committed_by_departed_process(store):
    tasks.setup_scheduler()
    # 本进程已经启动。另一进程刚提交完就退出，没有触发器或投递失败事件留在本进程。
    row = _row(delay=-1)
    with retrains.reserve(row) as accepted:
        assert accepted
    assert not _pending()
    check = tasks.scheduler.get_job(tasks._RECOVERY_JOB)
    assert check and check.trigger.interval == timedelta(seconds=30)
    for _ in range(2):
        check.func()
        assert _pending() == [row]
    job = tasks.scheduler.get_job(tasks.manual_retrain_job_id(MODEL))
    tasks.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    check.func()
    assert not _pending()
    tasks.run_auto_retrain.assert_called_once()


def test_recovered_duplicate_automatic_rows_still_have_one_eligible_winner(store, monkeypatch):
    # 旧版本可能为同一次巡检留下两条待执行记录，撤销重复项不能阻止获选任务复核。
    for _ in range(2):
        retrains.save(_row(kind="auto"))
    report = {"inspection_id": "origin", "summary": {"critical_features": 1, "needs_retrain": True}}
    monkeypatch.setattr(tasks.monitoring, "health_status", lambda _: ("需重训", report))
    tasks.restore_retrains()
    job, = tasks.scheduler.get_jobs()
    tasks.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    tasks.restore_retrains()
    tasks.run_auto_retrain.assert_called_once()
    assert {row["status"] for row in retrains.snapshot([])} == {"cancelled", "no_data"}


def test_receipt_does_not_replace_original_request_fields(store):
    running = retrains.changed(_row(), "running", "正在训练")
    retrains.save(running)
    receipt = retrains.changed(running, "no_data", "无样本", queue_version=40, next_trigger="other")
    retrains.write_json_atomic(retrains._receipt(running["job_id"]), receipt)
    tasks.restore_retrains()
    result = _stored(store, running)
    assert result["status"] == "no_data"
    assert result["queue_version"] == 1 and "next_trigger" not in result
