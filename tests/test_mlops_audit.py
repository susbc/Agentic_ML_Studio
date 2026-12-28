"""跨巡检、历史、外部数据源与延迟重训的回归检查。"""

import asyncio
import json
from datetime import timezone
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import scheduler
from backend.api import database, mlops
from backend.runtime_state import RuntimeStateStore
from backend.services import mlops_monitoring as monitor
from backend.services import mlops_retrains as retrains
from model_code.mlops_monitor import DataDriftMonitor

MODEL = "manual:origin"
OTHER = "automl:other"
SOURCE = {"connection_id": "store1", "table_name": "labels", "time_column": "created"}


@pytest.fixture
def client(tmp_path, monkeypatch):
    for key, path in {
        "SAVED_DIR": "saved", "LOGS_DIR": "logs", "PREDICTION_LOG_PATH": "logs/predictions.jsonl",
        "ONLINE_SOURCES_PATH": "sources.json", "MLOPS_SETTINGS_PATH": "settings.json",
    }.items():
        monkeypatch.setattr(monitor, key, tmp_path / path)
    monkeypatch.setattr(mlops, "list_model_records", lambda: [
        {"model_id": MODEL, "source": "manual_training"}, {"model_id": OTHER, "source": "automl"},
    ])
    monkeypatch.setattr(scheduler, "scheduler", AsyncIOScheduler(timezone=timezone.utc))
    monkeypatch.setattr(retrains, "runtime_state", RuntimeStateStore(tmp_path / "state"))
    monkeypatch.setattr(scheduler, "send_alert", AsyncMock())
    monkeypatch.setattr(scheduler, "run_auto_retrain", Mock(return_value={"status": "no_data", "message": "无数据"}))
    for model_id in (MODEL, OTHER):
        monitor.write_baseline(model_id, pd.DataFrame({"x": range(150)}), ["x"])
        monitor.append_predictions(model_id, [{"x": i + 400} for i in range(150)])
    connector = Mock()
    connector.read_monitor_window.return_value = pd.DataFrame({"x": range(400, 550)})
    monkeypatch.setattr(database, "get_connector", lambda key: connector)
    monkeypatch.setattr(mlops, "get_connector", lambda key: connector)
    app = FastAPI()
    app.include_router(mlops.router)
    return TestClient(app)


def _run_queued():
    job, = scheduler.scheduler.get_jobs()
    scheduler.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))


def test_invalid_binding_file_is_never_treated_as_unbound(client):
    monitor.ONLINE_SOURCES_PATH.write_text("{bad", encoding="utf-8")
    response = client.post("/api/mlops/inspect", json={}).json()
    assert [r["status"] for r in response["results"]] == ["online_source_error"] * 2
    assert not monitor.report_paths()
    with pytest.raises(ValueError):
        monitor.get_online_source(MODEL)
    assert client.get("/api/mlops/online-sources").status_code == 503
    assert client.put(f"/api/mlops/online-sources/{MODEL}", json=SOURCE).status_code == 503
    assert monitor.ONLINE_SOURCES_PATH.read_text() == "{bad"
    assert client.post("/api/mlops/retrain", params={"model_version": MODEL}).status_code == 400
    assert not scheduler.scheduler.get_jobs()


@pytest.mark.parametrize("bad", [None, [], {}, {"connection_id": "id"}, {**SOURCE, "limit": -2}])
def test_bad_entry_blocks_only_its_own_model(client, bad):
    monitor.ONLINE_SOURCES_PATH.write_text(json.dumps({MODEL: bad}), encoding="utf-8")
    results = client.post("/api/mlops/inspect", json={}).json()["results"]
    assert [r["status"] for r in results] == ["online_source_error", "ok"]
    assert monitor.latest_report(MODEL) is None
    assert client.get("/api/mlops/health").json()["models"][0]["健康度"] == "数据源异常"
    assert client.put(f"/api/mlops/online-sources/{MODEL}", json=SOURCE).is_success
    assert monitor.inspect_model(MODEL, 3, "手动巡检")["status"] == "ok"


def test_changed_database_connection_invalidates_auto_review_even_with_same_table(client):
    monitor.set_online_source(MODEL, SOURCE)
    report = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    assert report["summary"]["needs_retrain"]
    assert SOURCE["connection_id"] not in str(report)
    asyncio.run(scheduler._handle_report(MODEL, report))
    monitor.set_online_source(MODEL, {**SOURCE, "connection_id": "store2"})
    assert not monitor.today_report_exists(MODEL)
    url = "/api/mlops/drift-report"
    current = client.get(url, params={"model_version": MODEL}).json()
    assert current["status"] == "source_changed" and current["features"] == {}
    assert current["last_success_at"] == report["timestamp"]
    previous = client.get(url, params={"model_version": MODEL, "inspection_id": report["inspection_id"]}).json()
    assert previous["summary"]["needs_retrain"]
    _run_queued()
    scheduler.run_auto_retrain.assert_not_called()
    assert retrains.snapshot([])[0]["status"] == "skipped"
    assert monitor.inspect_model(MODEL, 7, "补跑巡检")["status"] == "ok"
    assert monitor.today_report_exists(MODEL)


def test_consumed_report_does_not_retrain_twice_after_queue_drains(client):
    report = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    for _ in range(2):
        asyncio.run(scheduler._handle_report(MODEL, report))
        if scheduler.scheduler.get_jobs():
            _run_queued()
    assert scheduler.run_auto_retrain.call_count == 1
    newer = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    asyncio.run(scheduler._handle_report(MODEL, newer))
    _run_queued()
    assert scheduler.run_auto_retrain.call_count == 2


def test_health_survives_log_read_failure_and_counts_are_unknown(client):
    monitor.PREDICTION_LOG_PATH.unlink()
    monitor.PREDICTION_LOG_PATH.mkdir()
    rows = client.get("/api/mlops/health").json()["models"]
    assert len(rows) == 2 and all(r["留存预测样本数"] is None for r in rows)


def test_only_raw_model_inputs_enter_prediction_log(client):
    artifact = {"preprocessor": object(), "feature_columns": ["x"]}
    monitor.append_predictions(MODEL, [{"x": 5, "label": 1, "unrelated": "private"}], artifact=artifact)
    assert "private" not in monitor.PREDICTION_LOG_PATH.read_text()
    assert list(monitor.online_frame_from_log(MODEL, 7)) == ["x"]


@pytest.mark.parametrize("columns", [
    ["city", "city_dist", "x", "x_stats"],
    ["city_dist", "city", "x_stats", "x"],
])
def test_real_columns_cannot_overwrite_baseline_distribution_or_stats(columns, tmp_path):
    frame = pd.DataFrame({"city": ["a"] * 150, "city_dist": range(150), "x": range(150), "x_stats": range(150)})
    drift = DataDriftMonitor()
    path = tmp_path / "raw.json"
    drift.save_baseline(drift.extract_baseline(frame, columns), path)
    report = drift.generate_drift_report(drift.load_baseline(path), frame.assign(city="b"))
    assert set(report["features"]) == set(columns)
    assert report["features"]["city"]["severity"] == "critical"
    assert not report["skipped_features"]


def test_repeated_interior_quantile_does_not_mask_mass_moving_above_it():
    baseline = [*range(-25, 0), *([0] * 950), *range(1, 26)]
    drift = DataDriftMonitor()
    assert drift.calculate_psi(baseline, baseline) == 0
    shifted = [x or 1 for x in baseline]
    assert drift.calculate_psi(baseline, shifted) > 0.2


def test_rebind_cancels_only_obsolete_automatic_review(client):
    monitor.set_online_source(MODEL, SOURCE)
    report = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    asyncio.run(scheduler._handle_report(MODEL, report))
    url = f"/api/mlops/online-sources/{MODEL}"
    assert client.put(url, json=SOURCE).is_success
    assert len(scheduler.scheduler.get_jobs()) == 1
    assert client.delete(url).is_success
    assert not scheduler.scheduler.get_jobs()
    assert retrains.snapshot([])[0]["status"] == "cancelled"
    assert monitor.health_status(MODEL) == ("待巡检", None)


def test_manual_request_checks_binding_even_without_a_report(client):
    assert client.post("/api/mlops/retrain", params={"model_version": MODEL}).is_success
    monitor.set_online_source(MODEL, SOURCE)
    _run_queued()
    scheduler.run_auto_retrain.assert_not_called()
    assert retrains.snapshot([])[0]["status"] == "skipped"


def test_retrain_rechecks_source_at_worker_handoff(client):
    monitor.set_online_source(MODEL, SOURCE)
    report = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    asyncio.run(scheduler._handle_report(MODEL, report))
    queued, = retrains.snapshot([])
    _run_queued()
    scheduler.run_auto_retrain.assert_called_once_with(
        MODEL, attempt_id=queued["job_id"], expected_sampling=report["sampling"],
    )


@pytest.mark.parametrize(("low", "high"), [(True, 2), (0.1, True), (0.3, 100.1)])
def test_threshold_bounds_agree_across_settings_and_storage(client, low, high):
    settings = {"psi_threshold_low": low, "psi_threshold_high": high}
    monitor.MLOPS_SETTINGS_PATH.write_text(json.dumps(settings))
    assert monitor.get_psi_thresholds() == (0.1, 0.2)
    with pytest.raises(ValueError):
        monitor.set_psi_thresholds(low, high)
    assert client.put("/api/mlops/settings", json=settings).status_code == 422


def test_failed_event_write_cannot_restore_stale_healthy_or_critical_report(client, monkeypatch):
    assert monitor.inspect_model(MODEL, 7, "每日巡检")["report"]["summary"]["needs_retrain"]
    monitor.PREDICTION_LOG_PATH.unlink()
    monkeypatch.setattr(monitor.mlops_history, "save", Mock(side_effect=OSError("event unavailable")))
    assert monitor.inspect_model(MODEL, 7, "手动巡检")["status"] == "insufficient_online"
    assert monitor.health_status(MODEL) == ("样本不足", None)
    assert not monitor.today_report_exists(MODEL)


@pytest.mark.parametrize("damage", ["missing_feature", "nonfinite_psi", "wrong_status"])
def test_damaged_report_never_recommends_retrain(client, damage):
    result = monitor.inspect_model(MODEL, 7, "每日巡检")
    report = result["report"]
    if damage == "missing_feature":
        report["features"].clear()
    elif damage == "nonfinite_psi":
        report["features"]["x"]["psi"] = float("nan")
    else:
        report["status"] = "inspection_error"
    monitor.report_paths()[0].write_text(json.dumps(report))
    assert monitor.health_status(MODEL) == ("待巡检", None)
    assert not monitor.today_report_exists(MODEL)
    assert not client.get("/api/mlops/drift-report", params={"model_version": MODEL}).json()["summary"]["needs_retrain"]


def test_damaged_event_cannot_break_history_detail(client):
    monitor.PREDICTION_LOG_PATH.unlink()
    event = monitor.inspect_model(MODEL, 7, "手动巡检")
    path, = monitor.LOGS_DIR.glob("inspection_event_*")
    path.write_text(json.dumps({**event, "summary": ["not a summary"]}))
    params = {"model_version": MODEL, "inspection_id": event["inspection_id"]}
    assert client.get("/api/mlops/drift-report", params=params).status_code == 404
    assert not client.get("/api/mlops/logs").json()["logs"]


def test_daily_retrain_uses_same_eligibility_as_health_and_still_alerts(client, monkeypatch):
    records = [
        {"model_id": MODEL, "source": "manual_training", "legacy": True},
        {"model_id": OTHER, "source": "automl", "has_retrain_config": True, "artifact_path": "expired.joblib"},
    ]
    monkeypatch.setattr(mlops, "list_model_records", lambda: records)
    monkeypatch.setattr(scheduler, "list_model_records", lambda: records)
    asyncio.run(scheduler.check_data_drift_job())
    assert not scheduler.scheduler.get_jobs()
    assert scheduler.send_alert.await_count == 2
    for row, call in zip(client.get("/api/mlops/health").json()["models"], scheduler.send_alert.await_args_list):
        assert row["重训不可用原因"] in call.args[1]
        assert "已安排" not in call.args[1]
        assert call.kwargs["level"] == "critical"


def test_error_marker_corruption_is_isolated_and_recoverable(client):
    monitor.PREDICTION_LOG_PATH.unlink()
    monitor.inspect_model(MODEL, 7, "手动巡检")
    marker, = monitor.LOGS_DIR.glob("inspection_problem_*")
    marker.write_text(json.dumps({"status": "ok", "model_id": MODEL, "bad": float("inf")}))
    detail = client.get("/api/mlops/drift-report", params={"model_version": MODEL}).json()
    assert detail["status"] == "inspection_error"
    monitor.append_predictions(MODEL, [{"x": i} for i in range(150)])
    assert monitor.inspect_model(MODEL, 7, "手动巡检")["status"] == "ok"
    assert monitor.health_status(MODEL)[0] == "健康"


def test_binding_change_supersedes_old_source_failure(client):
    monitor.PREDICTION_LOG_PATH.unlink()
    assert monitor.inspect_model(MODEL, 7, "每日巡检")["status"] == "insufficient_online"
    assert client.put(f"/api/mlops/online-sources/{MODEL}", json=SOURCE).is_success
    assert monitor.health_status(MODEL) == ("待巡检", None)
    assert client.get("/api/mlops/logs").json()["logs"][0]["status"] == "insufficient_online"
    assert monitor.inspect_model(MODEL, 7, "每日巡检")["status"] == "ok"
    assert monitor.health_status(MODEL)[0] == "需重训"


def test_invalid_source_can_be_repaired_without_losing_other_entries(client):
    monitor.ONLINE_SOURCES_PATH.write_text(json.dumps({MODEL: None, OTHER: SOURCE}))
    view = client.get("/api/mlops/online-sources").json()
    assert view["sources"] == {OTHER: SOURCE} and list(view["errors"]) == [MODEL]
    assert client.delete(f"/api/mlops/online-sources/{MODEL}").is_success
    assert client.get("/api/mlops/online-sources").json() == {"sources": {OTHER: SOURCE}}


def test_deleted_problem_marker_does_not_restore_superseded_success(client):
    assert monitor.inspect_model(MODEL, 7, "每日巡检")["report"]["summary"]["needs_retrain"]
    monitor.PREDICTION_LOG_PATH.unlink()
    assert monitor.inspect_model(MODEL, 7, "手动巡检")["status"] == "insufficient_online"
    marker, = monitor.LOGS_DIR.glob("inspection_problem_*")
    marker.unlink()
    assert monitor.health_status(MODEL) == ("样本不足", None)
    assert not monitor.today_report_exists(MODEL)
    monitor.append_predictions(MODEL, [{"x": i} for i in range(150)])
    assert monitor.inspect_model(MODEL, 7, "补跑巡检")["status"] == "ok"
    assert monitor.health_status(MODEL)[0] == "健康"


def test_history_over_capacity_does_not_reread_every_file_on_refresh(client, monkeypatch):
    from functools import lru_cache

    history = monitor.mlops_history
    for _ in range(6):
        monitor.inspect_model(MODEL, 7, "手动巡检")
    # 缩小缓存模拟历史多于缓存上限的长期部署。
    monkeypatch.setattr(history, "_header", lru_cache(maxsize=4)(history._header.__wrapped__))
    reader = Mock(wraps=history.read)
    monkeypatch.setattr(history, "read", reader)
    first = history.History(monitor.LOGS_DIR).all
    reader.reset_mock()
    assert len(first) == 6 and history.History(monitor.LOGS_DIR).all == first
    assert reader.call_count <= 2


def test_source_error_clears_after_unbinding_broken_table(client, monkeypatch):
    monitor.set_online_source(MODEL, SOURCE)
    monkeypatch.setattr(database, "get_connector", Mock(side_effect=OSError("private failure")))
    result = client.post("/api/mlops/inspect", json={"model_id": MODEL}).json()
    assert result["results"][0]["status"] == "online_source_error"
    assert monitor.health_status(MODEL) == ("数据源异常", None)
    assert client.delete(f"/api/mlops/online-sources/{MODEL}").is_success
    assert monitor.health_status(MODEL) == ("待巡检", None)
    assert client.get("/api/mlops/logs").json()["logs"][0]["status"] == "online_source_error"


def test_bad_retrain_metadata_does_not_hide_other_jobs(client, monkeypatch):
    store = retrains.runtime_state
    monkeypatch.setattr(mlops, "runtime_state", store)
    monkeypatch.setattr(mlops, "list_model_records", lambda: [
        {"model_id": MODEL, "source": "manual_training", "artifact_path": "a.joblib", "has_retrain_config": True},
    ])
    store.put("training_jobs", "bad", {"artifact_path": ["bad"]})
    store.put("training_jobs", "good", {"artifact_path": "a.joblib"})
    assert client.get("/api/mlops/health").json()["models"][0]["重训不可用原因"] is None
    store.put("mlops_retrains", "bad", {"updated_at": "9999", "status": "queued"})
    assert client.post("/api/mlops/retrain", params={"model_version": MODEL}).is_success
    _run_queued()
    jobs = client.get("/api/mlops/status").json()["retrain_jobs"]
    assert len(jobs) == 1 and jobs[0]["model_id"] == MODEL and jobs[0]["status"] == "no_data"


def test_late_automatic_trigger_cannot_retrain_a_report_already_handled_manually(client):
    old = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    recent = monitor.inspect_model(MODEL, 7, "每日巡检")["report"]
    assert client.post("/api/mlops/retrain", params={"model_version": MODEL}).is_success
    _run_queued()
    manual, = retrains.snapshot([])
    assert manual["inspection_id"] == recent["inspection_id"]
    assert asyncio.run(scheduler.schedule_auto_retrain(MODEL, inspection_id=old["inspection_id"]))
    scheduler.scheduler.remove_all_jobs()
    scheduler.restore_retrains()
    _run_queued()
    latest, _ = retrains.snapshot([])
    assert latest["review_inspection_id"] == recent["inspection_id"]
    assert latest["status"] == "skipped"
    scheduler.run_auto_retrain.assert_called_once()
