"""共用日志快照、采样窗口和逐次历史的跨入口回归测试。"""

import asyncio
import json
import threading
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend import scheduler
from backend.api import database, mlops
from backend.services import mlops_monitoring as monitoring
from backend.services import mlops_samples as samples
from backend.services.workflow_monitoring import publish_baseline
from backend.storage.workflow_artifacts import workflow_state_path, write_json_atomic


@pytest.fixture
def env(tmp_path, monkeypatch):
    for name, path in {
        "SAVED_DIR": "saved", "LOGS_DIR": "logs", "PREDICTION_LOG_PATH": "logs/predictions.jsonl",
        "ONLINE_SOURCES_PATH": "bindings.json", "MLOPS_SETTINGS_PATH": "thresholds.json",
    }.items():
        monkeypatch.setattr(monitoring, name, tmp_path / path)
    records = [{"model_id": "manual:a"}, {"model_id": "automl:z"}]
    monkeypatch.setattr(mlops, "list_model_records", lambda: records)
    monkeypatch.setattr(scheduler, "list_model_records", lambda: records)
    monkeypatch.setattr(scheduler, "cancel_auto_retrain", Mock())
    monkeypatch.setattr(scheduler, "schedule_auto_retrain", AsyncMock(return_value=True))
    monkeypatch.setattr(scheduler, "send_alert", AsyncMock())
    for item in records:
        monitoring.write_baseline(item["model_id"], pd.DataFrame({"x": range(120)}), ["x"])
        monitoring.append_predictions(item["model_id"], [{"x": row} for row in range(120)])
    app = FastAPI()
    app.include_router(mlops.router)
    return TestClient(app), records


def _track_reads(monkeypatch):
    calls = []
    original = Path.open

    def tracked(path, mode="r", *args, **kwargs):
        if path == monitoring.PREDICTION_LOG_PATH and "r" in mode:
            calls.append(threading.get_ident())
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked)
    return calls


@pytest.mark.parametrize("source", ["手动巡检", "每日巡检", "补跑巡检"])
def test_one_log_scan_per_batch_off_event_loop(env, monkeypatch, source):
    _, records = env
    path = monitoring.PREDICTION_LOG_PATH
    with path.open("ab") as stream:
        stream.write(b'\xff\n[1,2]\nnull\n{"model_id":[],"features":{}}\n')
        for days in (5, 32, -1):
            entry = {"model_id": "manual:a", "features": {"x": 300},
                     "ts": (datetime.now() - timedelta(days=days)).isoformat()}
            stream.write(json.dumps(entry).encode() + b"\n")
    calls = _track_reads(monkeypatch)
    if source == "手动巡检":
        response = asyncio.run(mlops.run_inspect(mlops.InspectRequest(days=2)))
        assert response["reports"] == 2
    elif source == "每日巡检":
        asyncio.run(scheduler.check_data_drift_job())
    else:
        asyncio.run(scheduler.catchup_inspection_job())
        asyncio.run(scheduler.catchup_inspection_job())
    assert len(calls) == 1 and calls[0] != threading.get_ident()
    reports = [monitoring.latest_report(r["model_id"]) for r in records]
    assert {r["source"] for r in reports} == {source}
    a, z = [r["sampling"] for r in reports]
    assert a["rows"] == (120 if source == "手动巡检" else 121) and z["rows"] == 120
    assert a["end"] == z["end"] and a["start"] == z["start"]
    assert datetime.fromisoformat(a["end"]) - datetime.fromisoformat(a["start"]) == timedelta(days=a["days"])
    assert a["source"] == z["source"] == "prediction_log"
    if source == "每日巡检":
        assert b"\xff" not in path.read_bytes()
        assert len(path.read_bytes().splitlines()) == 242


def test_overflow_spill_keeps_rows_in_order_and_does_not_change_psi(env, monkeypatch):
    client, records = env
    original = monitoring.online_frame_from_log("automl:z", 3)
    actual = {r["model_id"]: monitoring.inspect_model(r["model_id"], 3, "对照")["report"] for r in records}
    monkeypatch.setattr(samples, "BUFFER_ROWS", 9)
    monkeypatch.setattr(samples, "BUFFER_BYTES", 400)
    assert monitoring.online_frame_from_log("automl:z", 3).equals(original)
    result = client.post("/api/mlops/inspect", json={"days": 3}).json()
    assert result["reports"] == 2
    for row in result["results"]:
        reference = actual[row["model_id"]]
        report = monitoring.latest_report(row["model_id"])
        for key in ("summary", "features", "skipped_features"):
            assert report[key] == reference[key]
        assert row["sampling"]["rows"] == 120


def test_concurrent_append_is_not_consumed_or_lost_by_daily_rotation(env, monkeypatch):
    path = monitoring.PREDICTION_LOG_PATH
    with path.open("ab") as stream:
        stream.write(b"invalid\n")
    read_lines = samples._lines

    def append_during_scan(stream, remaining):
        monitoring.append_predictions("manual:a", [{"x": 999}])
        yield from read_lines(stream, remaining)

    with monkeypatch.context() as patch:
        patch.setattr(samples, "_lines", append_during_scan)
        asyncio.run(scheduler.check_data_drift_job())
    assert monitoring.latest_report("manual:a")["sampling"]["rows"] == 120
    assert monitoring.online_frame_from_log("manual:a", 7).x.tolist() == [*range(120), 999]
    assert monitoring.prune_prediction_log() == 1
    assert monitoring.prediction_counts() == {"manual:a": 121, "automl:z": 120}


@pytest.mark.parametrize("time_column", [None, "created"])
def test_database_only_batch_records_exact_query_and_reads_no_log(env, monkeypatch, time_column):
    client, _ = env
    connector = Mock()
    connector.read_monitor_window.return_value = pd.DataFrame({"x": range(100)})
    monkeypatch.setattr(database, "get_connector", lambda key: connector)
    monitoring.set_online_source("manual:a", {
        "connection_id": "private_key", "table_name": "sales", "time_column": time_column, "limit": 111,
    })
    calls = _track_reads(monkeypatch)
    result = client.post("/api/mlops/inspect", json={"model_id": "manual:a", "days": 12}).json()
    assert result["reports"] == 1
    assert not calls
    report = monitoring.latest_report("manual:a")
    assert result["results"][0]["sampling"] == report["sampling"]
    info = report["sampling"]
    assert info["source"] == "database" and info["table_name"] == "sales"
    assert info["rows"] == 100 and info["limit"] == 111
    assert "private_key" not in str(report)
    if time_column:
        query = connector.read_monitor_window.call_args.kwargs
        assert info["days"] == 12
        assert info["start"] == query["start"].isoformat()
        assert info["end"] == query["end"].isoformat()
    else:
        assert info["days"] is info["start"] is info["end"] is None
    connector.disconnect.assert_called_once()


def test_unreadable_log_fails_closed_and_database_inspection_survives(env, monkeypatch):
    client, _ = env
    connector = Mock()
    connector.read_monitor_window.return_value = pd.DataFrame({"x": range(100)})
    monkeypatch.setattr(database, "get_connector", lambda key: connector)
    monitoring.set_online_source("automl:z", {"connection_id": "private", "table_name": "sales"})
    monitoring.PREDICTION_LOG_PATH.unlink()
    monitoring.PREDICTION_LOG_PATH.mkdir()
    response = client.post("/api/mlops/inspect", json={}).json()
    assert [r["status"] for r in response["results"]] == ["online_source_error", "ok"]


def test_same_day_history_keeps_success_failures_and_thresholds_after_recovery(env):
    client, _ = env
    model = "manual:a"
    monitoring.append_predictions(model, [{"x": 500}] * 200)
    monitoring.set_psi_thresholds(0.22, 0.37)

    def inspect():
        return client.post("/api/mlops/inspect", json={"model_id": model}).json()["results"][0]

    first = inspect()
    assert first["summary"]["needs_retrain"]
    samples_path = monitoring.PREDICTION_LOG_PATH
    data = samples_path.read_bytes()
    samples_path.unlink()
    skipped = inspect()
    assert skipped["status"] == "insufficient_online"
    samples_path.write_bytes(data)
    monitoring.set_psi_thresholds(11, 22)
    last = inspect()
    assert not last["summary"]["needs_retrain"]
    assert len(monitoring.report_paths(model)) == 2
    ids = [item["inspection_id"] for item in (last, skipped, first)]
    assert len(set(ids)) == 3
    logs = client.get("/api/mlops/logs?limit=3").json()["logs"]
    assert [item["inspection_id"] for item in logs] == ids
    assert [item["结果"] for item in logs] == ["正常", "跳过", "建议重训"]
    assert "0.37" in logs[2]["详情"] and "11" in logs[0]["详情"]
    url = "/api/mlops/drift-report"
    for item in (last, skipped, first):
        params = {"model_version": model, "inspection_id": item["inspection_id"]}
        detail = client.get(url, params=params).json()
        assert detail["timestamp"] == item["timestamp"]
        assert detail["sampling"] == item["sampling"]
        if item == skipped:
            assert detail["features"] == {} and detail["summary"]["total_features"] == 0
        elif item == first:
            assert detail["thresholds"] == {"low": 0.22, "high": 0.37}
            assert detail["features"]["x"]["severity"] == "critical"
    assert client.get(url, params={"model_version": model}).json()["inspection_id"] == ids[0]
    assert client.get(url, params={"model_version": "automl:z", "inspection_id": ids[2]}).status_code == 404
    assert client.get(url, params={"model_version": model, "inspection_id": "../../secret"}).status_code == 404


def test_legacy_history_uses_report_time_across_models_and_reloads_replacements(env):
    client, _ = env

    def legacy(name, timestamp):
        path = monitoring.LOGS_DIR / f"drift_report_manual_{name}_20260101.json"
        write_json_atomic(path, {
            "timestamp": timestamp, "model_id": f"manual:{name}", "summary": {},
            "features": {"x": {"severity": "warning", "psi": 0.2}},
        })
        return path

    legacy("zz", "2026-01-06T03:00:00+08:00")
    legacy("aa", "2026-01-06T01:00:00+00:00")
    bad = legacy("broken", "invalid")
    assert client.get("/api/mlops/logs?days=1").json()["logs"][0]["model_id"] == "manual:aa"
    rows = client.get("/api/mlops/logs?limit=2").json()["logs"]
    assert [r["model_id"] for r in rows] == ["manual:aa", "manual:zz"]
    params = {"model_version": "manual:zz", "inspection_id": rows[1]["inspection_id"]}
    detail = client.get("/api/mlops/drift-report", params=params).json()
    assert detail["summary"]["drifted_features"] == 1 and detail["summary"]["critical_features"] == 0
    assert rows[1]["结果"] == "告警"
    legacy("zz", "2026-01-09T00:00:00Z")
    bad.write_text("{", encoding="utf-8")
    assert client.get("/api/mlops/logs?limit=1").json()["logs"][0]["model_id"] == "manual:zz"
    assert client.get("/api/mlops/logs?model_version=manual:aa").json()["logs"] == rows[:1]


def test_workflow_history_is_explicitly_viewable_but_never_current_after_rerun(env, tmp_path):
    client, records = env
    task_id = "task_12345678"
    model = f"workflow:model_{task_id}"
    records[:] = [{"model_id": model}]
    state = workflow_state_path(tmp_path, task_id)
    ids = []
    for run in ("first", "second"):
        write_json_atomic(state, {"status": "completed", "run_id": run})
        assert publish_baseline(monitoring.SAVED_DIR, model, run, pd.DataFrame({"x": range(120)}), ["x"])
        monitoring.append_predictions(model, [{"x": x} for x in range(120)], artifact={"run_id": run})
        response = client.post("/api/mlops/inspect", json={}).json()["results"][0]
        assert response["sampling"]["rows"] == 120
        ids.append(response["inspection_id"])
    url = "/api/mlops/drift-report"
    assert client.get(url, params={"model_version": model}).json()["workflow_run_id"] == "second"
    old = client.get(url, params={"model_version": model, "inspection_id": ids[0]}).json()
    assert old["workflow_run_id"] == "first"
    assert monitoring.latest_report(model)["inspection_id"] == ids[1]


def test_paging_is_applied_after_model_filter_and_limit_is_independent_of_days(env):
    client, _ = env
    for _ in range(3):
        assert client.post("/api/mlops/inspect", json={"days": 14}).json()["reports"] == 2
    params = {"model_version": "manual:a", "days": 1, "limit": 2}
    first = client.get("/api/mlops/logs", params=params).json()
    last = client.get("/api/mlops/logs", params={**params, "offset": 2}).json()
    assert first["has_more"] and len(first["logs"]) == 2
    assert not last["has_more"] and len(last["logs"]) == 1
    rows = first["logs"] + last["logs"]
    assert len({r["inspection_id"] for r in rows}) == 3
    assert all(r["model_id"] == "manual:a" and r["sampling"]["days"] == 14 for r in rows)
    assert client.get("/api/mlops/logs?offset=-1").status_code == 422
    assert client.get("/api/mlops/logs?limit=101").status_code == 422


def test_batch_freezes_thresholds_and_bindings_until_next_inspection(env):
    _, records = env
    monitoring.set_psi_thresholds(0.4, 0.65)

    async def change_settings_between_models():
        reports = []
        async for item in monitoring.inspect_batch(records, 7, "手动巡检"):
            reports.append(item["report"])
            if len(reports) == 1:
                monitoring.set_psi_thresholds(0.1, 0.2)
                monitoring.set_online_source("automl:z", {"connection_id": "missing", "table_name": "new_table"})
        return reports

    for report in asyncio.run(change_settings_between_models()):
        assert report["thresholds"] == {"low": 0.4, "high": 0.65}
        assert report["sampling"]["source"] == "prediction_log"
    assert monitoring.inspect_model("manual:a", 7, "手动巡检")["report"]["thresholds"] == {"low": 0.1, "high": 0.2}


def test_corrupt_newest_result_cannot_reactivate_an_older_retraining_request(env):
    client, _ = env
    model = "manual:a"
    monitoring.append_predictions(model, [{"x": 500}] * 200)
    critical = monitoring.inspect_model(model, 7, "每日巡检")["report"]
    assert critical["summary"]["needs_retrain"]
    monitoring.set_psi_thresholds(12, 40)
    current = monitoring.inspect_model(model, 7, "手动巡检")
    assert not current["report"]["summary"]["needs_retrain"]
    Path(current["path"]).write_text("{", encoding="utf-8")
    assert monitoring.health_status(model) == ("待巡检", None)
    assert not monitoring.today_report_exists(model)
    assert client.get("/api/mlops/logs").json()["logs"][0]["inspection_id"] == critical["inspection_id"]
    monitoring.inspect_model(model, 7, "补跑巡检")
    assert monitoring.health_status(model)[0] == "健康"


def test_complete_severity_wins_over_inconsistent_legacy_summary_everywhere(env):
    client, _ = env
    report = {
        "model_id": "manual:a", "timestamp": "2026-01-07T12:00:00",
        "features": {"x": {"psi": 0.2, "severity": "warning"}},
        "summary": {"total_features": 1, "critical_features": 1, "drifted_features": 1, "needs_retrain": True},
        "thresholds": {"low": 0.1, "high": 0.2},
    }
    write_json_atomic(monitoring.LOGS_DIR / "drift_report_manual_a_20260107.json", report)
    detail = client.get("/api/mlops/drift-report?model_version=manual:a").json()
    assert detail["summary"]["critical_features"] == 0
    assert not detail["summary"]["needs_retrain"]
    assert monitoring.health_status("manual:a")[0] == "漂移告警"
    assert client.get("/api/mlops/logs").json()["logs"][0]["结果"] == "告警"
    asyncio.run(scheduler._handle_report("manual:a", report))
    scheduler.schedule_auto_retrain.assert_not_awaited()
    assert scheduler.send_alert.await_args.kwargs["level"] == "warning"
