import json
import threading
import uuid

from fastapi.testclient import TestClient
from mcp.types import LATEST_PROTOCOL_VERSION

from backend.main import app
from backend.runtime_state import RuntimeStateStore
from backend.services import agent_pipeline, agent_runs
from core.automl.automl_optimizer import OptimizationCancelled


def _upload_data(client):
    rows = ["weight,category,target"]
    for i in range(80):
        rows.append(f"{i / 3},{'a' if i % 2 else 'b'},{i * 2.3 + (i % 2) * 0.7}")
    uploaded = client.post(
        "/api/training/datasets",
        files={"file": ("training.csv", "\n".join(rows), "text/csv")},
        data={"target_col": "target", "problem_type": "regression"},
    )
    assert uploaded.status_code == 201, uploaded.text
    return {
        "dataset_id": uploaded.json()["dataset_id"],
        "target_col": "target",
        "problem_type": "regression",
    }


def _events(response):
    assert response.status_code == 200, response.text
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


def _call_mcp(client, name, run_id):
    response = client.post(
        "/api/mcp",
        headers={
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": LATEST_PROTOCOL_VERSION,
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": name, "arguments": {"run_id": run_id}},
        },
    )
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert not result.get("isError"), result
    return result["structuredContent"]


def test_uploaded_csv_trains_and_replays_progress_with_the_same_mcp_run_id(monkeypatch):
    monkeypatch.setenv("API_KEY", "agent-test-key")
    monkeypatch.setattr(agent_pipeline, "_configured_agents", lambda: None)
    with TestClient(
        app, base_url="http://127.0.0.1", headers={"X-API-Key": "agent-test-key"}
    ) as client:
        payload = _upload_data(client)
        submission = {"Idempotency-Key": str(uuid.uuid4())}
        created = client.post("/api/agent-runs", json=payload, headers=submission)
        assert created.status_code == 202, created.text
        run_id = created.json()["run_id"]
        run_path = f"/api/agent-runs/{run_id}"
        retry = client.post("/api/agent-runs", json=payload, headers=submission)
        assert retry.json()["run_id"] == run_id
        assert (
            client.post(
                "/api/agent-runs",
                json={**payload, "n_trials": 11},
                headers=submission,
            ).status_code
            == 409
        )

        events = _events(client.get(f"{run_path}/events"))
        assert [event["seq"] for event in events] == list(range(1, len(events) + 1))
        assert all(event["run_id"] == run_id for event in events)
        assert {event["stage"] for event in events} >= {
            "data",
            "eda",
            "features",
            "automl",
            "training",
            "evaluation",
        }
        assert events[-1]["status"] == "completed", events[-1]
        assert (
            _events(client.get(f"{run_path}/events", params={"cursor": 3}))
            == events[3:]
        )

        snapshot = client.get(run_path).json()
        result = snapshot["result"]
        assert snapshot["status"] == "completed"
        assert snapshot["last_seq"] == events[-1]["seq"]
        assert result["metrics_evaluation"]["scope"] == "holdout"
        assert result["metrics_evaluation"]["rows"] == 20
        assert set(result["metrics"]) == {"rmse", "mae", "r2"}
        assert result["model_id"]
        assert client.get(f"/api/models/{result['model_id']}").status_code == 200

        mcp_status = _call_mcp(client, "get_run_status", run_id)
        assert mcp_status["run_id"] == run_id
        assert mcp_status["status"] == snapshot["status"]
        assert mcp_status["last_seq"] == snapshot["last_seq"]
        assert _call_mcp(client, "get_run_summary", run_id) == {
            "run_id": run_id,
            "status": "completed",
            "model_id": result["model_id"],
            "evaluation_scope": "holdout",
            "metrics": result["metrics"],
        }


def test_running_run_cancels_and_persists_in_the_event_stream(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    reached_training = threading.Event()

    def cancellable_pipeline(*, emit, cancel_event, **kwargs):
        emit({"stage": "training", "status": "running", "message": "训练中"})
        reached_training.set()
        if not cancel_event.wait(5):
            raise TimeoutError
        raise OptimizationCancelled("cancelled")

    monkeypatch.setattr(agent_runs, "run_agent_pipeline", cancellable_pipeline)
    with TestClient(app) as client:
        payload = _upload_data(client)
        assert (
            client.post(
                "/api/agent-runs", json={**payload, "target_col": "missing"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/agent-runs",
                json={**payload, "dataset_id": "missing"},
            ).status_code
            == 404
        )
        created = client.post("/api/agent-runs", json=payload).json()
        run_path = f"/api/agent-runs/{created['run_id']}"
        assert reached_training.wait(5)
        cancelled = client.post(f"{run_path}/cancel").json()
        assert cancelled["cancel_requested"]
        replay = _events(
            client.get(f"{run_path}/events", params={"cursor": created["last_seq"]})
        )
        assert [event["status"] for event in replay[-2:]] == ["cancelling", "cancelled"]
        snapshot = client.get(run_path).json()
        assert snapshot["status"] == "cancelled"
        assert snapshot["result"] is None
        assert client.post(f"{run_path}/cancel").json() == snapshot


def test_startup_recovers_committed_result_and_records_interruption(
    monkeypatch, tmp_path
):
    store = RuntimeStateStore(tmp_path)
    monkeypatch.setattr(agent_runs, "runtime_state", store)
    interrupted, committed = uuid.uuid4().hex, uuid.uuid4().hex
    for run_id in (interrupted, committed):
        store.put(
            agent_runs.RUN_NAMESPACE,
            run_id,
            {
                "run_id": run_id,
                "stage": "training",
                "status": "running",
                "last_seq": 0,
                "events": [],
                "cancel_requested": False,
            },
        )
    expected = {
        "metrics": {"rmse": 0.5},
        "model_id": f"workflow:model_task_{committed}",
    }
    monkeypatch.setattr(
        agent_runs,
        "recover_agent_pipeline_result",
        lambda run_id: expected if run_id == committed else None,
    )
    assert agent_runs.recover_interrupted_agent_runs() == 2
    assert agent_runs.get_run(committed)["result"] == expected
    assert agent_runs.get_run(interrupted)["status"] == "failed"
    events, status = agent_runs.get_run_events(committed, 0)
    assert len(events) == 1
    assert status == events[0]["status"] == "completed"
    assert agent_runs.recover_interrupted_agent_runs() == 0
