"""Exercise the installed desktop app without opening a browser or using real data."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

ROOT = Path(__file__).resolve().parents[1]
APP_NAME = "agentic-ml-studio"


def request(origin, path, *, data=None, headers=None):
    client = build_opener(ProxyHandler({}))
    with client.open(
        Request(origin + path, data=data, headers=headers or {}), timeout=5
    ) as result:
        return result.read()


def request_json(origin, path, data=None, headers=None):
    return json.loads(
        request(
            origin,
            path,
            data=None if data is None else json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json", **(headers or {})},
        )
    )


def start_url(process, port_file):
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline and process.poll() is None:
        try:
            port = int(port_file.read_text(encoding="utf-8").strip())
            origin = f"http://127.0.0.1:{port}"
            if request_json(origin, "/health")["status"] == "healthy":
                return origin
        except (OSError, URLError, ValueError):
            time.sleep(0.5)
    raise RuntimeError(
        f"Desktop launcher did not become healthy (exit={process.poll()})"
    )


def check_vue_and_mcp(origin):
    health = request_json(origin, "/health")
    version = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
    if health["version"] != version:
        raise RuntimeError(f"Unexpected frozen app version: {health['version']}")

    page = request(origin, "/agent-workflow")
    match = re.search(rb'src="(/assets/[^"\s]+\.js)"', page)
    if not match or not request(origin, match.group(1).decode("ascii")):
        raise RuntimeError("Packaged Vue entry point or JavaScript is missing")

    headers = {"Accept": "application/json, text/event-stream"}
    headers["MCP-Protocol-Version"] = "2025-11-25"
    initialized = request_json(
        origin,
        "/api/mcp",
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": headers["MCP-Protocol-Version"],
                "capabilities": {},
                "clientInfo": {"name": "desktop-smoke", "version": "1.0"},
            },
        },
        headers,
    )
    headers["MCP-Protocol-Version"] = initialized["result"]["protocolVersion"]
    listed = request_json(
        origin, "/api/mcp", {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers
    )
    tools = {tool["name"] for tool in listed["result"]["tools"]}
    if tools != {"get_run_status", "get_run_summary"}:
        raise RuntimeError(f"Unexpected MCP tools: {tools}")


def train_synthetic_model(origin):
    boundary = "AgenticDesktopSmokeBoundary"
    data = "feature,target\r\n" + "".join(
        f"{i},{2 * i + (i % 6) / 13:.3f}\r\n" for i in range(80)
    )
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="target_col"\r\n\r\ntarget\r\n'
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="smoke.csv"\r\n'
        f"Content-Type: text/csv\r\n\r\n{data}\r\n--{boundary}--\r\n"
    ).encode("utf-8")
    dataset = json.loads(
        request(
            origin,
            "/api/training/datasets",
            data=body,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
        )
    )
    job = request_json(
        origin,
        "/api/training/jobs",
        {
            "dataset_id": dataset["dataset_id"],
            "algorithm": "linear_regression",
            "problem_type": "regression",
        },
    )
    path = "/api/training/jobs/" + job["job_id"]
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        status = request_json(origin, path)
        if status["status"] == "completed":
            result = request_json(origin, path + "/result")
            if result["metrics"]["rmse"] >= 1:
                raise RuntimeError(
                    "The packaged estimator failed to fit the synthetic data"
                )
            return
        if status["status"] in {"failed", "cancelled"}:
            raise RuntimeError(f"Packaged training failed: {status.get('error')}")
        time.sleep(0.3)
    raise RuntimeError("Packaged training did not finish")


def run(executable):
    with tempfile.TemporaryDirectory(prefix="agentic-desktop-smoke-") as temp:
        temp_dir = Path(temp)
        env = dict(
            os.environ,
            LAUNCHER_NO_BROWSER="1",
            UPDATE_CHECK_ENABLED="false",
            API_KEY="",
            LLM_API_KEY="",
            HOME=temp,
            XDG_DATA_HOME=temp,
            WIN_PD_OVERRIDE_LOCAL_APPDATA=temp,
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
        )
        data_dir = temp_dir / APP_NAME
        if sys.platform == "win32":
            data_dir /= APP_NAME
        env["ML_RUNTIME_STATE_DIR"] = str(data_dir / "saved" / "runtime_state")
        log_path = temp_dir / "console.log"
        with log_path.open("wb") as log:
            app = subprocess.Popen(
                [str(executable)], env=env, stdout=log, stderr=subprocess.STDOUT
            )
            try:
                origin = start_url(app, data_dir / "launcher.port")
                check_vue_and_mcp(origin)
                train_synthetic_model(origin)
                subprocess.run(
                    [str(executable), "-c", "import lightgbm, xgboost, catboost"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=45,
                    check=True,
                )
            except BaseException:
                for failure_log in (log_path, data_dir / "logs" / "launcher.log"):
                    if failure_log.exists():
                        print(
                            failure_log.read_text(encoding="utf-8", errors="replace")[
                                -14000:
                            ],
                            file=sys.stderr,
                        )
                raise
            finally:
                stop_process(app)
    print(f"Installed desktop smoke passed: {executable}")


def stop_process(app):
    if app.poll() is not None:
        return
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/PID", str(app.pid), "/T", "/F"],
            check=False,
            capture_output=True,
        )
    else:
        app.terminate()
    try:
        app.wait(timeout=15)
    except subprocess.TimeoutExpired:
        app.kill()
        app.wait(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    run(parser.parse_args().executable.resolve(strict=True))
