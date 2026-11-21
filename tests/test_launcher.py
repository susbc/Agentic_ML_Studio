"""桌面启动器 launcher.py 单元测试（桌面打包计划 Task 7）。

只测 helper（冻结态 env/目录/模板重定向、开发态零改动、端口探测、单实例锁、
健康轮询、multiprocessing -c 拦截、LAUNCHER_NO_BROWSER），不真正拉起 uvicorn：
main() 编排测试以 mock 替代 _start_server / wait_for_health。
"""
import multiprocessing.spawn
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import launcher

# prepare_environment / load_dotenv / main 会直接写 os.environ 与 CWD，
# 用 autouse fixture 快照恢复，避免污染同进程内其他测试（conftest 在
# import 期设置的 ML_ARTIFACT_ROOT 必须原样保留）。
_MUTATED_ENV_KEYS = (
    "ML_ARTIFACT_ROOT",
    "LLM_CONFIG_PATH",
    "DATABASE_CONNECTIONS_PATH",
    "DATABASE_CONFIG_SECRET_PATH",
    "FRONTEND_DIST_PATH",
    "UPDATE_CHECK_ENABLED",
    "UPDATE_CHECK_INTERVAL_HOURS",
    "UPDATE_GITHUB_REPO",
    "LAUNCHER_NO_BROWSER",
)


@pytest.fixture(autouse=True)
def _restore_env_and_cwd():
    saved_env = {key: os.environ.get(key) for key in _MUTATED_ENV_KEYS}
    saved_cwd = os.getcwd()
    yield
    for key, value in saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    os.chdir(saved_cwd)


def _make_bundle(tmp_path: Path) -> Path:
    """构造冻结态 bundle 资源目录（datas 落点：config 模板 + frontend/dist）。"""
    bundle = tmp_path / "bundle"
    (bundle / "config").mkdir(parents=True)
    (bundle / "config" / "llm_providers.example.json").write_text(
        '{"providers": {}}', encoding="utf-8"
    )
    (bundle / "frontend" / "dist").mkdir(parents=True)
    (bundle / "frontend" / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
    return bundle


def _patch_frozen(monkeypatch, bundle: Path, data_dir: Path) -> None:
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(bundle), raising=False)
    monkeypatch.setattr(launcher.platformdirs, "user_data_dir", lambda *a, **k: str(data_dir))


def test_prepare_frozen(tmp_path, monkeypatch):
    bundle = _make_bundle(tmp_path)
    data_dir = tmp_path / "data"
    _patch_frozen(monkeypatch, bundle, data_dir)

    assert launcher.prepare_environment() == data_dir

    # 五个 env 全部指向数据目录 / bundle（backend 模块 import 期读取）
    assert os.environ["ML_ARTIFACT_ROOT"] == str(data_dir)
    assert os.environ["LLM_CONFIG_PATH"] == str(data_dir / "config" / "llm_providers.json")
    assert os.environ["DATABASE_CONNECTIONS_PATH"] == str(data_dir / "config" / "saved_connections.json")
    assert os.environ["DATABASE_CONFIG_SECRET_PATH"] == str(data_dir / "config" / ".db_config_secret")
    assert os.environ["FRONTEND_DIST_PATH"] == str(bundle / "frontend" / "dist")

    # 可写目录齐备
    for sub in ("config", "logs", "saved", "output"):
        assert (data_dir / sub).is_dir(), sub

    # 首跑：example 复制为 llm_providers.json；.env 模板存在且绝不含 API_KEY
    assert (data_dir / "config" / "llm_providers.json").read_text(encoding="utf-8") == '{"providers": {}}'
    env_text = (data_dir / ".env").read_text(encoding="utf-8")
    assert env_text.strip()
    assert "API_KEY" not in env_text


def test_prepare_dev_unchanged(monkeypatch):
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    keys = (
        "ML_ARTIFACT_ROOT",
        "LLM_CONFIG_PATH",
        "DATABASE_CONNECTIONS_PATH",
        "DATABASE_CONFIG_SECRET_PATH",
        "FRONTEND_DIST_PATH",
    )
    for key in keys:
        monkeypatch.delenv(key, raising=False)

    assert launcher.prepare_environment() == Path(launcher.__file__).resolve().parent
    for key in keys:
        assert key not in os.environ, key


def test_second_run_preserves_existing_config(tmp_path, monkeypatch):
    bundle = _make_bundle(tmp_path)
    data_dir = tmp_path / "data"
    (data_dir / "config").mkdir(parents=True)
    custom_config = '{"providers": {"mine": {"id": "mine", "enabled": true}}}'
    custom_env = "# 用户自定义配置，二次启动必须原样保留\nUPDATE_CHECK_ENABLED=false\n"
    (data_dir / "config" / "llm_providers.json").write_text(custom_config, encoding="utf-8")
    (data_dir / ".env").write_text(custom_env, encoding="utf-8")
    _patch_frozen(monkeypatch, bundle, data_dir)

    launcher.prepare_environment()

    assert (data_dir / "config" / "llm_providers.json").read_text(encoding="utf-8") == custom_config
    assert (data_dir / ".env").read_text(encoding="utf-8") == custom_env


def test_find_free_port_skips_occupied():
    blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        blocker.bind(("127.0.0.1", 8000))
        blocker.listen(1)
    except OSError:
        # 8000 已被本机其他进程占用：find_free_port 同样必须跳过它
        blocker.close()
        blocker = None
    try:
        port = launcher.find_free_port(8000)
        assert port > 8000
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", port))
    finally:
        if blocker is not None:
            blocker.close()


def test_lock_single_instance(tmp_path):
    try:
        assert launcher.acquire_single_instance_lock(tmp_path) is True
        # 同目录第二次获取必须失败（即使同一进程内）
        assert launcher.acquire_single_instance_lock(tmp_path) is False
        # 锁文件写端口供二次实例重定向，可回读
        launcher.write_port_to_lock(8123)
        assert launcher.read_port_from_lock(tmp_path) == 8123
    finally:
        launcher.release_single_instance_lock()


def test_wait_health_timeout_false():
    port = launcher.find_free_port(8000)  # 保证无服务监听
    assert launcher.wait_for_health(port, timeout=0.2) is False


def test_spawn_interception(monkeypatch):
    calls = {}

    def fake_spawn_main(**kwargs):
        calls.update(kwargs)

    monkeypatch.setattr(multiprocessing.spawn, "spawn_main", fake_spawn_main)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "agentic-ml-studio",
            "-c",
            "from multiprocessing.spawn import spawn_main; spawn_main(pipe_handle=42)",
        ],
    )

    # 开发态：恒不拦截（行为逐字不变）
    monkeypatch.delattr(sys, "frozen", raising=False)
    assert launcher.intercept_frozen_spawn() is False

    # 冻结态 + -c：按 CPython 语义执行子进程代码并返回 True
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert launcher.intercept_frozen_spawn() is True
    assert calls == {"pipe_handle": 42}


def test_no_browser_env(tmp_path, monkeypatch):
    opened = []
    ports_written = []
    started = {}
    monkeypatch.setattr(launcher.webbrowser, "open", lambda url, *a, **k: opened.append(url))
    monkeypatch.setattr(launcher, "prepare_environment", lambda: tmp_path)
    monkeypatch.setattr(launcher, "acquire_single_instance_lock", lambda data_dir: True)
    monkeypatch.setattr(launcher, "write_port_to_lock", lambda port: ports_written.append(port))
    monkeypatch.setattr(launcher, "find_free_port", lambda start=8000: 8123)
    monkeypatch.setattr(launcher, "wait_for_health", lambda port, timeout=90.0: True)
    monkeypatch.setattr(launcher, "_install_signal_handlers", lambda server: None)

    server = SimpleNamespace(should_exit=True)  # 立即满足退出条件，main() 不阻塞
    thread = SimpleNamespace(is_alive=lambda: False, join=lambda timeout=None: None)

    def fake_start_server(port):
        started["port"] = port
        return server, thread

    monkeypatch.setattr(launcher, "_start_server", fake_start_server)

    # 默认：健康就绪后打开实际端口
    monkeypatch.delenv("LAUNCHER_NO_BROWSER", raising=False)
    launcher.main()
    assert started["port"] == 8123
    assert ports_written == [8123]
    assert opened == ["http://127.0.0.1:8123"]

    # LAUNCHER_NO_BROWSER=1（CI 冒烟）：全流程不开浏览器
    opened.clear()
    ports_written.clear()
    monkeypatch.setenv("LAUNCHER_NO_BROWSER", "1")
    launcher.main()
    assert opened == []
    assert ports_written == [8123]
