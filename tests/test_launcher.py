"""桌面启动器 launcher.py 单元测试（桌面打包计划 Task 7）。

只测 helper（冻结态 env/目录/模板重定向、开发态零改动、端口探测、单实例锁、
健康轮询、multiprocessing -c 拦截、LAUNCHER_NO_BROWSER），不真正拉起 uvicorn：
main() 编排测试以 mock 替代 _start_server / wait_for_health。

冻结态子进程 spawn 拦截覆盖三种命令行形态（review BLOCKER 回归）：
- CPython multiprocessing `-c` 引导；
- joblib/loky POSIX worker `-m joblib.externals.loky.backend.popen_loky_posix`；
- joblib/loky Windows 冻结 worker `--multiprocessing-fork <裸管道句柄>`。
另含一条真实 joblib.Parallel 端到端集成测试（以 wrapper 子进程模拟冻结 exe）。
"""
import multiprocessing.spawn
import os
import socket
import sys
import threading
import time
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
    # 上次运行残留的端口文件：获取锁后必须清空，二次实例绝不读到陈旧端口
    (tmp_path / "launcher.port").write_text("9999", encoding="utf-8")
    try:
        assert launcher.acquire_single_instance_lock(tmp_path) is True
        assert launcher.read_port_from_lock(tmp_path) is None
        # 同目录第二次获取必须失败（即使同一进程内）
        assert launcher.acquire_single_instance_lock(tmp_path) is False
        # 端口写在与锁文件分离的端口文件内并可回读：Windows msvcrt 字节范围锁
        # 会阻止其他进程【读取】被锁字节，端口若写在锁文件被锁区域内，二次实例
        # 读取会 PermissionError → 回退 8000 → 重定向失败（review MAJOR 回归）
        launcher.write_port_to_lock(8123)
        assert launcher.read_port_from_lock(tmp_path) == 8123
        assert (tmp_path / "launcher.lock").read_text(encoding="utf-8") == ""
        assert (tmp_path / "launcher.port").read_text(encoding="utf-8") == "8123"
    finally:
        launcher.release_single_instance_lock()


def test_read_port_invalid_values(tmp_path):
    # 缺失 / 空 / 非法 / 越界 → None（绝不抛）
    assert launcher.read_port_from_lock(tmp_path) is None
    port_file = tmp_path / "launcher.port"
    for raw in ("", "  ", "abc", "0", "65536", "-1"):
        port_file.write_text(raw, encoding="utf-8")
        assert launcher.read_port_from_lock(tmp_path) is None, raw


def test_wait_for_port_appears_late(tmp_path):
    # 主实例获取锁后尚未写入端口的启动窗口：二次实例短暂轮询等待
    def _write_later():
        time.sleep(0.3)
        (tmp_path / "launcher.port").write_text("8321", encoding="utf-8")

    threading.Thread(target=_write_later, daemon=True).start()
    assert launcher.wait_for_port_in_lock(tmp_path, timeout=5.0) == 8321


def test_wait_for_port_timeout_none(tmp_path):
    assert launcher.wait_for_port_in_lock(tmp_path, timeout=0.3) is None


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


def test_spawn_interception_loky_module_form(monkeypatch):
    """review BLOCKER 回归：joblib 1.5.x vendored loky 的 POSIX worker 以
    `exe -m joblib.externals.loky.backend.popen_loky_posix --process-name X --pipe N`
    拉起（popen_loky_posix._launch）；PyInstaller bootloader 不识别 -m，会重执行
    launcher main()（抢锁失败→开浏览器→exit 0→父进程 TerminatedWorkerError）。
    拦截必须按 `python -m` 语义用 runpy 以 __main__ 执行该模块并透传剩余参数。
    """
    recorded = {}

    def fake_run_module(mod_name, init_globals=None, run_name=None, alter_sys=False):
        recorded.update(
            mod_name=mod_name, run_name=run_name, alter_sys=alter_sys, argv=list(sys.argv)
        )

    monkeypatch.setattr(launcher.runpy, "run_module", fake_run_module)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "/Applications/Agentic ML Studio.app/Contents/MacOS/agentic-ml-studio",
            "-m",
            "joblib.externals.loky.backend.popen_loky_posix",
            "--process-name",
            "LokyProcess-0",
            "--pipe",
            "7",
        ],
    )

    assert launcher.intercept_frozen_spawn() is True
    assert recorded["mod_name"] == "joblib.externals.loky.backend.popen_loky_posix"
    assert recorded["run_name"] == "__main__"
    assert recorded["alter_sys"] is True
    # 模块 __main__ 块的 argparse 读 sys.argv[1:]，必须与原始 spawn 命令一致
    assert recorded["argv"][1:] == ["--process-name", "LokyProcess-0", "--pipe", "7"]

    # 独立发行的 loky（未 vendored）同形态同样拦截
    monkeypatch.setattr(
        sys, "argv", ["exe", "-m", "loky.backend.popen_loky_posix", "--pipe", "7"]
    )
    assert launcher.intercept_frozen_spawn() is True
    assert recorded["mod_name"] == "loky.backend.popen_loky_posix"

    # 白名单之外的 -m 形态不拦截（避免误伤）
    monkeypatch.setattr(sys, "argv", ["exe", "-m", "http.server", "8000"])
    assert launcher.intercept_frozen_spawn() is False

    # 开发态恒不拦截（行为逐字不变）
    monkeypatch.delattr(sys, "frozen", raising=False)
    monkeypatch.setattr(
        sys, "argv", ["exe", "-m", "joblib.externals.loky.backend.popen_loky_posix", "--pipe", "7"]
    )
    assert launcher.intercept_frozen_spawn() is False


def test_spawn_interception_win32_loky_frozen_form(monkeypatch):
    """Windows joblib/loky 冻结 worker 命令行为 `exe --multiprocessing-fork <int>`
    （裸管道句柄、无 parent_pid，见 popen_loky_win32.get_command_line 的 frozen
    分支）。PyInstaller 替换过的 multiprocessing.freeze_support 会对该形态做
    `arg.split('=')` 抛 ValueError，故拦截必须在 freeze_support 之前处理它，
    并以 NtQueryInformationProcess 取回父 PID 供跨进程 DuplicateHandle。
    """
    recorded = {}
    fake_win32_module = SimpleNamespace(main=lambda **kwargs: recorded.update(kwargs))
    # 真实 popen_loky_win32 在 macOS/Linux 不可导入（msvcrt/_winapi），用替身
    monkeypatch.setitem(
        sys.modules, "joblib.externals.loky.backend.popen_loky_win32", fake_win32_module
    )
    monkeypatch.setattr(launcher, "_windows_parent_pid", lambda: 4242)
    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "argv", ["agentic-ml-studio.exe", "--multiprocessing-fork", "1234"])

    assert launcher.intercept_frozen_spawn() is True
    assert recorded == {"pipe_handle": 1234, "parent_pid": 4242}


def test_spawn_interception_win32_cpython_form_deferred(monkeypatch):
    """CPython multiprocessing 冻结形态（key=value）PyInstaller 的 freeze_support
    能正确处理，拦截必须放行（返回 False）交由其接管。"""
    monkeypatch.setattr(launcher.os, "name", "nt")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(
        sys,
        "argv",
        ["agentic-ml-studio.exe", "--multiprocessing-fork", "pipe_handle=1234", "parent_pid=5678"],
    )
    assert launcher.intercept_frozen_spawn() is False


def test_windows_parent_pid_returns_none_off_windows(monkeypatch):
    monkeypatch.setattr(launcher.os, "name", "posix")
    assert launcher._windows_parent_pid() is None


@pytest.mark.skipif(os.name != "posix", reason="loky POSIX -m spawn 形态专属")
def test_frozen_loky_worker_end_to_end(monkeypatch):
    """集成回归（review BLOCKER）：真实 joblib.Parallel + 真实 loky 引导链路，
    仅把 fork_exec 的「exec 冻结 exe」换成「exec 模拟冻结态的 wrapper 子进程」：
    wrapper 置 sys.frozen 后调用与冻结 exe 完全相同的 intercept_frozen_spawn()
    代码路径，验证 -m spawn 形态被 runpy 接管、worker 完成计算并把结果传回。
    若 joblib 升级改变 spawn 命令行形态，fake_fork_exec 的断言会先失败。
    """
    import joblib

    import joblib.externals.loky.backend.fork_exec as fork_exec_module

    repo_root = str(Path(launcher.__file__).resolve().parent)
    wrapper_code = (
        "import os, sys;"
        "sys.path.insert(0, os.environ['MLP_TEST_REPO_ROOT']);"
        "sys.frozen = True;"
        "sys.argv = [sys.executable, '-m',"
        " 'joblib.externals.loky.backend.popen_loky_posix'] + sys.argv[1:];"
        "import launcher;"
        "intercepted = launcher.intercept_frozen_spawn();"
        # 正常路径下 loky 模块 __main__ 块必然 sys.exit，走不到下面两行；
        # 78=未拦截（会重执行 launcher），79=拦截了但模块未退出——都是失败信号
        "sys.exit(79 if intercepted else 78)"
    )

    def fake_fork_exec(cmd, keep_fds, env=None):
        # 钉死 spawn 形态：loky POSIX worker 必须是 `-m <popen 模块> --pipe N`
        assert cmd[1] == "-m", f"loky POSIX spawn 形态已变化: {cmd}"
        assert cmd[2] == "joblib.externals.loky.backend.popen_loky_posix", cmd
        child_env = {**os.environ, **(env or {}), "MLP_TEST_REPO_ROOT": repo_root}
        # os.posix_spawn 继承已置 inheritable 的 fd（与真实 fork_exec 语义一致），
        # 且不引入 subprocess.Popen 对象（避免与 loky 的 waitpid 抢收割）
        return os.posix_spawn(
            sys.executable,
            [sys.executable, "-c", wrapper_code, *cmd[3:]],
            child_env,
        )

    monkeypatch.setattr(fork_exec_module, "fork_exec", fake_fork_exec)
    results = joblib.Parallel(n_jobs=2)(
        joblib.delayed(abs)(value) for value in (-1, -2, -3, -4)
    )
    assert results == [1, 2, 3, 4]


def test_main_intercepts_spawn_before_freeze_support(monkeypatch):
    """main() 内拦截必须先于 multiprocessing.freeze_support()：PyInstaller 把
    freeze_support 替换为会对 `--multiprocessing-fork <int>` 裸参数做
    `arg.split('=')` 的实现——Windows loky 冻结 worker 若先走 freeze_support
    会在拦截前直接 ValueError 崩掉。"""
    order = []
    monkeypatch.setattr(
        launcher.multiprocessing, "freeze_support", lambda: order.append("freeze_support")
    )
    monkeypatch.setattr(
        launcher, "intercept_frozen_spawn", lambda: (order.append("intercept"), True)[1]
    )
    launcher.main()
    # intercept 返回 True → main 立即返回，freeze_support 绝不执行
    assert order == ["intercept"]


def test_second_instance_opens_existing_url(tmp_path, monkeypatch):
    """Review Focus #3：运行中重复双击 → 不起第二份服务，直接打开已有实例 URL
    （端口来自端口文件，而非固定 8000——端口被占场景主实例可能在 8001+）。"""
    opened = []
    monkeypatch.setattr(launcher.webbrowser, "open", lambda url, *a, **k: opened.append(url))
    monkeypatch.setattr(launcher, "prepare_environment", lambda: tmp_path)
    monkeypatch.setattr(launcher, "acquire_single_instance_lock", lambda data_dir: False)
    (tmp_path / "launcher.port").write_text("8123", encoding="utf-8")
    monkeypatch.delenv("LAUNCHER_NO_BROWSER", raising=False)

    launcher.main()

    assert opened == ["http://127.0.0.1:8123"]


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
