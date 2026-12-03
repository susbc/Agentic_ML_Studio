"""桌面启动器（PyInstaller 打包入口，桌面打包计划 Task 7 / spec §5.2-§5.3）。

职责与入口顺序（main()）：
1. intercept_frozen_spawn() —— 冻结态子进程 spawn 拦截，必须最先执行（在
   multiprocessing.freeze_support() 之前：PyInstaller 把 freeze_support 替换为
   会对 `--multiprocessing-fork` 后所有参数做 arg.split('=') 的实现，Windows
   joblib/loky 冻结 worker 的裸句柄参数会使其直接 ValueError 崩掉）。三种形态：
   a) CPython multiprocessing spawn / loky resource_tracker：
      `exe -c "<引导代码>"` —— 按 CPython 语义 exec；
   b) joblib/loky POSIX worker（训练主路径，RandomForest/RandomizedSearchCV
      n_jobs=-1 必触发）：`exe -m joblib.externals.loky.backend.popen_loky_posix
      --process-name X --pipe N` —— PyInstaller 不识别 -m，须用 runpy 以
      __main__ 语义执行该模块；
   c) joblib/loky Windows 冻结 worker：`exe --multiprocessing-fork <裸管道句柄>`
      —— 转 popen_loky_win32.main，父 PID 经 NtQueryInformationProcess 取回。
   不拦截则子进程重执行 main()：抢锁失败→开浏览器→exit 0→父进程训练以
   TerminatedWorkerError 失败（训练挂死/无限弹窗）。
2. multiprocessing.freeze_support() —— CPython multiprocessing 冻结兼容入口
   （Windows key=value 形态由 PyInstaller 替换实现接管）。
3. prepare_environment() —— 冻结态：数据目录 = platformdirs.user_data_dir
   ("agentic-ml-studio")，设置 ML_ARTIFACT_ROOT / LLM_CONFIG_PATH /
   DATABASE_CONNECTIONS_PATH / DATABASE_CONFIG_SECRET_PATH / FRONTEND_DIST_PATH，
   建 config/logs/saved/output，首跑复制 LLM 配置模板并写 .env 模板（绝不含
   API_KEY），load_dotenv(DATA_DIR/.env)；开发态：原样返回 PROJECT_ROOT，
   不设任何 env（行为逐字不变）。
4. 单实例锁 —— 已有实例：读端口文件（短暂轮询等待主实例写入）直接开浏览器
   退出，绝不起第二份服务。
5. find_free_port() —— 8000 起探测递增；host 仅绑 127.0.0.1。
6. write_port_to_lock() —— 端口立即写入独立端口文件 launcher.port 供二次实例
   重定向（先于起服务：backend.main import 需数秒，期间双击也要能拿到端口；
   端口绝不写在锁文件内——Windows msvcrt 字节范围锁会阻止其他进程读取被锁
   字节，二次实例将读不到端口而错误回退 8000）。
7. _start_server() —— env 就绪之后才 import backend.main（其模块级常量在
   import 期读取 env），uvicorn.Server 于后台线程 run()。
8. wait_for_health() —— 轮询 /health 至就绪（默认 90s，ML 库加载慢）。
9. webbrowser.open(实际端口) —— LAUNCHER_NO_BROWSER=1 跳过（CI 冒烟用）。
10. SIGINT/SIGTERM → server.should_exit=True → lifespan 优雅停机（含调度器）。

helper 与启动分离：单测只调 helper（tests/test_launcher.py），不拉起服务。
开发态可直接 `python launcher.py`（等价于在项目根起 uvicorn + 开浏览器）。
"""
import io
import logging
import multiprocessing
import os
import runpy
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

import platformdirs
from dotenv import load_dotenv

logger = logging.getLogger("launcher")

APP_NAME = "agentic-ml-studio"
PROJECT_ROOT = Path(__file__).resolve().parent

# 服务仅绑回环地址；端口从 8000 探测递增；就绪超时 90s（ML 库加载慢）。
HOST = "127.0.0.1"
DEFAULT_PORT = 8000
_PORT_SCAN_ATTEMPTS = 100
_HEALTH_TIMEOUT_SECONDS = 90.0
_LOCK_FILENAME = "launcher.lock"
# 端口写在独立文件（不与锁共用）：Windows msvcrt.locking 的字节范围锁会阻止
# 其他进程【读取】被锁字节，端口若落在锁文件被锁区域内，二次实例读取将
# PermissionError → 错误回退 DEFAULT_PORT，端口占用场景重定向彻底失效。
_PORT_FILENAME = "launcher.port"
# 二次实例等待主实例写入端口的轮询上限（主实例在获取锁后立即写端口，
# 正常窗口仅毫秒级；超时回退 DEFAULT_PORT 保持旧行为）。
_PORT_WAIT_TIMEOUT_SECONDS = 5.0

# joblib vendored loky（训练主路径）与独立发行 loky 的 POSIX worker 引导模块：
# 冻结态以 `exe -m <module> --process-name X --pipe N` 拉起，须用 runpy 接管。
_LOKY_MAIN_MODULES = (
    "joblib.externals.loky.backend.popen_loky_posix",
    "loky.backend.popen_loky_posix",
)

# 模块级持有锁文件句柄：进程存活期间锁有效，进程退出（含崩溃）OS 自动释放。
_lock_handle = None
# 获锁后记录的端口文件路径（write_port_to_lock 写入目标）。
_port_file: Optional[Path] = None


def is_frozen() -> bool:
    """是否 PyInstaller 冻结态。"""
    return bool(getattr(sys, "frozen", False))


def resolve_bundle_dir() -> Path:
    """解析 bundle 资源根目录（datas 落点）。

    - onefile：sys._MEIPASS（临时解包目录）；
    - onedir（PyInstaller 6+）：可执行文件同级 _internal/；
    - 旧版 onedir 布局：datas 与可执行文件同级，回退 exe 所在目录；
    - 开发态：launcher.py 所在目录（即 PROJECT_ROOT）。
    """
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        return Path(meipass)
    if is_frozen():
        exe_dir = Path(sys.executable).parent
        internal = exe_dir / "_internal"
        return internal if internal.is_dir() else exe_dir
    return PROJECT_ROOT


def _env_template() -> str:
    """首跑 .env 默认模板：只含非敏感默认项，绝不含 API_KEY。

    LLM 提供商与密钥走应用内「LLM 配置」页（存数据目录 config/
    llm_providers.json），数据库连接走「数据库管理」页，均不落本文件。
    """
    return """# Agentic ML Studio 首次运行自动生成的默认配置。
# 已存在的 .env 不会被覆盖；修改后重启应用生效。

# LLM 提供商与密钥：请在应用内「LLM 配置」页面填写，
# 保存在数据目录 config/llm_providers.json，不写入本文件。

# 外部数据库连接（MySQL/PostgreSQL/Neo4j，可选）：在应用内「数据库管理」配置。

# 更新检查（可选）：置 false 可关闭后台 GitHub Releases 检查
UPDATE_CHECK_ENABLED=true
UPDATE_CHECK_INTERVAL_HOURS=6
UPDATE_GITHUB_REPO=susbc/Machine_Learning_Project
"""


def prepare_environment() -> Path:
    """冻结态重定向全部可写路径到用户数据目录；开发态零改动。

    必须在 import backend.main 之前调用：backend/core 的模块级路径常量
    （ARTIFACT_ROOT、FRONTEND_DIST_PATH 等）在 import 期一次性读取 env。
    """
    if not is_frozen():
        # 开发态：不设任何 env、不建任何目录，行为逐字不变。
        return PROJECT_ROOT

    data_dir = Path(platformdirs.user_data_dir(APP_NAME))
    for sub in ("config", "logs", "saved", "output"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    bundle = resolve_bundle_dir()

    # 首跑：复制 LLM 提供商配置模板（已存在绝不覆盖，用户可能已配好密钥）
    example = bundle / "config" / "llm_providers.example.json"
    target = data_dir / "config" / "llm_providers.json"
    if not target.exists() and example.exists():
        shutil.copyfile(example, target)

    # 首跑：写 .env 模板（LLM 占位说明，绝无 API_KEY；已存在绝不覆盖）
    env_path = data_dir / ".env"
    if not env_path.exists():
        env_path.write_text(_env_template(), encoding="utf-8")

    os.environ["ML_ARTIFACT_ROOT"] = str(data_dir)
    os.environ["LLM_CONFIG_PATH"] = str(data_dir / "config" / "llm_providers.json")
    os.environ["DATABASE_CONNECTIONS_PATH"] = str(data_dir / "config" / "saved_connections.json")
    os.environ["DATABASE_CONFIG_SECRET_PATH"] = str(data_dir / "config" / ".db_config_secret")
    os.environ["FRONTEND_DIST_PATH"] = str(bundle / "frontend" / "dist")

    # .env 用户自定义项（override=False：绝不覆盖上面已显式设置的 env）
    load_dotenv(env_path)

    # 工作目录切到数据目录：让 CWD 相对写入（如 catboost_info/）落可写目录，
    # 而非只读 bundle 或不可写的启动目录（仅冻结态；开发态绝不 chdir）。
    try:
        os.chdir(data_dir)
    except OSError as exc:
        logger.warning("切换工作目录到数据目录失败（忽略）: %s", exc)

    return data_dir


def _setup_logging(data_dir: Path) -> None:
    """冻结态：启动日志落 DATA_DIR/logs/launcher.log（.app 双击无终端可见）。

    开发态不动任何 logging 配置（行为逐字不变）。
    """
    if not is_frozen():
        return
    try:
        log_path = data_dir / "logs" / "launcher.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(log_path, encoding="utf-8")
    except OSError:
        return
    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler],
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def find_free_port(start: int = DEFAULT_PORT, attempts: int = _PORT_SCAN_ATTEMPTS) -> int:
    """自 start 起用裸 socket bind 探测可用端口（占用递增），返回可绑定端口。"""
    for port in range(start, start + attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            # 刻意不设 SO_REUSEADDR：macOS 上它会让探测在已有通配符监听
            # （*:port）时仍绑定 127.0.0.1:port 成功，误报可用。裸 bind 最
            # 严格——探测可绑定则 uvicorn 必然可绑定。
            try:
                sock.bind((HOST, port))
            except OSError:
                continue
            return port
    raise RuntimeError(f"未找到可用端口：{start}..{start + attempts - 1} 均被占用")


def lock_path(data_dir: Path) -> Path:
    """单实例锁文件路径（DATA_DIR 内；仅用于 OS 字节锁，不承载数据）。"""
    return data_dir / _LOCK_FILENAME


def port_path(data_dir: Path) -> Path:
    """端口文件路径（DATA_DIR 内，内容为当前服务端口，任何进程可读）。"""
    return data_dir / _PORT_FILENAME


def acquire_single_instance_lock(data_dir: Path) -> bool:
    """OS 级文件锁实现单实例守卫；成功返回 True 并持有句柄至进程退出。

    POSIX 用 flock、Windows 用 msvcrt.locking——两者都在进程死亡（含崩溃）
    时由 OS 自动释放，天然免疫陈旧锁。锁文件不含数据（端口写独立的
    launcher.port，见 port_path 注释）；获锁成功后立即清空上次运行残留的
    端口文件，保证二次实例在本次启动窗口内只会读到「尚未就绪」而非陈旧端口。
    """
    global _lock_handle, _port_file
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        handle = open(lock_path(data_dir), "a+", encoding="utf-8")
    except OSError:
        return False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return False
    _lock_handle = handle  # 持有句柄：关闭即释放锁
    _port_file = port_path(data_dir)
    try:
        _port_file.write_text("", encoding="utf-8")
    except OSError as exc:
        logger.warning("清空端口文件失败（忽略）: %s", exc)
    return True


def release_single_instance_lock() -> None:
    """显式释放单实例锁（正常路径靠进程退出自动释放；测试/清理用）。"""
    global _lock_handle, _port_file
    if _lock_handle is not None:
        try:
            _lock_handle.close()
        except OSError:
            pass
        _lock_handle = None
    _port_file = None


def write_port_to_lock(port: int) -> None:
    """把实际服务端口写入端口文件（供二次实例重定向到已运行实例）。

    在 find_free_port() 之后、起服务之前调用：backend.main 的 import 需数秒，
    端口先落盘可把二次实例读不到端口的窗口压到毫秒级。
    """
    if _lock_handle is None or _port_file is None:
        return
    try:
        _port_file.write_text(str(port), encoding="utf-8")
    except OSError as exc:
        logger.warning("写入端口文件失败（忽略）: %s", exc)


def read_port_from_lock(data_dir: Path) -> Optional[int]:
    """读端口文件内端口（二次实例用）；缺失/空/非法/越界 → None。"""
    try:
        raw = port_path(data_dir).read_text(encoding="utf-8").strip()
        port = int(raw)
    except (OSError, ValueError):
        return None
    return port if 1 <= port <= 65535 else None


def wait_for_port_in_lock(
    data_dir: Path, timeout: float = _PORT_WAIT_TIMEOUT_SECONDS
) -> Optional[int]:
    """轮询等待端口文件出现端口（主实例获锁后尚未写完的启动窗口）；超时 → None。"""
    deadline = time.monotonic() + timeout
    while True:
        port = read_port_from_lock(data_dir)
        if port is not None or time.monotonic() >= deadline:
            return port
        time.sleep(0.1)


def wait_for_health(port: int, timeout: float = _HEALTH_TIMEOUT_SECONDS) -> bool:
    """轮询 /health 至就绪；超时返回 False（绝不抛）。"""
    url = f"http://{HOST}:{port}/health"
    deadline = time.monotonic() + timeout
    while True:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as response:
                if 200 <= response.status < 300:
                    return True
        except Exception:
            pass
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.2)


def intercept_frozen_spawn() -> bool:
    """冻结态拦截子进程 spawn 调用（三种命令行形态，见模块 docstring）。

    若不拦截，冻结 exe 会忽略 -c/-m 旗标重新执行入口 main()——训练触发的
    joblib/sklearn/loky 多进程子进程将再跑一遍启动流程（抢锁失败→开浏览器
    →exit 0），父进程训练以 TerminatedWorkerError 失败（训练挂死/无限弹窗）。
    命中任一形态则按其原生语义执行子进程引导并返回 True，调用方随即退出；
    开发态恒返回 False（行为逐字不变）。

    必须在 multiprocessing.freeze_support() 之前调用：PyInstaller 替换过的
    freeze_support 对 `--multiprocessing-fork` 后的参数一律做 arg.split('=')，
    Windows loky 冻结 worker 的裸句柄参数会使其 ValueError 崩掉。CPython
    multiprocessing 的冻结形态（key=value）则放行（返回 False），仍由
    freeze_support 接管。
    """
    if not is_frozen():
        return False
    argv = sys.argv[1:]
    if not argv:
        return False

    # 形态 b：joblib/loky POSIX worker `exe -m <popen 模块> --process-name X --pipe N`
    # （popen_loky_posix._launch 以 fork_exec 直接 exec 冻结 exe）
    if argv[0] == "-m" and len(argv) >= 2 and argv[1] in _LOKY_MAIN_MODULES:
        return _run_module_as_main(argv[1], argv[2:])

    # 形态 c：joblib/loky Windows 冻结 worker `exe --multiprocessing-fork <裸句柄>`；
    # key=value 形态属 CPython multiprocessing，放行给 freeze_support
    if os.name == "nt" and argv[0] == "--multiprocessing-fork":
        rest = argv[1:]
        if rest and not any("=" in arg for arg in rest):
            return _run_loky_win32_child(int(rest[0]))
        return False

    # 形态 a：CPython multiprocessing spawn / loky resource_tracker 的 -c 引导代码
    if "-c" not in argv:
        return False
    idx = argv.index("-c")
    if idx + 1 >= len(argv):
        return False
    code = argv[idx + 1]
    sys.argv = ["-c"] + argv[idx + 2:]
    exec(compile(code, "<string>", "exec"), {"__name__": "__main__"})
    return True


def _run_module_as_main(module: str, rest_argv: list) -> bool:
    """按 `python -m` 语义执行模块（runpy，run_name=__main__）。

    loky popen 模块的 __main__ 块用 argparse 解析 sys.argv[1:]（--pipe/--
    process-name），引导完成后自行 sys.exit——SystemExit 会穿透本函数直接
    终止子进程（与原生 `python -m` 行为一致）。
    """
    sys.argv = [module, *rest_argv]
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    return True


def _run_loky_win32_child(pipe_handle: int) -> bool:
    """Windows joblib/loky 冻结 worker：转 loky 官方引导入口 popen_loky_win32.main。

    冻结形态命令行（popen_loky_win32.get_command_line）只传
    `--multiprocessing-fork <管道句柄>`，不带 parent_pid；而该句柄不可继承
    （CreatePipe 默认安全属性 + CreateProcess bInheritHandles=False），子进程
    必须持父进程句柄跨进程 DuplicateHandle——父 PID 经
    NtQueryInformationProcess 取回。main() 引导完成后自行 sys.exit。
    """
    from joblib.externals.loky.backend import popen_loky_win32

    popen_loky_win32.main(pipe_handle=pipe_handle, parent_pid=_windows_parent_pid())
    return True


def _windows_parent_pid() -> Optional[int]:
    """当前进程的父 PID（Windows NtQueryInformationProcess）；非 Windows/失败 → None。"""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _ProcessBasicInformation(ctypes.Structure):
            _fields_ = [
                ("Reserved1", ctypes.c_void_p),
                ("PebBaseAddress", ctypes.c_void_p),
                ("Reserved2", ctypes.c_void_p * 2),
                ("UniqueProcessId", ctypes.c_void_p),
                ("InheritedFromUniqueProcessId", ctypes.c_void_p),
            ]

        kernel32 = ctypes.windll.kernel32
        ntdll = ctypes.windll.ntdll
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        ntdll.NtQueryInformationProcess.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.ULONG,
            ctypes.c_void_p,
        ]
        ntdll.NtQueryInformationProcess.restype = ctypes.c_long  # NTSTATUS
        info = _ProcessBasicInformation()
        status = ntdll.NtQueryInformationProcess(
            kernel32.GetCurrentProcess(),
            0,  # ProcessBasicInformation
            ctypes.byref(info),
            ctypes.sizeof(info),
            None,
        )
        if status != 0 or not info.InheritedFromUniqueProcessId:
            return None
        return int(info.InheritedFromUniqueProcessId)
    except Exception as exc:  # 防御兜底：取不到父 PID 时 main 内 source_process=None
        logger.debug("获取父进程 PID 失败: %s", exc)
        return None


def _start_server(port: int):
    """进程内起 uvicorn（冻结态不能 `sys.executable -m uvicorn`）。

    backend.main 必须在 prepare_environment 设置 env 之后 import（模块级
    常量 import 期读取 env）；Server.run() 于后台线程执行，uvicorn 在非主
    线程自动跳过信号捕获，停机由主线程信号处理器置 should_exit 驱动。
    """
    import uvicorn

    from backend.main import app

    config = uvicorn.Config(app, host=HOST, port=port, log_level="info")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="uvicorn-server", daemon=True)
    thread.start()
    return server, thread


def _install_signal_handlers(server) -> None:
    """SIGINT/SIGTERM → server.should_exit=True（lifespan 负责停调度器）。"""

    def _request_exit(signum, _frame):
        logger.info("收到信号 %s，正在关闭服务…", signum)
        server.should_exit = True

    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _request_exit)
        except (ValueError, OSError, RuntimeError):
            logger.debug("无法安装信号处理器 %s（忽略）", name)


def _serve_forever(server, thread) -> None:
    """主线程阻塞直至服务停止：信号置 should_exit 或服务线程自行退出。"""
    while not server.should_exit and thread.is_alive():
        thread.join(timeout=0.2)
    server.should_exit = True
    if thread.is_alive():
        thread.join(timeout=15.0)


def _browser_disabled() -> bool:
    """LAUNCHER_NO_BROWSER=1（CI 冒烟）时跳过开浏览器。"""
    return os.getenv("LAUNCHER_NO_BROWSER", "").strip().lower() in {"1", "true", "yes", "on"}


def _open_browser(url: str) -> None:
    if _browser_disabled():
        return
    if not is_frozen() or sys.platform != "linux":
        webbrowser.open(url)
        return

    # Desktop packages depend on xdg-utils. The system browser must use its own libraries.
    environment = os.environ.copy()
    original_library_path = environment.pop("LD_LIBRARY_PATH_ORIG", None)
    if original_library_path is None:
        environment.pop("LD_LIBRARY_PATH", None)
    else:
        environment["LD_LIBRARY_PATH"] = original_library_path
    try:
        subprocess.Popen(
            ["xdg-open", url],
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        logger.exception("无法打开浏览器，请访问 %s", url)


def main() -> None:
    """打包入口：spawn 拦截 → env 重定向 → 单实例锁 → 起服务 → 开浏览器。"""
    if is_frozen() and os.name == "nt":
        # A redirected Windows console can use a code page that lacks Chinese or emoji.
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, io.TextIOWrapper):
                stream.reconfigure(errors="backslashreplace")

    if intercept_frozen_spawn():
        # 子进程 spawn（-c / loky -m / loky Windows 裸句柄）：引导载荷已按
        # 原生语义执行完毕（正常在其内部 sys.exit），直接返回
        return
    # 拦截之后才调 freeze_support：PyInstaller 的替换实现对 Windows loky
    # 冻结 worker 的裸句柄参数会 ValueError（拦截已先行接管该形态），
    # CPython multiprocessing 的 key=value 冻结形态仍由此接管。
    multiprocessing.freeze_support()

    data_dir = prepare_environment()
    _setup_logging(data_dir)
    logger.info("数据目录就绪：%s", data_dir)

    if not acquire_single_instance_lock(data_dir):
        existing_port = wait_for_port_in_lock(data_dir)
        url = f"http://{HOST}:{existing_port or DEFAULT_PORT}"
        logger.info("检测到已运行实例，直接打开浏览器：%s", url)
        print(f"Agentic ML Studio 已在运行，打开浏览器：{url}")
        _open_browser(url)
        return

    port = find_free_port()
    # 端口先落盘再起服务：backend.main import 需数秒，期间二次双击也能拿到端口
    write_port_to_lock(port)
    server, thread = _start_server(port)
    logger.info("服务启动中：http://%s:%d", HOST, port)

    if wait_for_health(port):
        _open_browser(f"http://{HOST}:{port}")
    else:
        logger.warning("等待健康检查超时（%.0fs），未自动打开浏览器", _HEALTH_TIMEOUT_SECONDS)

    _install_signal_handlers(server)
    _serve_forever(server, thread)


if __name__ == "__main__":
    main()
