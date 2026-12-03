# -*- mode: python ; coding: utf-8 -*-
# ruff: noqa: F821  -- Analysis/PYZ/EXE/COLLECT/BUNDLE/SPECPATH 由 PyInstaller 注入
"""Agentic ML Studio PyInstaller 规格（桌面打包计划 Task 8 / spec §5.5，macOS PoC 迭代产物）。

入口＝launcher.py（进程内起 uvicorn 后台线程 + 浏览器形态，非子进程）。
形态＝onedir（COLLECT，dist/agentic-ml-studio/）；macOS 额外 BUNDLE 成
`Agentic ML Studio.app`（console=False 无终端）；Win/Linux v1 保留控制台便于排障。

收集策略（参照 text2sql_agent/text2sql.spec 的已验证做法）：
- collect_all：ML 原生库全家桶（sklearn/scipy/xgboost/lightgbm/catboost/optuna/
  pandas/pyarrow/plotly/category_encoders）+ pydantic 系 + langchain 系/openai +
  apscheduler（triggers/executors/jobstores 走 entry_points 动态加载）+ uvicorn +
  sqlalchemy（方言 importlib 动态加载）。
- hiddenimports：backend.* / core.*（**排除 core.knowledge**：torch/faiss/
  sentence_transformers 只被知识检索使用，冻结包按裁决排除）/ model_code.* 全子
  模块——backend 与 core 含 PEP420 命名空间子包（backend/api、core/llm 无
  __init__.py），collect_submodules 不枚举它们，故按磁盘 .py 树生成点分名；
  外加 uvicorn loops/protocols 实现、SQLAlchemy MySQL/PostgreSQL 方言驱动、
  openpyxl/python-multipart 等惰性导入。
- datas：launcher.py（loky 冻结 worker 引导要 runpy.run_path(__main__.__file__)，
  源文件须落 _MEIPASS 根）、frontend/dist（launcher 设 FRONTEND_DIST_PATH=
  bundle/frontend/dist）、config/llm_providers.example.json（首跑复制进数据
  目录）、VERSION（core.version 冻结态读 _MEIPASS/VERSION）、backend/static
  （/static 挂载 + SPA 兜底 index）、model_code/config/*.xlsx（core.paths
  PROJECT_ROOT 派生的只读 CONFIG_DIR）。

数据不落 bundle：冻结态 launcher.prepare_environment() 把 ML_ARTIFACT_ROOT /
LLM_CONFIG_PATH / DATABASE_CONNECTIONS_PATH / DATABASE_CONFIG_SECRET_PATH 全部
重定向 platformdirs.user_data_dir("agentic-ml-studio")（spec §5.2）。
"""
import sys
from importlib.metadata import distributions
from pathlib import Path

from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

PROJECT_ROOT = Path(SPECPATH)
IS_MAC = sys.platform == "darwin"

# 版本号单一事实源＝仓库根 VERSION 文件（Task 3）：installer 配方（Task 9）、
# CI（Task 10）与此处 plist 同源。
_VERSION_FILE = PROJECT_ROOT / "VERSION"
APP_VERSION = (
    _VERSION_FILE.read_text(encoding="utf-8").strip()
    if _VERSION_FILE.is_file()
    else "0.0.0"
)

datas = []
binaries = []
hiddenimports = []

# collect_submodules 的子进程会 __import__ 每个子包；个别测试辅助包 import 期
# 即崩（xgboost.testing 顶层 pytest.importorskip("hypothesis") 抛 Skipped），
# 必须用 filter 在入队前排除——过滤发生在 import 之前，安全。
_SUBMODULE_FILTERS = {
    "xgboost": lambda name: not name.startswith("xgboost.testing"),
    # The embedded MCP server uses no CLI. Importing mcp.cli exits without the CLI extra.
    "mcp": lambda name: name != "mcp.cli" and not name.startswith("mcp.cli."),
}


def _default_submodule_filter(name: str) -> bool:
    """通用过滤：排除各包内测试套件与 conftest 模块（review 发现项）。

    sklearn/scipy/optuna 等随 collect_all 拖进约 1.8k 个 *.tests.* 测试模块
    （运行时绝不 import，只撑大 PYZ）；scipy/conftest.py 甚至把 pytest_timeout
    连带进包（pytest 本体是 excludes 项）。排除发生在 import 之前，安全。
    """
    parts = name.split(".")
    if "tests" in parts:
        return False
    return not any("conftest" in part for part in parts)


def _submodule_filter(pkg: str):
    """合成包专属过滤器与通用测试模块过滤器。"""
    specific = _SUBMODULE_FILTERS.get(pkg)

    def _filter(name: str) -> bool:
        if not _default_submodule_filter(name):
            return False
        return specific(name) if specific is not None else True

    return _filter


def _collect_all(pkg: str) -> None:
    """整包收集：数据文件 + 原生库 + 全子模块（已滤测试模块）+ dist-info metadata。"""
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_all(
        pkg, filter_submodules=_submodule_filter(pkg)
    )
    datas.extend(pkg_datas)
    binaries.extend(pkg_binaries)
    hiddenimports.extend(pkg_hiddenimports)


# --- 第三方整包收集（plan Task 8 Step 1 钉定清单 + PoC 迭代补充）---
_COLLECT_ALL_PACKAGES = (
    # plan 钉定的 ML/AutoML 全家桶（原生库 + 数据文件缺一不可）。
    "sklearn",
    "scipy",
    "xgboost",
    "lightgbm",
    "catboost",
    "optuna",
    "pandas",
    "pyarrow",
    "plotly",
    "pydantic",
    "langchain",
    "langchain_openai",
    "openai",
    "category_encoders",
    "apscheduler",
    "uvicorn",
    # PoC 迭代补充（均有明确理由）：
    # pydantic v2 的 Rust 原生扩展是独立发行包，collect_all("pydantic") 不含。
    "pydantic_core",
    # core.llm 直接 import langchain_core（ChatOpenai 基座），独立发行包。
    "langchain_core",
    # SQLAlchemy 2.0 方言经 importlib 动态加载（mysql+pymysql/postgresql+psycopg2）。
    "sqlalchemy",
    # sklearn/joblib 多进程与线程池控制（训练 joblib 依赖）。
    "joblib",
    "threadpoolctl",
    # pd.read_excel(engine="openpyxl") 惰性导入。
    "openpyxl",
    # 时区数据（pandas 依赖）。
    "pytz",
    "tzdata",
    # launcher/backend 直接依赖的轻量件（metadata 版本探测需要 dist-info）。
    "platformdirs",
    "dotenv",
    "fastapi",
    "starlette",
    "mcp",
    "importlib_metadata",
)
for _pkg in _COLLECT_ALL_PACKAGES:
    _collect_all(_pkg)

# pytz/tzdata 纯数据包再显式收一遍数据文件（双保险，缺席不致命）。
for _pkg in ("pytz", "tzdata"):
    try:
        datas += collect_data_files(_pkg)
    except Exception:  # noqa: BLE001 -- 未安装时跳过即可
        pass


# --- 项目模块隐藏导入 ---
# backend/api、core/llm 等是 PEP420 命名空间目录（无 __init__.py），
# collect_submodules 不枚举，按磁盘 .py 树生成点分名（构建时自动跟随源码）。
def _walk_submodules(rel_dir: str, prefix: str, exclude_prefixes: tuple = ()) -> list:
    """rel_dir 下 .py 文件 → 点分模块名列表（跳过 __pycache__，__init__ 归并为包名）。"""
    root = PROJECT_ROOT / rel_dir
    names = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root)
        if "__pycache__" in rel.parts:
            continue
        parts = list(rel.with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        dotted = ".".join([prefix, *parts]) if parts else prefix
        if any(dotted == ex or dotted.startswith(ex + ".") for ex in exclude_prefixes):
            continue
        names.append(dotted)
    return names


# core.knowledge 绝不进冻结包（torch/faiss/sentence_transformers 只被它使用，
# 全局约束：后端路径永不导入 core.knowledge）。
hiddenimports += _walk_submodules("backend", "backend")
hiddenimports += _walk_submodules("core", "core", exclude_prefixes=("core.knowledge",))
hiddenimports += _walk_submodules("model_code", "model_code")
hiddenimports += ["backend", "core"]
# 常规包子模块用官方收集器复核（与磁盘树取并集，防遗漏）。
hiddenimports += collect_submodules("backend")
hiddenimports += collect_submodules("model_code")

# uvicorn 运行时动态导入（loops/protocols/lifespan 按配置字符串 importlib 加载）。
hiddenimports += [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.loops.asyncio",
    "uvicorn.loops.uvloop",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.http.h11_impl",
    "uvicorn.protocols.http.httptools_impl",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.protocols.websockets.websockets_impl",
    "uvicorn.protocols.websockets.wsproto_impl",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "uvicorn.lifespan.off",
    "uvloop",
    "httptools",
    "websockets",
    "wsproto",
    "h11",
]

# SQLAlchemy 方言驱动（db_connector 用 "mysql+pymysql"/"postgresql+psycopg2"
# URL 经 entry_points/importlib 动态解析，Analysis 静态追踪不到）。
hiddenimports += [
    "pymysql",
    "psycopg2",
    "sqlalchemy.dialects.mysql.pymysql",
    "sqlalchemy.dialects.postgresql.psycopg2",
]

# FastAPI File/Form 上传依赖 python-multipart（starlette 惰性导入）。
hiddenimports += ["multipart", "python_multipart"]

# tiktoken 运行时经 pkgutil.iter_modules 发现编码插件（cl100k_base 等定义在
# tiktoken_ext.openai_public），Analysis 静态追踪不到；缺失会让冻结态
# tiktoken.get_encoding/encoding_for_model 抛 PluginNotFound——langchain_core
# 的 token 计数回退路径即依赖它（transformers 已排除，见 excludes 注释）。
hiddenimports += ["tiktoken_ext.openai_public"]

# --- 项目数据文件（落 bundle _internal/，launcher.resolve_bundle_dir 解析）---
datas += [
    # launcher.py 源文件必须真实存在于 _MEIPASS 根：冻结态 __main__.__file__ =
    # _MEIPASS/launcher.py（PyInstaller 虚拟路径，磁盘无此文件），而训练触发的
    # loky worker 引导（spawn.prepare → _fixup_main_from_path）会对它
    # runpy.run_path——缺失则每个 worker FileNotFoundError 崩溃。文件带
    # `if __name__ == "__main__"` 守卫，worker 内以 __mp_main__ 执行无副作用。
    (str(PROJECT_ROOT / "launcher.py"), "."),
    # Vue 构建产物：launcher 设 FRONTEND_DIST_PATH=bundle/frontend/dist。
    (str(PROJECT_ROOT / "frontend" / "dist"), "frontend/dist"),
    # 首跑复制模板 → DATA_DIR/config/llm_providers.json（launcher.prepare_environment）。
    (str(PROJECT_ROOT / "config" / "llm_providers.example.json"), "config"),
    # core.version 冻结态读 sys._MEIPASS/VERSION。
    (str(PROJECT_ROOT / "VERSION"), "."),
    (str(PROJECT_ROOT / "LICENSE"), "."),
    (str(PROJECT_ROOT / "NOTICE"), "."),
    # backend.main 的 /static 挂载目录（缺失会触发对只读 bundle 的 mkdir）。
    (str(PROJECT_ROOT / "backend" / "static"), "backend/static"),
]

# Preserve distributed dependency license files, including PEP 639 license folders.
for _dist in distributions():
    for _entry in _dist.files or ():
        _parts = _entry.parts
        if len(_parts) < 2 or not _parts[0].endswith(".dist-info"):
            continue
        if _parts[1] != "licenses" and not _entry.name.lower().startswith(("license", "copying", "notice")):
            continue
        _license = _dist.locate_file(_entry)
        if _license.is_file():
            datas.append((str(_license), str(Path("third_party_licenses", *_parts[:-1]))))

# model_code/config/config.py 的 CONFIG_DIR=PROJECT_ROOT/model_code/config 是
# 随代码分发的只读静态资源目录（import 期 mkdir exist_ok：目录必须已在 bundle 内，
# 否则冻结态会对 bundle 发起写操作）。
_CONFIG_XLSX = sorted((PROJECT_ROOT / "model_code" / "config").glob("*.xlsx"))
datas += [(str(_p), "model_code/config") for _p in _CONFIG_XLSX]

# --- 排除：知识检索重依赖（裁决：桌面 v1 不捆 torch/faiss，约 2GB）与
# 遗留 Streamlit 工作台 / 开发工具（plan Global Constraints 钉定清单）---
# transformers：langchain_core.language_models.base / langchain_openai.embeddings.base
# 的可选分词器回退导入（缺失时 langchain 优雅降级，运行时用 tiktoken）；不排除会
# 拖进 41MB 代码并经 hook-transformers copy_metadata 连带 torch/faiss dist-info。
excludes = [
    "torch",
    "faiss",
    "sentence_transformers",
    "transformers",
    "streamlit",
    "altair",
    "pytest",
    "bandit",
    "pip_audit",
    "tkinter",
]

a = Analysis(
    ["launcher.py"],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="agentic-ml-studio",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    # Mac .app 双击无终端（windowed）；Win/Linux v1 保留控制台便于排障（spec §5.3）。
    console=not IS_MAC,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="agentic-ml-studio",
)

if IS_MAC:
    app = BUNDLE(
        coll,
        name="Agentic ML Studio.app",
        icon=None,
        bundle_identifier="com.susuancode.agentic-ml-studio",
        info_plist={
            "CFBundleName": "Agentic ML Studio",
            "CFBundleDisplayName": "Agentic ML Studio",
            "CFBundleShortVersionString": APP_VERSION,
            "CFBundleVersion": APP_VERSION,
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
            "LSApplicationCategoryType": "public.app-category.developer-tools",
            "NSHumanReadableCopyright": "溯算编程（susuancode） · Agentic ML Studio",
        },
    )
