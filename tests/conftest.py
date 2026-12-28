"""在导入服务前隔离测试目录及本地通知配置。"""

import os
import tempfile
from pathlib import Path

_runtime = tempfile.TemporaryDirectory(prefix="mlops-tests-")
os.environ.update(
    ML_ARTIFACT_ROOT=_runtime.name,
    ML_RUNTIME_STATE_DIR=str(Path(_runtime.name) / "saved" / "runtime_state"),
    DATABASE_CONNECTIONS_PATH=str(Path(_runtime.name) / "connections.json"),
    UPDATE_CHECK_ENABLED="false",
    FEISHU_WEBHOOK="",
    ALERT_EMAIL="",
)
