# 🚀 Agentic ML Studio

<p align="center"><img src="docs/assets/brand-logo-full.png" width="120" alt="Agentic ML Studio 标志"></p>
<p align="center"><strong>上传 CSV，让多个 Agent 协作完成表格数据建模。</strong></p>

![GitHub Stars](https://img.shields.io/github/stars/susbc/Agentic_ML_Studio) [![Apache 2.0](https://img.shields.io/github/license/susbc/Agentic_ML_Studio)](LICENSE)

## ✨ 核心功能

- **多 Agent 建模**：从探索性数据分析（EDA）、特征策略到 AutoML 训练。
- **调参与评估**：用 Optuna 为 LightGBM、XGBoost、CatBoost 等模型调参，查看训练进度和留出集指标。
- **模型管理与预测**：管理已训练模型，执行单条和批量预测。
- **MLOps 监控**支持漂移巡检、复评、重训和重启后的发布核验。

![工作台总览](docs/assets/overview.png)

[查看多 Agent 工作流截图](docs/assets/agent-workflow.png)（合成演示数据）

## ⚡ 快速开始

**桌面版 v3.0.3**

| 系统 | 安装包 | 安装方式 |
| --- | --- | --- |
| Windows | [x64 `.exe`](https://github.com/susbc/Agentic_ML_Studio/releases/download/v3.0.3/agentic-ml-studio-3.0.3-windows-x64.exe) | 运行安装向导 |
| macOS | [Intel `.dmg`](https://github.com/susbc/Agentic_ML_Studio/releases/download/v3.0.3/agentic-ml-studio-3.0.3-macos-x64.dmg) · [Apple 芯片 `.dmg`](https://github.com/susbc/Agentic_ML_Studio/releases/download/v3.0.3/agentic-ml-studio-3.0.3-macos-arm64.dmg) | 打开磁盘映像，将应用拖入「应用程序」 |
| Linux | [x64 `.deb`](https://github.com/susbc/Agentic_ML_Studio/releases/download/v3.0.3/agentic-ml-studio-3.0.3-linux-x64.deb) · [ARM64 `.deb`](https://github.com/susbc/Agentic_ML_Studio/releases/download/v3.0.3/agentic-ml-studio-3.0.3-linux-arm64.deb) | 用系统软件包安装器打开，需支持 DEB 且 glibc ≥ 2.28 |

Windows 安装包未签名，macOS 安装包未经 Apple 公证。安装后打开应用，工作台会在默认浏览器中启动。

下载后可核对安装包的 SHA-256。[下载校验清单 `SHA256SUMS.txt`](https://github.com/susbc/Agentic_ML_Studio/releases/download/v3.0.3/SHA256SUMS.txt)

**源码运行。** 需要 Python 3.12 和 Node.js 22.12+。

```bash
git clone https://github.com/susbc/Agentic_ML_Studio.git
cd Agentic_ML_Studio
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Windows 用 `py -3.12 -m venv .venv` 创建环境，用 `.venv\Scripts\python.exe` 运行 Python。

打开 [Agent 工作流](http://127.0.0.1:8000/agent-workflow)，上传 CSV、选择目标列并开始建模。默认使用规则模式，可在「大模型配置」接入 Ollama 等 OpenAI 兼容服务。

**MCP。** 连接 `http://127.0.0.1:8000/api/mcp`（Streamable HTTP），凭界面中的 `run_id` 调用 `get_run_status` 或 `get_run_summary`。设置 `API_KEY` 后可用 `Authorization: Bearer <key>` 或 `X-API-Key` 鉴权。

## 重训发布与恢复

服务在启动及定期核对时检查未完成的重训，按已记录的模型摘要和训练任务核实发布结果。清理时先把文件移入同卷的私有 `.purge-*` 目录，核对身份、链接数和内容，再处置隔离文件。切换存储卷、暂时无法访问原目录或文件仍被共享时，服务保留清理进度。

如果日志提示无法排他还原，请根据 `original` 和 `isolated` 路径核对原文件和隔离文件。不要批量删除 `.retrain-*` 或 `.purge-*`。请使用单独的服务账号，避免其他进程写入隔离目录。

## 📂 项目结构

| 目录 | 用途 |
| --- | --- |
| `frontend/` | Vue 3 + TypeScript 工作台 |
| `backend/` | FastAPI 与 MCP |
| `core/`、`model_code/` | 训练、评估与预测 |
| `packaging/` | 桌面打包与[签名配置](packaging/SIGNING.md) |

## 🤝 社区与许可证

- 欢迎提交 Pull Request 或通过 [GitHub Issues](https://github.com/susbc/Agentic_ML_Studio/issues) 反馈问题。
- 邮箱：[sscode@yeah.net](mailto:sscode@yeah.net)
- 许可证：[Apache License 2.0](LICENSE)
