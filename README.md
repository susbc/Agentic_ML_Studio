# Agentic ML Studio

面向表格数据的 AutoML 工作台。上传 CSV，交给 EDA、特征策略和 AutoML 三个 Agent 协作完成建模，在 Vue 中查看训练进度和留出集指标。

## 界面预览

![工作台总览](docs/assets/overview.png)

![CSV 多 Agent 建模与留出集评估](docs/assets/agent-workflow.png)

截图中的训练结果来自合成演示数据。

## 功能

- CSV 建模、模型管理、单条与批量预测。
- Optuna 调参，支持 LightGBM、XGBoost、CatBoost 等模型。
- Agent 使用结构化输出。特征策略通过字段校验，缺少有效参数范围时使用规则搜索空间。
- 浏览器刷新后可继续查看训练进度。MCP 客户端可凭同一个运行 ID 查询状态和评估结果。

## 桌面安装

在 [GitHub Releases](https://github.com/susbc/Machine_Learning_Project/releases/latest) 的 Assets 中下载对应的安装包。

| 系统 | 安装包 | 安装方式 |
| --- | --- | --- |
| Windows x64 | `windows-x64.exe` | 双击运行安装向导 |
| Linux x64 / ARM64 | `linux-x64.deb` / `linux-arm64.deb` | 用系统的软件包安装器打开。面向采用 DEB 且 glibc ≥ 2.28 的桌面系统，包括符合条件的麒麟和统信 UOS 版本 |
| macOS Intel / Apple 芯片 | `macos-x64.dmg` / `macos-arm64.dmg` | 打开磁盘映像，将应用拖入「应用程序」 |

打开应用后会启动本地服务并打开默认浏览器。桌面版启动时检查更新，运行期间默认每 6 小时复查。GitHub 正式发布适配当前系统和架构的安装包后，工作台会提醒并提供下载链接。退出应用后覆盖安装即可保留用户数据。

维护者可参阅 [桌面发布签名配置](packaging/SIGNING.md)。

## 从源码运行

需要 Python 3.12 和 Node.js 22.12+。在仓库根目录安装依赖、构建前端并启动服务。

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
npm --prefix frontend ci
npm --prefix frontend run build
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

打开 [Agent 工作流](http://127.0.0.1:8000/agent-workflow)，上传 CSV、选择目标列后启动建模。默认可用规则模式，也可在「大模型配置」中接入 Ollama 等 OpenAI 兼容服务。

## MCP

在客户端添加 Streamable HTTP 服务 `http://127.0.0.1:8000/api/mcp`。使用工作台显示的 `run_id` 调用 `get_run_status` 或 `get_run_summary`。启用 `API_KEY` 时，请求携带 `Authorization: Bearer <key>` 或 `X-API-Key`。

## 许可证

[Apache License 2.0](LICENSE)
