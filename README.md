<div align="center">

<img src="docs/assets/brand-logo-full.png" alt="溯算编程 SUSUAN PROGRAMMING" width="220" />

# Machine Learning Project

**Agentic AutoML Platform** · 由 [溯算编程（susuancode）](https://github.com/susuancode) 构建与维护

</div>

Agentic AutoML Platform 是一个面向表格数据的建模工作台。通过 Vue 上传或复用 CSV 后，EDA、特征策略和 AutoML 三个 Agent 分阶段协作，完成 Optuna 调参、留出集评估和模型登记。Vue 可恢复训练进度，外部 MCP 客户端可凭同一个 `run_id` 查询状态和评估结果。平台还提供手动训练、数据库连接、预测和 MLOps 漂移监控。

## 当前状态

- 主版本：v3.0.0
- 主要入口：Vue + TypeScript 前端（FastAPI 托管或 Vite 开发模式）+ FastAPI API；Streamlit Web UI 暂作旧功能回退入口
- 核心任务：数据上传/数据库取数、特征工程、模型训练、AutoML 调参、预测、模型监控
- 推荐运行环境：Python 3.12 + 项目本地虚拟环境 `.venv`

## 项目结构

```text
.
├── backend/
│   ├── api/                 # REST 路由、请求校验与 SSE 事件流
│   ├── mcp/                 # Streamable HTTP 状态与评估查询工具
│   ├── services/            # 多 Agent 编排、共享训练评估与任务状态
│   ├── storage/             # 工作流模型产物事务、原子写入与恢复
│   ├── runtime_state.py     # SQLite 任务状态与有界后台执行器
│   └── main.py              # 服务装配、鉴权与前端托管
├── core/
│   ├── paths.py             # 代码资源与可写产物的统一路径配置
│   ├── automl/              # Optuna AutoML 优化器
│   ├── knowledge/           # Neo4j/FAISS/Schema Embedding 知识检索
│   └── llm/                 # LLM 调用与 Pydantic 结构化输出
├── model_code/              # 训练、预测、预处理、模型工厂、数据库连接
├── web_app/                 # Streamlit 应用和页面（迁移期 fallback）
├── frontend/                # Vue + TypeScript 前端工作台
├── config/                  # LLM Provider 等本地配置（密钥文件不入库）
├── docs/                    # 前端迁移 runbook 等工程文档
├── tests/                   # 单元测试和集成测试
├── scripts/                 # 数据生成与辅助脚本；独立演示位于 examples/
├── input_data/              # 本地输入数据目录
├── output/                  # 工作流中间产物和预测输出
├── saved/                   # FastAPI 工作流模型产物与 runtime_state 持久化
└── model_code/saved/        # 传统训练流水线模型产物
```

CSV 工作流由 `backend/services/agent_pipeline.py` 编排，调用 `core/llm/agent_orchestrator.py` 中的各个角色。共享的 `workflow_training.py` 负责划分数据、校验搜索空间、训练和评估。REST、SSE 和 MCP 都通过 `agent_runs.py` 读取持久化运行状态，模型产物由 `backend/storage/workflow_artifacts.py` 事务化发布。手动训练等入口复用 `backend/services/datasets.py` 完成数据准备、指标计算和预测。

代码资源路径固定于仓库；可写目录由 `ML_ARTIFACT_ROOT` 控制，默认仍在仓库内。
传统训练默认统一写入 `model_code/saved/`，预测结果写入 `output/`，不再随启动目录变化。
显式传入的 `model_dir`、`output_dir` 优先；`ML_RUNTIME_STATE_DIR` 可单独覆盖运行状态目录。
pytest 在收集测试前分配独立临时产物目录，避免样例模型与测试任务进入正式模型库。

## 快速开始

### 1. 创建并安装依赖

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

### 2. 启动 Vue + FastAPI 工作台

开发模式：

```bash
.venv/bin/python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
cd frontend
npm install
npm run dev
```

访问：http://localhost:5173

生产托管模式：

```bash
cd frontend
npm install
npm run build
cd ..
.venv/bin/python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000
```

访问：http://localhost:8000

FastAPI 会优先托管 `frontend/dist`，并支持 Vue history 路由刷新。详见 `docs/frontend-replacement-runbook.md`。

手动训练和 AutoML 的数据集、任务状态及结果会持久化到
`saved/runtime_state/`。后台任务默认使用 2 个工作线程、最多接收 32 个
执行中或排队任务，可通过以下环境变量调整：

```bash
export ML_BACKGROUND_WORKERS=2
export ML_MAX_PENDING_JOBS=32
# 自动清理超过指定天数的数据集和已结束任务，默认 30 天
export ML_RUNTIME_RETENTION_DAYS=30
# 可选：统一迁移模型和工作流输出根目录（修改配置不会自动搬迁现有文件）
export ML_ARTIFACT_ROOT=/path/to/artifacts
# 可选：修改 SQLite 元数据与运行时对象的保存位置
export ML_RUNTIME_STATE_DIR=/path/to/runtime_state
```

本地持久化执行器适用于单实例部署。多实例或多机部署时，应将
`backend/runtime_state.py` 的执行器替换为 Redis/Celery 等共享队列；HTTP
接口和任务状态结构不需要随之改变。

> **安全提示**：将服务绑定到 `0.0.0.0` 等公开地址前，请设置 `API_KEY` 环境变量启用接口鉴权（所有 `/api/*` 请求需携带 `X-API-Key` 头）；仅本机访问时建议改用 `--host 127.0.0.1`。
>
> ```bash
> export API_KEY=$(openssl rand -hex 32)   # 后端鉴权密钥
> # 前端构建期注入：VITE_API_KEY=$API_KEY npm run build
> ```

### 3. 启动 Streamlit Web UI 回退入口

```bash
.venv/bin/python -m streamlit run web_app/app.py --server.port 8501
```

访问：http://localhost:8501

### 4. 单独启动 FastAPI API

```bash
.venv/bin/python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

访问：

- API 首页：http://localhost:8000
- API 文档：http://localhost:8000/docs
- 健康检查：http://localhost:8000/health

## 主要功能

- 模型训练：分类支持 LightGBM、XGBoost、CatBoost、随机森林和逻辑回归；回归支持 LightGBM、XGBoost、CatBoost、随机森林和线性回归。
- 预测输出：加载训练摘要和 schema-v3 模型产物；分类使用训练阈值，回归直接返回连续浮点预测值。
- AutoML：基于 Optuna TPE 进行贝叶斯调参和模型选择，并按任务类型选择指标及优化方向。已合并历史「自动迭代」的三项增强能力（均可选）：平台期早停（连续 N 轮改进不足阈值即停止搜索）、特征选择（随机森林重要性 + 中位数阈值，作为 Pipeline 一环逐折拟合，选择器随模型产物持久化，训练/推理一致）、智能采样（二分类负样本降采样，只作用训练集，测试集保持原始分布）。
- 多 Agent 建模。以 CSV 为入口，依次生成 EDA 诊断、特征策略和 AutoML 配置，再训练、评估并登记模型。SSE 支持断线续看。
- MCP 接入。通过同一个 `run_id` 只读查询建模状态、模型 ID 和留出集指标。
- 数据库连接：支持 SQLite、MySQL、PostgreSQL 等常见数据库连接与查询构建。
- 知识检索：提供 Neo4j 图谱、FAISS 向量索引和 Schema Embedding 组件。
- MLOps：支持数值与类别特征的 PSI 数据漂移检测、基线保存、巡检日志和重训触发接口；每日巡检调度器已内置，但线上数据源接入前为占位实现（见「已知注意事项」）。
- Web UI：Vue 工作台提供数据管理、手动训练、AutoML、AI 智能分析、数据库连接、LLM 配置、Agent 工作流、MLOps 监控、模型管理与多模型对比、预测实验室（单条和 CSV 批量预测）等主线页面；Streamlit 暂时保留为回退和历史功能对照入口。

## 分类与回归任务

手动训练、AutoML 和 Agent 工作流共享同一套任务类型规则。默认的 `auto`
模式按照目标列的原生数据类型解析任务：连续数值目标解析为回归；字符串或类别目标解析为
分类（即使字符串内容看起来像数字）；低基数整数目标也可能解析为分类。手动训练页面在数据
上传完成后显示最终解析类型、原因以及可用模型和指标；AutoML 在任务提交响应中返回这些
信息，Agent 工作流则在训练进度与完成结果中返回这些信息。当前不提供上传前任务类型预检。

需要覆盖自动判断时，可显式选择二分类、多分类或回归。显式回归允许目标列是可转换为有限
数值的内容。手动训练和独立 AutoML 会在入队前校验兼容性。CSV Agent 工作流在后台校验目标值、划分与交叉验证可行性，并保存失败原因供页面查询。

回归目前支持以下五种算法：

- LightGBM（`lightgbm`）
- XGBoost（`xgboost`）
- CatBoost（`catboost`）
- 随机森林（`random_forest`）
- 线性回归（`linear_regression`）

回归结果使用 RMSE、MAE 和 R²；RMSE/MAE 越小越好，R² 越大越好。AutoML 可将
`optimization_metric` 设为 `auto`，此时回归默认优化 RMSE，也可显式选择
`rmse`、`mae` 或 `r2`。保存后的 schema-v3 产物会保留最终任务类型和指标方向，
模型注册表及后续预测不会重新推断任务类型。

CSV Agent 工作流先划分 75% 的训练集和 25% 的留出集。EDA、特征策略校验和交叉验证使用训练集，预处理在每个训练折内拟合。`best_metric` 和 `best_value` 记录交叉验证结果。选定模型后在训练集重拟合，再计算留出集的 `metrics`，以 `metrics_evaluation.scope=holdout` 标记。

在 Vue 工作台中，可从“手动训练”或“AutoML”上传 CSV，选择目标列，将任务类型保留为
“自动识别”或改为“回归”，再选择兼容算法并启动任务。等任务完成并保存模型后，可在
“模型管理”查看任务类型，并在“预测实验室”进行单条或 CSV 批量预测。也可直接创建一个
最小 AutoML 回归任务：

```bash
curl -X POST http://127.0.0.1:8000/api/automl/jobs \
  -F 'file=@linear-regression.csv;type=text/csv' \
  -F 'target_col=price' \
  -F 'problem_type=auto' \
  -F 'optimization_metric=auto' \
  -F 'candidate_models=["linear_regression"]' \
  -F 'n_trials=1' \
  -F 'cv_folds=3' \
  -F 'use_llm=false'
```

响应中的 `job_id` 可用于轮询 `GET /api/automl/jobs/{job_id}`，完成后通过结果接口查看
结果，并通过 `POST /api/automl/jobs/{job_id}/save` 保存模型。若启用了 `API_KEY`，
以上请求还需添加 `X-API-Key` 请求头。

回归单条和批量预测中的 `prediction` 是连续浮点值；分类专属的
`encoded_prediction` 与 `probability` 均为 `null`。批量汇总中的
`positive_rate` 和 `average_probability` 也为 `null`。当前范围仅支持单目标、独立同分布
的表格回归；时间序列预测和多输出回归尚不支持。

## 传统训练流水线

`model_code.main_model.run()` 是传统训练/预测入口。数据文件默认使用竖线分隔 CSV，字段规则来自 Excel 配置表。

```python
from model_code.main_model import run

run(
    data_month="202605",
    data_path="input_data/train_data.csv",
    config_path="input_data/field_config.xlsx",
    is_train=True,
    is_predict=True,
    output_dir="output",
    model_dir="model_code/saved",
    algorithm="auto",
)
```

字段配置表至少需要包含：

- `field_name`：字段名
- `field_type`：字段类型，必须有一个 `key` 和一个 `label`
- 可选预处理规则：缺失值、异常值、编码、标准化等

## FastAPI Agent 工作流

在 Vue 的「Agent 工作流」页面，可以上传 CSV，或输入「数据管理」中已上传的 `dataset_id`。选好目标列和训练参数后提交，页面会显示 EDA、特征策略、AutoML 配置、训练和留出集评估阶段。刷新后会重新打开上一次运行，也可以用 `run_id` 查询其他运行。未配置可用的 LLM 时，Agent 会使用规则生成建议。

特征策略根据训练分区校验日期提取动作。月份、星期等类别列会使用规则编码，有效日期列保留日期提取。AutoML 按候选模型校验参数范围，保留有效设置，为缺少可变范围的可调模型补上规则搜索空间。搜索沿用提交运行时设定的 Trial 预算。

在「大模型配置」中编辑 Ollama 对应的 OpenAI 兼容供应商，可以设置每次 Agent 模型请求的超时（1–600 秒）。留空使用默认的 20 秒。配置在下一次建模运行时生效。

- `POST /api/agent-runs` 接受 `dataset_id`、`target_col` 及可选的 `problem_type`、`n_trials`、`cv_folds`，返回 `run_id`。重复提交同一组参数时可复用同一个 UUID 格式的 `Idempotency-Key`。
- `GET /api/agent-runs/{run_id}` 查询运行与评估结果。`GET /api/agent-runs/{run_id}/events?cursor=0` 订阅事件，重连时把 `cursor` 设为最后收到的事件序号。`POST /api/agent-runs/{run_id}/cancel` 取消当前运行。
- MCP 客户端使用 Streamable HTTP 连接 `http://127.0.0.1:8000/api/mcp`。传入同一个 `run_id` 调用 `get_run_status` 或 `get_run_summary`。配置了 `API_KEY` 时，客户端随请求发送 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`。使用自定义域名时，将实际服务主机加入 `MCP_ALLOWED_HOSTS`。

首版在单个 FastAPI 进程内执行后台训练。运行事件与已完成的评估结果会持久化。服务重启后可查询历史运行，重启中断的训练需要重新提交。

### 本地配对验证

在一份 22,500 行的二分类 CSV 上，用 5 个随机种子做分层划分。每组两边共享训练集、5,625 行留出集和 3 个交叉验证折，均在实验配置里排除 `duration`，各完成 10 次搜索。复跑时复用已保存的策略，CV 和 Optuna 种子固定为 42。

| 对照条件 | 规则版平均 ROC AUC | 修正后的 LLM 版平均 ROC AUC | LLM − 规则 |
| --- | ---: | ---: | ---: |
| 各自使用原有候选模型和搜索配置 | 0.80962 | 0.80447 | −0.00515 |
| 固定 LightGBM，共用规则搜索空间 | 0.80919 | 0.80986 | +0.00067 |

完整方案的对照中，规则版在 5 组里都领先。固定 LightGBM 后，两边使用相同的 10 个学习率，LLM 特征领先 3 组，规则特征领先 2 组。各组留出样本部分重叠，这些数字描述的是这份 CSV 上对数据划分的敏感性。

### 自然语言取数演示

典型调用顺序：

1. `POST /api/workflow/step1_retrieve_data`：自然语言转 SQL 并生成任务数据。
2. `POST /api/workflow/step2_generate_features`：生成结构化特征工程策略。
3. `GET /api/workflow/step3_train_stream`：执行特征工程和 AutoML 训练，通过 SSE 推送进度。
4. `POST /api/workflow/predict`：加载模型产物并在线预测。

注意：当前 Step 1 仍保留 demo 数据路径，接入真实数据库时需要替换 `backend/api/workflow.py` 中的 DEMO MODE 段落。

## 环境变量

常用配置：

```bash
export ML_DATA_PATH=input_data/train_data.csv
export ML_CONFIG_PATH=input_data/field_config.xlsx
export ML_OUTPUT_DIR=output
export ML_MODEL_DIR=model_code/saved
export LLM_API_KEY=your_api_key
export LLM_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# 安全与部署
export API_KEY=$(openssl rand -hex 32)     # /api/* 接口鉴权（对外部署时必需）
export ALLOW_NETWORK_API_WITHOUT_AUTH=1    # 未配置 API_KEY 时显式放开远程访问（不推荐）
export FRONTEND_DIST_PATH=frontend/dist    # 自定义前端构建产物目录（可选）
export ML_MAX_UPLOAD_MB=100                 # 数据文件上传大小上限（MB）

# MLOps 监控（backend/scheduler.py）
export ACTIVE_MODEL_VERSION=task_xxxxxxxx  # 每日巡检监控的工作流任务 ID
export FEISHU_WEBHOOK=https://open.feishu.cn/...  # 漂移告警飞书 webhook
export ALERT_EMAIL=a@example.com,b@example.com    # 告警邮件收件人（预留）
```

## 测试

测试分为两个独立任务运行。`tests/knowledge` 会导入 sentence-transformers（加载 torch），
与 lightgbm/xgboost 的原生库在同一进程内会触发段错误，因此通过 `pytest.ini` 的
`norecursedirs` 从主任务中排除，必须单独运行：

```bash
# 主任务（不含 tests/knowledge）
.venv/bin/python -m pytest

# 独立任务：knowledge 测试（需要本地 Neo4j，如 bolt://localhost:7687）
.venv/bin/python -m pytest tests/knowledge
```

运行局部测试：

```bash
.venv/bin/python -m pytest tests/test_database.py::TestQueryBuilder -q
```

当前测试套件包含需要外部服务或本地模型缓存的用例，例如 Neo4j、FAISS、HuggingFace sentence-transformers 和 LLM 相关模块。没有对应服务或离线模型缓存时，这些测试会失败（CI 的 `test-knowledge` 任务通过 Neo4j service 容器提供依赖，并标记为允许失败）。

## Docker

```bash
docker compose up web
```

默认暴露 Streamlit：`http://localhost:8501`

后台训练服务可通过 profile 启动：

```bash
docker compose --profile training up trainer
```

## 已知注意事项

- 请优先使用 `.venv/bin/python` 启动服务和测试，避免系统 Python 与项目依赖混用。
- `requirements.txt` 按 Python 3.12 依赖栈更新，并对 LangChain/Pydantic、requests/chardet 等已知冲突使用兼容约束；如果遇到 LightGBM、FAISS、sentence-transformers 等二进制依赖问题，建议重建虚拟环境。
- 知识检索和 LLM 测试需要外部服务或可用 API Key；CI 中建议 mock 或用 pytest marker 隔离。
- `backend/api/workflow.py` 的 Step 1 目前仍是 demo 数据，生产使用前需要接入真实数据库执行链路。
- MLOps 调度器（`backend/scheduler.py`）的 `fetch_online_data` 仍是占位实现（返回空），
  接入生产数据源前每日巡检会自动跳过；自动重训链路尚未实现，触发后只会发出
  跳过/失败告警，不会误报"重训成功"。

## 开源协议

本项目采用 [MIT License](LICENSE)。本地 LLM Provider 配置不会进入版本控制；
首次配置可复制 `config/llm_providers.example.json` 为
`config/llm_providers.json`，再通过界面或本地文件填写密钥。

---

<div align="center">
<sub>© 2026 溯算编程（susuancode）· Agentic AutoML Platform</sub>
</div>

更新于 2026-12-03
