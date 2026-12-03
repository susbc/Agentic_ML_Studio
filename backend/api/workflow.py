"""
Agentic AutoML Workflow - FastAPI 业务路由

整合所有核心模块，提供完整的生产级 ML 工作流 API。

核心设计:
1. task_id 管理有状态工作流
2. 文件系统作为中间存储 (output/{task_id}/)
3. SSE 实时推送训练进度
4. 模型 + 执行器一起持久化

API 端点:
- POST /api/workflow/step1_retrieve_data - 自然语言转 SQL 并提取数据
- POST /api/workflow/step2_generate_features - 生成特征工程策略
- GET /api/workflow/step3_train_stream - 数据清洗 + AutoML 调参 + SSE 推送
- POST /api/workflow/predict - 线上推理预测
"""

import os
import json
import uuid
import joblib
import asyncio
import logging
import re
import threading
import pandas as pd
import numpy as np
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from concurrent.futures import ThreadPoolExecutor

# 修复导入路径 - 确保使用正确的模块
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from core.llm.agent_orchestrator import create_orchestrator
from core.automl.automl_agent import AutoMLAgent, extract_data_features
from core.automl.problem_spec import (
    ProblemSpec,
    ProblemSpecError,
    ProblemType,
    resolve_problem_spec,
    validate_cv,
    validate_train_test_split,
)
from core.automl.automl_optimizer import OptimizationCancelled
from core.llm.agent_schemas import FeatureStrategy

from backend.services.datasets import predict_with_artifact
from backend.services.workflow_training import (
    _agent_visible_eda,
    _build_workflow_eda_summary,
    _build_workflow_partition,
    _coordinate_automl_config,
    _partition_provenance_id,
    _validate_workflow_partition,
    _with_residual_categorical_encoding,
    _workflow_dataset_fingerprint as _workflow_dataset_fingerprint,
    WORKFLOW_HOLDOUT_SIZE,
    WORKFLOW_SELECTION_SCHEMA_VERSION,
    WorkflowTrainingContext,
    fit_workflow_model,
)
from backend.storage.workflow_artifacts import (
    artifact_transaction_lock,
    commit_staged_workflow_artifact,
    committed_completed_state,
    iter_visible_workflow_artifact_paths,
    reconcile_workflow_artifact_paths,
    stage_workflow_artifact,
    workflow_transaction_paths,
    write_json_atomic,
)

from core.paths import ARTIFACT_ROOT as PROJECT_ROOT

logger = logging.getLogger(__name__)

# ==================== 路由配置 ====================

router = APIRouter(prefix="/api/workflow", tags=["Agentic AutoML Workflow"])

# 线程池：专门用来跑阻塞的 ML 训练任务
executor_pool = ThreadPoolExecutor(max_workers=4)

TASK_ID_PATTERN = re.compile(r"^task_(?:[a-f0-9]{8}|[a-f0-9]{32})$")
# 基于项目根目录（而非 CWD），从任意目录启动服务都能定位同一份数据
OUTPUT_DIR = PROJECT_ROOT / "output"
SAVED_DIR = PROJECT_ROOT / "saved"
WORKFLOW_PARTITION_FILENAME = "workflow_partition.json"


class StaleWorkflowRun(RuntimeError):
    """A superseded/cancelled run attempted to mutate shared task state."""


@dataclass
class WorkflowRunControl:
    run_id: str
    cancel_event: threading.Event
    previous_completed_state: Optional[Dict[str, Any]] = None


workflow_run_lock = threading.RLock()
active_workflow_runs: Dict[str, WorkflowRunControl] = {}


def _claim_workflow_run(task_id: str) -> WorkflowRunControl:
    with workflow_run_lock:
        _reconcile_task_artifact(task_id)
        if task_id in active_workflow_runs:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "workflow_run_active",
                    "field": "task_id",
                    "message": "该任务已有训练运行，请等待其结束",
                },
            )
        persisted = _read_workflow_state(task_id)
        committed_state = committed_completed_state(persisted)
        previous_completed_state = dict(committed_state) if committed_state else None
        control = WorkflowRunControl(
            uuid.uuid4().hex,
            threading.Event(),
            previous_completed_state,
        )
        active_workflow_runs[task_id] = control
        return control


def _require_current_run(task_id: str, run_id: str, *, allow_cancelled: bool = False) -> WorkflowRunControl:
    with workflow_run_lock:
        control = active_workflow_runs.get(task_id)
        if control is None or control.run_id != run_id:
            raise StaleWorkflowRun("工作流运行已失效")
        if control.cancel_event.is_set() and not allow_cancelled:
            raise OptimizationCancelled("工作流运行已取消")
        return control


def _write_run_state(
    task_id: str, run_id: str, payload: Dict[str, Any], *, allow_cancelled: bool = False
) -> None:
    with workflow_run_lock:
        control = _require_current_run(task_id, run_id, allow_cancelled=allow_cancelled)
        state = {"run_id": run_id, **payload}
        if control.previous_completed_state is not None and state.get("status") != "completed":
            state["committed_artifact_state"] = control.previous_completed_state
        _write_workflow_state(task_id, state)


def _commit_completed_run(
    task_id: str,
    run_id: str,
    artifact: Dict[str, Any],
    artifact_path: Path,
    completed_state: Dict[str, Any],
) -> None:
    """Publish artifact/state with a restart-recoverable terminal transaction."""
    state_path = _safe_child_path(get_task_dir(task_id), WORKFLOW_STATE_FILENAME)
    paths = workflow_transaction_paths(artifact_path, state_path, task_id, run_id)
    try:
        stage_workflow_artifact(paths, artifact)
    except Exception:
        paths.staged.unlink(missing_ok=True)
        raise
    try:
        with workflow_run_lock, artifact_transaction_lock:
            control = _require_current_run(task_id, run_id)
            current_state = _read_workflow_state(task_id)
            previous_completed_state = control.previous_completed_state
            if (
                previous_completed_state is None
                and current_state is not None
                and current_state.get("status") == "completed"
            ):
                previous_completed_state = dict(current_state)

            def commit_state() -> None:
                _write_workflow_state(task_id, {"run_id": run_id, **completed_state})
                active_workflow_runs.pop(task_id, None)

            commit_staged_workflow_artifact(
                paths,
                run_id,
                previous_completed_state,
                lambda: _require_current_run(task_id, run_id),
                commit_state,
            )
    except Exception:
        with artifact_transaction_lock:
            _reconcile_task_artifact(task_id)
        raise


def _artifact_belongs_to_run(path: Path, run_id: str) -> bool:
    if not path.is_file():
        return False
    try:
        artifact = joblib.load(path)
    except Exception:
        return False
    return isinstance(artifact, dict) and artifact.get("run_id") == run_id


def _finalize_unsuccessful_run(
    task_id: str, run_id: str, payload: Dict[str, Any]
) -> None:
    """Persist a failed/cancelled terminal state and remove only this run's artifact."""
    with workflow_run_lock:
        control = _require_current_run(task_id, run_id, allow_cancelled=True)
        artifact_path = get_saved_path(f"model_{validate_task_id(task_id)}.pkl")
        if _artifact_belongs_to_run(artifact_path, run_id):
            artifact_path.unlink()
        state = {"run_id": run_id, **payload}
        if control.previous_completed_state is not None:
            state["committed_artifact_state"] = control.previous_completed_state
        _write_workflow_state(task_id, state)
        active_workflow_runs.pop(task_id, None)


def _persist_completed_run_baseline(
    task_id: str, run_id: str, baseline_data: Dict[str, Any], monitor: Any
) -> bool:
    """Publish a non-critical baseline only while this completed run remains latest."""
    baseline_path = get_saved_path(f"baseline_{validate_task_id(task_id)}.json")
    temporary = baseline_path.with_name(f".{baseline_path.name}.{run_id}.tmp")
    try:
        monitor.save_baseline(baseline_data, temporary)
        with workflow_run_lock:
            active = active_workflow_runs.get(task_id)
            state = _read_workflow_state(task_id)
            if (
                (active is not None and active.run_id != run_id)
                or not state
                or state.get("run_id") != run_id
                or state.get("status") != "completed"
            ):
                return False
            os.replace(temporary, baseline_path)
            return True
    finally:
        temporary.unlink(missing_ok=True)


def _release_workflow_run(task_id: str, run_id: str) -> None:
    with workflow_run_lock:
        control = active_workflow_runs.get(task_id)
        if control is not None and control.run_id == run_id:
            active_workflow_runs.pop(task_id, None)


def validate_task_id(task_id: str) -> str:
    """限制任务 ID 格式，避免路径穿越和任意文件访问。"""
    if not TASK_ID_PATTERN.fullmatch(task_id):
        raise HTTPException(status_code=400, detail="无效的 task_id")
    return task_id


def _safe_child_path(base_dir: Path, *parts: str) -> Path:
    base = base_dir.resolve()
    path = base.joinpath(*parts).resolve()
    if path != base and base not in path.parents:
        raise HTTPException(status_code=400, detail="无效的文件路径")
    return path


def get_task_dir(task_id: str) -> Path:
    return _safe_child_path(OUTPUT_DIR, validate_task_id(task_id))


def get_saved_path(filename: str) -> Path:
    return _safe_child_path(SAVED_DIR, filename)


WORKFLOW_STATE_FILENAME = "workflow_state.json"


def _write_workflow_state(task_id: str, payload: Dict[str, Any]) -> None:
    """Atomically persist one task's restart-safe workflow status."""
    task_dir = get_task_dir(task_id)
    task_dir.mkdir(parents=True, exist_ok=True)
    state_path = _safe_child_path(task_dir, WORKFLOW_STATE_FILENAME)
    state = {"task_id": validate_task_id(task_id), **payload}
    write_json_atomic(state_path, state)


def _read_workflow_state(task_id: str) -> Optional[Dict[str, Any]]:
    """Load persisted task state without relying on process-local runtime data."""
    state_path = _safe_child_path(get_task_dir(task_id), WORKFLOW_STATE_FILENAME)
    if not state_path.is_file():
        return None
    try:
        with open(state_path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError) as exc:
        logger.warning("读取工作流状态失败 task_id=%s error=%s", task_id, exc)
        return None
    return state if isinstance(state, dict) else None


def _reconcile_task_artifact(task_id: str) -> bool:
    artifact_path = get_saved_path(f"model_{validate_task_id(task_id)}.pkl")
    state_path = _safe_child_path(get_task_dir(task_id), WORKFLOW_STATE_FILENAME)
    return reconcile_workflow_artifact_paths(artifact_path, state_path, task_id)


def _write_workflow_json(path: Path, payload: Dict[str, Any]) -> None:
    """Atomically persist workflow metadata alongside the immutable raw frame."""
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_or_create_workflow_partition(
    task_dir: Path,
    frame: pd.DataFrame,
    target_col: str,
    problem_type: Optional[str] = "auto",
) -> tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Create the immutable train/holdout assignment before EDA or Agent selection."""
    partition_path = task_dir / WORKFLOW_PARTITION_FILENAME
    if partition_path.is_file():
        partition = json.loads(partition_path.read_text(encoding="utf-8"))
        if not isinstance(partition, dict):
            raise ValueError("工作流数据分区元数据无效")
        train_positions, holdout_positions = _validate_workflow_partition(
            partition, frame, target_col, problem_type
        )
    else:
        partition = _build_workflow_partition(frame, target_col, problem_type)
        train_positions = partition["train_positions"]
        holdout_positions = partition["holdout_positions"]
        _write_workflow_json(partition_path, partition)
    return partition, frame.iloc[train_positions].copy(), frame.iloc[holdout_positions].copy()


def _strategy_document(
    strategy: FeatureStrategy, partition: Dict[str, Any], eda_report_text: str
) -> Dict[str, Any]:
    return {
        "schema_version": WORKFLOW_SELECTION_SCHEMA_VERSION,
        "dataset_fingerprint": partition["dataset_fingerprint"],
        "provenance_id": partition["provenance_id"],
        "requested_type": partition["requested_type"],
        "resolved_type": partition["resolved_type"],
        "split_semantics": partition["split_semantics"],
        "eda_report_text": eda_report_text,
        "strategy": strategy.model_dump(),
    }


def _load_provenanced_strategy(
    strategy_path: Path, partition: Dict[str, Any]
) -> tuple[FeatureStrategy, Dict[str, Any]]:
    try:
        document = json.loads(strategy_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise _workflow_detail(
            422, "workflow_strategy_invalid", "feature_strategy", "工作流特征策略无效"
        ) from exc
    if not isinstance(document, dict) or document.get("schema_version") != WORKFLOW_SELECTION_SCHEMA_VERSION:
        raise _workflow_detail(
            422,
            "workflow_strategy_provenance_required",
            "feature_strategy",
            "工作流特征策略缺少可信来源，请重新运行特征生成",
        )
    if any(
        document.get(field) != partition.get(field)
        for field in (
            "dataset_fingerprint",
            "provenance_id",
            "requested_type",
            "resolved_type",
            "split_semantics",
        )
    ):
        raise _workflow_detail(
            422,
            "workflow_strategy_provenance_mismatch",
            "feature_strategy",
            "工作流特征策略与数据分区来源不一致，请重新运行特征生成",
        )
    try:
        strategy = FeatureStrategy.model_validate(document.get("strategy"))
    except Exception as exc:
        raise _workflow_detail(
            422, "workflow_strategy_invalid", "feature_strategy", "工作流特征策略无效"
        ) from exc
    return strategy, document


def _persist_workflow_selection(
    task_dir: Path,
    partition: Dict[str, Any],
    eda_summary: Dict[str, Any],
    strategy: FeatureStrategy,
    eda_report_text: str,
) -> None:
    """Publish a matching selection generation; provenance rejects any interrupted mix."""
    _write_workflow_json(task_dir / WORKFLOW_PARTITION_FILENAME, partition)
    _write_workflow_json(task_dir / "eda_summary.json", eda_summary)
    _write_workflow_json(
        task_dir / "feature_strategy.json",
        _strategy_document(strategy, partition, eda_report_text),
    )

# 初始化 LLM 编排器 (从环境变量读取 API Key)
orchestrator = create_orchestrator(
    model_name="qwen-plus",
    max_retries=3
)


def recommend_automl_config(data_features: Dict[str, Any], scenario: str) -> Dict[str, Any]:
    """Return an Agent recommendation, with an offline-safe deterministic fallback."""
    try:
        return orchestrator.run_automl_agent(
            json.dumps(data_features, ensure_ascii=False), scenario
        ).model_dump()
    except Exception:
        logger.exception("AutoML Agent 调用失败，使用任务感知规则配置")
        return AutoMLAgent().generate_config(data_features, scenario)


# ==================== 请求体定义 ====================

class DataRetrievalRequest(BaseModel):
    """步骤 1：数据提取请求"""
    user_query: str = Field(..., description="用户自然语言查询", example="查询所有司机订单数据")
    target_col: str = Field(..., description="目标变量列名", example="is_fraud")


class FeatureGenerationRequest(BaseModel):
    """步骤 2：特征策略生成请求"""
    task_id: str = Field(..., description="任务 ID (从步骤 1 获取)")
    eda_report_text: str = Field("", description="可选：用户补充的业务先验知识")


class PredictRequest(BaseModel):
    """步骤 4：线上预测请求"""
    model_version: str = Field(..., description="模型版本 (task_id)", example="task_abc123")
    features: Dict[str, Any] = Field(..., description="特征字典", example={"age": 35, "income": 5000})


# ==================== 步骤 1: 数据提取 ====================

@router.post("/step1_retrieve_data")
async def retrieve_data(req: DataRetrievalRequest):
    """
    步骤 1：自然语言转 SQL 并提取数据
    
    1. 从 Neo4j 获取图谱 Schema
    2. DataRetrieval_Agent 生成 SQL
    3. 执行 SQL 拉取数据
    4. 统计学压缩计算 (eda_summary)
    5. 落盘保存中间结果
    
    Returns:
        task_id: 任务 ID (用于后续步骤)
        sql_executed: 执行的 SQL
        eda_summary: 数据概览
    """
    try:
        # 生成唯一任务 ID
        task_id = f"task_{uuid.uuid4().hex[:8]}"
        logger.info(f"创建新任务：{task_id}")
        
        # 1. 模拟从 Neo4j 获取图谱 Schema (实际使用时替换为真实查询)
        graph_schema = """
        - 表名：orders (订单表)
          字段：order_id (string), driver_id (bigint), order_fee (decimal), is_fraud (int)
          关联关系：orders.driver_id = driver_info.driver_id
        
        - 表名：driver_info (司机信息表)
          字段：driver_id (bigint), age (int), city_code (string)
        """
        
        # 2. DataRetrieval_Agent 生成 SQL
        # LLM 调用是同步阻塞的，移出事件循环线程，避免卡住所有并发请求
        logger.info("调用 DataRetrieval_Agent 生成 SQL...")
        sql_result = await asyncio.to_thread(
            orchestrator.run_data_retrieval_agent, graph_schema, req.user_query
        )
        
        if not sql_result.is_executable:
            return {
                "status": "error",
                "msg": "数据不足，无法生成 SQL",
                "thought": sql_result.thought_process
            }
        
        logger.info(f"SQL 生成完成：{sql_result.sql[:100]}...")
        
        # =====================================================================
        # [DEMO MODE] 模拟数据 — 真实环境请取消下方注释并移除本标记块
        # from model_code.database import DatabaseConnector
        # db = DatabaseConnector(db_config)
        # db.connect()
        # df = db.query(sql_result.sql)
        # db.disconnect()
        # =====================================================================

        # 模拟数据（局部 RNG：np.random.seed 会改写进程级全局状态，污染并发请求）
        rng = np.random.default_rng(42)
        n_samples = 1000
        df = pd.DataFrame({
            'order_id': range(n_samples),
            'driver_id': rng.integers(1, 100, n_samples),
            'order_fee': rng.uniform(10, 500, n_samples),
            'age': rng.integers(20, 60, n_samples),
            'city_code': rng.choice(['北京', '上海', '广州', '深圳'], n_samples),
            'is_fraud': rng.integers(0, 2, n_samples)
        })
        
        logger.info(f"数据提取完成：{df.shape}")
        
        # 4. 先持久化原始数据与不可变 train/holdout assignment，再计算任何 Agent 可见统计。
        task_dir = get_task_dir(task_id)
        task_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(task_dir / "raw_data.parquet", index=False)
        partition, train_frame, _ = _load_or_create_workflow_partition(
            task_dir, df, req.target_col, problem_type=None
        )
        eda_summary = _build_workflow_eda_summary(
            train_frame,
            req.target_col,
            partition=partition,
            source_rows=len(df),
            user_query=req.user_query,
        )
        _write_workflow_json(task_dir / "eda_summary.json", eda_summary)
        
        # 保存 SQL
        with open(task_dir / "query.sql", "w", encoding='utf-8') as f:
            f.write(sql_result.sql)
        
        logger.info(f"中间结果已保存：output/{task_id}/")
        
        return {
            "status": "success",
            "task_id": task_id,
            "sql_executed": sql_result.sql,
            "thought_process": sql_result.thought_process,
            "eda_summary": eda_summary,
            "data_shape": list(df.shape)
        }
        
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("步骤 1 数据提取失败")
        raise HTTPException(
            status_code=500, detail="数据提取失败，请检查查询配置后重试"
        ) from exc


# ==================== 步骤 2: 特征策略生成 ====================

@router.post("/step2_generate_features")
async def generate_features(req: FeatureGenerationRequest):
    """
    步骤 2：生成特征工程策略
    
    1. 读取上一步的统计画像
    2. EDA_Agent + Feature_Agent 生成策略
    3. 落盘保存策略 JSON (前端可渲染成表格让用户确认)
    
    Returns:
        strategy: 特征处理策略
    """
    try:
        logger.info(f"任务 {req.task_id}: 生成特征策略...")
        
        # 1. 读取上一步的统计画像
        task_dir = get_task_dir(req.task_id)
        eda_summary_path = task_dir / "eda_summary.json"
        if not os.path.exists(eda_summary_path):
            raise HTTPException(status_code=404, detail=f"未找到任务 {req.task_id} 的 eda_summary")
        
        with open(eda_summary_path, "r", encoding='utf-8') as f:
            previous_summary = json.load(f)
        if not isinstance(previous_summary, dict):
            raise ValueError("工作流 EDA 摘要无效")
        target_col = previous_summary.get("target", "is_fraud")
        data_path = task_dir / "raw_data.parquet"
        frame = pd.read_parquet(data_path)
        try:
            desired_partition = _build_workflow_partition(frame, target_col, "auto")
        except ProblemSpecError:
            # Step 2 precedes the user's final override.  A neutral split keeps a
            # valid numeric-string regression override reachable without applying
            # an incompatible auto-classification split validation first.
            desired_partition = _build_workflow_partition(frame, target_col, None)
        partition_path = task_dir / WORKFLOW_PARTITION_FILENAME
        partition: Dict[str, Any]
        if partition_path.is_file():
            try:
                loaded_partition = json.loads(partition_path.read_text(encoding="utf-8"))
                if not isinstance(loaded_partition, dict):
                    raise ValueError("工作流数据分区元数据无效")
                _validate_workflow_partition(loaded_partition, frame, target_col)
                same_semantics = all(
                    loaded_partition.get(field) == desired_partition.get(field)
                    for field in ("requested_type", "resolved_type", "split_semantics")
                )
                partition = loaded_partition if same_semantics else desired_partition
            except (OSError, ValueError, KeyError):
                partition = desired_partition
        else:
            partition = desired_partition
        train_frame = frame.iloc[partition["train_positions"]].copy()
        eda_summary = _build_workflow_eda_summary(
            train_frame,
            target_col,
            partition=partition,
            source_rows=len(frame),
            user_query=previous_summary.get("user_query"),
        )
        eda_summary_json = json.dumps(_agent_visible_eda(eda_summary), ensure_ascii=False)
        
        # 2. Feature_Agent 生成策略
        # LLM 调用是同步阻塞的，移出事件循环线程
        logger.info("调用 Feature_Agent 生成策略...")
        strategy_obj = await asyncio.to_thread(
            orchestrator.run_feature_agent,
            eda_summary_json,
            req.eda_report_text,
        )
        
        logger.info(f"策略生成完成：{len(strategy_obj.actions)} 个动作")
        
        # 3. 作为同一 provenance generation 落盘，Step 3 不接受裸 legacy 策略。
        _persist_workflow_selection(
            task_dir, partition, eda_summary, strategy_obj, req.eda_report_text
        )
        
        return {
            "status": "success",
            "task_id": req.task_id,
            "strategy": strategy_obj.model_dump(),
            "actions_count": len(strategy_obj.actions)
        }
        
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("步骤 2 特征策略生成失败 task_id=%s", req.task_id)
        raise HTTPException(
            status_code=500, detail="特征策略生成失败，请检查任务配置后重试"
        ) from exc


# ==================== 步骤 3: 训练 + SSE 推送 ====================


def _workflow_detail(status_code: int, code: str, field: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=status_code,
        detail={"code": code, "field": field, "message": message},
    )


def _prepare_workflow_training(
    task_id: str, problem_type: str, cv_folds: int
) -> WorkflowTrainingContext:
    """Resolve target semantics, holdout, and exact CV feasibility before SSE."""
    task_dir = get_task_dir(task_id)
    data_path = task_dir / "raw_data.parquet"
    if not data_path.is_file():
        raise _workflow_detail(404, "workflow_data_missing", "task_id", "工作流原始数据不存在")
    strategy_path = task_dir / "feature_strategy.json"
    if not strategy_path.is_file():
        raise _workflow_detail(404, "workflow_strategy_missing", "task_id", "工作流特征策略不存在")

    try:
        frame = pd.read_parquet(data_path)
    except Exception as exc:
        logger.exception("读取工作流数据失败 task_id=%s", task_id)
        raise _workflow_detail(400, "workflow_data_invalid", "task_id", "工作流原始数据无法读取") from exc
    eda_summary: Dict[str, Any] = {}
    eda_path = task_dir / "eda_summary.json"
    if eda_path.is_file():
        try:
            loaded = json.loads(eda_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                eda_summary = loaded
        except (OSError, ValueError) as exc:
            logger.exception("读取工作流 EDA 摘要失败 task_id=%s", task_id)
            raise _workflow_detail(422, "workflow_eda_invalid", "task_id", "工作流 EDA 摘要无效") from exc
    target_col = eda_summary.get("target", "is_fraud")
    if not isinstance(target_col, str) or target_col not in frame.columns:
        raise _workflow_detail(422, "target_not_found", "target_col", "目标列不存在")

    try:
        # Resolve the explicit override before any type-specific partition
        # validation.  In particular, finite numeric strings remain a valid
        # regression target even though native-dtype auto inference is multiclass.
        valid_target = frame.loc[frame[target_col].notna(), target_col]
        spec = resolve_problem_spec(valid_target, target_col, problem_type)
        validate_train_test_split(spec, valid_target, WORKFLOW_HOLDOUT_SIZE)
    except ProblemSpecError as exc:
        raise HTTPException(status_code=422, detail=exc.as_detail()) from exc

    partition_path = task_dir / WORKFLOW_PARTITION_FILENAME
    if not partition_path.is_file():
        # A pre-round-2 task has no way to prove which rows informed its strategy.
        raise _workflow_detail(
            422,
            "workflow_strategy_provenance_required",
            "feature_strategy",
            "工作流特征策略缺少可信来源，请重新运行特征生成",
        )
    try:
        current_partition = json.loads(partition_path.read_text(encoding="utf-8"))
        if not isinstance(current_partition, dict):
            raise ValueError("工作流数据分区元数据无效")
        current_train_positions, current_holdout_positions = _validate_workflow_partition(
            current_partition, frame, target_col
        )
    except (OSError, ValueError, KeyError, ProblemSpecError) as exc:
        logger.exception("读取工作流数据分区失败 task_id=%s", task_id)
        raise _workflow_detail(
            422,
            "workflow_partition_provenance_mismatch",
            "task_id",
            "工作流原始数据与分区来源不一致，请重新运行特征生成",
        ) from exc

    strategy, strategy_document = _load_provenanced_strategy(
        strategy_path, current_partition
    )
    if (
        eda_summary.get("schema_version") != WORKFLOW_SELECTION_SCHEMA_VERSION
        or eda_summary.get("dataset_fingerprint") != current_partition["dataset_fingerprint"]
        or eda_summary.get("provenance_id") != current_partition["provenance_id"]
    ):
        raise _workflow_detail(
            422,
            "workflow_eda_provenance_mismatch",
            "task_id",
            "工作流 EDA 与数据分区来源不一致，请重新运行特征生成",
        )

    desired_partition = _build_workflow_partition(frame, target_col, problem_type)
    desired_semantics_match = all(
        current_partition.get(field) == desired_partition.get(field)
        for field in ("requested_type", "resolved_type", "split_semantics", "stratified")
    )
    if not desired_semantics_match:
        desired_train = frame.iloc[desired_partition["train_positions"]].copy()
        desired_eda = _build_workflow_eda_summary(
            desired_train,
            target_col,
            partition=desired_partition,
            source_rows=len(frame),
            user_query=eda_summary.get("user_query"),
        )
        if desired_partition["train_positions"] != current_train_positions:
            try:
                strategy = orchestrator.run_feature_agent(
                    json.dumps(_agent_visible_eda(desired_eda), ensure_ascii=False),
                    str(strategy_document.get("eda_report_text") or ""),
                )
            except Exception as exc:
                logger.exception("按最终任务语义重新生成特征策略失败 task_id=%s", task_id)
                raise _workflow_detail(
                    422,
                    "workflow_strategy_regeneration_failed",
                    "feature_strategy",
                    "最终任务类型需要重新生成特征策略，请重试",
                ) from exc
        _persist_workflow_selection(
            task_dir,
            desired_partition,
            desired_eda,
            strategy,
            str(strategy_document.get("eda_report_text") or ""),
        )
        current_partition = desired_partition
        eda_summary = desired_eda
        current_train_positions = desired_partition["train_positions"]
        current_holdout_positions = desired_partition["holdout_positions"]

    train_frame = frame.iloc[current_train_positions].copy()
    holdout_frame = frame.iloc[current_holdout_positions].copy()

    X_train = train_frame.drop(columns=[target_col])
    X_holdout = holdout_frame.drop(columns=[target_col])
    if X_train.shape[1] == 0:
        raise _workflow_detail(422, "features_missing", "target_col", "未找到可训练特征列")
    y_train = train_frame[target_col]
    y_holdout = holdout_frame[target_col]
    try:
        validate_cv(spec, y_train, cv_folds)
    except ProblemSpecError as exc:
        raise HTTPException(status_code=422, detail=exc.as_detail()) from exc

    user_query = eda_summary.get("user_query")
    eda_summary = _build_workflow_eda_summary(
        train_frame,
        target_col,
        partition=current_partition,
        source_rows=len(frame),
        user_query=user_query,
    )
    _write_workflow_json(eda_path, eda_summary)
    execution_strategy = _with_residual_categorical_encoding(train_frame, target_col, strategy)
    return WorkflowTrainingContext(
        target_col=target_col,
        execution_strategy=execution_strategy,
        eda_summary=eda_summary,
        spec=spec,
        X_train=X_train,
        X_holdout=X_holdout,
        y_train=y_train,
        y_holdout=y_holdout,
        train_frame=train_frame,
        cv_folds=cv_folds,
    )


def _safe_workflow_error(exc: Exception) -> str:
    logger.error("工作流训练失败 error_type=%s", type(exc).__name__, exc_info=True)
    return "模型训练失败，请检查配置后重试"

@router.get("/step3_train_stream")
async def train_stream(
    task_id: str = Query(..., description="任务 ID"),
    problem_type: str = Query("auto", description="任务类型：auto/分类/回归"),
    n_trials: int = Query(30, description="Optuna Trial 次数", ge=10, le=100),
    cv_folds: int = Query(5, description="交叉验证折数", ge=3, le=10)
):
    """预检并启动一个 task 独占、holdout-safe 的训练运行。"""
    # 预检包含 parquet 读取与可能的 LLM 策略重生成，均为同步阻塞调用，
    # 整体移出事件循环线程
    context = await asyncio.to_thread(
        _prepare_workflow_training, task_id, problem_type, cv_folds
    )
    control = _claim_workflow_run(task_id)
    run_id = control.run_id
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    completion_payload: Dict[str, Any] = {}
    problem_spec = context.spec.to_dict()
    state_metadata: Dict[str, Any] = {
        "requested_type": problem_type,
        "problem_spec": problem_spec,
        "cv_folds": cv_folds,
    }

    try:
        _write_run_state(task_id, run_id, {"status": "running", **state_metadata})
    except Exception:
        _release_workflow_run(task_id, run_id)
        raise
    
    def background_training_task():
        """Run model selection on training rows and evaluate once on holdout."""
        try:
            logger.info(
                "任务 %s: 开始训练 run_id=%s requested_type=%s cv_folds=%s",
                task_id,
                run_id,
                problem_type,
                cv_folds,
            )
            _require_current_run(task_id, run_id)
            spec = context.spec
            data_features = extract_data_features(context.train_frame, context.target_col)
            data_features["task_type"] = spec.resolved_type.value
            scenario = context.eda_summary.get("user_query", "通用机器学习建模")
            suggested_config = recommend_automl_config(data_features, scenario)
            optuna_config, suggested_type, agent_corrections = _coordinate_automl_config(
                suggested_config, spec, n_trials
            )
            state_metadata.update(
                {
                    "problem_spec": problem_spec,
                    "suggested_type": suggested_type,
                    "agent_corrections": agent_corrections,
                    "best_metric": optuna_config["optimization_metric"],
                }
            )
            _write_run_state(task_id, run_id, {"status": "running", **state_metadata})
            logger.info(
                "任务 %s: resolved_type=%s suggested_type=%s metric=%s candidates=%s corrections=%s",
                task_id,
                spec.resolved_type.value,
                suggested_type,
                optuna_config["optimization_metric"],
                optuna_config["candidate_models"],
                agent_corrections,
            )

            # 4. SSE 回调函数 (适配 AutoMLOptimizer.optimize() 的返回值)
            import optuna

            def sse_callback(study: optuna.Study, trial: optuna.Trial):
                """Optuna Trial 结束时的回调，推送 SSE"""
                if trial.state.is_finished():
                    _require_current_run(task_id, run_id)
                    try:
                        current_best = float(study.best_value)
                    except ValueError:
                        current_best = None
                    payload = {
                        "status": "RUNNING",
                        "trial": trial.number,
                        "metric": optuna_config["optimization_metric"],
                        "value": float(trial.value) if trial.value is not None else None,
                        "best_value": current_best,
                        "best_metric": optuna_config["optimization_metric"],
                        "params": trial.params,
                        "problem_spec": problem_spec,
                        "suggested_type": suggested_type,
                        "agent_corrections": agent_corrections,
                        "run_id": run_id,
                        "cv_folds": cv_folds,
                    }
                    try:
                        asyncio.run_coroutine_threadsafe(queue.put(payload), loop)
                    except Exception as e:
                        logger.error(f"推送 SSE 数据失败：{e}")

            artifact = fit_workflow_model(
                context,
                run_id=run_id,
                optuna_config=optuna_config,
                suggested_type=suggested_type,
                agent_corrections=agent_corrections,
                cancel_event=control.cancel_event,
                on_trial=sse_callback,
            )
            _require_current_run(task_id, run_id)
            artifact_path = get_saved_path(f"model_{validate_task_id(task_id)}.pkl")
            best_metric = artifact["best_metric"]
            best_value = artifact["best_value"]
            metrics = artifact["metrics"]
            metrics_evaluation = artifact["metrics_evaluation"]
            selected_algorithm = artifact["selected_algorithm"]
            feature_executor = artifact["feature_executor"]
            completed_state = {
                "status": "completed",
                **state_metadata,
                "best_metric": best_metric,
                "best_value": best_value,
                "metrics": metrics,
                "metrics_evaluation": metrics_evaluation,
                "selected_algorithm": selected_algorithm,
                "cv_folds": cv_folds,
            }
            done_payload = {
                "status": "DONE",
                "metric": best_metric,
                "value": best_value,
                "problem_spec": problem_spec,
                "suggested_type": suggested_type,
                "agent_corrections": agent_corrections,
                "best_metric": best_metric,
                "best_value": best_value,
                "metrics": metrics,
                "metrics_evaluation": metrics_evaluation,
                "selected_algorithm": selected_algorithm,
                "run_id": run_id,
                "cv_folds": cv_folds,
            }
            _commit_completed_run(
                task_id, run_id, artifact, artifact_path, completed_state
            )
            logger.info("模型已保存 task_id=%s run_id=%s", task_id, run_id)
            logger.info(
                "workflow_training_completed task_id=%s resolved_type=%s "
                "selected_algorithm=%s metric=%s",
                task_id,
                spec.resolved_type.value,
                selected_algorithm,
                best_metric,
            )
            completion_payload.update(done_payload)

            # 基线只使用生产模型实际拟合的 train 行；holdout 不进入拟合状态。
            try:
                from model_code.mlops_monitor import DataDriftMonitor

                monitor = DataDriftMonitor()
                transformed_train = feature_executor.transform(context.X_train)
                baseline_data = monitor.extract_baseline(
                    transformed_train, features=list(transformed_train.columns)
                )

                if _persist_completed_run_baseline(
                    task_id, run_id, baseline_data, monitor
                ):
                    logger.info("基线数据已保存 task_id=%s run_id=%s", task_id, run_id)
                else:
                    logger.info("跳过失效运行基线 task_id=%s run_id=%s", task_id, run_id)
            except Exception as e:
                logger.warning("保存基线数据失败 task_id=%s error_type=%s", task_id, type(e).__name__)

        except StaleWorkflowRun:
            logger.warning("忽略失效工作流运行 task_id=%s run_id=%s", task_id, run_id)
        except OptimizationCancelled:
            canonical_error = "训练已取消"
            try:
                _finalize_unsuccessful_run(
                    task_id,
                    run_id,
                    {"status": "cancelled", **state_metadata, "error": canonical_error},
                )
                asyncio.run_coroutine_threadsafe(
                    queue.put({"status": "CANCELLED", "error": canonical_error, "run_id": run_id}), loop
                )
            except StaleWorkflowRun:
                pass
        except Exception as e:
            canonical_error = _safe_workflow_error(e)
            try:
                _finalize_unsuccessful_run(
                    task_id,
                    run_id,
                    {"status": "failed", **state_metadata, "error": canonical_error},
                )
                asyncio.run_coroutine_threadsafe(
                    queue.put({"status": "ERROR", "error": canonical_error, "run_id": run_id}), loop
                )
            except StaleWorkflowRun:
                logger.warning("失效运行未写失败状态 task_id=%s run_id=%s", task_id, run_id)
        finally:
            _release_workflow_run(task_id, run_id)
            asyncio.run_coroutine_threadsafe(queue.put(None), loop)
    
    # 将阻塞的训练任务扔进线程池
    loop.run_in_executor(executor_pool, background_training_task)
    
    # SSE 事件生成器
    async def event_generator():
        """
        SSE 事件流生成器

        【优化】：超时时间从 300 秒改为 60 秒，更快响应连接断开
        """
        while True:
            try:
                data = await asyncio.wait_for(queue.get(), timeout=60)

                if data is None:
                    if completion_payload:
                        yield f"data: {json.dumps(completion_payload, ensure_ascii=False)}\n\n"
                    break

                yield f"data: {json.dumps(data)}\n\n"

            except asyncio.TimeoutError:
                # 超时，发送心跳 (60 秒无数据)
                yield f"data: {json.dumps({'status': 'HEARTBEAT'})}\n\n"
            except Exception as e:
                logger.error(f"SSE 推送错误：{e}")
                break
    
    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@router.post("/task/{task_id}/run/{run_id}/cancel")
async def cancel_workflow_run(task_id: str, run_id: str):
    validate_task_id(task_id)
    _reconcile_task_artifact(task_id)
    with workflow_run_lock:
        control = active_workflow_runs.get(task_id)
        if control is not None and control.run_id == run_id:
            control.cancel_event.set()
            status = "cancelling"
        else:
            persisted = _read_workflow_state(task_id)
            if (
                not persisted
                or persisted.get("run_id") != run_id
                or persisted.get("status") not in {"completed", "cancelled", "failed"}
            ):
                raise HTTPException(status_code=404, detail="未找到活动训练运行")
            status = persisted["status"]
    return {"task_id": task_id, "run_id": run_id, "status": status}


# ==================== 步骤 4: 线上预测 ====================

@router.post("/predict")
async def predict_online(req: PredictRequest):
    """
    步骤 4：线上推理预测
    
    1. 加载持久化的神器包 (模型 + 执行器)
    2. 将前端 JSON 转为 DataFrame
    3. 严格使用训练时的状态进行特征清洗 (transform, NOT fit_transform)
    4. 预测并返回
    
    Returns:
        prediction: 预测结果
        probability: 概率值
    """
    try:
        # 1. 加载持久化的神器包
        model_version = validate_task_id(req.model_version)
        artifact_path = get_saved_path(f"model_{model_version}.pkl")
        with artifact_transaction_lock:
            if not _reconcile_task_artifact(model_version) or not os.path.exists(artifact_path):
                raise HTTPException(
                    status_code=404,
                    detail=f"模型未找到：{model_version}，请先训练模型"
                )
            artifact = joblib.load(artifact_path)
        model = artifact.get("model")  # mock 模式下为 None

        logger.info(f"加载模型：{model_version}")

        # 2. mock 模式保留模拟预测
        if model is None:
            logger.warning("模型未加载，使用模拟预测结果")
            return {
                "status": "success",
                "model_version": model_version,
                "prediction": 0.85,
                "probability": 0.85,
                "input_features": req.features
            }

        # 3. 共享推理：executor 仅 transform（绝不重新 fit）、无二次 get_dummies、
        #    标签反变换为原始标签、概率为预测类别的概率
        result = predict_with_artifact(artifact, [req.features])[0]

        return {
            "status": "success",
            "model_version": model_version,
            "prediction": result["prediction"],
            "probability": result["probability"],
            "encoded_prediction": result["encoded_prediction"],
            "diagnostics": result["diagnostics"],
            "input_features": req.features
        }

    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("工作流预测失败 model_version=%s", req.model_version)
        raise HTTPException(
            status_code=500, detail="模型预测失败，请检查输入后重试"
        ) from exc


# ==================== 辅助接口 ====================

@router.get("/task/{task_id}/status")
async def get_task_status(task_id: str):
    """获取任务状态"""
    task_dir = get_task_dir(task_id)

    if not os.path.exists(task_dir):
        return {"status": "not_found", "task_id": task_id}

    with artifact_transaction_lock:
        artifact_visible = _reconcile_task_artifact(task_id)
        files = os.listdir(task_dir)

        status = {
            "task_id": task_id,
            "status": "in_progress",
            "files": files
        }
        persisted_state = _read_workflow_state(task_id)
        if persisted_state:
            status.update(
                {
                    key: value
                    for key, value in persisted_state.items()
                    if key not in {"task_id", "files", "committed_artifact_state", "agent_pipeline_result"}
                }
            )

        if "raw_data.parquet" in files:
            status["step1"] = "done"
        if "feature_strategy.json" in files:
            status["step2"] = "done"
        if status["status"] == "completed":
            status["step3"] = "done"

        model_path = get_saved_path(f"model_{validate_task_id(task_id)}.pkl")
        can_restore_from_artifact = persisted_state is None or status["status"] == "completed"
        if artifact_visible and model_path.exists() and can_restore_from_artifact:
            status["step3"] = "done"
            status["status"] = "completed"

            # 加载模型获取通用指标和持久化任务语义。
            try:
                artifact = joblib.load(model_path)
                status["best_metric"] = artifact.get("best_metric") or artifact.get("config", {}).get(
                    "optimization_metric", "roc_auc"
                )
                status["best_value"] = artifact.get("best_value", 0)
                status["feature_columns"] = artifact.get("feature_columns", [])
                for field in (
                    "problem_spec",
                    "suggested_type",
                    "agent_corrections",
                    "metrics",
                    "metrics_evaluation",
                ):
                    if field in artifact:
                        status[field] = artifact[field]

                # 只有没有 schema-v3 任务元数据的旧分类产物保留 best_auc。
                schema_version = artifact.get("artifact_schema_version", 0)
                if int(schema_version) < 3 and artifact.get("problem_type") != "regression":
                    status["best_auc"] = artifact.get("best_value", 0)
            except Exception as e:
                logger.warning("读取模型状态失败：%s", e)

    return status


@router.get("/task/{task_id}/importance")
async def get_feature_importance(task_id: str):
    """
    获取特征重要性

    Args:
        task_id: 任务 ID

    Returns:
        List[Dict]: 特征重要性列表
    """
    model_path = get_saved_path(f"model_{validate_task_id(task_id)}.pkl")

    try:
        with artifact_transaction_lock:
            if not _reconcile_task_artifact(task_id) or not os.path.exists(model_path):
                return []
            artifact = joblib.load(model_path)
        model = artifact.get("model")
        feature_columns = artifact.get("feature_columns", [])

        if model is None:
            return []

        if not hasattr(model, 'feature_importances_'):
            return []

        importances = model.feature_importances_

        # 构建特征重要性列表
        importance_list = []
        for i, col in enumerate(feature_columns):
            if i < len(importances):
                importance_list.append({
                    "feature": col,
                    "importance": float(importances[i])
                })

        # 按重要性排序
        importance_list.sort(key=lambda x: x["importance"], reverse=True)

        return importance_list

    except Exception as e:
        logger.error(f"获取特征重要性失败：{e}")
        return []


@router.get("/models")
async def list_models():
    """列出所有已训练的模型"""
    if not SAVED_DIR.exists():
        return {"models": []}

    models = []
    for path in iter_visible_workflow_artifact_paths(SAVED_DIR, OUTPUT_DIR):
        task_id = path.name.replace("model_", "").replace(".pkl", "")
        try:
            validate_task_id(task_id)
            models.append({
                "task_id": task_id,
                "model_path": str(path),
            })
        except HTTPException:
            logger.warning("跳过无效模型文件名：%s", path.name)

    return {"models": models}
