"""Dataset-driven multi-agent workflow with typed stage outputs and holdout evaluation."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import optuna
import pandas as pd
from pydantic import BaseModel

from backend.services import workflow_monitoring
from backend.services.workflow_training import (
    WorkflowTrainingContext,
    _agent_visible_eda,
    _build_workflow_eda_summary,
    _build_workflow_partition,
    _coordinate_automl_config,
    _with_residual_categorical_encoding,
    fit_workflow_model,
)
from backend.storage.workflow_artifacts import (
    artifact_transaction_lock,
    commit_staged_workflow_artifact,
    reconcile_workflow_artifact_paths,
    stage_workflow_artifact,
    workflow_artifact_path,
    workflow_state_path,
    workflow_transaction_paths,
    write_json_atomic,
)
from core.automl.automl_agent import AutoMLAgent, extract_data_features
from core.automl.automl_optimizer import OptimizationCancelled
from core.automl.problem_spec import ProblemSpecError, resolve_problem_spec, validate_cv
from core.llm.agent_orchestrator import AgentOrchestrator, create_orchestrator
from core.llm.agent_schemas import (
    AutoMLConfig,
    EDAReport,
    FeatureAction,
    FeatureStrategy,
    RiskFlag,
)
from core.paths import ARTIFACT_ROOT, PROJECT_ROOT
from model_code.llm.llm_connector import LLMManager

logger = logging.getLogger(__name__)

AgentOutput = TypeVar("AgentOutput", bound=BaseModel)
DEFAULT_AGENT_REQUEST_TIMEOUT = 20


def _configured_agents() -> AgentOrchestrator | None:
    """Use the active OpenAI-compatible provider or the workflow environment config."""
    config_path = Path(
        os.getenv("LLM_CONFIG_PATH") or PROJECT_ROOT / "config" / "llm_providers.json"
    )
    if config_path.is_file():
        manager = LLMManager(storage_path=str(config_path))
        active = manager.configs.get(manager.active_provider, {})
        defaults = {
            "openai": ("https://api.openai.com/v1", "gpt-3.5-turbo"),
            "qwen": ("https://dashscope.aliyuncs.com/compatible-mode/v1", "qwen-plus"),
            "zhipu": ("https://open.bigmodel.cn/api/paas/v4/", "glm-4"),
        }.get(active.get("type"))
        config = active.get("config", active)
        if defaults and manager.get_active_provider() and config.get("api_key"):
            timeout = config.get("request_timeout")
            if type(timeout) is not int or not 1 <= timeout <= 600:
                timeout = DEFAULT_AGENT_REQUEST_TIMEOUT
            return create_orchestrator(
                api_key=config["api_key"],
                base_url=config.get("base_url") or defaults[0],
                model_name=config.get("model") or defaults[1],
                max_retries=1,
                request_timeout=timeout,
            )
    if os.getenv("LLM_API_KEY"):
        return create_orchestrator(
            max_retries=1, request_timeout=DEFAULT_AGENT_REQUEST_TIMEOUT
        )
    return None


def _agent_output(
    role: str,
    schema: type[AgentOutput],
    llm: Callable[[], AgentOutput] | None,
    rules: Callable[[], AgentOutput],
) -> tuple[AgentOutput, str]:
    if llm is not None:
        try:
            output = schema.model_validate(llm())
            json.dumps(output.model_dump(mode="json"), allow_nan=False)
            return output, "llm"
        except Exception as exc:
            logger.warning(
                "Agent 使用规则回退 role=%s error_type=%s", role, type(exc).__name__
            )
    return rules(), "rules"


def _rule_eda(profile: dict[str, Any]) -> EDAReport:
    risks = []
    for column, stats in profile["features"].items():
        if column == profile["target"]:
            continue
        if stats["null_rate"] > 0.5:
            risks.append(
                RiskFlag(
                    type="high_missing_rate",
                    column=column,
                    value=stats["null_rate"],
                    severity="high",
                )
            )
        elif stats["unique_values"] <= 1:
            risks.append(
                RiskFlag(
                    type="single_value",
                    column=column,
                    value=stats["unique_values"],
                    severity="low",
                )
            )
    return EDAReport(
        overview=f"训练分区含 {profile['rows']} 行、{profile['columns'] - 1} 个特征，目标列为 {profile['target']}。",
        risk_flags=risks,
        recommendations=[
            "使用训练分区拟合缺失值填充与类别编码，再将相同参数应用到留出集。"
        ],
    )


def _rule_feature_action(column: str, values: pd.Series) -> FeatureAction:
    if pd.api.types.is_numeric_dtype(values.dtype) and not pd.api.types.is_bool_dtype(
        values.dtype
    ):
        action = "fillna_median" if values.notna().any() else "fillna_constant"
        reason = "根据训练数据填充数值特征"
    else:
        action = "frequency_encode"
        reason = "使用训练数据的类别频率进行无监督编码"
    return FeatureAction(column=column, action=action, reason=reason)


def _rule_features(features: pd.DataFrame) -> FeatureStrategy:
    return FeatureStrategy(
        actions=[
            _rule_feature_action(column, values) for column, values in features.items()
        ]
    )


def _supports_date_extraction(values: pd.Series) -> bool:
    if pd.api.types.is_datetime64_any_dtype(values.dtype):
        return True
    non_null = values.dropna()
    kind = pd.api.types.infer_dtype(non_null.to_numpy(), skipna=False)
    if kind == "string":
        # Require calendar components before parsing so a time alone cannot inherit today's date.
        calendar_date = (
            r"^\d{8}$"
            r"|(?<!\d)\d{4}[-/.]\d{1,2}[-/.]\d{1,2}(?!\d)"
            r"|(?<!\d)\d{1,2}[-/.]\d{1,2}[-/.](?:\d{4}|\d{2})(?!\d)"
            r"|\b[A-Za-z]{3,9}[\s,./-]+\d{1,2}[\s,./-]+\d{4}(?!\d)"
            r"|(?<!\d)\d{1,2}[\s,./-]+[A-Za-z]{3,9}[\s,./-]+\d{4}(?!\d)"
            r"|(?<!\d)\d{4}[\s,./-]+[A-Za-z]{3,9}[\s,./-]+\d{1,2}(?!\d)"
        )
        if not non_null.str.strip().str.contains(calendar_date).all():
            return False
    elif kind not in {"date", "datetime", "datetime64"}:
        return False
    try:
        parsed = pd.to_datetime(non_null, errors="coerce")
    except (OverflowError, TypeError, ValueError):
        return False
    return pd.api.types.is_datetime64_any_dtype(parsed.dtype) and bool(
        parsed.notna().all()
    )


def _checked_features(
    strategy: FeatureStrategy, features: pd.DataFrame
) -> FeatureStrategy:
    actions = [
        (
            action.model_copy(
                update={
                    "action": "frequency_encode",
                    "reason": "使用无监督编码，避免标签信息进入特征",
                }
            )
            if action.action == "target_encode"
            else action
        )
        for action in strategy.actions
        if action.column in features
    ]
    date_columns = dict.fromkeys(
        action.column for action in actions if action.action.startswith("extract_")
    )
    invalid_dates = {
        column: features[column]
        for column in date_columns
        if not _supports_date_extraction(features[column])
    }
    actions = [
        action
        for action in actions
        if not (action.action.startswith("extract_") and action.column in invalid_dates)
    ]
    dropped = {action.column for action in actions if action.action == "drop"}
    encoded = {action.column for action in actions if action.action.endswith("_encode")}
    filled = {
        action.column for action in actions if action.action.startswith("fillna_")
    }
    for column, values in invalid_dates.items():
        if column in dropped or column in encoded:
            continue
        fallback = _rule_feature_action(column, values)
        if fallback.action == "frequency_encode" or column not in filled:
            actions.append(fallback)
    if not actions or dropped == set(features.columns):
        raise ValueError("特征策略未保留可训练的字段")
    return FeatureStrategy(actions=actions)


def _workflow_task_id(run_id: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}", run_id):
        raise ValueError("无效的建模运行 ID")
    return f"task_{run_id}"


def _publish_result(
    task_id: str,
    run_id: str,
    artifact: dict[str, Any],
    result: dict[str, Any],
    check_current: Callable[[], None],
) -> None:
    artifact_path = workflow_artifact_path(ARTIFACT_ROOT, task_id)
    state_path = workflow_state_path(ARTIFACT_ROOT, task_id)
    paths = workflow_transaction_paths(artifact_path, state_path, task_id, run_id)
    try:
        stage_workflow_artifact(paths, artifact)
        with artifact_transaction_lock:
            check_current()
            commit_staged_workflow_artifact(
                paths,
                run_id,
                None,
                check_current,
                lambda: write_json_atomic(
                    state_path,
                    {
                        "status": "completed",
                        "task_id": task_id,
                        "run_id": run_id,
                        "cv_folds": result["cv_folds"],
                        "agent_pipeline_result": result,
                    },
                ),
            )
    except Exception:
        with artifact_transaction_lock:
            reconcile_workflow_artifact_paths(artifact_path, state_path, task_id)
        raise
    finally:
        paths.staged.unlink(missing_ok=True)


def recover_agent_pipeline_result(run_id: str) -> dict[str, Any] | None:
    """Recover a committed result when the run runtime terminates after publication."""
    task_id = _workflow_task_id(run_id)
    state_path = workflow_state_path(ARTIFACT_ROOT, task_id)
    artifact_path = workflow_artifact_path(ARTIFACT_ROOT, task_id)
    with artifact_transaction_lock:
        if not reconcile_workflow_artifact_paths(artifact_path, state_path, task_id):
            return None
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if (
            isinstance(state, dict)
            and state.get("status") == "completed"
            and state.get("run_id") == run_id
        ):
            result = state.get("agent_pipeline_result")
            return result if isinstance(result, dict) else None
    return None


def run_agent_pipeline(
    *,
    frame: pd.DataFrame,
    dataset_id: str,
    run_id: str,
    target_col: str,
    problem_type: str,
    n_trials: int,
    cv_folds: int,
    emit: Callable[[dict[str, Any]], None],
    cancel_event: threading.Event,
) -> dict[str, Any]:
    """Run EDA, feature and AutoML roles before fitting and publishing a model."""
    task_id = _workflow_task_id(run_id)
    scenario = "表格数据建模"

    def check_current() -> None:
        if cancel_event.is_set():
            raise OptimizationCancelled("工作流运行已取消")

    def stage(name: str, status: str, message: str, **details: Any) -> None:
        check_current()
        emit({"stage": name, "status": status, "message": message, **details})

    stage("data", "running", "正在校验数据和建模目标")
    if target_col not in frame.columns:
        raise ProblemSpecError("target_not_found", "target_col", "目标列不存在")
    if len(frame.columns) < 2:
        raise ProblemSpecError("features_missing", "target_col", "未找到可训练特征列")
    partition = _build_workflow_partition(frame, target_col, problem_type)
    train_frame = frame.iloc[partition["train_positions"]].copy()
    holdout_frame = frame.iloc[partition["holdout_positions"]].copy()
    train_features = train_frame.drop(columns=[target_col])
    spec = resolve_problem_spec(frame[target_col].dropna(), target_col, problem_type)
    validate_cv(spec, train_frame[target_col], cv_folds)
    stage(
        "data",
        "completed",
        "已划分训练分区和留出集",
        train_rows=len(train_frame),
        holdout_rows=len(holdout_frame),
    )

    try:
        agents = _configured_agents()
    except Exception as exc:
        logger.warning("工作流模型提供方初始化失败 error_type=%s", type(exc).__name__)
        agents = None

    stage("eda", "running", "EDA Agent 正在分析训练分区")
    profile = _agent_visible_eda(
        _build_workflow_eda_summary(
            train_frame, target_col, partition=partition, source_rows=len(frame)
        )
    )
    profile_json = json.dumps(profile, ensure_ascii=False, allow_nan=False)
    eda_report, eda_mode = _agent_output(
        "eda",
        EDAReport,
        (lambda: agents.run_eda_agent(profile_json, scenario)) if agents else None,
        lambda: _rule_eda(profile),
    )
    stage(
        "eda",
        "completed",
        "已生成训练数据诊断",
        mode=eda_mode,
        risk_count=len(eda_report.risk_flags),
    )

    stage("features", "running", "特征 Agent 正在制定处理策略")
    eda_json = eda_report.model_dump_json()
    feature_strategy, feature_mode = _agent_output(
        "features",
        FeatureStrategy,
        (
            (
                lambda: _checked_features(
                    agents.run_feature_agent(profile_json, eda_json), train_features
                )
            )
            if agents
            else None
        ),
        lambda: _rule_features(train_features),
    )
    execution_strategy = _with_residual_categorical_encoding(
        train_frame, target_col, feature_strategy
    )
    stage(
        "features",
        "completed",
        "已生成特征处理策略",
        mode=feature_mode,
        actions_count=len(execution_strategy.actions),
    )

    stage("automl", "running", "AutoML Agent 正在推荐候选模型和优化指标")
    data_features = extract_data_features(train_frame, target_col)
    data_features["task_type"] = spec.resolved_type.value
    data_features["feature_strategy_actions"] = len(execution_strategy.actions)
    data_features_json = json.dumps(data_features, ensure_ascii=False, allow_nan=False)
    automl_plan, automl_mode = _agent_output(
        "automl",
        AutoMLConfig,
        (
            (lambda: agents.run_automl_agent(data_features_json, scenario))
            if agents
            else None
        ),
        lambda: AutoMLConfig.model_validate(
            AutoMLAgent().generate_config(data_features, scenario)
        ),
    )
    optuna_config, suggested_type, agent_corrections = _coordinate_automl_config(
        automl_plan.model_dump(exclude_none=True), spec, n_trials, fallback_to_rules=True
    )
    stage(
        "automl",
        "completed",
        "已校验 AutoML 搜索计划",
        mode=automl_mode,
        candidate_models=optuna_config["candidate_models"],
        metric=optuna_config["optimization_metric"],
    )

    context = WorkflowTrainingContext(
        target_col=target_col,
        execution_strategy=execution_strategy,
        spec=spec,
        X_train=train_features,
        X_holdout=holdout_frame.drop(columns=[target_col]),
        y_train=train_frame[target_col],
        y_holdout=holdout_frame[target_col],
        train_frame=train_frame,
        cv_folds=cv_folds,
        eda_summary=profile,
    )

    def on_trial(study: optuna.Study, trial: optuna.Trial) -> None:
        if not trial.state.is_finished():
            return
        try:
            best_value = float(study.best_value)
        except ValueError:
            best_value = None
        stage(
            "training",
            "running",
            f"已完成第 {trial.number + 1} 次试验",
            trial=trial.number,
            value=float(trial.value) if trial.value is not None else None,
            best_value=best_value,
            metric=optuna_config["optimization_metric"],
        )

    def on_evaluation() -> None:
        stage("training", "completed", "已完成交叉验证与最优模型拟合")
        stage("evaluation", "running", "正在留出集上评估模型")

    stage(
        "training",
        "running",
        "正在训练分区上交叉验证并拟合模型",
        n_trials=n_trials,
        cv_folds=cv_folds,
    )
    artifact = fit_workflow_model(
        context,
        run_id=run_id,
        optuna_config=optuna_config,
        suggested_type=suggested_type,
        agent_corrections=agent_corrections,
        cancel_event=cancel_event,
        on_trial=on_trial,
        on_evaluation=on_evaluation,
    )
    artifact["input_columns"] = workflow_monitoring.input_columns(train_features, execution_strategy)
    result = {
        "task_id": task_id,
        "dataset_id": dataset_id,
        "model_id": workflow_monitoring.model_id(task_id),
        "target_col": target_col,
        "problem_spec": artifact["problem_spec"],
        "best_metric": artifact["best_metric"],
        "best_value": artifact["best_value"],
        "metrics": artifact["metrics"],
        "metrics_evaluation": artifact["metrics_evaluation"],
        "selected_algorithm": artifact["selected_algorithm"],
        "cv_folds": cv_folds,
        "eda_report": eda_report.model_dump(mode="json"),
        "feature_strategy": execution_strategy.model_dump(mode="json"),
        "automl_config": optuna_config,
        "agent_corrections": agent_corrections,
        "agent_modes": {
            "eda": eda_mode,
            "features": feature_mode,
            "automl": automl_mode,
        },
        "data_provenance": {
            "dataset_fingerprint": partition["dataset_fingerprint"],
            "partition_id": partition["provenance_id"],
            "split_semantics": partition["split_semantics"],
        },
    }
    stage(
        "evaluation",
        "completed",
        "已完成留出集评估",
        metrics_evaluation=artifact["metrics_evaluation"],
    )
    _publish_result(task_id, run_id, artifact, result, check_current)
    workflow_monitoring.publish_baseline(
        ARTIFACT_ROOT / "saved", result["model_id"], run_id, train_features, artifact["input_columns"]
    )
    return result
