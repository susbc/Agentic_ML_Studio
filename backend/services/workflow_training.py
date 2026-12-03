"""Shared holdout partitioning, AutoML configuration and model fitting."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import optuna
import pandas as pd

from backend.services.datasets import (
    compute_classification_metrics,
    compute_regression_metrics,
)
from core.automl.automl_optimizer import AutoMLOptimizer, OptimizationCancelled
from core.automl.problem_spec import (
    ProblemSpec,
    ProblemType,
    resolve_metric,
    resolve_problem_spec,
    validate_train_test_split,
)
from core.llm.agent_schemas import FeatureAction, FeatureStrategy
from model_code.feature_executor import FeatureEngineeringTransformer

logger = logging.getLogger(__name__)

WORKFLOW_HOLDOUT_SIZE = 0.25
WORKFLOW_RANDOM_STATE = 42
WORKFLOW_SELECTION_SCHEMA_VERSION = 2


def _build_workflow_eda_summary(
    train_frame: pd.DataFrame,
    target_col: str,
    *,
    partition: Dict[str, Any],
    source_rows: int,
    user_query: Optional[str] = None,
) -> Dict[str, Any]:
    """Build Agent-visible statistics exclusively from the persisted training partition."""
    features: Dict[str, Dict[str, Any]] = {}
    for column in train_frame.columns:
        values = train_frame[column]
        stats: Dict[str, Any] = {
            "type": str(values.dtype),
            "null_rate": float(values.isnull().mean()),
            "unique_values": int(values.nunique()),
        }
        if pd.api.types.is_numeric_dtype(values):
            for name, value in (("mean", values.mean()), ("std", values.std())):
                stats[name] = (
                    float(value) if pd.notna(value) and np.isfinite(value) else None
                )
        features[column] = stats
    summary: Dict[str, Any] = {
        "rows": int(len(train_frame)),
        "source_rows": int(source_rows),
        "columns": int(len(train_frame.columns)),
        "target": target_col,
        "features": features,
        "evaluation_scope": "train_partition",
        "schema_version": WORKFLOW_SELECTION_SCHEMA_VERSION,
        "dataset_fingerprint": partition["dataset_fingerprint"],
        "provenance_id": partition["provenance_id"],
        "requested_type": partition["requested_type"],
        "resolved_type": partition["resolved_type"],
        "split_semantics": partition["split_semantics"],
    }
    if user_query:
        summary["user_query"] = user_query
    return summary


def _agent_visible_eda(summary: Dict[str, Any]) -> Dict[str, Any]:
    """Keep provenance persisted but out of the statistical Agent prompt."""
    return {
        key: value
        for key, value in summary.items()
        if key not in {"dataset_fingerprint", "provenance_id"}
    }


def _workflow_dataset_fingerprint(frame: pd.DataFrame, target_col: str) -> str:
    """Hash ordered schema and values so same-shape replacement/reordering is detectable."""
    schema = {
        "target": target_col,
        "columns": [str(column) for column in frame.columns],
        "dtypes": [str(dtype) for dtype in frame.dtypes],
        "rows": int(len(frame)),
    }
    digest = hashlib.sha256(
        json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )
    row_hashes = pd.util.hash_pandas_object(frame, index=True).to_numpy(dtype="uint64")
    digest.update(row_hashes.tobytes())
    return digest.hexdigest()


def _partition_provenance_id(partition: Dict[str, Any]) -> str:
    identity = {
        key: partition[key]
        for key in (
            "schema_version",
            "dataset_fingerprint",
            "target",
            "row_count",
            "requested_type",
            "resolved_type",
            "split_semantics",
            "stratified",
            "holdout_size",
            "random_state",
            "train_positions",
            "holdout_positions",
        )
    }
    return hashlib.sha256(
        json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _build_workflow_partition(
    frame: pd.DataFrame, target_col: str, problem_type: Optional[str]
) -> Dict[str, Any]:
    """Build a deterministic partition for neutral or already-resolved task semantics."""
    from sklearn.model_selection import train_test_split

    valid_positions = np.flatnonzero(frame[target_col].notna()).tolist()
    target = frame.iloc[valid_positions][target_col]
    if problem_type is None:
        requested_type = None
        resolved_type = None
        split_semantics = "type_neutral"
        stratify = None
    else:
        spec = resolve_problem_spec(target, target_col, problem_type)
        validate_train_test_split(spec, target, WORKFLOW_HOLDOUT_SIZE)
        requested_type = spec.requested_type.value
        resolved_type = spec.resolved_type.value
        stratify = target if spec.resolved_type != ProblemType.REGRESSION else None
        split_semantics = "stratified" if stratify is not None else "random"
    train_positions, holdout_positions = train_test_split(
        valid_positions,
        test_size=WORKFLOW_HOLDOUT_SIZE,
        random_state=WORKFLOW_RANDOM_STATE,
        stratify=stratify,
    )
    partition: Dict[str, Any] = {
        "schema_version": WORKFLOW_SELECTION_SCHEMA_VERSION,
        "dataset_fingerprint": _workflow_dataset_fingerprint(frame, target_col),
        "target": target_col,
        "row_count": int(len(frame)),
        "requested_type": requested_type,
        "resolved_type": resolved_type,
        "split_semantics": split_semantics,
        "stratified": stratify is not None,
        "holdout_size": WORKFLOW_HOLDOUT_SIZE,
        "random_state": WORKFLOW_RANDOM_STATE,
        "train_positions": [int(position) for position in train_positions],
        "holdout_positions": [int(position) for position in holdout_positions],
    }
    partition["provenance_id"] = _partition_provenance_id(partition)
    return partition


def _validate_workflow_partition(
    partition: Dict[str, Any],
    frame: pd.DataFrame,
    target_col: str,
    problem_type: Optional[str] = None,
) -> tuple[list[int], list[int]]:
    """Validate persisted positional assignment before any Agent-visible statistics are read."""
    train_positions = partition.get("train_positions")
    holdout_positions = partition.get("holdout_positions")
    if (
        partition.get("schema_version") != WORKFLOW_SELECTION_SCHEMA_VERSION
        or partition.get("target") != target_col
        or partition.get("row_count") != len(frame)
        or partition.get("dataset_fingerprint")
        != _workflow_dataset_fingerprint(frame, target_col)
        or partition.get("holdout_size") != WORKFLOW_HOLDOUT_SIZE
        or partition.get("random_state") != WORKFLOW_RANDOM_STATE
        or partition.get("provenance_id") != _partition_provenance_id(partition)
        or not isinstance(train_positions, list)
        or not isinstance(holdout_positions, list)
        or not all(
            type(position) is int for position in [*train_positions, *holdout_positions]
        )
    ):
        raise ValueError("工作流数据分区指纹或元数据无效")
    train_set = set(train_positions)
    holdout_set = set(holdout_positions)
    valid_positions = set(np.flatnonzero(frame[target_col].notna()).tolist())
    if (
        len(train_set) != len(train_positions)
        or len(holdout_set) != len(holdout_positions)
        or train_set & holdout_set
        or train_set | holdout_set != valid_positions
    ):
        raise ValueError("工作流数据分区行号无效")
    if problem_type is not None:
        target = frame.iloc[sorted(valid_positions)][target_col]
        spec = resolve_problem_spec(target, target_col, problem_type)
        expected_semantics = (
            "random" if spec.resolved_type == ProblemType.REGRESSION else "stratified"
        )
        if (
            partition.get("requested_type") != spec.requested_type.value
            or partition.get("resolved_type") != spec.resolved_type.value
            or partition.get("split_semantics") != expected_semantics
            or partition.get("stratified") != (expected_semantics == "stratified")
        ):
            raise ValueError("工作流数据分区任务语义不一致")
    return train_positions, holdout_positions


def _coordinate_automl_config(
    suggested: Dict[str, Any],
    spec: ProblemSpec,
    n_trials: int,
    *,
    fallback_to_rules: bool = False,
) -> tuple[Dict[str, Any], Optional[str], list[Dict[str, Any]]]:
    """Reconcile advisory LLM output with the canonical resolved problem spec."""
    resolved_type = spec.resolved_type.value
    suggested_type = suggested.get("task_type")
    corrections: list[Dict[str, Any]] = []

    if suggested_type != resolved_type:
        corrections.append(
            {
                "field": "task_type",
                "suggested": suggested_type,
                "resolved": resolved_type,
                "reason": "Agent 建议不能覆盖规范任务类型",
            }
        )

    suggested_metric = suggested.get("optimization_metric")
    try:
        metric = resolve_metric(spec, suggested_metric)
    except Exception:
        metric = resolve_metric(spec, "auto")
        corrections.append(
            {
                "field": "optimization_metric",
                "suggested": suggested_metric,
                "resolved": metric,
                "reason": "指标与规范任务类型不兼容",
            }
        )

    raw_candidates = suggested.get("candidate_models")
    if not isinstance(raw_candidates, list):
        raw_candidates = []
    candidates = []
    for model_name in raw_candidates:
        if model_name in spec.algorithms:
            if model_name not in candidates:
                candidates.append(model_name)
        else:
            corrections.append(
                {
                    "field": "candidate_models",
                    "suggested": model_name,
                    "resolved": None,
                    "reason": "模型与规范任务类型不兼容，已移除",
                }
            )

    if not candidates:
        baseline = (
            "linear_regression"
            if spec.resolved_type == ProblemType.REGRESSION
            else "random_forest"
        )
        candidates = [baseline]
        corrections.append(
            {
                "field": "candidate_models",
                "suggested": raw_candidates,
                "resolved": candidates,
                "reason": "没有兼容候选模型，使用确定性基线",
            }
        )

    suggested_spaces = suggested.get("search_spaces")
    if not isinstance(suggested_spaces, dict):
        suggested_spaces = {}
    if suggested_type != resolved_type:
        search_spaces = {model_name: {} for model_name in candidates}
        if suggested_spaces:
            corrections.append(
                {
                    "field": "search_spaces",
                    "suggested": suggested_spaces,
                    "resolved": dict(search_spaces),
                    "reason": "Agent 任务类型不匹配，丢弃可能不兼容的搜索参数",
                }
            )
    else:
        search_spaces = {}
        for model_name in candidates:
            safe_space, space_corrections = _validate_search_space(
                model_name,
                resolved_type,
                suggested_spaces.get(model_name, {}),
            )
            search_spaces[model_name] = safe_space
            corrections.extend(space_corrections)
    if fallback_to_rules:
        for model_name, safe_space in search_spaces.items():
            if _has_variable_search_rule(safe_space):
                continue
            fallback = _rule_search_space(model_name)
            if not fallback:
                continue
            resolved_space = {**fallback, **safe_space}
            if not _has_variable_search_rule(resolved_space):
                # A fixed value covers each rule parameter. Open one dimension.
                first_parameter = next(iter(fallback))
                resolved_space[first_parameter] = fallback[first_parameter]
            search_spaces[model_name] = resolved_space
            corrections.append(
                {
                    "field": f"search_spaces.{model_name}",
                    "suggested": suggested_spaces.get(model_name),
                    "resolved": resolved_space,
                    "reason": "缺少可搜索的超参数范围，使用模型规则搜索空间",
                }
            )
    return (
        {
            "task_type": resolved_type,
            "optimization_metric": metric,
            "candidate_models": candidates,
            "n_trials": n_trials,
            "search_spaces": search_spaces,
            "rationale": suggested.get("rationale", ""),
        },
        suggested_type,
        corrections,
    )


def _has_variable_search_rule(space: Dict[str, Any]) -> bool:
    for rule in space.values():
        if rule["type"] == "categorical":
            choices = rule["choices"]
            if any(choice != choices[0] for choice in choices[1:]):
                return True
        elif rule["low"] < rule["high"]:
            return True
    return False


def _rule_search_space(model_name: str) -> Dict[str, Any]:
    """Select independent, task-safe axes from the shared estimator grids."""
    from model_code.model_factory import ModelFactory

    parameters = {
        "lightgbm": ("n_estimators", "learning_rate", "num_leaves"),
        "xgboost": ("n_estimators", "learning_rate", "max_depth"),
        "catboost": ("iterations", "learning_rate", "depth"),
        "random_forest": ("n_estimators", "max_depth"),
        "logistic_regression": ("C",),
    }.get(model_name, ())
    grid = ModelFactory.get_param_grid(model_name)
    return {
        parameter: {
            "type": "categorical",
            "choices": _canonical_domain_values(grid[parameter]),
        }
        for parameter in parameters
    }


def _validate_search_space(
    model_name: str, resolved_type: str, search_space: Any
) -> tuple[Dict[str, Any], list[Dict[str, Any]]]:
    """Drop rules outside the estimator's canonical safe tuning domain."""
    from model_code.model_factory import ModelFactory

    corrections: list[Dict[str, Any]] = []
    if not isinstance(search_space, dict):
        return {}, [
            {
                "field": f"search_spaces.{model_name}",
                "suggested": search_space,
                "resolved": {},
                "reason": "搜索空间必须是参数到规则的对象",
            }
        ]

    parameter_domains = dict(ModelFactory.get_param_grid(model_name))
    if model_name == "catboost":
        parameter_domains["n_estimators"] = parameter_domains["iterations"]
        if resolved_type != ProblemType.REGRESSION.value:
            parameter_domains["auto_class_weights"] = ["Balanced", "SqrtBalanced"]
    if (
        model_name in {"lightgbm", "xgboost"}
        and resolved_type != ProblemType.REGRESSION.value
    ):
        # This parameter is task-specific and therefore is not in the shared
        # factory grid.  The bounds admit the documented Agent suggestions
        # while excluding non-positive or unbounded estimator inputs.
        parameter_domains["scale_pos_weight"] = [1e-6, 1e6]

    safe_space: Dict[str, Any] = {}
    for param_name, rule in search_space.items():
        field = f"search_spaces.{model_name}.{param_name}"
        domain = parameter_domains.get(param_name)
        reason = _search_rule_error(param_name, rule, parameter_domains)
        if reason is None:
            safe_rule = dict(rule)
            if safe_rule["type"] == "int":
                safe_rule["low"] = int(safe_rule["low"])
                safe_rule["high"] = int(safe_rule["high"])
            elif safe_rule["type"] == "categorical" and _is_integer_domain(domain):
                safe_rule["choices"] = [int(value) for value in safe_rule["choices"]]
            safe_space[param_name] = safe_rule
        else:
            corrections.append(
                {
                    "field": field,
                    "suggested": rule,
                    "resolved": None,
                    "reason": reason,
                }
            )
    if model_name == "catboost" and "n_estimators" in safe_space:
        alias_rule = safe_space.pop("n_estimators")
        canonical_rule = safe_space.setdefault("iterations", alias_rule)
        corrections.append(
            {
                "field": "search_spaces.catboost.n_estimators",
                "suggested": search_space["n_estimators"],
                "resolved": {"iterations": canonical_rule},
                "reason": "CatBoost 统一使用 iterations，已有有效的 iterations 优先",
            }
        )
    return safe_space, corrections


def _search_rule_error(
    param_name: str, rule: Any, parameter_domains: Dict[str, Any]
) -> Optional[str]:
    if param_name not in parameter_domains:
        return "参数不受该任务对应的 estimator 支持，已移除"
    if not isinstance(rule, dict):
        return "搜索规则必须是对象，已移除"
    rule_type = rule.get("type")
    if rule_type not in {"int", "float", "loguniform", "categorical"}:
        return "搜索规则类型无效，已移除"
    if rule_type == "categorical":
        choices = rule.get("choices")
        if not isinstance(choices, list) or not choices:
            return "categorical 规则必须提供非空 choices，已移除"
        return _categorical_domain_error(choices, parameter_domains[param_name])

    if _is_integer_domain(parameter_domains[param_name]) and rule_type != "int":
        return "整数 estimator 参数只支持 int 或整数 categorical 规则，已移除"

    low = rule.get("low")
    high = rule.get("high")
    if rule_type == "int":
        valid_bounds = _is_integral_number(low) and _is_integral_number(high)
    else:
        valid_bounds = _is_finite_number(low) and _is_finite_number(high)
    if not valid_bounds or low > high:
        return "数值搜索规则必须提供有效且有序的 low/high，已移除"
    if rule_type == "loguniform" and low <= 0:
        return "loguniform 的 low 必须大于 0，已移除"
    domain_error = _numeric_domain_error(low, high, parameter_domains[param_name])
    if domain_error is not None:
        return domain_error
    return None


def _canonical_domain_values(domain: Any) -> list[Any]:
    """Normalize ModelFactory grids without weakening numpy scalar checks."""
    if isinstance(domain, np.ndarray):
        return domain.tolist()
    if isinstance(domain, (list, tuple)):
        return list(domain)
    return [domain]


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, np.integer)):
        return True
    return isinstance(value, (float, np.floating)) and bool(np.isfinite(value))


def _is_integral_number(value: Any) -> bool:
    return _is_finite_number(value) and value == int(value)


def _is_integer_domain(domain: Any) -> bool:
    supported = _canonical_domain_values(domain)
    return bool(supported) and all(_is_integral_number(value) for value in supported)


def _categorical_domain_error(choices: list[Any], domain: Any) -> Optional[str]:
    supported = _canonical_domain_values(domain)
    if supported and all(_is_finite_number(value) for value in supported):
        lower, upper = min(supported), max(supported)
        integer_domain = _is_integer_domain(domain)
        if all(
            _is_finite_number(choice)
            and lower <= choice <= upper
            and (not integer_domain or _is_integral_number(choice))
            for choice in choices
        ):
            return None
    elif all(any(choice == value for value in supported) for choice in choices):
        return None
    return "categorical choices 超出该 estimator 的安全支持域，已移除"


def _numeric_domain_error(low: Any, high: Any, domain: Any) -> Optional[str]:
    supported = _canonical_domain_values(domain)
    if not supported or not all(_is_finite_number(value) for value in supported):
        return "数值规则不适用于该 estimator 参数，已移除"
    if low < min(supported) or high > max(supported):
        return "low/high 超出该 estimator 的安全支持域，已移除"
    return None


def _with_residual_categorical_encoding(
    df: pd.DataFrame, target_col: str, strategy: FeatureStrategy
) -> FeatureStrategy:
    """Ensure workflow estimators receive numeric features and inference reuses the encoding."""
    handled = {
        action.column
        for action in strategy.actions
        if action.action == "drop" or action.action.endswith("_encode")
    }
    automatic = [
        FeatureAction(
            column=column,
            action="frequency_encode",
            reason="工作流为残留类别特征应用确定性无监督编码",
        )
        for column in df.columns
        if column != target_col
        and column not in handled
        and (
            pd.api.types.is_string_dtype(df[column].dtype)
            or isinstance(df[column].dtype, pd.CategoricalDtype)
        )
    ]
    if not automatic:
        return strategy
    return FeatureStrategy(actions=[*strategy.actions, *automatic])


@dataclass
class WorkflowTrainingContext:
    target_col: str
    execution_strategy: FeatureStrategy
    spec: ProblemSpec
    X_train: pd.DataFrame
    X_holdout: pd.DataFrame
    y_train: pd.Series
    y_holdout: pd.Series
    train_frame: pd.DataFrame
    cv_folds: int
    eda_summary: Dict[str, Any]


def fit_workflow_model(
    context: WorkflowTrainingContext,
    *,
    run_id: str,
    optuna_config: Dict[str, Any],
    suggested_type: Optional[str],
    agent_corrections: list[Dict[str, Any]],
    cancel_event: threading.Event,
    on_trial: Callable[[optuna.Study, optuna.Trial], None],
    on_evaluation: Optional[Callable[[], None]] = None,
) -> Dict[str, Any]:
    """Fit and select using training rows, then evaluate the frozen pipeline once."""
    spec = context.spec
    cv_folds = context.cv_folds
    n_trials = optuna_config["n_trials"]
    problem_spec = spec.to_dict()

    # 标签编码只 fit train；holdout 仅 transform。
    if spec.resolved_type == ProblemType.REGRESSION:
        label_encoder = None
        y_train = pd.Series(
            pd.to_numeric(context.y_train, errors="raise").astype(float),
            name=context.target_col,
        )
        y_holdout = pd.Series(
            pd.to_numeric(context.y_holdout, errors="raise").astype(float),
            name=context.target_col,
        )
    else:
        from sklearn.preprocessing import LabelEncoder

        label_encoder = LabelEncoder()
        y_train = pd.Series(
            label_encoder.fit_transform(context.y_train),
            index=context.y_train.index,
            name=context.target_col,
        )
        y_holdout = pd.Series(
            label_encoder.transform(context.y_holdout),
            index=context.y_holdout.index,
            name=context.target_col,
        )

    feature_transformer = FeatureEngineeringTransformer(
        strategy=context.execution_strategy,
        target_col=context.target_col,
        allow_target_encoding=False,
    )
    optimizer = AutoMLOptimizer(
        context.X_train,
        y_train,
        optuna_config,
        cv_splits=cv_folds,
        n_jobs=1,
        feature_transformer=feature_transformer,
        cancel_event=cancel_event,
    )

    # 运行优化并获取最佳模型
    try:
        study, fitted_pipeline = optimizer.optimize(
            n_trials=n_trials, show_progress=False, callbacks=[on_trial]
        )
        best_value = float(study.best_value)
        selected_algorithm = (
            study.best_params.get("model_type") or optuna_config["candidate_models"][0]
        )
    except Exception as e:
        logger.error(f"Optuna 优化失败：{e}")
        raise

    if cancel_event.is_set():
        raise OptimizationCancelled("工作流运行已取消")
    if on_evaluation is not None:
        on_evaluation()
    feature_executor = fitted_pipeline.named_steps["features"].executor_
    best_model = fitted_pipeline.named_steps["model"]

    best_metric = optuna_config["optimization_metric"]
    if spec.resolved_type == ProblemType.REGRESSION:
        metrics = compute_regression_metrics(
            fitted_pipeline, context.X_holdout, y_holdout
        )
    else:
        metrics = compute_classification_metrics(
            fitted_pipeline, context.X_holdout, y_holdout
        )
    metrics_evaluation = {
        "scope": "holdout",
        "rows": int(len(context.X_holdout)),
        "train_rows": int(len(context.X_train)),
        "random_state": WORKFLOW_RANDOM_STATE,
    }
    artifact = {
        "artifact_schema_version": 3,
        "problem_type": spec.resolved_type.value,
        "problem_spec": problem_spec,
        "metric_directions": spec.metric_directions,
        "run_id": run_id,
        "cv_folds": cv_folds,
        "feature_executor": feature_executor,
        "model": best_model,
        "label_encoder": label_encoder,
        "config": optuna_config,
        "best_metric": best_metric,
        "best_value": best_value,
        "metrics": metrics,
        "metrics_evaluation": metrics_evaluation,
        "selected_algorithm": selected_algorithm,
        "suggested_type": suggested_type,
        "agent_corrections": agent_corrections,
        "feature_columns": list(feature_executor.state["feature_columns"]),
    }
    return artifact
