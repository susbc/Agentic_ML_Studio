"""按原始训练配置拟合候选模型，仅当同一留出集上的指标严格改善时登记。"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator
from concurrent.futures import TimeoutError
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.base import clone

from backend.api import training as training_api
from backend.api.models import _load_artifact, list_model_records
from backend.runtime_state import background_tasks
from backend.services import mlops_monitoring as monitoring
from backend.services import mlops_retrains as retrains
from backend.services.automl_partitions import training_groups
from backend.services.datasets import parse_artifact_problem_metadata
from backend.services.retrain_cleanup import PublicationWorkspace
from backend.services.retrain_evaluation import compare_on_holdout
from backend.services.retrain_recipe import fitted_rows, prepare_retrain_bundle
from backend.services.retrain_source import find_job, recover_config, source_frame
from core.automl.problem_spec import ProblemType, resolve_metric, resolve_problem_spec, validate_algorithm

logger = logging.getLogger(__name__)

RETRAIN_TIMEOUT_SECONDS = 3600
MIN_RETRAIN_ROWS = 100


class _RegistrationUnconfirmed(Exception):
    """模型文件已提交，登记结果需要再从持久队列核实。"""


def _labelled_frame(frame: pd.DataFrame, target: str, task: ProblemType) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame) or not frame.columns.is_unique or target not in frame:
        raise ValueError("重训数据缺少目标列或存在重复列名")
    labels = frame[target]
    if task == ProblemType.REGRESSION:
        labels = pd.to_numeric(labels, errors="coerce")
    valid = labels.notna() & ~labels.isin([np.inf, -np.inf])
    if not pd.api.types.is_numeric_dtype(labels):
        valid &= ~labels.map(lambda value: isinstance(value, str) and not value.strip())
    if valid.sum() < MIN_RETRAIN_ROWS:
        raise ValueError(f"重训至少需要 {MIN_RETRAIN_ROWS} 行有效标签，当前仅有 {valid.sum()} 行")
    clean = frame.loc[valid].reset_index(drop=True)
    clean[target] = labels.loc[valid].reset_index(drop=True)
    # 共用划分函数会在错误中列出稀有标签。重训消息会进入告警，只报告数量要求。
    if task != ProblemType.REGRESSION and not clean[target].duplicated(keep=False).all():
        raise ValueError("分类重训每个类别至少需要 2 条有效记录")
    return clean


def _prepare_retrain(
    record, incumbent, metadata, *, expected_sampling: dict | None = None,
) -> tuple[training_api.RetrainPlan, pd.DataFrame, str]:
    store = training_api.runtime_state
    binding = monitoring.get_online_source(record["model_id"])
    if expected_sampling is not None and not monitoring.sampling_matches(expected_sampling, binding):
        raise ValueError("巡检源已变更，请重新巡检")
    job = None
    if binding is None or "retrain_config" not in incumbent:
        job = find_job(record, store)
    config = recover_config(incumbent, job, store)
    target = metadata.problem_spec.target.column
    if (
        config.get("source") not in {"manual", "automl"}
        or not config.get("algorithm")
        or not isinstance(config.get("params"), dict)
        or config.get("target_col") != target
        or config.get("feature_columns") != incumbent.get("feature_columns")
    ):
        raise ValueError("重训配置不完整或与模型的目标、特征列不一致")
    validate_algorithm(metadata.problem_spec, config["algorithm"])
    config["optimization_metric"] = resolve_metric(
        metadata.problem_spec,
        config.get("optimization_metric") or record.get("optimization_metric") or record.get("best_metric"),
    )
    if binding is not None:
        try:
            frame = monitoring.online_frame_from_binding(binding, days=30)
        except Exception as exc:
            raise ValueError("读取绑定数据源失败，请检查连接与字段配置") from exc
        source = "binding"
    else:
        frame = source_frame(job, store)
        source = "original"

    frame = _labelled_frame(frame, target, metadata.problem_type)
    spec = resolve_problem_spec(frame[target], target, metadata.problem_type.value)
    bundle = prepare_retrain_bundle(frame, config, spec)
    if spec.resolved_type != ProblemType.REGRESSION:
        classes = getattr(incumbent.get("label_encoder"), "classes_", None)
        if not np.array_equal(classes, bundle.label_encoder.classes_) or any(
            part.nunique() != spec.target.unique_count for part in (bundle.y_train, bundle.y_test)
        ):
            raise ValueError("训练集和留出集的类别必须与原模型一致")
    # 复用数值/类别列路由和预处理超参数，丢弃原训练集上学到的统计量。
    bundle.preprocessor = clone(incumbent["preprocessor"])
    group = config.get("group_column")
    X_fit, y_fit = fitted_rows(bundle, config)
    plan = training_api.RetrainPlan(config, bundle, X_fit, y_fit, training_groups(bundle, frame, group))
    # 任务快照也只保留白名单、目标和分组列，避免下次回填或重训引入其他字段。
    columns = [*bundle.feature_columns, target, *([group] if group else [])]
    return plan, frame.loc[:, columns], source


def _release_candidate(job: training_api.TrainingJob) -> None:
    # 运行时快照仍可用于回填与再次重训，无需常驻内存。
    with training_api.training_lock:
        training_api.training_jobs.pop(job.job_id, None)
        training_api.training_datasets.pop(job.dataset_id, None)


@contextmanager
def _fit_candidate(
    model_id: str, plan: training_api.RetrainPlan, frame: pd.DataFrame, *, attempt_id: str | None = None,
) -> Iterator[tuple[training_api.TrainingJob, dict | None]]:
    config = plan.config
    target = config["target_col"]
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset = training_api.TrainingDataset(
        dataset_id=uuid.uuid4().hex,
        filename=f"retrain_{monitoring.model_slug(model_id)}_{stamp}.csv",
        df=frame, target_col=target, fields=training_api._infer_fields(frame, target),
        created_at=training_api._now(), problem_spec=plan.bundle.problem_spec.to_dict(),
    )
    job = training_api.TrainingJob(
        job_id=uuid.uuid4().hex, dataset_id=dataset.dataset_id,
        algorithm=config["algorithm"], params=config["params"], feature_columns=plan.bundle.feature_columns,
        status="queued", progress=0, created_at=training_api._now(), updated_at=training_api._now(),
        test_size=config["test_size"], random_state=config["random_state"], problem_spec=dataset.problem_spec,
    )
    if attempt_id is not None:
        retrains.attach_candidate(attempt_id, model_id, job.job_id, dataset.dataset_id)
    training_api._persist_dataset(dataset)
    training_api._persist_job(job)
    with training_api.training_lock:
        training_api.training_datasets[dataset.dataset_id] = dataset
        training_api.training_jobs[job.job_id] = job
    try:
        future = background_tasks.submit(
            f"training-{job.job_id}", training_api._run_training_job, job.job_id, job.test_size, job.random_state, plan,
        )
    except Exception:
        with training_api.training_lock:
            job.status = "failed"
            job.error = "重训任务提交失败，请检查后台队列"
            job.updated_at = training_api._now()
        _release_candidate(job)
        training_api._persist_job(job)
        raise
    try:
        try:
            candidate = future.result(timeout=RETRAIN_TIMEOUT_SECONDS)
        except TimeoutError:
            job.cancel_event.set()
            if future.cancel():
                training_api._mark_cancelled(job)
            raise
        yield job, candidate
    finally:
        # 超时时工作线程可能仍在运行，等它退出再释放同一份取消标记和数据集。
        future.add_done_callback(lambda _: _release_candidate(job))


def _publish(job, plan, artifact, comparison, *, attempt_id: str | None = None) -> str:
    destination, relative = training_api._manual_artifact_path(job.job_id)
    artifact["retrain_evaluation"] = comparison
    artifact["metrics_evaluation"] = {
        "scope": "holdout", "rows": comparison["n_samples"],
        "train_rows": len(plan.X_fit), "random_state": job.random_state,
    }
    def checkpoint(signature):
        if attempt_id is not None:
            retrains.record_evaluation(
                attempt_id, job.job_id, comparison, artifact_path=relative, signature=signature,
            )

    workspace = None
    if attempt_id is not None:
        artifact["retrain_attempt_id"] = attempt_id
        workspace = PublicationWorkspace(retrains.runtime_state, attempt_id, job.job_id, comparison["old_model_id"])
    uncertain = None
    with training_api.publish_model(destination, artifact, before_replace=checkpoint, workspace=workspace):
        saved = replace(job, artifact_path=relative, updated_at=training_api._now())
        try:
            training_api._persist_job(saved, write_result=False)
        except Exception as exc:
            # 提交成功后连接也可能报错。仅在确认未登记时让发布上下文撤回文件。
            try:
                stored = training_api.runtime_state.get(training_api.JOB_NAMESPACE, job.job_id)
            except Exception:
                uncertain = exc
            else:
                if not stored or stored.get("artifact_path") != relative:
                    raise
                if (stored.get("job_id") != job.job_id or stored.get("dataset_id") != job.dataset_id
                        or stored.get("status") != "completed" or stored.get("experiment") is not None):
                    uncertain = exc
    if uncertain is not None:
        # 出发布上下文后再上报，让终态核验或重启恢复按原凭据决定是否补登记。
        raise _RegistrationUnconfirmed from uncertain
    with training_api.training_lock:
        job.artifact_path = relative
        job.updated_at = saved.updated_at
    return f"manual:{destination.stem}"


def run_auto_retrain(
    model_id: str, *, expected_sampling: dict | None = None, attempt_id: str | None = None,
) -> dict:
    record = next((item for item in list_model_records() if item["model_id"] == model_id), None)
    if record is None:
        return {"status": "model_missing", "message": f"未找到模型 {model_id}，自动重训未执行"}
    if not model_id.startswith(("manual:", "automl:")):
        return {"status": "unsupported", "message": "仅手动训练和 AutoML 来源的模型支持自动重训"}
    try:
        incumbent = _load_artifact(record)
        metadata = parse_artifact_problem_metadata(incumbent)
        if metadata is None:
            return {"status": "unsupported", "message": "旧版模型缺少任务元数据，无法进行同一留出集复评"}
    except Exception:
        return {"status": "retrain_failed", "message": "原模型文件或任务元数据不可用，未保存新模型"}

    try:
        plan, frame, source = _prepare_retrain(record, incumbent, metadata, expected_sampling=expected_sampling)
    except FileNotFoundError:
        return {"status": "no_data", "message": "原训练数据或 AutoML 结果已不存在，无法重训"}
    except ValueError as exc:
        return {"status": "no_data", "message": f"自动重训未执行，{exc}"}
    except Exception as exc:
        logger.warning("重训准备失败 model=%s error_type=%s", model_id, type(exc).__name__)
        return {"status": "retrain_failed", "message": "无法恢复原模型训练配置或输入数据，未保存新模型"}

    try:
        with _fit_candidate(model_id, plan, frame, attempt_id=attempt_id) as (job, candidate):
            if job.status != "completed" or not candidate:
                return {"status": "retrain_failed", "message": f"候选模型训练未完成（{job.status}），未保存新模型"}
            bundle = plan.bundle
            metric = plan.config["optimization_metric"]
            comparison = compare_on_holdout(
                incumbent, candidate, bundle.X_test,
                frame.loc[bundle.X_test.index, plan.config["target_col"]], metric, bundle.problem_spec,
            )
            comparison.update(old_model_id=model_id, data_source=source)
            summary = (
                f"同一留出集 {comparison['n_samples']} 行，{metric} "
                f"旧 {comparison['old_value']:.6g} → 新 {comparison['new_value']:.6g}"
            )
            if not comparison["improved"]:
                if attempt_id is not None:
                    retrains.record_evaluation(attempt_id, job.job_id, comparison)
                return {
                    "status": "not_improved", "comparison": comparison, "training_job_id": job.job_id,
                    "message": f"新模型未超越旧模型，{summary}",
                }
            new_id = _publish(job, plan, candidate, comparison, attempt_id=attempt_id)
    except _RegistrationUnconfirmed:
        return {"status": "interrupted", "message": "候选模型已写入，尚未确认登记结果"}
    except TimeoutError:
        return {"status": "retrain_failed", "message": "重训超时，已请求取消，未保存新模型"}
    except Exception as exc:
        logger.warning("重训、复评或保存失败 model=%s error_type=%s", model_id, type(exc).__name__)
        return {"status": "retrain_failed", "message": "训练、同一留出集复评或保存失败，保留原模型"}

    try:
        baseline = monitoring.write_baseline_for_saved_model(new_id, plan.X_fit, plan.config["target_col"])
    except Exception as exc:
        logger.warning("重训基线写入失败 model=%s error_type=%s", new_id, type(exc).__name__)
        baseline = None
    if baseline is None:
        summary += "。监控基线写入失败，巡检时将尝试回填"
    return {
        "status": "retrained", "new_model_id": new_id, "training_job_id": job.job_id, "comparison": comparison,
        "message": f"自动重训完成并保存新模型 {new_id}，{summary}",
    }
