"""
MLOps API - 模型监控与漂移检测接口

数据全部来自真实运行数据：
1. PSI 漂移检测：训练基线（模型保存时写入 / 存量回填）vs 预测日志（每次预测落盘）
2. 模型健康度：模型 registry + 留存预测样本数 + 最新漂移报告结论
3. 巡检日志：落盘的漂移巡检报告（每日 03:00 调度 + 手动巡检）
4. 手动巡检与重训触发
"""

import logging
import math
from typing import Annotated, Any, Dict, Optional

from fastapi import APIRouter, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, validator
from sqlalchemy.exc import SQLAlchemyError

from backend.runtime_state import runtime_state
from backend.services import mlops_monitoring as monitoring
from backend.services import mlops_retrains as retrains
from backend.services.mlops_alerts import describe_report
from backend.services.mlops_history import History

from .database import TABLE_NAME_PATTERN, get_connector
from .models import list_model_records

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/mlops", tags=["MLOps 监控"])


class InspectRequest(BaseModel):
    model_id: Optional[str] = None
    days: int = Field(default=7, ge=1, le=30)


class OnlineSourcePayload(BaseModel):
    connection_id: str
    table_name: str
    time_column: Optional[str] = None
    limit: int = Field(default=5000, ge=1, le=50000)


class PsiThresholdPayload(BaseModel):
    psi_threshold_low: float = Field(gt=0, lt=100)
    psi_threshold_high: float = Field(gt=0, le=100)

    @validator("psi_threshold_low", "psi_threshold_high", pre=True)
    def reject_boolean(cls, value):
        if isinstance(value, bool):
            raise ValueError("PSI 阈值必须是数值")
        return value

    @validator("psi_threshold_high")
    def validate_order(cls, value: float, values: Dict[str, Any]) -> float:
        low = values.get("psi_threshold_low")
        if low is not None and value <= low:
            raise ValueError("严重阈值必须大于轻微阈值")
        return value


@router.get("/drift-report")
async def get_drift_report(
    model_version: str = Query(..., description="模型版本 (model_id)"),
    baseline_path: Annotated[Optional[str], Query(description="兼容旧客户端的基线标记")] = None,
    inspection_id: Annotated[Optional[str], Query(min_length=1, max_length=128)] = None,
):
    """默认查询当前运行状态，指定巡检编号时只返回该模型对应的历史快照。"""
    return await run_in_threadpool(_drift_report, model_version, inspection_id, baseline_path)


def _drift_report(model_version: str, inspection_id: Optional[str], baseline_path: Optional[str]):
    if inspection_id is not None:
        item = History(monitoring.LOGS_DIR, include_events=True).find(model_version, inspection_id)
        if item is None:
            raise HTTPException(404, "未找到该模型的指定巡检记录")
        return _report_detail(item)
    problem, report = monitoring.inspection_state(model_version)
    empty_summary = {
        "total_features": 0,
        "drifted_features": 0,
        "critical_features": 0,
        "needs_retrain": False,
    }
    if problem is not None:
        return {
            **problem,
            "features": {},
            "summary": empty_summary,
            "last_success_at": report.get("timestamp") if report else None,
        }
    if report is not None:
        return _report_detail(report)
    if baseline_path or monitoring.baseline_path(model_version).is_file():
        return {
            "features": {},
            "summary": empty_summary,
            "message": "基线已存在但尚无巡检报告，请点击「立即巡检」或等待每日 03:00 巡检",
        }
    return {
        "features": {},
        "summary": empty_summary,
        "message": "未找到基线数据或巡检报告：重新保存模型可写入基线，随后执行巡检",
    }


def _report_detail(item: dict) -> dict:
    outcome = describe_report(item)
    features = item.get("features", {})
    summary = {
        "total_features": len(features), **item.get("summary", {}),
        "critical_features": outcome["critical"], "drifted_features": outcome["drifted"],
        "needs_retrain": outcome["needs_retrain"],
    }
    return {**item, "features": features, "summary": summary}


@router.post("/inspect")
async def run_inspect(payload: InspectRequest) -> Dict[str, Any]:
    """手动触发漂移巡检：缺基线时先尝试从留存训练数据回填。"""
    from backend.scheduler import cancel_auto_retrain

    records = await run_in_threadpool(list_model_records)
    if payload.model_id:
        records = [record for record in records if record["model_id"] == payload.model_id]
        if not records:
            raise HTTPException(status_code=404, detail="未找到模型")
    results = []
    async for item in monitoring.inspect_batch(records, payload.days, source="手动巡检"):
        report = item.get("report", {})
        summary = report.get("summary")
        if not summary or not describe_report(report)["needs_retrain"]:
            await run_in_threadpool(cancel_auto_retrain, item["model_id"])
        detail = report or item
        results.append({
            "model_id": item["model_id"],
            "status": item["status"],
            "message": item["message"],
            "summary": summary,
            **{key: detail[key] for key in ("inspection_id", "timestamp", "sampling", "workflow_run_id") if key in detail},
            "skipped_features": report.get("skipped_features", item.get("skipped_features", {})),
        })
    return {
        "inspected": len(results),
        "reports": sum(1 for item in results if item["status"] == "ok"),
        "results": results,
    }


@router.get("/settings")
def get_settings() -> Dict[str, Any]:
    low, high = monitoring.get_psi_thresholds()
    return {"psi_threshold_low": low, "psi_threshold_high": high}


@router.put("/settings")
def put_settings(payload: PsiThresholdPayload) -> Dict[str, Any]:
    try:
        low, high = monitoring.set_psi_thresholds(payload.psi_threshold_low, payload.psi_threshold_high)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"psi_threshold_low": low, "psi_threshold_high": high}


@router.get("/online-sources")
def list_online_sources() -> Dict[str, Any]:
    """模型 → 数据库巡检源绑定列表。"""
    try:
        bindings = monitoring.list_online_sources()
    except monitoring.SourceConfigError as exc:
        raise HTTPException(503, str(exc)) from exc
    sources, errors = {}, {}
    for model_id in bindings:
        try:
            sources[model_id] = monitoring.checked_binding(bindings, model_id)
        except monitoring.SourceConfigError as exc:
            errors[model_id] = str(exc)
    return {"sources": sources, **({"errors": errors} if errors else {})}


def _validate_source(payload: OnlineSourcePayload) -> None:
    connector = get_connector(payload.connection_id)
    try:
        connector.validate_monitor_source(payload.table_name, payload.time_column)
    finally:
        connector.disconnect()


def _update_source(model_id: str, binding: Optional[dict]) -> None:
    from backend.scheduler import cancel_auto_retrain

    try:
        if monitoring.update_online_source(model_id, binding):
            cancel_auto_retrain(model_id)
    except monitoring.SourceConfigError as exc:
        raise HTTPException(503, str(exc)) from exc


@router.put("/online-sources/{model_id:path}")
async def bind_online_source(model_id: str, payload: OnlineSourcePayload) -> Dict[str, Any]:
    """把已保存连接的数据库表绑定为该模型巡检的线上数据源。"""
    if not payload.connection_id.strip():
        raise HTTPException(status_code=400, detail="请选择数据库连接")
    if not TABLE_NAME_PATTERN.fullmatch(payload.table_name):
        raise HTTPException(status_code=400, detail="无效的表名：仅支持字母/数字/下划线，可带 schema 前缀")
    try:
        await run_in_threadpool(_validate_source, payload)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail="未找到数据表") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (RuntimeError, SQLAlchemyError) as exc:
        raise HTTPException(status_code=400, detail="无法读取巡检表结构，请检查数据库连接和访问权限") from exc
    binding = payload.model_dump(exclude_none=True)
    await run_in_threadpool(_update_source, model_id, binding)
    return {"model_id": model_id, "source": binding}


@router.delete("/online-sources/{model_id:path}", status_code=204)
async def unbind_online_source(model_id: str) -> Response:
    await run_in_threadpool(_update_source, model_id, None)
    return Response(status_code=204)


@router.get("/health")
def get_model_health():
    """模型健康度：registry 指标 + 留存预测样本数 + 最新漂移结论。"""
    eligibility = retrains.RetrainEligibility(runtime_state)
    history = History(monitoring.LOGS_DIR, include_events=True)
    try:
        counts = monitoring.prediction_counts()
    except OSError:
        logger.warning("预测日志不可读，暂不提供留存样本数", exc_info=True)
        counts = None
    source_error = None
    try:
        bindings = monitoring.resolved_sources()
    except monitoring.SourceConfigError as exc:
        bindings, source_error = {}, str(exc)
    models = []
    for record in list_model_records():
        model_id = record["model_id"]
        metrics = record.get("metrics") or {}
        metric_name = record.get("best_metric") or record.get("optimization_metric")
        value = metrics.get(metric_name) if isinstance(metric_name, str) else None
        if value is None and metrics:
            metric_name = metric_name or next(iter(metrics))
            value = metrics.get(metric_name)
        try:
            binding = monitoring.checked_binding(bindings, model_id)
            reason = source_error or eligibility.disabled_reason(record, binding is not None)
            health = "数据源异常" if source_error else monitoring.health_status(
                model_id, history=history, bindings=bindings,
            )[0]
        except monitoring.SourceConfigError as exc:
            reason, health = str(exc), "数据源异常"
        count = counts.get(model_id, 0) if counts is not None else None
        models.append(
            {
                "模型": model_id,
                "最佳指标": round(float(value), 4) if isinstance(value, (int, float)) and math.isfinite(value) else None,
                "指标名": metric_name,
                "健康度": health,
                "重训不可用原因": reason,
                "留存预测样本数": count,
                "调用次数": count,  # 兼容旧客户端
                "预测延迟 (ms)": None,
            }
        )
    return {"models": models}


@router.get("/logs")
async def get_inspection_logs(
    days: Annotated[int, Query(description="旧版日志条数参数", ge=1, le=30)] = 7,
    limit: Annotated[Optional[int], Query(description="返回的巡检记录数", ge=1, le=100)] = None,
    model_version: Optional[str] = None,
    offset: Annotated[int, Query(description="跳过的巡检记录数", ge=0)] = 0,
):
    """按记录内的巡检时间倒序取最近 N 条，包含失败与跳过的巡检。"""
    return await run_in_threadpool(_history_rows, limit or days, model_version, offset)


def _history_rows(limit: int, model_version: Optional[str], offset: int) -> dict:
    logs = []
    for entry in History(monitoring.LOGS_DIR, include_events=True).all:
        if model_version is not None and entry.model_id != model_version:
            continue
        if offset:
            offset -= 1
            continue
        if len(logs) == limit:
            return {"logs": logs, "has_more": True}
        report = entry.load()
        if report is None:
            continue
        if report["status"] == "ok":
            description = describe_report(report)
            result, detail = description["result"], description["detail"]
        else:
            failed = report["status"] in {"inspection_error", "online_source_error"}
            result = "巡检失败" if failed else "跳过"
            detail = report.get("message", "未生成漂移报告")
        logs.append({
            "时间": entry.timestamp.isoformat(sep=" ", timespec="seconds"),
            "事件": report.get("source", "每日巡检"),
            "结果": result,
            "详情": f"{entry.model_id}：{detail}",
            **{key: report[key] for key in ("inspection_id", "model_id", "status", "timestamp",
                                           "sampling", "workflow_run_id") if key in report},
        })
    return {"logs": logs, "has_more": False}


@router.post("/retrain")
async def trigger_retrain(
    model_version: str = Query(..., description="模型版本"),
    force: bool = Query(False, description="是否强制重训"),
):
    """手动请求替代尚未执行的自动重训，拒绝不存在、重复或不支持的目标。"""
    from backend.scheduler import manual_retrain_job_id, schedule_manual_retrain

    model_version = model_version.strip()
    records = await run_in_threadpool(list_model_records)
    record = next((r for r in records if r["model_id"] == model_version), None)
    if record is None:
        raise HTTPException(status_code=404, detail="未找到模型，请刷新模型列表")
    try:
        bindings = await run_in_threadpool(monitoring.resolved_sources)
        binding = monitoring.checked_binding(bindings, model_version)
    except monitoring.SourceConfigError as exc:
        raise HTTPException(400, str(exc)) from exc
    eligibility = retrains.RetrainEligibility(runtime_state)
    reason = await run_in_threadpool(eligibility.disabled_reason, record, binding is not None)
    if reason:
        raise HTTPException(status_code=400, detail=reason)
    # 上一次成功报告若已被一次失败巡检取代，不能作为这次手动请求的关联依据。
    _, current = await run_in_threadpool(monitoring.health_status, model_version)
    job_id = manual_retrain_job_id(model_version)
    try:
        attempt = await schedule_manual_retrain(
            model_version, (current or {}).get("inspection_id"), monitoring.sampling_source(binding),
        )
    except Exception as exc:
        logger.exception("手动重训排队失败 model=%s", model_version)
        raise HTTPException(503, "重训任务无法持久化或调度，请稍后重试") from exc
    if attempt is None:
        raise HTTPException(status_code=409, detail="该模型已有排队或执行中的重训任务")
    logger.info("触发重训任务：model_version=%s, force=%s, job=%s", model_version, force, job_id)
    return {
        "status": "success",
        "message": f"模型 {model_version} 的重训任务已排队",
        "job_id": job_id,
        "attempt_id": attempt["job_id"],
        "scheduled_time": attempt["next_run"],
    }


@router.get("/status")
async def get_mlops_status():
    from backend.scheduler import active_retrains, scheduler

    jobs = scheduler.get_jobs()
    next_runs = [
        job.next_run_time for job in jobs
        if job.id in {"daily_drift_check", "startup_catchup_inspection"} and getattr(job, "next_run_time", None)
    ]
    next_run = min(next_runs) if next_runs else None

    return {
        "scheduler_running": scheduler.running,
        "active_task_id": None,
        "retrain_jobs": await run_in_threadpool(retrains.snapshot, active_retrains(jobs)),
        "next_run": str(next_run) if next_run else None,
        "jobs": [
            {
                "id": job.id,
                "name": job.name,
                "next_run": str(job.next_run_time) if getattr(job, "next_run_time", None) else None,
            }
            for job in jobs
        ],
    }
