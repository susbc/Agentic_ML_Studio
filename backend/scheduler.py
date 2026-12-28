"""每日 03:00 巡检与启动补跑。严重漂移只在下一个 04:00 复核后重训一次。"""

import asyncio
import logging
import os
import threading
from datetime import datetime, timedelta
from typing import Any, Dict, Optional
from urllib.parse import quote

from apscheduler.events import EVENT_SCHEDULER_SHUTDOWN
from apscheduler.jobstores.base import JobLookupError
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger

from backend.api.models import list_model_records
from backend.services import mlops_monitoring as monitoring
from backend.services import mlops_retrains as retrains
from backend.services.auto_retrain import run_auto_retrain
from backend.services.mlops_alerts import alert_details, describe_report

logger = logging.getLogger("MLOps_Monitor")

# 全局调度器实例
scheduler = AsyncIOScheduler()
_stopping: dict[AsyncIOScheduler, asyncio.Future] = {}
_restart_requested: set[AsyncIOScheduler] = set()
_running_retrains: dict[str, dict] = {}
_claiming_retrains: set[str] = set()
_queue_lock = threading.Lock()
_RECOVERY_JOB = "recover_pending_retrains"

# 告警配置（PSI 阈值已移至 config/mlops_settings.json，由巡检统一读取）
ALERT_CONFIG = {
    "feishu_webhook": os.getenv("FEISHU_WEBHOOK", ""),
    "email_recipients": [
        addr.strip() for addr in os.getenv("ALERT_EMAIL", "").split(",") if addr.strip()
    ],
}


async def _handle_report(
    model_id: str, report: Dict[str, Any], *, record: Optional[dict] = None,
    eligibility: Optional[retrains.RetrainEligibility] = None,
) -> None:
    outcome = describe_report(report)
    # 排队和通知互不依赖，避免 webhook 失败造成严重漂移未处理。
    action = ""
    reason = None
    if outcome["needs_retrain"]:
        if model_id.startswith(("workflow:", "legacy:")):
            reason = "该来源不支持自动重训，请在原训练流程中复核模型"
        elif eligibility and record and record.get("source"):
            bound = (report.get("sampling") or {}).get("source") == "database"
            try:
                reason = await asyncio.to_thread(eligibility.disabled_reason, record, bound)
            except Exception:
                logger.exception("检查重训资格失败 model=%s", model_id)
                reason = "无法核实原训练任务，未安排自动重训"
    if not outcome["needs_retrain"] or reason:
        await asyncio.to_thread(cancel_auto_retrain, model_id)
        if reason:
            action = f"{reason}。"
    else:
        try:
            inspection_id = report.get("inspection_id")
            if inspection_id and await asyncio.to_thread(retrains.was_consumed, model_id, inspection_id):
                return
            options = {"inspection_id": inspection_id} if inspection_id else {}
            if await schedule_auto_retrain(model_id, **options):
                action = "已安排在下一个 04:00 复核漂移状态并按需重训。"
            else:
                action = "该模型已有重训任务。"
        except Exception:
            logger.exception("自动重训调度失败 model=%s", model_id)
            action = "自动重训调度失败，请检查调度器。"

    level = outcome["level"]
    if level == "info":
        return
    title = "🚨 MLOps 严重漂移告警" if level == "critical" else "⚠️ MLOps 漂移警告"
    await send_alert(title, f"模型 {model_id}，{outcome['detail']}。{action}", level=level, drift_report=report)


async def _inspect_models(*, catchup: bool) -> None:
    source = "补跑巡检" if catchup else "每日巡检"
    records = await asyncio.to_thread(list_model_records)
    by_id = {record["model_id"]: record for record in records}
    eligibility = retrains.RetrainEligibility(retrains.runtime_state)
    completed = 0
    async for item in monitoring.inspect_batch(records, days=7, source=source, catchup=catchup, prune=not catchup):
        model_id = item["model_id"]
        if item["status"] == "pending_review":
            try:
                reason = await asyncio.to_thread(eligibility.disabled_reason, by_id[model_id], item["bound"])
                if not reason:
                    await schedule_auto_retrain(
                        model_id, inspection_id=item["inspection_id"], inspected_at=datetime.fromisoformat(item["timestamp"]),
                    )
            except Exception:
                logger.exception("补投自动重训失败 model=%s", model_id)
            continue
        if item["status"] != "ok":
            await asyncio.to_thread(cancel_auto_retrain, model_id)
            logger.info("%s跳过 model=%s：%s", source, model_id, item.get("message", item["status"]))
            continue
        completed += 1
        try:
            await _handle_report(model_id, item["report"], record=by_id.get(model_id), eligibility=eligibility)
        except Exception:
            logger.exception("%s告警处理失败 model=%s", source, model_id)
    logger.info("%s完成：%d/%d 个模型产出报告", source, completed, len(records))


async def check_data_drift_job():
    await _inspect_models(catchup=False)


async def catchup_inspection_job():
    """对当日还没有报告的模型补跑一次，沿用每日巡检的告警和重训策略。"""
    await _inspect_models(catchup=True)


async def send_alert(
    title: str,
    message: str,
    level: str = "info",
    drift_report: Optional[Dict] = None
):
    """记录告警，并在已配置时发送飞书 webhook。"""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    alert_message = (
        f"【MLOps 监控告警】\n通知时间 {timestamp}\n级别 {level.upper()}\n{title}\n{message}"
    )
    if drift_report:
        alert_message += "\n" + alert_details(drift_report)

    # 记录日志
    if level == "critical":
        logger.critical(alert_message)
    elif level == "error":
        logger.error(alert_message)
    elif level == "warning":
        logger.warning(alert_message)
    else:
        logger.info(alert_message)
    
    # 发送飞书通知
    feishu_webhook = ALERT_CONFIG.get("feishu_webhook")
    if feishu_webhook:
        try:
            import requests
            
            payload = {
                "msg_type": "text",
                "content": {
                    "text": alert_message
                }
            }

            # 同步 requests 在事件循环线程中直接调用会阻塞整个服务，
            # 移到工作线程执行
            response = await asyncio.to_thread(
                requests.post, feishu_webhook, json=payload, timeout=10
            )
            response.raise_for_status()
            logger.info("飞书告警已发送")
            
        except Exception as exc:
            # HTTP 异常消息可能含 webhook 凭证。
            logger.error("飞书告警发送失败 error_type=%s", type(exc).__name__)


def manual_retrain_job_id(model_id: str) -> str:
    # 普通模型沿用原编号。文件名转义会把 a:b 与 a_b 合并，不能用来区分调度任务。
    source, sep, name = model_id.partition(":")
    if sep and source.isalnum():
        return f"manual_retrain_{source}_{quote(name, safe='')}"
    return f"manual_retrain_:{model_id}"


def is_retraining(model_id: str) -> bool:
    return model_id in _running_retrains


def active_retrains(jobs: list) -> list[dict]:
    """只在事件循环线程内读取正在执行的任务和调度器中尚未触发的日期任务。"""
    active = {}
    for job in jobs:
        attempt = (getattr(job, "kwargs", None) or {}).get("attempt")
        if attempt:
            active[attempt["job_id"]] = attempt
    for attempt in _running_retrains.copy().values():
        active[attempt["job_id"]] = attempt
    return list(active.values())


def _remove_auto_job(model_id: str) -> None:
    try:
        scheduler.remove_job(f"auto_retrain_{model_id}")
    except JobLookupError:
        pass
    except Exception:
        # 撤销已经提交，即使删除内存触发器失败，旧回调也无法领取。
        logger.exception("移除已撤销的自动重训触发器失败 model=%s", model_id)


def cancel_auto_retrain(model_id: str) -> None:
    """先持久化撤销，再移除触发器。已投递的旧回调也必须通过领取检查。"""
    try:
        with _queue_lock:
            retrains.cancel_queued_auto(model_id)
            _remove_auto_job(model_id)
    except Exception:
        logger.exception("撤销自动重训失败 model=%s", model_id)


def _job_id(row: dict) -> str:
    model_id = row["model_id"]
    return manual_retrain_job_id(model_id) if row["kind"] == "manual" else f"auto_retrain_{model_id}"


def _install(row: dict, run_date: datetime) -> None:
    # 持久任务允许补执行。实际执行前仍复核最新巡检结论或手动提交时的来源。
    scheduler.add_job(
        _retrain_if_still_needed if row["kind"] == "auto" else auto_retrain_job,
        "date", run_date=run_date, args=[row["model_id"]], kwargs={"attempt": row},
        id=_job_id(row), max_instances=1, misfire_grace_time=None,
    )


def _enqueue(row: dict, run_date: datetime) -> bool:
    model_id = row["model_id"]
    job_id = _job_id(row)
    with _queue_lock:
        # 其他进程可先完成或撤销同一个任务，不让失效的内存触发器挡住新请求。
        for key in {job_id, manual_retrain_job_id(model_id)}:
            existing = scheduler.get_job(key)
            if existing:
                old = existing.kwargs.get("attempt")
                if not old or retrains.pending(old):
                    return False
                try:
                    scheduler.remove_job(key)
                except JobLookupError:
                    pass
        try:
            with retrains.reserve(row) as accepted:
                if not accepted:
                    return False
                _install(row, run_date)
        except Exception:
            # SQLite 提交失败时移除刚注册的触发器。即使已投递，也无法领取未提交的任务。
            job = scheduler.get_job(job_id)
            if job and job.kwargs.get("attempt", {}).get("job_id") == row["job_id"]:
                scheduler.remove_job(job_id)
            raise
        if row["kind"] == "manual":
            _remove_auto_job(model_id)
        return True


async def schedule_manual_retrain(
    model_id: str, inspection_id: str | None, sampling: dict,
) -> dict | None:
    if is_retraining(model_id):
        return None
    run_date = datetime.now(scheduler.timezone) + timedelta(seconds=5)
    row = retrains.queued(model_id, "manual", run_date, inspection_id)
    row["review_sampling"] = sampling
    return row if await asyncio.to_thread(_enqueue, row, run_date) else None


async def schedule_auto_retrain(
    task_id: str, *, inspection_id: str | None = None, inspected_at: datetime | None = None,
) -> bool:
    """每个模型只保留一个待执行任务，错过今日 04:00 则安排在明天。"""
    if is_retraining(task_id):
        return False
    now = datetime.now(scheduler.timezone)
    origin = inspected_at.astimezone(scheduler.timezone) if inspected_at else now
    run_date = origin.replace(hour=4, minute=0, second=0, microsecond=0)
    if run_date <= origin:
        run_date += timedelta(days=1)
    attempt = retrains.queued(task_id, "auto", run_date, inspection_id)
    if not await asyncio.to_thread(_enqueue, attempt, max(now, run_date)):
        return False
    logger.info("已安排自动重训复核 model=%s run_date=%s", task_id, run_date)
    return True


def restore_retrains() -> None:
    """按原任务编号和绝对时间补齐缺失的触发器，逾期任务立即补执行。"""
    with _queue_lock:
        now = datetime.now(scheduler.timezone)
        active_ids = {item["job_id"] for item in _running_retrains.copy().values()}
        try:
            pending, unresolved = retrains.recovery_plan(now, active_ids)
        except Exception:
            logger.exception("重训队列读取失败，30 秒后重试")
            return
        for row, when in pending:
            try:
                job_id = _job_id(row)
                current = scheduler.get_job(job_id)
                if current and current.kwargs.get("attempt", {}).get("job_id") == row["job_id"]:
                    continue
                if current:
                    scheduler.remove_job(job_id)
                _install(row, max(now, when))
                logger.info("已恢复重训任务 model=%s job=%s", row["model_id"], row["job_id"])
            except Exception:
                logger.exception("重训触发器恢复失败，30 秒后重试 job=%s", row["job_id"])
    retrains.reconcile_running(unresolved)
    retrains.cleanup_publications()


async def _retrain_if_still_needed(model_id: str, *, attempt: dict | None = None) -> None:
    await auto_retrain_job(model_id, attempt=attempt, recheck=True)


def _review(model_id: str, attempt: dict) -> str | None:
    """复核期间只读取状态。即使进程退出，也不会提前消费报告或中断尚未执行的任务。"""
    try:
        status, report = monitoring.health_status(model_id)
        if report and report.get("inspection_id"):
            attempt["review_inspection_id"] = report["inspection_id"]
        if status != "需重训" or not report or not describe_report(report)["needs_retrain"]:
            return f"复核后跳过自动重训，当前健康度为{status}"
        # 带持久编号的手动任务可能尚未提交或已在其他进程完成，统一由 claim 在事务中判定。
        manual = scheduler.get_job(manual_retrain_job_id(model_id))
        if manual and not manual.kwargs.get("attempt"):
            return "存在手动重训任务，跳过自动重训"
        if isinstance(report.get("sampling"), dict):
            attempt["review_sampling"] = report["sampling"]
    except Exception:
        logger.exception("复核漂移状态失败，跳过自动重训 model=%s", model_id)
        return "无法复核漂移状态，跳过自动重训"
    return None


def _execute_retrain(attempt: dict, direct: bool) -> dict | None:
    """同一个线程持有执行锁、训练并提交结果。调度协程停止不影响已启动线程写回。"""
    # 逾期任务可能在 _install 注册触发器后立刻投递，等 reserve 提交再读取。
    with _queue_lock:
        row = attempt if direct else retrains.pending(attempt)
    if not row:
        return None
    model_id = row["model_id"]
    auto = row["kind"] == "auto"
    skip = _review(model_id, row) if auto else None
    if not auto and "review_sampling" in row:
        try:
            binding = monitoring.get_online_source(model_id)
            matches = monitoring.sampling_matches(row["review_sampling"], binding)
        except monitoring.SourceConfigError:
            matches = False
        if not matches:
            skip = "巡检源已变更或不可读，请确认后重新发起手动重训"

    lock = retrains.worker_lock(model_id)
    if lock is None:
        # 执行者仍持锁时不争抢。若请求仍在排队，下一次核对会补投。
        return None
    with lock:
        running = retrains.claim(row, direct=direct, skip=skip)
        if running is None:
            return None
        _running_retrains[model_id] = running
        try:
            options = {"expected_sampling": running["review_sampling"]} if "review_sampling" in running else {}
            try:
                result = run_auto_retrain(model_id, attempt_id=running["job_id"], **options)
            except Exception:
                logger.exception("重训异常 model=%s", model_id)
                result = {"status": "retrain_failed", "message": f"模型 {model_id} 重训异常，请检查后台日志。"}
            if not auto:
                result = {**result, "message": result["message"].replace("自动重训", "手动重训")}
            return retrains.finish(retrains.changed(running, **result))
        finally:
            _running_retrains.pop(model_id, None)


async def auto_retrain_job(task_id: str, *, attempt: dict | None = None, recheck: bool = False):
    """手动和自动任务共用执行入口，避免同一模型同时启动两次训练。"""
    kind = "auto" if recheck else "manual"
    direct = attempt is None
    if direct:
        # 兼容直接调用，调度器和重启恢复始终提供原始任务编号。
        attempt = retrains.queued(task_id, kind, datetime.now(scheduler.timezone))
    if attempt.get("model_id") != task_id or attempt.get("kind") != kind:
        return
    if attempt["job_id"] in _claiming_retrains:
        return
    _claiming_retrains.add(attempt["job_id"])
    try:
        result = await asyncio.to_thread(_execute_retrain, attempt, direct)
    except Exception:
        logger.exception("重训任务状态处理失败，将重新核对持久化记录 job=%s", attempt["job_id"])
        return
    finally:
        _claiming_retrains.discard(attempt["job_id"])
    if result is None:
        return
    levels = {
        "retrained": "info",
        "not_improved": "info",
        "no_data": "warning",
        "unsupported": "warning",
        "model_missing": "warning",
        "retrain_failed": "error",
        "interrupted": "warning",
    }
    names = {
        "retrained": "完成",
        "not_improved": "未超越旧模型",
        "no_data": "未执行",
        "unsupported": "未执行",
        "model_missing": "未执行",
        "retrain_failed": "失败",
        "interrupted": "结果待核实",
    }
    kind = "自动" if recheck else "手动"
    await send_alert(
        f"MLOps {kind}重训{names.get(result['status'], '')}",
        f"模型 {task_id}，任务 {attempt['job_id']}。{result['message']}",
        level=levels.get(result["status"], "warning"),
    )


def setup_scheduler():
    """恢复队列并注册巡检任务。启动前的 pending 队列不会按 ID 去重。"""
    # date 任务提交给执行器失败时可能直接消失，另一进程退出也不会产生本地事件。
    # 定期核对 SQLite 里的未结束记录，覆盖两种情况及写回失败的结果。
    if not scheduler.get_job(_RECOVERY_JOB):
        scheduler.add_job(
            restore_retrains, "interval", seconds=30, id=_RECOVERY_JOB,
            max_instances=1, coalesce=True, misfire_grace_time=None,
        )
    restore_retrains()
    retrains.cleanup_committed_receipts()
    if not scheduler.get_job("daily_drift_check"):
        scheduler.add_job(
            check_data_drift_job,
            CronTrigger(hour=3, minute=0, timezone=scheduler.timezone),
            id="daily_drift_check", max_instances=1, misfire_grace_time=3600,
        )
    if not scheduler.get_job("startup_catchup_inspection"):
        scheduler.add_job(
            catchup_inspection_job, "date",
            run_date=datetime.now(scheduler.timezone) + timedelta(seconds=10),
            id="startup_catchup_inspection", misfire_grace_time=600,
        )
    logger.info("MLOps 调度器配置完成")
    logger.info("  - 每日 03:00: 数据漂移巡检（misfire 宽限 1 小时 + 启动补跑）")
    logger.info("  - 自动重训：严重漂移在下一个 04:00 复核后一次性触发")


def start_scheduler():
    """启动调度器（幂等：已在运行时不重复注册任务）"""
    if scheduler in _stopping:
        _restart_requested.add(scheduler)
        return
    if scheduler.running:
        logger.info("MLOps 调度器已在运行，跳过重复启动")
        return
    setup_scheduler()
    scheduler.start()
    logger.info("🚀 MLOps 后台监控任务已启动")


def stop_scheduler() -> asyncio.Future | None:
    """等待 AsyncIOScheduler 真正关闭，合并关闭期间的重复启停请求。"""
    target = scheduler
    _restart_requested.discard(target)
    if target in _stopping:
        return _stopping[target]
    if not target.running:
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # 兼容从事件循环以外的线程请求停机。
        target.shutdown(wait=False)
        return None
    stopped = loop.create_future()
    _stopping[target] = stopped

    def complete():
        _stopping.pop(target, None)
        if not stopped.done():
            stopped.set_result(None)
        logger.info("🛑 MLOps 后台监控任务已关闭")
        if target in _restart_requested:
            _restart_requested.discard(target)
            if target is scheduler:
                start_scheduler()

    def on_shutdown(_event):
        target.remove_listener(on_shutdown)
        # 事件发出后 APScheduler 还会清空事件循环引用，下一轮才能安全启动。
        loop.call_soon_threadsafe(complete)

    target.add_listener(on_shutdown, EVENT_SCHEDULER_SHUTDOWN)
    target.shutdown(wait=False)
    return stopped


__all__ = [
    "scheduler",
    "setup_scheduler",
    "start_scheduler",
    "stop_scheduler",
    "manual_retrain_job_id",
    "schedule_manual_retrain",
    "restore_retrains",
    "is_retraining",
    "cancel_auto_retrain",
]
