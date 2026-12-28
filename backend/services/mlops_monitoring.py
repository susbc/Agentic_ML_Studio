"""MLOps 真实数据监控：预测日志、训练基线、漂移巡检与报告管理。"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from datetime import datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from core.paths import ARTIFACT_ROOT, LOGS_DIR, SAVED_DIR
from model_code.mlops_monitor import DataDriftMonitor

from backend.runtime_state import RuntimeStateStore, runtime_state
from backend.services import mlops_history, workflow_monitoring
from backend.services.mlops_alerts import DEFAULT_PSI_HIGH, DEFAULT_PSI_LOW, describe_report
from backend.services.mlops_history import History
from backend.services.mlops_samples import Rotation, SampleWindow, entries, parse_time as _parse_time, sampling_info, source_id
from backend.services.retrain_source import baseline_rows
from backend.storage.workflow_artifacts import write_json_atomic

logger = logging.getLogger(__name__)

PREDICTION_LOG_PATH = LOGS_DIR / "prediction_log.jsonl"
# 巡检线上数据源绑定（模型 → 数据库表），使生产落库数据可直接参与 PSI 巡检。
ONLINE_SOURCES_PATH = ARTIFACT_ROOT / "config" / "mlops_online_sources.json"
MLOPS_SETTINGS_PATH = ARTIFACT_ROOT / "config" / "mlops_settings.json"
# PSI 在小样本下会把抽样噪声误判为漂移：10 分箱 + 30 行时噪声 PSI 常超 0.2。
# 因此巡检门槛设为 100 行，并按样本量自适应分箱（n//50，2~10 箱）。
MIN_ONLINE_ROWS = 100
# 预测日志轮转：超过保留窗口的条目无巡检价值；文件超上限时保留最近一半行。
PREDICTION_LOG_MAX_BYTES = 20 * 1024 * 1024
PREDICTION_LOG_RETENTION_DAYS = 30
_log_lock = threading.Lock()
_history_lock = threading.Lock()
_sources_lock = threading.Lock()
_SAFE_SLUG = re.compile(r"[^A-Za-z0-9_.-]")


def model_slug(model_id: str) -> str:
    return _SAFE_SLUG.sub("_", model_id)


def _storage_slug(model_id: str, run_id: Optional[str] = None) -> str:
    run_id = run_id or workflow_monitoring.current_run_id(SAVED_DIR, model_id)
    return model_slug(f"{model_id}_{run_id}" if run_id else model_id)


def baseline_path(model_id: str, *, run_id: Optional[str] = None) -> Path:
    run_id = run_id or workflow_monitoring.current_run_id(SAVED_DIR, model_id)
    if run_id:
        return workflow_monitoring.baseline_path(SAVED_DIR, model_id, run_id)
    return SAVED_DIR / f"baseline_{model_slug(model_id)}.json"


def report_paths(model_id: Optional[str] = None) -> List[Path]:
    history = History(LOGS_DIR)
    reports = history.all
    if model_id is not None:
        run_id = workflow_monitoring.current_run_id(SAVED_DIR, model_id)
        reports = history.reports[model_id, run_id]
    return [entry.path for entry in reversed(reports)]


def append_predictions(
    model_id: str, feature_rows: Iterable[Dict[str, Any]], *, artifact: Optional[Dict[str, Any]] = None
) -> None:
    """把线上预测的输入特征追加到预测日志，作为漂移巡检的真实线上数据源。"""
    rows = [row for row in feature_rows if isinstance(row, dict)]
    if not rows:
        return
    try:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        entry = {"ts": datetime.now().isoformat(timespec="seconds"), "model_id": model_id}
        if model_id.startswith(workflow_monitoring.PREFIX):
            # 推理开始后任务可能已重新发布，使用实际完成此次预测的产物版本。
            if artifact is not None:
                entry["workflow_run_id"] = artifact.get("run_id") or workflow_monitoring.LEGACY
                columns = artifact.get("input_columns")
                if columns:
                    rows = [{key: row[key] for key in columns if key in row} for row in rows]
            else:
                entry["workflow_run_id"] = workflow_monitoring.current_run_id(SAVED_DIR, model_id)
        elif artifact is not None and artifact.get("preprocessor") is not None:
            columns = artifact.get("feature_columns")
            if columns:
                rows = [{key: row[key] for key in columns if key in row} for row in rows]
        with _log_lock, PREDICTION_LOG_PATH.open("a", encoding="utf-8") as handle:
            for features in rows:
                handle.write(json.dumps({**entry, "features": features}, ensure_ascii=False) + "\n")
        if PREDICTION_LOG_PATH.stat().st_size > PREDICTION_LOG_MAX_BYTES:
            prune_prediction_log()
    except OSError as exc:
        logger.warning("预测日志写入失败 model=%s：%s", model_id, exc)


def _rotation(end: datetime) -> Rotation:
    return Rotation(end - timedelta(days=PREDICTION_LOG_RETENTION_DAYS), PREDICTION_LOG_MAX_BYTES)


def prune_prediction_log() -> int:
    rotation = _rotation(datetime.now())
    for _ in entries(PREDICTION_LOG_PATH, _log_lock, rotation):
        pass
    return rotation.removed


def prediction_counts() -> Dict[str, int]:
    """留存的有效样本行数。批量请求一次可产生多行，不能解释为调用次数。"""
    counts: Dict[str, int] = {}
    runs: Dict[str, Optional[str]] = {}
    for entry, _, _ in entries(PREDICTION_LOG_PATH, _log_lock):
        model_id = entry["model_id"]
        if model_id.startswith(workflow_monitoring.PREFIX):
            if model_id not in runs:
                runs[model_id] = workflow_monitoring.current_run_id(SAVED_DIR, model_id)
            if runs[model_id] != entry.get("workflow_run_id", workflow_monitoring.LEGACY):
                continue
        counts[model_id] = counts.get(model_id, 0) + 1
    return counts


def online_frame(
    model_id: str, days: int, *, run_id: Optional[str] = None, batch: Optional[SampleWindow] = None,
) -> pd.DataFrame:
    """数据库绑定与日志互斥。返回实际查询窗口，不为无时间列的表虚构采样时段。"""
    if batch is not None:
        binding = batch.bindings.get(model_id)
        if binding is not None:
            return online_frame_from_binding(binding, days, end=batch.end)
        frame = batch.take(model_id)
        frame.attrs["sampling"] = sampling_info(None, days, batch.end, len(frame))
        return frame
    binding = get_online_source(model_id)
    if binding is not None:
        return online_frame_from_binding(binding, days)
    return online_frame_from_log(model_id, days, run_id=run_id)


def online_frame_from_log(model_id: str, days: int, *, run_id: Optional[str] = None) -> pd.DataFrame:
    run_id = run_id or workflow_monitoring.current_run_id(SAVED_DIR, model_id)
    window = SampleWindow(days, datetime.now(), {model_id: run_id}, {})
    try:
        window.scan(PREDICTION_LOG_PATH, _log_lock)
        frame = window.take(model_id)
        frame.attrs["sampling"] = sampling_info(None, days, window.end, len(frame))
        return frame
    finally:
        window.close()


def _valid_thresholds(low: Any, high: Any) -> bool:
    return type(low) in (int, float) and type(high) in (int, float) and 0 < low < high <= 100


def get_psi_thresholds() -> Tuple[float, float]:
    """读取 PSI 阈值配置（轻微/严重），损坏或缺失时回退默认 0.1/0.2。"""
    try:
        payload = json.loads(MLOPS_SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return DEFAULT_PSI_LOW, DEFAULT_PSI_HIGH
    if not isinstance(payload, dict):
        return DEFAULT_PSI_LOW, DEFAULT_PSI_HIGH
    low = payload.get("psi_threshold_low", DEFAULT_PSI_LOW)
    high = payload.get("psi_threshold_high", DEFAULT_PSI_HIGH)
    if not _valid_thresholds(low, high):
        return DEFAULT_PSI_LOW, DEFAULT_PSI_HIGH
    return float(low), float(high)


def set_psi_thresholds(low: float, high: float) -> Tuple[float, float]:
    if not _valid_thresholds(low, high):
        raise ValueError("PSI 阈值需满足 0 < 轻微 < 严重 ≤ 100")
    write_json_atomic(MLOPS_SETTINGS_PATH, {"psi_threshold_low": low, "psi_threshold_high": high})
    return float(low), float(high)


class SourceConfigError(ValueError):
    """无法确定模型的巡检源，禁止回退到日志或旧训练集。"""


def _load_online_sources() -> dict:
    try:
        payload = json.loads(ONLINE_SOURCES_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        raise SourceConfigError("巡检源绑定配置损坏或不可读，请检查配置文件") from exc
    if not isinstance(payload, dict):
        raise SourceConfigError("巡检源绑定配置格式无效，请检查配置文件")
    return payload


def _save_online_sources(mapping: Dict[str, Dict[str, Any]]) -> None:
    write_json_atomic(ONLINE_SOURCES_PATH, mapping)


def checked_binding(sources: dict, model_id: str) -> Optional[dict]:
    if model_id not in sources:
        return None
    binding = sources[model_id]
    if (
        not isinstance(binding, dict)
        or not all(isinstance(binding.get(key), str) and binding[key].strip() for key in ("connection_id", "table_name"))
        or (binding.get("time_column") is not None and (
            not isinstance(binding["time_column"], str) or not binding["time_column"].strip()
        ))
        or type(binding.get("limit", 5000)) is not int
        or not 1 <= binding.get("limit", 5000) <= 50000
    ):
        raise SourceConfigError("该模型的巡检源绑定配置无效，请重新绑定或解除绑定")
    return binding


def sampling_matches(sampling: dict, binding: Optional[dict]) -> bool:
    if binding is None:
        return sampling.get("source") == "prediction_log"
    return sampling.get("source") == "database" and sampling.get("source_id") == source_id(binding)


def resolved_sources() -> dict:
    """冻结本批巡检使用的连接目标。内部标识不写回配置，也不交给绑定接口。"""
    from backend.api.database import connection_target_ids

    sources = list_online_sources()
    if not sources:
        return {}
    targets = connection_target_ids()
    return {
        key: {**item, "_target_id": targets.get(item["connection_id"])}
        if isinstance(item, dict) and isinstance(item.get("connection_id"), str) else item
        for key, item in sources.items()
    }


def get_online_source(model_id: str) -> Optional[Dict[str, Any]]:
    return checked_binding(resolved_sources(), model_id)


def sampling_source(binding: Optional[dict]) -> dict:
    """手动重训可能没有巡检记录，入队时只记录待使用的来源。"""
    if binding is None:
        return {"source": "prediction_log"}
    return {"source": "database", "source_id": source_id(binding)}


def update_online_source(model_id: str, binding: Optional[dict]) -> bool:
    """单次读改写。相同绑定（含省略默认值）不影响正在等待复核的任务。"""
    with _sources_lock:
        mapping = _load_online_sources()
        if binding is None:
            if model_id not in mapping:
                return False
            del mapping[model_id]
        else:
            binding = {key: value for key, value in binding.items() if key != "_target_id"}
            checked_binding({model_id: binding}, model_id)
            try:
                previous = checked_binding(mapping, model_id)
            except SourceConfigError:
                previous = None
            if previous and source_id(previous) == source_id(binding):
                return False
            mapping[model_id] = binding
        _save_online_sources(mapping)
        return True


def set_online_source(model_id: str, binding: Dict[str, Any]) -> Dict[str, Any]:
    update_online_source(model_id, binding)
    return binding


def clear_online_source(model_id: str) -> None:
    update_online_source(model_id, None)


def list_online_sources() -> dict:
    return _load_online_sources()


def online_frame_from_binding(
    binding: Dict[str, Any], days: int, *, end: Optional[datetime] = None,
) -> pd.DataFrame:
    """从绑定的数据库表读取线上数据；配置 time_column 时按近 N 天过滤。"""
    from backend.api.database import connection_target_id, get_connector

    end = end or datetime.now()
    connector = get_connector(binding["connection_id"])
    try:
        if "_target_id" in binding and binding["_target_id"] != connection_target_id(getattr(connector, "config", None)):
            raise SourceConfigError("巡检源连接已变更，请重新巡检")
        frame = connector.read_monitor_window(
            binding["table_name"],
            time_column=binding.get("time_column") or None,
            start=end - timedelta(days=days),
            end=end,
            limit=int(binding.get("limit", 5000)),
        )
        frame.attrs["sampling"] = sampling_info(binding, days, end, len(frame))
        return frame
    finally:
        connector.disconnect()


def today_report(model_id: str, *, history: Optional[History] = None, bindings: Optional[dict] = None) -> Optional[dict]:
    problem, report = inspection_state(model_id, history=history, bindings=bindings)
    if problem is not None:
        return None
    stamp = _parse_time(report.get("timestamp")) if report else None
    return report if stamp is not None and stamp.date() == datetime.now().date() else None


def today_report_exists(model_id: str, *, history: Optional[History] = None, bindings: Optional[dict] = None) -> bool:
    return today_report(model_id, history=history, bindings=bindings) is not None


def write_baseline(model_id: str, df: pd.DataFrame, features: List[str]) -> Path:
    monitor = DataDriftMonitor()
    baseline = monitor.extract_baseline(df, features)
    path = baseline_path(model_id)
    write_json_atomic(path, baseline)
    return path


def write_baseline_for_saved_model(
    model_id: str, frame: pd.DataFrame, target_col: str, exclude_columns: Iterable[str] = ()
) -> Optional[Path]:
    """模型保存成功后写入监控基线；特征列 = 数据列去除目标列与 key 列。"""
    if not isinstance(frame, pd.DataFrame):
        return None
    excluded = set(exclude_columns)
    features = [col for col in frame.columns if col != target_col and col not in excluded]
    if not features:
        return None
    try:
        return write_baseline(model_id, frame, features)
    except (OSError, ValueError) as exc:
        logger.warning("监控基线写入失败 model=%s：%s", model_id, exc)
        return None


def backfill_baseline(record: Dict[str, Any], store: RuntimeStateStore = runtime_state) -> Optional[Path]:
    """基线缺失时从仍保留的训练数据集回填，使存量模型可被监控。"""
    existing = baseline_path(record["model_id"])
    if existing.is_file():
        return existing
    try:
        if record["model_id"].startswith(workflow_monitoring.PREFIX):
            return workflow_monitoring.backfill(SAVED_DIR, record["model_id"], store)
        rows = baseline_rows(record, store, SAVED_DIR)
        if rows is None or rows.empty:
            return None
        return write_baseline(record["model_id"], rows, list(rows.columns))
    except Exception as exc:
        logger.warning("基线回填失败 model=%s error_type=%s", record.get("model_id"), type(exc).__name__)
        return None


def _problem_path(model_id: str, run_id: Optional[str] = None) -> Path:
    return LOGS_DIR / f"inspection_problem_{_storage_slug(model_id, run_id)}.json"


def _record_problem(
    model_id: str, source: str, status: str, message: str, *, run_id: Optional[str] = None, **details: Any
) -> Dict[str, Any]:
    """当前问题挡住过期的成功状态，另存历史供恢复后回看。"""
    problem = {
        "model_id": model_id,
        "source": source,
        "timestamp": datetime.now().isoformat(),
        "status": status,
        "message": message,
        **details,
    }
    if run_id:
        problem["workflow_run_id"] = run_id
    with _history_lock:
        try:
            mlops_history.save(LOGS_DIR, _storage_slug(model_id, run_id), problem)
        except (OSError, ValueError, TypeError):
            problem.pop("inspection_id", None)
            logger.exception("巡检历史写入失败 model=%s", model_id)
        try:
            write_json_atomic(_problem_path(model_id, run_id), problem)
        except (OSError, ValueError, TypeError):
            logger.exception("巡检状态写入失败 model=%s", model_id)
    return problem


def inspection_problem(model_id: str) -> Optional[Dict[str, Any]]:
    path = _problem_path(model_id)
    try:
        path.stat()
        problem = mlops_history.read(path)
        if problem and problem["model_id"] == model_id:
            return problem
    except FileNotFoundError:
        return None
    except OSError:
        logger.warning("巡检状态不可读 model=%s", model_id)
    return {"status": "inspection_error", "message": "巡检状态不可读，请重新巡检"}


def _prepare_batch(records: list, days: int, source: str, catchup: bool, prune: bool):
    history = History(LOGS_DIR, include_events=True) if catchup else None
    selected = []
    runs = {}
    prepared = {}
    bindings = {}
    config_error = None
    try:
        sources = resolved_sources()
    except SourceConfigError as exc:
        config_error = str(exc)
        sources = {}
    for record in records:
        model_id = record["model_id"]
        try:
            if config_error:
                raise SourceConfigError(config_error)
            binding = checked_binding(sources, model_id)
            existing = today_report(model_id, history=history, bindings=sources) if catchup else None
            if existing is not None:
                # 报告已落盘、入队尚未提交时可能停服。只给调度器重投必要字段，避免重算 PSI。
                if (existing.get("source") in ("每日巡检", "补跑巡检") and existing.get("inspection_id")
                        and describe_report(existing)["needs_retrain"]):
                    selected.append(record)
                    prepared[model_id] = {
                        "model_id": model_id, "status": "pending_review",
                        "inspection_id": existing["inspection_id"], "timestamp": existing["timestamp"],
                        "bound": (existing.get("sampling") or {}).get("source") == "database",
                    }
                continue
            runs[model_id] = workflow_monitoring.current_run_id(SAVED_DIR, model_id)
            if binding is not None:
                bindings[model_id] = binding
        except SourceConfigError as exc:
            prepared[model_id] = _record_problem(
                model_id, source, "online_source_error", str(exc), source_snapshot={"source": "invalid"},
            )
        except Exception:
            logger.exception("巡检准备失败 model=%s", model_id)
            prepared[model_id] = _record_problem(model_id, source, "inspection_error", "巡检准备失败，请检查模型状态")
        selected.append(record)
    batch = SampleWindow(days, datetime.now(), runs, bindings, thresholds=get_psi_thresholds())
    # 日常清理与巡检共用文件快照，避免定时巡检重复读取一次完整日志。
    batch.scan(PREDICTION_LOG_PATH, _log_lock, _rotation(batch.end) if prune else None)
    return selected, batch, prepared


async def inspect_batch(records: list, days: int, source: str, *, catchup: bool = False, prune: bool = False):
    """一个批次仅扫描一次预测日志。逐一交付结果，通知或单模型失败不影响后续任务。"""
    selected, batch, prepared = await asyncio.to_thread(_prepare_batch, records, days, source, catchup, prune)
    try:
        for record in selected:
            model_id = record["model_id"]
            if model_id in prepared:
                yield prepared[model_id]
                continue
            try:
                item = await asyncio.to_thread(inspect_record, record, days=days, source=source, batch=batch)
                yield {**item, "model_id": model_id}
            except Exception:
                logger.exception("巡检异常 model=%s", model_id)
                yield await asyncio.to_thread(
                    _record_problem, model_id, source, "inspection_error", "巡检失败，请检查训练基线和模型数据",
                    run_id=batch.runs[model_id],
                )
    finally:
        await asyncio.to_thread(batch.close)


def inspect_record(
    record: Dict[str, Any], days: int, source: str, *, batch: Optional[SampleWindow] = None,
) -> Dict[str, Any]:
    """手动、定时和补跑共用的单模型边界，回填失败也不影响其他模型。"""
    model_id = record["model_id"]
    run_id = batch.runs[model_id] if batch else workflow_monitoring.current_run_id(SAVED_DIR, model_id)
    try:
        backfill_baseline(record)
        return inspect_model(model_id, days, source, run_id=run_id, batch=batch)
    except Exception:
        logger.exception("模型巡检失败 model=%s", model_id)
        return _record_problem(model_id, source, "inspection_error", "巡检失败，请检查训练基线和模型数据", run_id=run_id)


def inspect_model(
    model_id: str, days: int, source: str, *, run_id: Optional[str] = None, batch: Optional[SampleWindow] = None,
) -> Dict[str, Any]:
    """基线与线上样本计算 PSI。仅完整、有效的报告可以建议自动重训。"""
    run_id = run_id or workflow_monitoring.current_run_id(SAVED_DIR, model_id)
    path = baseline_path(model_id, run_id=run_id)
    problem = partial(_record_problem, model_id, source, run_id=run_id)
    if not path.is_file():
        if run_id:
            return problem("no_baseline", "缺少与当前运行匹配的原始训练基线，请确认数据和分区可回溯或重新运行工作流")
        return problem("no_baseline", "缺少训练基线，请重新保存模型或确认训练数据仍可回溯")
    try:
        if batch is not None:
            frame = online_frame(model_id, days, run_id=run_id, batch=batch)
        else:
            frame = online_frame(model_id, days, run_id=run_id) if run_id else online_frame(model_id, days)
    except Exception as exc:
        logger.warning("巡检线上数据源读取失败 model=%s error=%s", model_id, type(exc).__name__)
        # 查询失败没有采样行数，但仍需识别该故障属于哪次绑定。
        try:
            snapshot = sampling_source(batch.bindings.get(model_id) if batch else get_online_source(model_id))
        except SourceConfigError:
            snapshot = {"source": "invalid"}
        return problem("online_source_error", "巡检数据源读取失败，请检查连接、表和时间列", source_snapshot=snapshot)
    sampling = frame.attrs.get("sampling")
    problem = partial(problem, sampling=sampling)
    if len(frame) < MIN_ONLINE_ROWS:
        return problem(
            "insufficient_online",
            f"线上样本不足（{len(frame)}/{MIN_ONLINE_ROWS}），跳过巡检",
        )
    monitor = DataDriftMonitor(bins=max(2, min(10, len(frame) // 50)))
    baseline = monitor.load_baseline(str(path))
    low, high = batch.thresholds if batch and batch.thresholds else get_psi_thresholds()
    report = monitor.generate_drift_report(
        baseline, frame, threshold_low=low, threshold_high=high, min_feature_rows=MIN_ONLINE_ROWS,
    )
    skipped = report["skipped_features"]
    if report["summary"]["total_features"] == 0:
        missing = bool(skipped) and all(item["reason"] == "missing_column" for item in skipped.values())
        message = (
            "预测输入字段与基线特征无交集，请检查字段名称"
            if missing
            else f"没有可评估的特征，请检查字段类型及每列有效样本数（至少 {MIN_ONLINE_ROWS} 条）"
        )
        return problem(
            "feature_mismatch" if missing else "invalid_features",
            message, skipped_features=skipped,
        )
    if skipped:
        report["message"] = f"{len(skipped)} 个特征无法评估，已保留其余结果，本次不自动重训"
    report.update(model_id=model_id, status="ok", sampling=sampling)
    report["source"] = source
    report["thresholds"] = {"low": low, "high": high}
    if run_id:
        if workflow_monitoring.current_run_id(SAVED_DIR, model_id) != run_id:
            return problem("model_changed", "工作流模型已更新，请重新巡检")
        report["workflow_run_id"] = run_id
    with _history_lock:
        target = mlops_history.save(LOGS_DIR, _storage_slug(model_id, run_id), report)
        _problem_path(model_id, run_id).unlink(missing_ok=True)
    logger.info("漂移巡检完成 model=%s report=%s", model_id, target)
    return {
        "model_id": model_id, "status": "ok", "report": report, "path": str(target),
        "message": report.get("message", "巡检完成"),
    }


def read_report(path: Path) -> Optional[Dict[str, Any]]:
    report = mlops_history.read(path)
    if report is None or report.get("status") != "ok":
        return None
    model_id = report["model_id"]
    if report.get("workflow_run_id") != workflow_monitoring.current_run_id(SAVED_DIR, model_id):
        return None
    return report


def latest_report(model_id: str, *, history: Optional[History] = None) -> Optional[Dict[str, Any]]:
    run_id = workflow_monitoring.current_run_id(SAVED_DIR, model_id)
    history = history or History(LOGS_DIR)
    reports = history.reports[model_id, run_id]
    if reports and history.damaged.get(_storage_slug(model_id, run_id), datetime.min) >= reports[0].timestamp:
        return None
    return reports[0].load() if reports else None


def inspection_state(
    model_id: str, *, history: Optional[History] = None, bindings: Optional[dict] = None,
) -> tuple[Optional[dict], Optional[dict]]:
    """当前状态按最新绑定复核，历史查询仍能读取变更前的快照。"""
    history = history or History(LOGS_DIR, include_events=True)
    report = latest_report(model_id, history=history)
    try:
        binding = checked_binding(bindings if bindings is not None else resolved_sources(), model_id)
    except SourceConfigError as exc:
        return {"model_id": model_id, "status": "online_source_error", "message": str(exc)}, report
    problem = inspection_problem(model_id)
    if problem is None:
        # 当前状态标记可能因中断或单文件写入失败而缺失，再按持久化的巡检事件核对。
        run_id = workflow_monitoring.current_run_id(SAVED_DIR, model_id)
        event = history.latest_events.get((model_id, run_id))
        if event and event.timestamp > history.damaged.get(_storage_slug(model_id, run_id), datetime.min):
            if report is None or event.timestamp >= _parse_time(report["timestamp"]):
                problem = event.load() or {"status": "inspection_error", "message": "巡检状态不可读，请重新巡检"}
    current = problem or report or {}
    sampling = current.get("sampling") or current.get("source_snapshot")
    # 早期无采样记录且当前未绑定的模型沿用历史行为。
    if ((sampling is not None and (not isinstance(sampling, dict) or not sampling_matches(sampling, binding)))
            or (not problem and report and binding and sampling is None)):
        problem = {"model_id": model_id, "status": "source_changed", "message": "巡检源已变更，请重新巡检"}
    return problem, report


def health_status(
    model_id: str, *, history: Optional[History] = None, bindings: Optional[dict] = None,
) -> Tuple[str, Optional[Dict[str, Any]]]:
    problem, report = inspection_state(model_id, history=history, bindings=bindings)
    if problem is not None:
        state = {
            "no_baseline": "未巡检",
            "insufficient_online": "样本不足",
            "feature_mismatch": "待巡检",
            "invalid_features": "数据异常",
            "online_source_error": "数据源异常",
            "source_changed": "待巡检",
        }.get(problem["status"], "巡检失败")
        return state, None
    if report is not None:
        outcome = describe_report(report)
        if outcome["needs_retrain"]:
            return "需重训", report
        if outcome["level"] in {"critical", "warning"}:
            return "漂移告警", report
        if report.get("skipped_features"):
            return "部分可评估", report
        return "健康", report
    if baseline_path(model_id).is_file():
        return "待巡检", None
    return "未巡检", None
