"""从巡检当时的判定和阈值生成日志与通知。重训执行状态由任务单独记录。"""

from __future__ import annotations

import math

DEFAULT_PSI_LOW = 0.1
DEFAULT_PSI_HIGH = 0.2


def _finite(value) -> bool:
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _thresholds(report: dict) -> tuple[float, float]:
    thresholds = report.get("thresholds") or {}
    low, high = thresholds.get("low"), thresholds.get("high")
    if _finite(low) and _finite(high) and 0 <= low < high:
        return low, high
    # 未保存阈值的历史版本使用出厂阈值，不能套用用户现在的配置。
    return DEFAULT_PSI_LOW, DEFAULT_PSI_HIGH


def _severity(info: dict, low: float, high: float) -> str:
    # 保存的 PSI 可能已经四舍五入，优先采用未舍入时判定的等级。
    level = info.get("severity")
    if level in ("critical", "warning", "normal"):
        return level
    psi = info.get("psi")
    if not _finite(psi):
        return "unknown"
    return "critical" if psi >= high else "warning" if psi >= low else "normal"


def describe_report(report: dict) -> dict:
    """仅原报告明确建议重训且判定完整时可以排队。历史缺失的计数从特征恢复。"""
    summary = report.get("summary") or {}
    low, high = _thresholds(report)
    features = report.get("features") or {}
    grades = {
        key: _severity(info, low, high)
        for key, info in features.items() if isinstance(info, dict)
    }
    # 保存了全部未舍入等级时，以明细为准。仅有部分明细的旧报告仍依赖原汇总。
    graded = (
        bool(grades) and len(grades) == len(features) == summary.get("total_features", len(features))
        and all(grade != "unknown" and features[key].get("severity") == grade for key, grade in grades.items())
    )
    skipped = len(report.get("skipped_features") or {})
    critical = summary.get("critical_features")
    if graded or type(critical) is not int:
        critical = sum(grade == "critical" for grade in grades.values())
    drifted = summary.get("drifted_features")
    if graded or type(drifted) is not int:
        drifted = sum(grade in ("critical", "warning") for grade in grades.values())
    # 部分老报告仅保留重训建议。已有明确等级时不能凭矛盾的建议升级告警。
    severe = critical > 0 or (
        not grades and summary.get("critical_features") is None and summary.get("needs_retrain") is True
    )
    recommend = severe and not skipped and summary.get("needs_retrain") is True
    if severe:
        level = "critical"
        result = "建议重训" if recommend else "严重漂移"
        count = f"{critical} 个特征" if critical else ""
        detail = f"{count}严重漂移（PSI ≥ {high}）"
        if drifted > critical > 0:
            detail += f"，另有 {drifted - critical} 个特征轻微漂移（PSI ≥ {low}）"
        if recommend:
            detail += "，建议重训"
    elif drifted:
        level, result = "warning", "告警"
        detail = f"{drifted} 个特征轻微漂移（PSI ≥ {low}）"
    else:
        level, result = "info", "正常"
        detail = f"已评估特征均未漂移（PSI < {low}）"
    if skipped:
        result = "部分可评估"
        detail += f"，另有 {skipped} 个特征无法评估，本次不触发自动重训"
    return {
        "result": result, "detail": detail, "level": level, "needs_retrain": recommend,
        "low": low, "high": high, "grades": grades,
        "critical": critical, "drifted": max(critical, drifted), "skipped": skipped,
    }


def alert_details(report: dict) -> str:
    """列出有漂移且 PSI 可读的特征，损坏或缺失的旧值不影响其余通知。"""
    description = describe_report(report)
    grades = description["grades"]
    features = report.get("features") or {}
    ranked = sorted(
        ((key, features[key]["psi"]) for key, grade in grades.items()
         if grade in ("warning", "critical") and _finite(features[key].get("psi"))),
        key=lambda item: item[1], reverse=True,
    )[:5]
    lines = [
        f"巡检时间 {report.get('timestamp') or '未记录'}",
        f"巡检编号 {report.get('inspection_id') or '未记录'}",
        f"当次阈值  轻微 ≥ {description['low']}，严重 ≥ {description['high']}",
        f"可评估 {(report.get('summary') or {}).get('total_features', len(grades))}，"
        f"漂移 {description['drifted']}，严重 {description['critical']}，跳过 {description['skipped']}",
    ]
    sampling = report.get("sampling") or {}
    if sampling.get("source") in ("prediction_log", "database"):
        database = sampling["source"] == "database"
        source = "绑定数据库表" if database else "预测日志"
        if sampling.get("start") and sampling.get("end"):
            lines.append(f"{source}  {sampling['start']} 至 {sampling['end']}，采样 {sampling.get('rows')} 行")
        elif database and not sampling.get("time_column"):
            lines.append(f"{source}  不限时间，采样 {sampling.get('rows')} 行")
    for key, value in ranked:
        label = "严重漂移" if grades[key] == "critical" else "轻微漂移"
        lines.append(f"- {key}  PSI={value:.4f}（{label}）")
    return "\n".join(lines)
