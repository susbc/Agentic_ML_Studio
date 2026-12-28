"""Compare an AutoML rerun against the effective, persisted training configuration."""
from __future__ import annotations

from backend.services.automl_inputs import AutoMLForm

# Bump the corresponding version whenever a policy changes its decisions.
STRATEGY_VERSIONS = {"recommendation": "2", "search": "3", "calibration": "3"}


def retrain_differences(job, form: AutoMLForm, summary: dict, columns) -> list[str]:
    previous = job.decision_summary
    differences = []

    def check(label, old, new):
        if old == new:
            return
        if isinstance(old, list) and isinstance(new, list):
            before, after = set(old), set(new)
            removed = [v for v in old if v not in after]
            added = [v for v in new if v not in before]
            changes = []
            if removed:
                changes.append("减少 " + "、".join(removed[:5]))
            if added:
                changes.append("新增 " + "、".join(added[:5]))
            differences.append(label + "（" + ("，".join(changes) or "顺序变化") + "）")
        else:
            differences.append(f"{label}（{old if old is not None else '未记录'} → {new}）")

    if previous.get("dataset_id"):
        differences.append("无法核实原训练数据版本")
    elif form.source_job_id != job.job_id:
        differences.append("未使用原实验快照")
    if previous.get("dataset_fingerprint") != summary["dataset_fingerprint"]:
        differences.append("数据指纹不一致或未记录")
    check("目标列", job.target_col, summary["target_col"])
    check("分组列", previous.get("group_column") or "不分组", summary.get("group_column") or "不分组")
    if previous.get("split_fingerprint") and previous["split_fingerprint"] != summary["split_fingerprint"]:
        differences.append("实际测试集包含的行发生变化")
    check("任务类型", job.problem_spec.get("resolved_type"), summary["problem_spec"]["resolved_type"])
    check("优化指标", job.optimization_metric, summary["optimization_metric"])
    check("候选模型", job.candidate_models or previous.get("candidate_models"), summary["candidate_models"])
    original_features = previous.get("feature_columns")
    # Older runs recorded the excluded fields. On the same data we can still explain
    # changes caused by the former name matcher, without loading the fitted model.
    if (original_features is None and "key_columns" in previous
            and previous.get("dataset_fingerprint") == summary["dataset_fingerprint"]):
        ignored = {job.target_col, *previous["key_columns"], *job.excluded_columns}
        original_features = [name for name in columns if name not in ignored]
    if original_features is None:
        differences.append("原实验未记录完整输入特征")
    else:
        check("输入特征", original_features, summary["feature_columns"])
    check("测试比例", job.test_size, summary["test_size"])
    for field, label in (
        ("random_state", "随机种子"), ("cv_folds", "交叉验证折数"), ("n_trials", "试验预算"),
        ("enable_feature_selection", "特征选择"), ("enable_sampling", "智能采样"),
        ("sampling_negative_ratio", "采样比例"), ("early_stopping_rounds", "早停轮数"),
        ("min_improvement", "最小改进量"),
    ):
        check(label, getattr(job, field), getattr(form, field))
    versions = previous.get("strategy_versions") or {}
    if not versions:
        differences.append("原实验未记录模型推荐、参数搜索和阈值校准的策略版本")
    else:
        for name, label in (("recommendation", "推荐"), ("search", "搜索"), ("calibration", "阈值校准")):
            check(label + "策略版本", versions.get(name), STRATEGY_VERSIONS[name])
    return differences
