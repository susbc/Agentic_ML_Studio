"""DataDriftMonitor 回归测试。

覆盖三类历史缺陷：
1. calculate_psi 对 pandas Series 输入抛 AttributeError（np.array 后无 dropna）；
2. 线上取值超出训练分箱边界时被 np.histogram 静默丢弃，漂移被低估；
3. 类别特征基线只有 {col}_dist 键，generate_drift_report 原循环将其跳过，
   类别漂移永远漏检。

另覆盖 scheduler.auto_retrain_job 的"假成功"修复：数据源未接入时必须
以跳过告警收尾，绝不能报告"重训完成"。
"""

import asyncio
import json

import numpy as np
import pandas as pd
import pytest

from model_code.mlops_monitor import DataDriftMonitor


def test_calculate_psi_accepts_pandas_series():
    monitor = DataDriftMonitor()
    expected = pd.Series(np.random.default_rng(0).normal(0, 1, 500))
    actual = pd.Series(np.random.default_rng(1).normal(0, 1, 500))

    psi = monitor.calculate_psi(expected, actual)

    assert psi < 0.1


def test_calculate_psi_counts_out_of_range_samples():
    monitor = DataDriftMonitor()
    expected = np.linspace(0, 1, 1000)
    actual = np.full(1000, 100.0)  # 全部超出训练范围

    psi = monitor.calculate_psi(expected, actual)

    assert psi >= 0.2


def test_calculate_psi_zero_for_identical_distribution():
    monitor = DataDriftMonitor()
    expected = np.linspace(0, 1, 1000)

    assert monitor.calculate_psi(expected, expected.copy()) == 0.0


@pytest.mark.parametrize("bins", [2, 10])
def test_numeric_psi_distinguishes_rare_flags_constants_and_new_values(bins):
    monitor = DataDriftMonitor(bins=bins)
    flag = [0] * 950 + [1] * 50
    changed = [0] * 50 + [1] * 950

    assert monitor.calculate_psi(flag, changed) == pytest.approx(1.8 * np.log(19))
    assert monitor.calculate_psi(flag, flag[::-1]) == 0
    assert monitor.calculate_psi([0] * 1000, [0] * 100) == 0
    assert monitor.calculate_psi([0] * 1000, [100] * 100) > 0.2
    assert monitor.calculate_psi(flag, [2] * 100) > 0.2


def test_numeric_psi_preserves_a_cut_even_when_all_inner_quantiles_equal_minimum():
    baseline = [0] * 950 + list(range(1, 51))
    assert DataDriftMonitor().calculate_psi(baseline, [100] * 100) > 0.2


def test_long_tail_frequency_distribution_survives_baseline_roundtrip(tmp_path):
    monitor = DataDriftMonitor()
    frame = pd.DataFrame({"product": [f"sku{i}" for i in range(1200)] * 3})
    path = tmp_path / "baseline.json"
    monitor.save_baseline(monitor.extract_baseline(frame, ["product"]), path)
    baseline = monitor.load_baseline(path)

    stable = monitor.generate_drift_report(baseline, frame)
    assert stable["features"]["product"]["psi"] == 0
    assert not stable["summary"]["needs_retrain"]

    shifted = monitor.generate_drift_report(baseline, pd.DataFrame({"product": ["new"] * 100}))
    assert shifted["features"]["product"]["severity"] == "critical"


def test_feature_sample_gate_reports_reasons_and_preserves_valid_columns():
    monitor = DataDriftMonitor()
    training = pd.DataFrame({name: range(100) for name in ("valid", "missing", "empty", "sparse", "bad")})
    training["city"] = "A"
    baseline = monitor.extract_baseline(training, list(training.columns))
    online = pd.DataFrame({
        "valid": [str(i) for i in range(100)],
        "empty": [None] * 100,
        "sparse": [120] + [None] * 99,
        "bad": [1] * 97 + ["?", np.inf, -np.inf],
        "city": ["A"] * 99 + [{"invalid": "json"}],
    })
    report = monitor.generate_drift_report(baseline, online, min_feature_rows=100)

    assert report["summary"]["total_features"] == 1
    assert not report["summary"]["needs_retrain"]
    assert report["features"]["valid"]["psi"] == 0
    assert report["skipped_features"] == {
        "missing": {"reason": "missing_column", "n_samples": 0},
        "empty": {"reason": "all_missing", "n_samples": 0},
        "sparse": {"reason": "insufficient_samples", "n_samples": 1},
        "bad": {"reason": "invalid_values", "n_samples": 97, "n_invalid": 3},
        "city": {"reason": "invalid_values", "n_samples": 99, "n_invalid": 1},
    }
    json.dumps(report, allow_nan=False)


def test_single_sample_stats_and_unusable_baselines_are_json_safe():
    monitor = DataDriftMonitor()
    data = pd.DataFrame({"valid": [1], "broken": [np.inf], "empty": [np.nan], "city": [None]})
    baseline = monitor.extract_baseline(data, list(data.columns))
    assert baseline["valid_stats"]["std"] is None
    json.dumps(baseline, allow_nan=False)
    baseline["valid_stats"]["std"] = np.nan  # 旧基线
    online = pd.DataFrame({"valid": [1], "broken": [2], "empty": [3], "city": ["A"]})

    report = monitor.generate_drift_report(baseline, online)

    assert report["features"]["valid"]["baseline_stats"]["std"] is None
    assert report["features"]["valid"]["online_stats"]["std"] is None
    assert report["skipped_features"] == {
        name: {"reason": "invalid_baseline", "n_samples": 1} for name in ("broken", "empty", "city")
    }
    json.dumps(report, allow_nan=False)


def test_categorical_drift_is_evaluated():
    monitor = DataDriftMonitor()
    df_train = pd.DataFrame({"city": ["北京"] * 500 + ["上海"] * 500})
    baseline = monitor.extract_baseline(df_train, ["city"])
    df_online = pd.DataFrame({"city": ["深圳"] * 900 + ["北京"] * 100})

    report = monitor.generate_drift_report(baseline, df_online)

    assert report["summary"]["total_features"] == 1
    assert report["summary"]["drifted_features"] == 1
    assert report["features"]["city"]["severity"] == "critical"
    assert report["summary"]["needs_retrain"] is True


def test_stable_categorical_feature_stays_normal():
    monitor = DataDriftMonitor()
    df_train = pd.DataFrame({"city": ["北京"] * 500 + ["上海"] * 500})
    baseline = monitor.extract_baseline(df_train, ["city"])

    report = monitor.generate_drift_report(baseline, df_train.copy())

    assert report["summary"]["total_features"] == 1
    assert report["summary"]["drifted_features"] == 0
    assert report["summary"]["needs_retrain"] is False


def test_mixed_numeric_and_categorical_features_all_counted():
    monitor = DataDriftMonitor()
    df_train = pd.DataFrame(
        {
            "age": np.random.default_rng(2).integers(20, 60, 1000),
            "city": ["北京"] * 500 + ["上海"] * 500,
        }
    )
    baseline = monitor.extract_baseline(df_train, ["age", "city"])

    report = monitor.generate_drift_report(baseline, df_train.copy())

    assert report["summary"]["total_features"] == 2


def test_auto_retrain_skips_honestly_without_data_source(monkeypatch):
    import backend.scheduler as scheduler

    alerts = []

    async def fake_send_alert(title, message, level="info", drift_report=None):
        alerts.append({"title": title, "message": message, "level": level})

    monkeypatch.setattr(scheduler, "send_alert", fake_send_alert)

    asyncio.run(scheduler.auto_retrain_job("task_deadbeef"))

    assert alerts, "数据源未接入时必须发出告警"
    assert alerts[0]["level"] == "warning"
    assert all("完成" not in alert["title"] for alert in alerts)
