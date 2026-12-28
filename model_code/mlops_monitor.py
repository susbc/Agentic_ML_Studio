"""
MLOps Monitor - 数据漂移监控模块

核心功能:
1. PSI (Population Stability Index) 计算
2. 训练基线数据提取
3. 漂移报告生成
4. 自动重训触发

默认评判标准:
- PSI < 0.1: 无显著漂移
- 0.1 ≤ PSI < 0.2: 轻微漂移 (需关注)
- PSI ≥ 0.2: 严重漂移 (建议重训)
"""

import json
import logging
import math
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _finite_or_none(value: Any) -> Optional[float]:
    """旧基线和单样本标准差中可能存在 NaN，不能原样放进 JSON 响应。"""
    return float(value) if pd.notna(value) and math.isfinite(value) else None


def _numeric_values(values: pd.Series) -> np.ndarray:
    # pd.to_numeric 会把时间戳转换成纳秒、丢弃复数的虚部。两者均不适合与实数基线比较。
    if (
        pd.api.types.is_datetime64_any_dtype(values)
        or pd.api.types.is_timedelta64_dtype(values)
        or pd.api.types.is_complex_dtype(values)
    ):
        return np.full(len(values), np.nan)
    return pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _valid_category(value: Any) -> bool:
    return pd.api.types.is_scalar(value) and (
        not isinstance(value, (float, np.floating)) or math.isfinite(value)
    )


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    """同一组箱上的概率分布。只平滑空箱，不截断真实的长尾概率。"""
    epsilon = min(0.0001, expected[expected > 0].min() / 2, actual[actual > 0].min() / 2)
    expected = np.where(expected == 0, epsilon, expected)
    actual = np.where(actual == 0, epsilon, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def _baseline_features(baseline: dict):
    # 旧格式将统计量和数据平铺。存在重名风险时，新格式为每列单独保存这些键。
    groups = baseline["columns"].values() if baseline.get("__mlops_schema__") == 2 else (baseline,)
    for group in groups:
        for key, data in group.items():
            if key.endswith("_stats") and isinstance(data, dict):
                continue
            categorical = key.endswith("_dist") and isinstance(data, dict)
            feature = key.removesuffix("_dist") if categorical else key
            yield feature, categorical, data, group.get(f"{feature}_stats", {})


class DataDriftMonitor:
    """
    数据漂移监控器
    
    使用 PSI (群体稳定性指标) 衡量线上数据与训练基线的分布差异
    """
    
    # PSI 阈值标准
    PSI_LOW = 0.1    # 轻微漂移阈值
    PSI_HIGH = 0.2   # 严重漂移阈值
    
    def __init__(self, bins: int = 10):
        """
        初始化监控器
        
        Args:
            bins: 分箱数量 (用于连续特征 PSI 计算)
        """
        self.bins = bins
    
    def calculate_psi(
        self,
        expected_array: np.ndarray,
        actual_array: np.ndarray,
        bins: Optional[int] = None
    ) -> float:
        """
        计算单个连续型特征的 PSI 值
        
        数学公式:
        PSI = Σ(actual% - expected%) × ln(actual% / expected%)
        
        Args:
            expected_array: 训练集 (基线) 数据
            actual_array: 线上真实数据
            bins: 分箱数量
            
        Returns:
            float: PSI 值
        """
        expected = _numeric_values(pd.Series(expected_array).dropna())
        actual = _numeric_values(pd.Series(actual_array).dropna())
        if not expected.size or not actual.size or not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise ValueError("数值 PSI 需要两组非空的有限数值")

        # 二值列、常量列等分位点会重合。按基线取值计数，额外一箱容纳全部新取值。
        support, counts = np.unique(expected, return_counts=True)
        if len(support) <= 10:
            observed = np.array([np.count_nonzero(actual == value) for value in support])
            return _psi(
                np.append(counts, 0) / len(expected),
                np.append(observed, len(actual) - observed.sum()) / len(actual),
            )

        # 高占比的重复值可能同时占据多个分位点。为其保留左右边界，避免其向任一侧
        # 迁移都被合并进相邻箱；普通连续值仍按原分位点分箱。
        quantiles = np.linspace(0, 1, max(2, bins or self.bins) + 1)[1:-1]
        cuts = np.quantile(expected, quantiles)
        repeated = support[(counts > 1) & (counts >= len(expected) / 10)]
        with np.errstate(over="ignore"):
            edges = np.unique(np.r_[-np.inf, cuts, repeated, np.nextafter(repeated, np.inf), np.inf])
        return _psi(
            np.histogram(expected, edges)[0] / len(expected),
            np.histogram(actual, edges)[0] / len(actual),
        )
    
    def calculate_categorical_psi(
        self,
        expected_array: List[Any] | Dict[str, float],
        actual_array: List[Any]
    ) -> float:
        """
        计算类别型特征的 PSI 值
        
        Args:
            expected_array: 原始训练样本或已保存的类别频率表
            actual_array: 线上真实数据
            
        Returns:
            float: PSI 值
        """
        # JSON 对象的键始终是字符串。直接对齐真实频率，避免重建样本时舍弃低频类别。
        if isinstance(expected_array, dict):
            expected = pd.Series(expected_array, dtype=float)
            expected.index = expected.index.astype(str)
        else:
            expected = pd.Series(expected_array).dropna().astype(str).value_counts(normalize=True)
        actual = pd.Series(actual_array).dropna().astype(str).value_counts(normalize=True)
        if (
            not np.isfinite(expected).all()
            or (expected < 0).any()
            or not np.isclose(expected.sum(), 1)
            or actual.empty
        ):
            raise ValueError("类别 PSI 需要有效的训练分布和非空线上样本")
        expected, actual = expected.align(actual, join="outer", fill_value=0)
        return _psi(expected.to_numpy(), actual.to_numpy())
    
    def extract_baseline(
        self,
        df_train: pd.DataFrame,
        features: List[str],
        max_samples: int = 10000
    ) -> Dict[str, Any]:
        """
        在训练完成时调用：提取并保存基线分布数据
        
        Args:
            df_train: 训练数据集
            features: 特征列名列表
            max_samples: 每个特征最多保存的样本数 (节省存储空间)
            
        Returns:
            Dict: 基线数据字典 {feature_name: [values...]}
        """
        logger.info(f"开始提取基线分布数据，共 {len(features)} 个特征...")
        
        names = set(features)
        grouped = any(f"{col}_{suffix}" in names for col in names for suffix in ("stats", "dist"))
        baseline = {"__mlops_schema__": 2, "columns": {}} if grouped else {}

        for col in features:
            if col not in df_train.columns:
                continue
            baseline_data = baseline["columns"].setdefault(col, {}) if grouped else baseline
            col_data = df_train[col].dropna()
            
            # 数值型特征：保存抽样数据
            if pd.api.types.is_numeric_dtype(col_data):
                # 无效基线保留空键，使报告可明确标记该列不可评估。
                if col_data.empty or not np.isfinite(_numeric_values(col_data)).all():
                    baseline_data[col] = []
                    baseline_data[f"{col}_stats"] = {"type": "numeric"}
                    continue
                if len(col_data) > max_samples:
                    # 随机抽样
                    baseline_data[col] = col_data.sample(n=max_samples, random_state=42).tolist()
                else:
                    baseline_data[col] = col_data.tolist()
                
                # 保存统计信息
                baseline_data[f"{col}_stats"] = {
                    "mean": _finite_or_none(col_data.mean()),
                    "std": _finite_or_none(col_data.std()),
                    "min": _finite_or_none(col_data.min()),
                    "max": _finite_or_none(col_data.max()),
                    "median": _finite_or_none(col_data.median()),
                    "type": "numeric"
                }
            
            # 类别型特征：保存类别分布
            else:
                value_counts = (
                    col_data.astype(str).value_counts(normalize=True).to_dict()
                    if all(_valid_category(value) for value in col_data)
                    else {}
                )
                baseline_data[f"{col}_dist"] = value_counts
                baseline_data[f"{col}_stats"] = {
                    "n_categories": len(value_counts),
                    "top_categories": list(value_counts.keys())[:10],
                    "type": "categorical"
                }
        
        logger.info("基线数据提取完成")
        return baseline
    
    def generate_drift_report(
        self,
        baseline_data: Dict[str, Any],
        df_online: pd.DataFrame,
        threshold_low: float = 0.1,
        threshold_high: float = 0.2,
        min_feature_rows: int = 1,
    ) -> Dict[str, Any]:
        """
        生成完整的漂移检测报告
        
        Args:
            baseline_data: 基线数据 (从 extract_baseline 获取)
            df_online: 线上真实数据
            threshold_low: 轻微漂移阈值
            threshold_high: 严重漂移阈值
            min_feature_rows: 单列参与计算所需的最少有效线上样本数
            
        Returns:
            Dict: 漂移报告
        """
        logger.info("开始生成漂移检测报告...")
        
        drift_report = {
            "timestamp": datetime.now().isoformat(),
            "n_samples_online": len(df_online),
            "features": {},
            "skipped_features": {},
            "summary": {
                "total_features": 0,
                "drifted_features": 0,
                "critical_features": 0,
                "needs_retrain": False
            }
        }
        
        skipped = drift_report["skipped_features"]
        for feature, categorical, data, stats in _baseline_features(baseline_data):
            if feature not in df_online.columns:
                skipped[feature] = {"reason": "missing_column", "n_samples": 0}
                continue

            online_data = df_online[feature]
            if not isinstance(online_data, pd.Series):  # 重名列不能与单列基线对齐
                skipped[feature] = {"reason": "invalid_values", "n_samples": 0, "n_invalid": len(df_online)}
                continue
            online_data = online_data.dropna()
            if online_data.empty:
                skipped[feature] = {"reason": "all_missing", "n_samples": 0}
                continue

            if categorical:
                n_valid = sum(_valid_category(value) for value in online_data)
            else:
                online_data = pd.Series(_numeric_values(online_data))
                n_valid = int(np.isfinite(online_data).sum())
            if n_valid != len(online_data):
                skipped[feature] = {
                    "reason": "invalid_values",
                    "n_samples": n_valid,
                    "n_invalid": len(online_data) - n_valid,
                }
                continue
            if n_valid < min_feature_rows:
                skipped[feature] = {"reason": "insufficient_samples", "n_samples": n_valid}
                continue

            try:
                if not isinstance(stats, dict) or (not categorical and not isinstance(data, list)):
                    raise ValueError("基线格式错误")
                if categorical:
                    psi = self.calculate_categorical_psi(data, online_data.tolist())
                else:
                    psi = self.calculate_psi(data, online_data)
                if not math.isfinite(psi):
                    raise ValueError("非有限 PSI")
            except (TypeError, ValueError, OverflowError):
                skipped[feature] = {"reason": "invalid_baseline", "n_samples": n_valid}
                continue
            
            # 判断漂移程度
            if psi >= threshold_high:
                severity = "critical"
                drift_report["summary"]["critical_features"] += 1
            elif psi >= threshold_low:
                severity = "warning"
            else:
                severity = "normal"
            
            if psi >= threshold_low:
                drift_report["summary"]["drifted_features"] += 1
            
            drift_report["summary"]["total_features"] += 1
            
            # 记录特征漂移信息
            drift_report["features"][feature] = {
                "psi": round(psi, 4),
                "severity": severity,
                "baseline_stats": {
                    name: _finite_or_none(value) if isinstance(value, float) else value
                    for name, value in stats.items()
                },
                "online_stats": {
                    "mean": _finite_or_none(online_data.mean()) if not categorical else None,
                    "std": _finite_or_none(online_data.std()) if not categorical else None,
                    "n_samples": len(online_data)
                }
            }
        
        # 可评估列的严重漂移仍应告警，但不凭不完整的数据建议自动重训。
        summary = drift_report["summary"]
        summary["needs_retrain"] = summary["critical_features"] > 0 and not skipped
        logger.info(f"漂移报告生成完成，发现 {summary['drifted_features']} 个漂移特征")
        return drift_report
    
    def save_baseline(self, baseline_data: Dict[str, Any], save_path: str):
        """
        保存基线数据到文件
        
        Args:
            baseline_data: 基线数据
            save_path: 保存路径
        """
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(baseline_data, f, indent=2, allow_nan=False)
        logger.info(f"基线数据已保存：{save_path}")
    
    def load_baseline(self, load_path: str) -> Dict[str, Any]:
        """
        从文件加载基线数据
        
        Args:
            load_path: 加载路径
            
        Returns:
            Dict: 基线数据
        """
        with open(load_path, "r", encoding="utf-8") as f:
            baseline_data = json.load(f)
        logger.info(f"基线数据已加载：{load_path}")
        return baseline_data


# ==========================================
# 便捷函数
# ==========================================

def check_drift(
    baseline_path: str,
    df_online: pd.DataFrame,
    threshold_low: float = 0.1,
    threshold_high: float = 0.2
) -> Dict[str, Any]:
    """
    便捷函数：检查数据漂移
    
    Args:
        baseline_path: 基线数据文件路径
        df_online: 线上数据
        threshold_low: 轻微漂移阈值
        threshold_high: 严重漂移阈值
        
    Returns:
        Dict: 漂移报告
    """
    monitor = DataDriftMonitor()
    baseline_data = monitor.load_baseline(baseline_path)
    report = monitor.generate_drift_report(
        baseline_data,
        df_online,
        threshold_low,
        threshold_high
    )
    return report


__all__ = [
    "DataDriftMonitor",
    "check_drift",
]
