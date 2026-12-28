"""AutoML-only grouped holdouts, frozen validation folds and input overlap diagnostics."""
from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, PredefinedSplit, StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder

from backend.services.automl_features import validate_automl_features
from backend.services.automl_search import sample_negative_rows
from backend.services.datasets import TrainBundle, build_preprocessor
from core.automl.problem_spec import ProblemType


def _groups(df, target, column):
    if column == target or column not in df.columns:
        raise ValueError("请选择目标列以外的有效分组列")
    valid = df.loc[df[target].notna(), column]
    codes, values = pd.factorize(valid, sort=False)
    if np.any(codes < 0) or any(isinstance(v, str) and not v.strip() for v in values):
        raise ValueError("分组列存在缺失或空白值，请先补齐，避免将同一组拆开")
    return codes


def training_groups(bundle: TrainBundle, df, group_col):
    if not group_col:
        return None
    groups = _groups(df, bundle.problem_spec.target.column, group_col)
    return groups[bundle.X_train.index]


def _coverage_order(order, group, label, coverage, folds):
    """Reserve a group per rare class first, leaving enough groups for each CV fold.

    The sparse pairs are sorted by group. A mixed group may cover several
    labels at once. Random tie-breaking keeps alternative assignments available.
    """
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    by_label = group[np.argsort(label * len(order) + rank[group], kind="stable")]
    ends = np.cumsum(coverage)
    offsets = np.r_[0, np.cumsum(np.bincount(group))]
    remaining = coverage.copy()
    chosen = np.zeros(len(order), dtype=bool)
    for cls in np.argsort(coverage, kind="stable"):
        if remaining[cls] < coverage[cls]:
            continue
        for candidate in by_label[ends[cls] - coverage[cls]:ends[cls]]:
            labels = label[offsets[candidate]:offsets[candidate + 1]]
            if np.all(remaining[labels] > folds):
                chosen[candidate] = True
                remaining[labels] -= 1
                break
        else:
            return None
    # Defer all groups containing labels that have reached their minimum.
    reserved = np.zeros(len(order), dtype=bool)
    reserved[group[remaining[label] == folds]] = True
    return order[np.argsort(np.where(chosen, 0, 1 + reserved)[order], kind="stable")]


def _dominant_labels(group, label, pair_counts, n_groups):
    """Reduce nearly pure groups to one anchor for stratification, keeping all rows together."""
    maxima = np.zeros(n_groups, dtype=pair_counts.dtype)
    np.maximum.at(maxima, group, pair_counts)
    indices = np.flatnonzero(pair_counts == maxima[group])
    return label[indices[np.r_[True, np.diff(group[indices]) != 0]]]


def _regression_seeds(minimum, maximum, order, partitions):
    """Reserve whole groups with varying targets, then pair distinct constant groups."""
    varies = minimum[order] != maximum[order]
    mixed = order[varies][:partitions]
    seeds = np.full(len(order), -1, dtype=int)
    seeds[mixed] = np.arange(len(mixed))
    if len(mixed) < partitions:
        pure = order[~varies]
        if len(pure) >= 2:
            # At most one group from the most frequent value per pair.
            values, counts = np.unique(minimum[pure], return_counts=True)
            if len(values) > 1:
                pairs = min(partitions - len(mixed), len(pure) // 2, len(pure) - counts.max())
                ordered = pure
                if np.any(minimum[pure[:pairs]] == minimum[pure[-pairs:]]):
                    ordered = pure[np.argsort(minimum[pure], kind="stable")]
                ids = np.arange(len(mixed), len(mixed) + pairs)
                seeds[ordered[:pairs]] = ids
                seeds[ordered[-pairs:]] = ids
    return seeds


def group_holdout(groups, y, test_size, random_state, *, classification, folds=1, require_varied_validation=False):
    """Choose whole groups by size and label coverage only, never by fitted model scores."""
    _, codes, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    min_train_rows = folds * (2 if require_varied_validation else 1)
    n_groups = len(sizes)
    if n_groups <= folds:
        raise ValueError(f"分组划分至少需要 {folds + 1} 个不同组，请减少折数或更换分组列")
    target = np.asarray(y)
    if classification:
        counts = np.bincount(target)
        # Sparse group/label pairs avoid allocating a group x class table for large uploads.
        pairs, pair_counts = np.unique(codes * len(counts) + target, return_counts=True)
        group, label = np.divmod(pairs, len(counts))
        coverage = np.bincount(label, minlength=len(counts))
        if coverage.min() <= folds:
            raise ValueError(
                f"分组划分要求每个类别至少分布在 {folds + 1} 个组，当前最少仅 {coverage.min()} 个组。"
                "请减少折数或更换分组列"
            )
        anchors = _dominant_labels(group, label, pair_counts, n_groups)
        anchor_counts = np.bincount(anchors, minlength=len(counts))
        stratify_groups = anchor_counts.min() > folds
        if stratify_groups:
            # Assigning one anchor per group guarantees coverage even with secondary labels.
            expected = anchor_counts * test_size
            take = np.clip(np.floor(expected).astype(int), 1, anchor_counts - folds)
            remaining = max(0, round(n_groups * test_size) - take.sum())
            eligible = np.flatnonzero(take < anchor_counts - folds)
            extra = eligible[np.argsort((take - expected)[eligible])[:remaining]]
            take[extra] += 1
            starts = np.cumsum(anchor_counts) - anchor_counts
            selected = np.arange(n_groups) < np.repeat(starts + take, anchor_counts)
    else:
        minimum, maximum = np.full(n_groups, np.inf), np.full(n_groups, -np.inf)
        np.minimum.at(minimum, codes, target)
        np.maximum.at(maximum, codes, target)
        # For R² every validation fold must vary. For other metrics two
        # disjoint varying folds suffice to make every training side vary.
        required = folds if require_varied_validation else min(folds, 2)
        seeds = _regression_seeds(minimum, maximum, np.arange(n_groups), required + 1)
        if seeds.max() < 1:
            raise ValueError("分组后无法让训练集和测试集目标均有变化，请更换分组列或补充样本。")

    rng = np.random.default_rng(random_state)
    best = None
    best_score = np.inf
    # Candidate scoring operates on group sizes and sparse counts, never on the feature matrix.
    # Limit repeated permutations for high-cardinality grouping without relaxing coverage.
    units = len(pairs) if classification else n_groups
    attempts = min(32, max(4, 2_000_000 // units))
    for attempt in range(attempts):
        order = rng.permutation(n_groups)
        if classification and stratify_groups:
            order = order[np.argsort(anchors[order], kind="stable")]
            chosen = order[selected]
        else:
            if classification and best is None and attempt >= attempts // 2:
                order = _coverage_order(order, group, label, coverage, folds)
                if order is None:
                    continue
            if not classification:
                # Keep the largest possible number of independently varying
                # partitions in training even when only a few groups have signal.
                seeds = _regression_seeds(minimum, maximum, order, required + 1)
                order = np.concatenate((order[seeds[order] == 0], order[seeds[order] < 0], order[seeds[order] > 0]))
            # Target a fraction of rows, not of groups. Uneven groups can differ by orders of magnitude.
            prefix = order[:-folds]
            cumulative = np.cumsum(sizes[prefix])
            distance = abs(cumulative - len(target) * test_size)
            if classification:
                # Restrict the cut to prefixes covering all classes and leaving enough groups for CV.
                rank = np.empty_like(order)
                rank[order] = np.arange(n_groups)
                positions = np.sort(label * n_groups + rank[group], kind="stable") % n_groups
                ends = np.cumsum(coverage)
                lower = positions[ends - coverage].max() + 1
                upper = positions[ends - folds].min()
                if lower > upper:
                    continue
                cut = np.clip(np.argmin(distance) + 1, lower, upper)
            else:
                cuts = np.arange(1, len(prefix) + 1)
                valid = np.flatnonzero((cuts >= (seeds == 0).sum()) & (cuts <= (seeds <= 0).sum()) &
                                       (len(target) - cumulative >= min_train_rows))
                if not valid.size:
                    continue
                cut = valid[np.argmin(distance[valid])] + 1
            chosen = order[:cut]
        held = np.zeros(n_groups, dtype=bool)
        held[chosen] = True
        rows = int(sizes[chosen].sum())
        if len(target) - rows < min_train_rows:
            continue
        score = abs(rows / len(target) - test_size)
        if classification:
            frequencies = np.bincount(label, weights=pair_counts * held[group], minlength=len(counts))
            score += np.abs(frequencies / counts - test_size).mean()
        if score < best_score:
            best, best_score = held, score
            if score == 0:
                break
    if best is None:
        detail = "各类别覆盖" if classification else "训练集和测试集目标均有变化且训练行数充足"
        raise ValueError(f"未找到满足{detail}的分组划分，已暂停训练。请调整分组列、测试比例、折数或随机种子")
    mask = best[codes]
    return np.flatnonzero(~mask), np.flatnonzero(mask)


def prepare_group_pipeline(
    df, target, ignored, *, group_col, test_size, random_state, problem_spec, cv_folds=2, metric="auto",
) -> TrainBundle:
    """Mirror the training frame cleaning while keeping group boundaries throughout the split."""
    groups = _groups(df, target, group_col)
    valid = df[target].notna()
    clean_target = df.loc[valid, target].reset_index(drop=True)
    features = df.loc[valid, ~df.columns.isin([target, group_col, *ignored])]
    features.index = pd.RangeIndex(len(features))
    if features.shape[1] == 0:
        raise ValueError("排除分组列后未找到可训练特征列")
    numeric = features.select_dtypes(include=[np.number]).columns
    if len(numeric):
        features.loc[:, numeric] = features[numeric].replace([np.inf, -np.inf], np.nan)
    if problem_spec.resolved_type == ProblemType.REGRESSION:
        encoder = None
        y = pd.to_numeric(clean_target, errors="raise").astype(float)
        if not np.isfinite(y.to_numpy()).all():
            raise ValueError("回归任务的目标列必须是有限数值")
    else:
        encoder = LabelEncoder()
        y = pd.Series(encoder.fit_transform(clean_target), name=target)
    train, test = group_holdout(
        groups, y, test_size, random_state, classification=encoder is not None,
        folds=cv_folds, require_varied_validation=metric == "r2",
    )
    X_train = features.iloc[train]
    return TrainBundle(
        X_train=X_train, X_test=features.iloc[test], y_train=y.iloc[train], y_test=y.iloc[test],
        label_encoder=encoder, problem_spec=problem_spec, preprocessor=build_preprocessor(X_train),
        feature_columns=features.columns.tolist(),
    )


def group_cv(bundle: TrainBundle, df, group_col, cv_folds, random_state, *, metric="auto") -> PredefinedSplit:
    """Freeze one fold number per training row for both cached and ordinary sklearn CV."""
    groups = training_groups(bundle, df, group_col)
    _, first, codes = np.unique(groups, return_index=True, return_inverse=True)
    if len(first) < cv_folds:
        raise ValueError(f"训练集仅有 {len(first)} 个组，请减少交叉验证折数")
    y = bundle.y_train.to_numpy()
    n_classes = len(bundle.label_encoder.classes_) if bundle.label_encoder is not None else 0
    if n_classes:
        pairs, counts = np.unique(codes * n_classes + y, return_counts=True)
        labels = _dominant_labels(*np.divmod(pairs, n_classes), counts, len(first))
    if n_classes and np.bincount(labels, minlength=n_classes).min() >= cv_folds:
        # Each validation fold contains a group anchored to every label.
        splitter = StratifiedKFold(cv_folds, shuffle=True, random_state=random_state)
        folds = np.empty(len(first), dtype=int)
        for i, (_, valid) in enumerate(splitter.split(labels, labels)):
            folds[valid] = i
        return PredefinedSplit(folds[codes])

    # StratifiedGroupKFold allocates a dense group x class matrix and tries each
    # fold for every group. Large tables use GroupKFold with the same coverage checks.
    dense = len(first) * n_classes <= 2_000_000 and len(first) * cv_folds <= 10_000
    splitter = StratifiedGroupKFold(cv_folds) if n_classes and dense else GroupKFold(cv_folds)
    rng = np.random.default_rng(random_state)
    for _ in range(5 if n_classes else 1):
        # Relabel group IDs for seeded tie-breaking. No reliance on sklearn's version-specific shuffle.
        ids = rng.permutation(len(first))[codes]
        folds = np.empty(len(y), dtype=int)
        constant = 0
        for i, (train, valid) in enumerate(splitter.split(y, y, ids)):
            if n_classes and len(np.unique(y[valid])) != n_classes:
                break
            if not n_classes:
                if metric == "r2" and np.ptp(y[valid]) == 0:
                    break
                constant += int(np.ptp(y[train]) == 0)
            folds[valid] = i
        else:
            if constant == 0:
                return PredefinedSplit(folds)
    if not n_classes:
        # A size-only GroupKFold can put all informative groups in a single fold.
        minimum, maximum = np.full(len(first), np.inf), np.full(len(first), -np.inf)
        np.minimum.at(minimum, codes, y)
        np.maximum.at(maximum, codes, y)
        order = rng.permutation(len(first))
        assignment = _regression_seeds(minimum, maximum, order, cv_folds)
        if assignment.max() < cv_folds - 1 and metric == "r2":
            raise ValueError("按组交叉验证时部分验证折的目标值完全相同，无法计算 R²。请减少折数或改用 RMSE。")
        # Keep enough groups for all folds when some folds cannot vary.
        if (assignment < 0).sum() < cv_folds - 1 - assignment.max():
            return PredefinedSplit(folds)
        sizes = np.bincount(codes)
        counts = np.bincount(assignment[assignment >= 0], weights=sizes[assignment >= 0], minlength=cv_folds)
        extra = order[assignment[order] < 0]
        for g in extra[np.argsort(-sizes[extra], kind="stable")]:
            idx = counts.argmin()
            assignment[g] = idx
            counts[idx] += sizes[g]
        return PredefinedSplit(assignment[codes])
    raise ValueError("按组交叉验证时部分验证折缺少类别，请减少折数、调整随机种子或更换分组列")


def _has_signal(frame: pd.DataFrame, positions) -> bool:
    """Short-circuit on one varying feature, accounting for the encoder's singleton bucket."""
    for _, source in frame.items():
        column = source.iloc[positions]
        if pd.api.types.is_numeric_dtype(column):
            if column.nunique() > 1:
                return True
        else:
            values = column.astype(object).where(column.notna(), "__missing__")
            if 1 < values.nunique() < len(column):
                return True
    return False


def calibration_split(X, y, groups, random_state, negative_ratio):
    """Return the same training-only split and fallback reason in preview and calibration."""
    if np.bincount(y, minlength=2).min() < 3:
        return None, None, "训练集少数类不足 3 条，无法稳定校准，使用默认阈值 0.5。"
    if groups is None:
        fit, cal = train_test_split(
            np.arange(len(y)), test_size=max(2, (len(y) + 4) // 5), random_state=random_state, stratify=y,
        )
    else:
        try:
            fit, cal = group_holdout(groups, y, 0.2, random_state, classification=True)
        except ValueError:
            return None, None, "无法在两侧均保留正负类的情况下按组校准，使用默认阈值 0.5。"
    # The calibration estimator still receives the original fit partition. The
    # sampled positions are only for checking whether there is anything to learn.
    positions = fit
    if negative_ratio < 1:
        kept, _, _ = sample_negative_rows(pd.Series(fit), y.iloc[fit], negative_ratio, random_state)
        positions = kept.to_numpy()
    if not _has_signal(X, positions):
        sampling = "经智能采样后" if len(positions) < len(fit) else ""
        return None, None, f"阈值校准的拟合子集{sampling}所有特征均无变化，使用默认阈值 0.5。"
    return fit, cal, ""


def inspect_partitions(
    bundle: TrainBundle, df, cv, summary, *, group_col, enable_sampling, negative_ratio, random_state, metric,
):
    """Diagnostics describe raw selected inputs. Never use holdout overlap to modify the split."""
    X, y = bundle.X_train, bundle.y_train
    test_positions = np.sort(bundle.X_test.index.to_numpy(dtype="<i8"))
    summary["split_fingerprint"] = hashlib.sha256(test_positions.tobytes()).hexdigest()
    warnings = summary.setdefault("split_warnings", [])
    # Hash each side separately so wide frames need not be copied just for overlap checks.
    train_hash = pd.util.hash_pandas_object(X, index=False)
    test_hash = pd.util.hash_pandas_object(bundle.X_test, index=False)
    keys = pd.concat([train_hash, test_hash], ignore_index=True)
    targets = pd.concat([y, bundle.y_test], ignore_index=True)
    pairs = pd.DataFrame({"x": keys, "y": targets})
    duplicates = int(pairs.duplicated().sum())
    overlap = int(test_hash.isin(train_hash).sum())
    conflicts = int((targets.groupby(keys, sort=False).transform("nunique") > 1).sum())
    checks = summary["partition_checks"] = {
        "duplicate_rows": duplicates, "overlapping_rows": overlap, "conflicting_rows": conflicts,
        "actual_test_ratio": len(test_hash) / len(keys), "degenerate_folds": [],
    }
    if group_col:
        groups = _groups(df, bundle.problem_spec.target.column, group_col)
        checks.update(group_col=group_col, train_groups=int(np.unique(groups[X.index]).size),
                      test_groups=int(np.unique(groups[test_positions]).size))
    if duplicates:
        warnings.append(f"输入与目标完全相同的重复行有 {duplicates} 条（每组首条不计）。")
    if overlap:
        warnings.append(f"测试集中有 {overlap} 条输入也出现在训练集中，评估结果可能偏高。建议核对重复样本或按组划分。")
    if conflicts:
        warnings.append(f"有 {conflicts} 条记录的输入相同但目标值不同，请核对目标和保留字段。")

    if enable_sampling and negative_ratio < 1:
        actual, sampled_y, _ = sample_negative_rows(X, y, negative_ratio, random_state)
        try:
            validate_automl_features(
                replace(bundle, X_train=actual, y_train=sampled_y), df[bundle.problem_spec.target.column], {}, preview=False,
            )
        except ValueError as exc:
            raise ValueError(f"智能采样后无法训练。{exc} 请提高负样本保留比例或关闭智能采样。") from exc

    if bundle.label_encoder is not None and len(bundle.label_encoder.classes_) == 2 and metric in {"accuracy", "f1"}:
        _, _, reason = calibration_split(
            X, y, groups[X.index] if group_col else None, random_state, negative_ratio if enable_sampling else 1.0,
        )
        if reason:
            warnings.append(reason)
    constant_targets = []
    for number, (train, valid) in enumerate(cv.split(X, y), start=1):
        if bundle.label_encoder is None and y.iloc[train].nunique() < 2:
            constant_targets.append(number)
        if metric == "r2" and y.iloc[valid].nunique() < 2:
            raise ValueError(f"第 {number} 折验证集目标值没有变化，无法计算 R²。请减少折数或改用 RMSE。")
        if enable_sampling and negative_ratio < 1:
            # Sample positions with the exact worker routine, avoiding a full-width copy per fold.
            chosen, _, _ = sample_negative_rows(pd.Series(train), y.iloc[train], negative_ratio, random_state)
            train = chosen.to_numpy()
        if not _has_signal(X, train):
            checks["degenerate_folds"].append(number)
    if constant_targets:
        checks["constant_target_folds"] = constant_targets
        numbers = "、".join(map(str, constant_targets))
        warnings.append(f"第 {numbers} 折训练集目标值完全相同，部分模型可能训练失败。建议调整折数、随机种子或补充样本。")
    if checks["degenerate_folds"]:
        numbers = "、".join(map(str, checks["degenerate_folds"]))
        advice = "提高负样本保留比例或关闭智能采样" if enable_sampling else "调整划分或补充样本"
        warnings.append(f"第 {numbers} 折训练集所有特征均无变化，部分模型可能训练失败。建议{advice}。")
