"""Bounded, search-local cache of model-independent CV transformations."""

import logging
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.sparse import issparse
from sklearn.base import clone

logger = logging.getLogger(__name__)

# Each concurrent search owns its own cache. Never persist training rows to disk.
FOLD_CACHE_BYTES = 64 * 1024 * 1024


def _matrix_bytes(matrix) -> int:
    if issparse(matrix) and matrix.format in {"csr", "csc"}:
        return matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    if isinstance(matrix, np.ndarray) and not matrix.dtype.hasobject:
        return matrix.nbytes
    # Unknown storage cost. Let the ordinary Pipeline handle this representation.
    return FOLD_CACHE_BYTES + 1


class FoldCache:
    """Bound to one training partition, deterministic splitter and feature configuration."""

    def __init__(self, X: pd.DataFrame, y: pd.Series, cv, steps: Callable, check_cancel: Callable,
                 sample: Callable | None = None):
        self._X = X
        self._y = y
        self._cv = cv
        self._steps = steps
        self._check_cancel = check_cancel
        self._sample = sample
        self._folds = []
        self._limit = FOLD_CACHE_BYTES

    def close(self) -> None:
        self._folds.clear()
        self._limit = 0

    def _prepare(self) -> bool:
        # Build atomically. Partial folds must never appear to be a complete CV run.
        folds = []
        remaining = self._limit
        for train, valid in self._cv.split(self._X, self._y):
            self._check_cancel()
            X_fit, y_fit = self._X.iloc[train], self._y.iloc[train]
            if self._sample:
                X_fit, y_fit, _ = self._sample(X_fit, y_fit)
            X_valid, y_valid = self._X.iloc[valid], self._y.iloc[valid]
            # The factory supplies fresh transformers for every split. Only the training
            # side participates in fitting, including the supervised feature selector.
            for _, step in self._steps():
                self._check_cancel()
                X_fit = step.fit_transform(X_fit, y_fit)
                self._check_cancel()
                X_valid = step.transform(X_valid)
            remaining -= _matrix_bytes(X_fit) + _matrix_bytes(X_valid)
            remaining -= y_fit.memory_usage(index=True) + y_valid.memory_usage(index=True)
            if remaining < 0:
                return False
            folds.append((X_fit, y_fit, X_valid, y_valid))
        self._folds = folds
        return True

    def scores(self, model, score_fold: Callable) -> np.ndarray | None:
        """None requests ordinary streaming cross-validation for this and subsequent trials."""
        if self._limit <= 0:
            return None
        try:
            if not self._folds and not self._prepare():
                self.close()
                return None
            return self._evaluate(model, score_fold)
        except MemoryError:
            self.close()
            logger.warning("AutoML 折缓存内存不足，改用逐折验证")
            return None

    def _evaluate(self, model, score_fold: Callable) -> np.ndarray:
        values = []
        for X_fit, y_fit, X_valid, y_valid in self._folds:
            self._check_cancel()
            # Some estimators can modify their inputs in place, including sparse indices.
            estimator = clone(model).fit(X_fit.copy(), y_fit.copy())
            values.append(score_fold(estimator, X_valid.copy(), y_valid.copy()))
            del estimator
        return np.asarray(values)
