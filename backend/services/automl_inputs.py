"""AutoML input selection, snapshots and preflight summaries."""
from __future__ import annotations

import hashlib
import json
from typing import Any

import pandas as pd
from fastapi import HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.api._common import validate_entity_id
from backend.services.automl_uploads import read_upload
from backend.services.datasets import read_uploaded_dataframe


class AutoMLForm(BaseModel):
    file: UploadFile | None = None
    source_job_id: str | None = None
    upload_id: str | None = Field(None, pattern=r"^[0-9a-f]{32}$")
    cache_upload: bool = False
    retrain_job_id: str | None = None
    retained_keys: str | None = None
    group_column: str | None = None
    source_label: str | None = Field(None, max_length=512)
    client_request_id: str | None = Field(None, pattern=r"^[A-Za-z0-9_-]{1,128}$")
    dataset_fingerprint: str | None = None
    excluded_columns: str | None = None
    target_col: str | None = None
    test_size: float | None = Field(None, ge=0.1, le=0.5)
    random_state: int = Field(42, ge=0, le=2**32 - 1)
    n_trials: int = Field(10, ge=1, le=100)
    cv_folds: int = Field(3, ge=2, le=10)
    candidate_models: str | None = None
    optimization_metric: str = "auto"
    problem_type: str = "auto"
    use_llm: bool = False
    business_context: str = Field("通用机器学习建模", max_length=2000)
    early_stopping_rounds: int = Field(0, ge=0, le=50)
    min_improvement: float = Field(0.001, ge=0, le=0.5)
    enable_feature_selection: bool = False
    enable_sampling: bool = False
    sampling_negative_ratio: float = Field(1.0, ge=0.01, le=1)

    @staticmethod
    def _columns(raw: str | None, label: str, columns, target: str) -> list[str]:
        try:
            names = json.loads(raw or "[]")
        except ValueError as exc:
            raise HTTPException(422, f"{label}必须是字段名列表") from exc
        if not isinstance(names, list) or not all(isinstance(n, str) and n in columns for n in names):
            raise HTTPException(422, f"{label}中包含无效的列，请重新选择")
        if target in names:
            raise HTTPException(422, f"目标列已自动排除，不能作为手动{label}")
        return list(dict.fromkeys(names))

    def exclusions(self, columns, target: str) -> list[str]:
        return self._columns(self.excluded_columns, "排除字段", columns, target)

    def retained(self, columns, target: str) -> list[str]:
        return self._columns(self.retained_keys, "保留字段", columns, target)


async def load_source(form: AutoMLForm, store, read_snapshot):
    """Source selection is exclusive. A previous job refers to its immutable input."""
    from starlette.concurrency import run_in_threadpool

    if sum(bool(value) for value in (form.file, form.source_job_id, form.upload_id)) != 1:
        raise HTTPException(422, "请指定且仅指定一个训练数据来源")
    if form.upload_id:
        return await run_in_threadpool(read_upload, store, form.upload_id, form.dataset_fingerprint)
    if form.source_job_id:
        return await run_in_threadpool(read_snapshot, validate_entity_id(form.source_job_id, "source_job_id"))
    filename = form.file.filename or "dataset"
    return await read_uploaded_dataframe(form.file), {
        "filename": filename, "source_label": form.source_label or filename,
    }


def fingerprint(df: pd.DataFrame) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps([(str(name), str(kind)) for name, kind in df.dtypes.items()]).encode())
    digest.update(pd.util.hash_pandas_object(df, index=False).values.tobytes())
    return digest.hexdigest()


def request_digest(form: AutoMLForm, signature: str, source: dict) -> str:
    payload = form.model_dump(exclude={"file", "client_request_id", "dataset_fingerprint", "upload_id", "cache_upload"})
    # Preserve existing receipts when replay/field overrides were not requested.
    for key in ("retained_keys", "retrain_job_id", "group_column"):
        if payload[key] is None:
            del payload[key]
    payload["filename"] = source["filename"] if form.file or form.upload_id else None
    if form.upload_id and (form.source_label or source["filename"]) != source["source_label"]:
        payload["source_label"] = source["source_label"]
    payload["fingerprint"] = signature
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def inspect_frame(df: pd.DataFrame, target: str, keys: list[str]) -> dict[str, Any]:
    """Return column metadata without serialising the training set to the browser."""
    missing = df.isna().sum()
    fields = [
        {"name": str(name), "dtype": str(kind), "missing": int(missing[name])}
        for name, kind in df.dtypes.items()
    ]
    return {
        "rows": len(df), "fields": fields, "target_col": target, "key_columns": keys,
        "valid_rows": int(df[target].count()),
        "missing_rate": float(missing.sum() / max(df.size, 1)),
    }
