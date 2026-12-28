"""手动训练提交去重。任务记录本身就是回执，随任务一起过期。"""

import hashlib
import json
import sqlite3
import uuid
from contextlib import closing
from typing import Annotated

from fastapi import HTTPException
from pydantic import BaseModel, StringConstraints

from backend.runtime_state import RuntimeStateStore


SubmissionId = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_-]{1,128}$")]


def submission_job_id(request_id: str) -> str:
    # 手动请求独立命名空间，避免与无请求号的 UUID4 任务或自动重训混用。
    return uuid.uuid5(uuid.NAMESPACE_URL, "manual-training/submissions/" + request_id).hex


def request_digest(payload: BaseModel) -> str:
    # 根据已填充默认值的请求计算摘要，允许重试时对象键顺序和 JSON 缩进变化。
    data = payload.model_dump(mode="json", exclude={"client_request_id"})
    try:
        encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    except ValueError as exc:
        raise HTTPException(422, "训练参数中的数值必须为有限数") from exc
    return hashlib.sha256(encoded).hexdigest()


def claim_submission(store: RuntimeStateStore, namespace: str, metadata: dict) -> bool:
    """仅首次插入任务的请求可以入队。用 SQLite 唯一键处理并发，禁止覆盖已开始的任务。"""
    payload = json.dumps(metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    with closing(sqlite3.connect(store.db_path, timeout=10)) as connection, connection:
        inserted = connection.execute(
            """INSERT INTO runtime_state(namespace, entity_id, payload) VALUES (?, ?, ?)
               ON CONFLICT(namespace, entity_id) DO NOTHING""",
            (namespace, metadata["job_id"], payload),
        )
        return inserted.rowcount == 1
