"""Bounded, short-lived server snapshots for repeated AutoML file previews."""
from __future__ import annotations

import logging
import threading
import time
import uuid

from fastapi import HTTPException

logger = logging.getLogger(__name__)
NAMESPACE = "automl_previews"
TTL_SECONDS = 30 * 60
MAX_FILES = 16
MAX_BYTES = 256 * 1024 * 1024
_lock = threading.RLock()
_scheduled = set()


def prune_uploads(store):
    """Expire abandoned previews even if no further requests arrive."""
    directory = store.blob_dir / NAMESPACE
    with _lock:
        try:
            now = time.time()
            files = []
            for path in directory.glob("*.joblib"):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                files.append((stat.st_mtime, path, stat.st_size))
            total = 0
            next_expiry = None
            for i, (created, path, size) in enumerate(sorted(files, reverse=True)):
                expires = created + TTL_SECONDS
                if expires <= now or i >= MAX_FILES or total + size > MAX_BYTES:
                    path.unlink(missing_ok=True)
                else:
                    total += size
                    next_expiry = expires
            if next_expiry is not None and directory not in _scheduled:
                def expire():
                    with _lock:
                        _scheduled.discard(directory)
                        prune_uploads(store)

                timer = threading.Timer(max(1, next_expiry - now), expire)
                timer.daemon = True
                timer.start()
                _scheduled.add(directory)
        except OSError:
            logger.warning("Cannot prune temporary AutoML previews", exc_info=True)


def cache_upload(store, frame, source, signature):
    token = uuid.uuid4().hex
    try:
        if frame.memory_usage(index=True, deep=True).sum() > MAX_BYTES:
            return None
        store.save_blob(NAMESPACE, token, (frame, source, signature))
        prune_uploads(store)
        if (store.blob_dir / NAMESPACE / f"{token}.joblib").is_file():
            return token
    except Exception:
        # The caller can always fall back to uploading the original File.
        logger.warning("Cannot cache AutoML preview", exc_info=True)
    return None


def read_upload(store, token, signature):
    if not signature:
        raise HTTPException(422, "请提供预检数据指纹")
    path = store.blob_dir / NAMESPACE / f"{token}.joblib"
    try:
        if path.stat().st_mtime + TTL_SECONDS <= time.time():
            path.unlink(missing_ok=True)
            raise FileNotFoundError
        frame, source, saved_signature = store.load_blob(NAMESPACE, token)
    except Exception as exc:
        raise HTTPException(410, "临时预检已过期，请重新上传数据") from exc
    if signature != saved_signature:
        raise HTTPException(409, "训练数据与预检版本不一致，请重新预检")
    return frame, source
