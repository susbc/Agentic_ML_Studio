"""Crash-safe publication and reconciliation for Agent workflow artifacts.

This module deliberately has no dependency on either API router.  Both the
workflow endpoints and the unified registry can therefore enforce the same
publication visibility rules without introducing a router import cycle.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

import joblib

logger = logging.getLogger(__name__)

LEGACY_TRANSACTION_SCHEMA_VERSION = 1
TRANSACTION_SCHEMA_VERSION = 2
WORKFLOW_STATE_FILENAME = "workflow_state.json"
COMMITTED_ARTIFACT_STATE_KEY = "committed_artifact_state"
artifact_transaction_lock = threading.RLock()


@dataclass(frozen=True)
class WorkflowArtifactPaths:
    task_id: str
    artifact: Path
    state: Path
    journal: Path
    staged: Path
    backup: Path


@dataclass(frozen=True)
class ArtifactIdentity:
    """A load-validated artifact identity; invalid is distinct from legacy."""

    kind: str
    run_id: Optional[str] = None


ABSENT_ARTIFACT = ArtifactIdentity("absent")
INVALID_ARTIFACT = ArtifactIdentity("invalid")
LEGACY_ARTIFACT = ArtifactIdentity("legacy")


def workflow_artifact_path(project_root: Path, task_id: str) -> Path:
    return project_root / "saved" / f"model_{task_id}.pkl"


def workflow_state_path(project_root: Path, task_id: str) -> Path:
    return project_root / "output" / task_id / WORKFLOW_STATE_FILENAME


def workflow_journal_path(artifact_path: Path) -> Path:
    return artifact_path.with_name(f".{artifact_path.name}.transaction.json")


def workflow_transaction_paths(artifact_path: Path, state_path: Path, task_id: str, run_id: str) -> WorkflowArtifactPaths:
    return WorkflowArtifactPaths(
        task_id=task_id,
        artifact=artifact_path,
        state=state_path,
        journal=workflow_journal_path(artifact_path),
        staged=artifact_path.with_name(f".{artifact_path.name}.{run_id}.staged"),
        backup=artifact_path.with_name(f".{artifact_path.name}.{run_id}.backup"),
    )


def _fsync_directory(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fsync_file(path: Path) -> None:
    with open(path, "rb") as handle:
        os.fsync(handle.fileno())


def write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    serialized = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def inspect_artifact_identity(path: Path) -> ArtifactIdentity:
    if not path.is_file():
        return ABSENT_ARTIFACT
    try:
        artifact = joblib.load(path)
    except Exception:
        return INVALID_ARTIFACT
    return artifact_identity(artifact)


def artifact_identity(artifact: Any) -> ArtifactIdentity:
    """Classify a loaded artifact without retaining its estimator."""
    if not isinstance(artifact, dict):
        return INVALID_ARTIFACT
    if "run_id" not in artifact:
        return LEGACY_ARTIFACT
    run_id = artifact.get("run_id")
    if isinstance(run_id, str) and run_id:
        return ArtifactIdentity("run_owned", run_id)
    return INVALID_ARTIFACT


def artifact_run_id(path: Path) -> Optional[str]:
    """Return a run id for run-owned artifacts (legacy compatibility helper)."""
    identity = inspect_artifact_identity(path)
    return identity.run_id if identity.kind == "run_owned" else None


def _artifact_integrity(path: Path) -> Optional[tuple[int, str]]:
    digest = hashlib.sha256()
    size = 0
    try:
        with open(path, "rb") as handle:
            while chunk := handle.read(1024 * 1024):
                size += len(chunk)
                digest.update(chunk)
    except OSError:
        return None
    return size, digest.hexdigest()


def _identity_payload(identity: ArtifactIdentity) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"kind": identity.kind}
    if identity.kind == "run_owned":
        payload["run_id"] = identity.run_id
    return payload


def _identity_from_payload(payload: Any) -> Optional[ArtifactIdentity]:
    if not isinstance(payload, dict):
        return None
    kind = payload.get("kind")
    if kind in ("absent", "invalid", "legacy"):
        return ArtifactIdentity(kind)
    run_id = payload.get("run_id")
    if kind == "run_owned" and isinstance(run_id, str) and run_id:
        return ArtifactIdentity(kind, run_id)
    return None


def _matches_recorded_old_artifact(
    path: Path,
    journal: Dict[str, Any],
) -> bool:
    expected_identity = _identity_from_payload(journal.get("old_artifact_identity"))
    expected_size = journal.get("old_artifact_size")
    expected_sha256 = journal.get("old_artifact_sha256")
    if (
        expected_identity is None
        or expected_identity.kind not in {"legacy", "run_owned"}
        or not isinstance(expected_size, int)
        or isinstance(expected_size, bool)
        or expected_size < 0
        or not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
    ):
        return False
    integrity = _artifact_integrity(path)
    if integrity != (expected_size, expected_sha256):
        return False
    return inspect_artifact_identity(path) == expected_identity


def committed_completed_state(state: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not state:
        return None
    if state.get("status") == "completed" and isinstance(state.get("run_id"), str):
        return state
    previous = state.get(COMMITTED_ARTIFACT_STATE_KEY)
    if (
        isinstance(previous, dict)
        and previous.get("status") == "completed"
        and isinstance(previous.get("run_id"), str)
    ):
        return previous
    return None


def _v1_old_completed_evidence(
    journal: Dict[str, Any],
    state: Optional[Dict[str, Any]],
    old_run_id: str,
) -> Optional[Dict[str, Any]]:
    """Return unambiguous v1 evidence that ``old_run_id`` was committed."""
    candidates = [journal.get("previous_completed_state"), committed_completed_state(state)]
    completed = [
        candidate
        for candidate in candidates
        if isinstance(candidate, dict) and candidate.get("status") == "completed"
    ]
    if not completed or any(candidate.get("run_id") != old_run_id for candidate in completed):
        return None
    return dict(completed[0])


def _journal_payload(
    paths: WorkflowArtifactPaths,
    run_id: str,
    previous_completed_state: Optional[Dict[str, Any]],
    old_identity: ArtifactIdentity,
    old_integrity: Optional[tuple[int, str]],
    stage: str,
) -> Dict[str, Any]:
    old_size, old_sha256 = old_integrity if old_integrity is not None else (None, None)
    return {
        "schema_version": TRANSACTION_SCHEMA_VERSION,
        "task_id": paths.task_id,
        "new_run_id": run_id,
        "old_run_id": old_identity.run_id,
        "old_artifact_identity": _identity_payload(old_identity),
        "old_artifact_size": old_size,
        "old_artifact_sha256": old_sha256,
        "artifact_name": paths.artifact.name,
        "staged_name": paths.staged.name,
        "backup_name": paths.backup.name,
        "stage": stage,
        "previous_completed_state": previous_completed_state,
    }


def update_transaction_stage(paths: WorkflowArtifactPaths, payload: Dict[str, Any], stage: str) -> Dict[str, Any]:
    updated = {**payload, "stage": stage}
    write_json_atomic(paths.journal, updated)
    return updated


def begin_artifact_transaction(
    paths: WorkflowArtifactPaths,
    run_id: str,
    previous_completed_state: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Journal the transaction and take a durable copy of the old canonical."""
    old_identity = inspect_artifact_identity(paths.artifact)
    old_integrity = (
        _artifact_integrity(paths.artifact)
        if old_identity.kind in {"legacy", "run_owned"}
        else None
    )
    if old_integrity is None and old_identity.kind in {"legacy", "run_owned"}:
        old_identity = INVALID_ARTIFACT
    payload = _journal_payload(
        paths,
        run_id,
        previous_completed_state,
        old_identity,
        old_integrity,
        "prepared",
    )
    write_json_atomic(paths.journal, payload)
    if old_identity.kind in {"legacy", "run_owned"}:
        shutil.copy2(paths.artifact, paths.backup)
        _fsync_file(paths.backup)
        _fsync_directory(paths.backup.parent)
        if not _matches_recorded_old_artifact(paths.backup, payload):
            raise OSError("工作流 artifact 备份完整性验证失败")
    return update_transaction_stage(paths, payload, "backup_ready")


def stage_workflow_artifact(paths: WorkflowArtifactPaths, artifact: Dict[str, Any]) -> None:
    paths.artifact.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, paths.staged)
    _fsync_file(paths.staged)
    _fsync_directory(paths.staged.parent)


def publish_staged_artifact(paths: WorkflowArtifactPaths, payload: Dict[str, Any]) -> Dict[str, Any]:
    os.replace(paths.staged, paths.artifact)
    _fsync_directory(paths.artifact.parent)
    return update_transaction_stage(paths, payload, "published")


def cleanup_artifact_transaction(paths: WorkflowArtifactPaths) -> None:
    """Delete recoverable material last; leave the journal if any cleanup fails."""
    for path in (paths.staged, paths.backup):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            logger.warning("工作流 artifact 事务清理失败 task_id=%s file=%s", paths.task_id, path.name)
            return
    paths.journal.unlink(missing_ok=True)
    _fsync_directory(paths.artifact.parent)


def commit_staged_workflow_artifact(
    paths: WorkflowArtifactPaths,
    run_id: str,
    previous_completed_state: Optional[Dict[str, Any]],
    check_current: Callable[[], None],
    commit_state: Callable[[], None],
) -> None:
    """Publish a staged model and commit its state while holding the artifact lock."""
    journal = begin_artifact_transaction(paths, run_id, previous_completed_state)
    check_current()
    journal = publish_staged_artifact(paths, journal)
    check_current()
    commit_state()
    try:
        update_transaction_stage(paths, journal, "state_committed")
        cleanup_artifact_transaction(paths)
    except Exception:
        logger.warning(
            "延迟清理工作流 artifact 事务 task_id=%s run_id=%s",
            paths.task_id,
            run_id,
            exc_info=True,
        )


def _paths_from_journal(
    artifact: Path,
    state: Path,
    task_id: str,
    journal: Dict[str, Any],
) -> Optional[WorkflowArtifactPaths]:
    version = journal.get("schema_version")
    run_id = journal.get("new_run_id")
    if (
        type(version) is not int
        or version not in {LEGACY_TRANSACTION_SCHEMA_VERSION, TRANSACTION_SCHEMA_VERSION}
        or journal.get("task_id") != task_id
        or not isinstance(run_id, str)
        or not run_id
        or any(separator in run_id for separator in ("/", "\\", "\x00"))
    ):
        return None
    if version == TRANSACTION_SCHEMA_VERSION and (
        journal.get("stage") not in ("prepared", "backup_ready", "published", "state_committed")
        or _identity_from_payload(journal.get("old_artifact_identity")) is None
    ):
        return None
    previous = journal.get("previous_completed_state")
    if isinstance(previous, dict) and previous.get("task_id", task_id) != task_id:
        return None
    expected = workflow_transaction_paths(
        artifact,
        state,
        task_id,
        run_id,
    )
    if (
        journal.get("artifact_name") != expected.artifact.name
        or journal.get("staged_name") != expected.staged.name
        or journal.get("backup_name") != expected.backup.name
    ):
        return None
    return expected


def _restore_previous_state(paths: WorkflowArtifactPaths, journal: Dict[str, Any]) -> None:
    previous = journal.get("previous_completed_state")
    if isinstance(previous, dict) and previous.get("status") == "completed":
        write_json_atomic(paths.state, previous)


def _mark_interrupted_first_run(paths: WorkflowArtifactPaths, journal: Dict[str, Any]) -> None:
    current = _read_json(paths.state)
    new_run_id = journal.get("new_run_id")
    if current and current.get("run_id") == new_run_id and current.get("status") != "completed":
        write_json_atomic(
            paths.state,
            {
                **current,
                "status": "failed",
                "error": "训练发布在服务重启时中断，请重新运行",
            },
        )


def _reconcile_v1_transaction(
    paths: WorkflowArtifactPaths,
    journal: Dict[str, Any],
    state: Optional[Dict[str, Any]],
    canonical_identity: ArtifactIdentity,
) -> bool:
    """Conservatively reconcile the checksum-less journal written by b8bfeab."""
    stage = journal.get("stage")
    if stage not in ("prepared", "backed_up", "published"):
        return False

    old_run_id = journal.get("old_run_id")
    old_completed_state = (
        _v1_old_completed_evidence(journal, state, old_run_id)
        if isinstance(old_run_id, str) and old_run_id
        else None
    )
    canonical_is_old_run = (
        old_completed_state is not None
        and canonical_identity.kind == "run_owned"
        and canonical_identity.run_id == old_run_id
    )
    canonical_is_legacy_old = old_run_id is None and canonical_identity.kind == "legacy"
    if canonical_is_old_run or canonical_is_legacy_old:
        if old_completed_state is not None:
            write_json_atomic(paths.state, old_completed_state)
        cleanup_artifact_transaction(paths)
        return True

    # A v1 prepared backup may be partial: it is never recovery evidence.
    if stage == "prepared":
        return False

    backup_identity = inspect_artifact_identity(paths.backup)
    backup_is_old_run = (
        old_completed_state is not None
        and backup_identity.kind == "run_owned"
        and backup_identity.run_id == old_run_id
    )
    backup_is_legacy_old = old_run_id is None and backup_identity.kind == "legacy"
    if not (backup_is_old_run or backup_is_legacy_old):
        # v1 has no digest. Keep every recovery file when identity/evidence is
        # ambiguous instead of destructively "cleaning" the only possible LKG.
        return False

    os.replace(paths.backup, paths.artifact)
    _fsync_directory(paths.artifact.parent)
    if old_completed_state is not None:
        write_json_atomic(paths.state, old_completed_state)
    cleanup_artifact_transaction(paths)
    return True


def reconcile_workflow_artifact_paths(
    artifact: Path, state_path: Path, task_id: str, *,
    identity_reader: Callable[[Path], ArtifactIdentity] | None = None,
) -> bool:
    """Recover one interrupted publication and report canonical visibility."""
    journal_path = workflow_journal_path(artifact)
    with artifact_transaction_lock:
        journal = _read_json(journal_path)
        if journal is not None:
            paths = _paths_from_journal(artifact, state_path, task_id, journal)
            if paths is None:
                logger.error("拒绝损坏的工作流 artifact 事务 task_id=%s", task_id)
                return False
            canonical_identity = inspect_artifact_identity(paths.artifact)
            state = _read_json(paths.state)
            if state and state.get("task_id", task_id) != task_id:
                return False
            state_run_id = state.get("run_id") if state else None
            committed = (
                canonical_identity.kind == "run_owned"
                and state is not None
                and state.get("status") == "completed"
                and state_run_id == canonical_identity.run_id
            )
            if committed:
                cleanup_artifact_transaction(paths)
                return True

            if journal.get("schema_version") == LEGACY_TRANSACTION_SCHEMA_VERSION:
                if not _reconcile_v1_transaction(
                    paths,
                    journal,
                    state,
                    canonical_identity,
                ):
                    logger.error(
                        "旧版工作流 artifact 事务证据不足，保留恢复材料 task_id=%s",
                        task_id,
                    )
                    return False
            else:
                canonical_is_old = _matches_recorded_old_artifact(paths.artifact, journal)
                backup_is_ready = (
                    journal.get("stage") == "backup_ready"
                    and _matches_recorded_old_artifact(paths.backup, journal)
                )
                if canonical_is_old:
                    _restore_previous_state(paths, journal)
                elif backup_is_ready:
                    os.replace(paths.backup, paths.artifact)
                    _fsync_directory(paths.artifact.parent)
                    _restore_previous_state(paths, journal)
                else:
                    if (
                        canonical_identity.kind == "run_owned"
                        and canonical_identity.run_id == journal.get("new_run_id")
                    ):
                        paths.artifact.unlink(missing_ok=True)
                        _fsync_directory(paths.artifact.parent)
                    _mark_interrupted_first_run(paths, journal)
                cleanup_artifact_transaction(paths)

        # A registry scan may reuse the identity of an unchanged file. Recovery
        # always reopens the canonical artifact, and state is checked on every scan.
        canonical_identity = (
            identity_reader(artifact) if identity_reader is not None and journal is None
            else inspect_artifact_identity(artifact)
        )
        if canonical_identity.kind in {"absent", "invalid"}:
            return False
        # Artifacts without a run id predate transactional workflow publication.
        if canonical_identity.kind == "legacy":
            return True
        state = _read_json(state_path)
        completed_state = committed_completed_state(state)
        if completed_state is None or completed_state.get("task_id", task_id) != task_id:
            return False
        return completed_state.get("run_id") == canonical_identity.run_id


def reconcile_workflow_artifact(
    project_root: Path, task_id: str, *, identity_reader: Callable[[Path], ArtifactIdentity] | None = None,
) -> bool:
    return reconcile_workflow_artifact_paths(
        workflow_artifact_path(project_root, task_id),
        workflow_state_path(project_root, task_id),
        task_id,
        identity_reader=identity_reader,
    )


def _task_id_from_artifact_name(name: str) -> Optional[str]:
    if not name.startswith("model_") or not name.endswith(".pkl"):
        return None
    return name[len("model_") : -len(".pkl")]


def workflow_artifact_candidates(saved: Path) -> list[tuple[str, Path]]:
    """Include pending publications, even if the canonical file is missing."""
    if not saved.is_dir():
        return []
    task_ids = {
        task_id
        for path in saved.glob("model_task_*.pkl")
        if (task_id := _task_id_from_artifact_name(path.name)) is not None
    }
    for journal in saved.glob(".model_task_*.pkl.transaction.json"):
        artifact_name = journal.name[1 : -len(".transaction.json")]
        task_id = _task_id_from_artifact_name(artifact_name)
        if task_id is not None:
            task_ids.add(task_id)
    return [(task_id, saved / f"model_{task_id}.pkl") for task_id in sorted(task_ids)]


def iter_visible_workflow_artifact_paths(saved: Path, output: Path) -> Iterable[Path]:
    visible = []
    for task_id, artifact in workflow_artifact_candidates(saved):
        state = output / task_id / WORKFLOW_STATE_FILENAME
        if reconcile_workflow_artifact_paths(artifact, state, task_id) and artifact.is_file():
            visible.append(artifact)
    return visible


def iter_visible_workflow_artifacts(project_root: Path) -> Iterable[Path]:
    return iter_visible_workflow_artifact_paths(
        project_root / "saved",
        project_root / "output",
    )
