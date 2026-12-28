"""独占复制期间，注册表和真实读写操作都必须核实当前模型。"""

import asyncio
import os
from io import BytesIO
from unittest.mock import Mock

import joblib
import pytest
from fastapi import HTTPException

from backend.api import models
from backend.services import manual_training_results as files
from backend.services import mlops_monitoring, mlops_retrains, retrain_source


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(mlops_monitoring, "SAVED_DIR", tmp_path / "saved")
    path = tmp_path / "saved" / "manual_training" / f"manual_training_{'a' * 32}.joblib"
    path.parent.mkdir(parents=True)
    joblib.dump({"metrics": {"score": 0.3}}, path)
    models._cached_metadata.cache_clear()
    yield path
    models._cached_metadata.cache_clear()


def _coarse_version(info):
    # 同一簇内、同一时钟刻度的等长原地写入不能依赖时间戳失效。
    return info.st_dev, info.st_ino, info.st_size


def test_baseline_backfill_rechecks_candidate_after_listing(candidate, monkeypatch):
    record, = models.list_model_records()
    with candidate.open("r+b") as writer:
        writer.write(b"\x00")
    store = Mock()
    store.list.return_value = [{"artifact_path": record["artifact_path"]}]
    load = Mock(side_effect=AssertionError("不能通过基线回填加载残片"))
    monkeypatch.setattr(joblib, "load", load)
    assert retrain_source.baseline_rows(record, store, mlops_monitoring.SAVED_DIR) is None
    load.assert_not_called()


def test_pending_header_blocks_real_cache_hit_and_previous_prediction_record(candidate, monkeypatch):
    monkeypatch.setattr(models, "_file_version", _coarse_version)
    load = Mock(wraps=joblib.load)
    monkeypatch.setattr(joblib, "load", load)
    record, = models.list_model_records()
    assert models.list_model_records() == [record]
    assert models._cached_metadata.cache_info().hits == 1
    buffer = BytesIO()
    updated = {"metrics": {"score": 0.7}}
    joblib.dump(updated, buffer)
    data = buffer.getvalue()
    assert len(data) == candidate.stat().st_size
    with candidate.open("r+b") as stream:
        stream.write(b"\x00" + data[1:])
    for _ in range(3):
        assert models.list_model_records() == []
    with pytest.raises(HTTPException) as error:
        models._load_artifact(record)
    assert error.value.status_code == 409
    load.assert_called_once()
    with candidate.open("r+b") as stream:
        stream.write(data[:1])
    assert models.list_model_records()[0]["metrics"] == updated["metrics"]
    assert models._load_artifact(record) == updated


@pytest.mark.parametrize("warm", [True, False])
def test_header_io_error_never_exposes_candidate_as_legacy(candidate, monkeypatch, warm):
    if warm:
        assert models.list_model_records()
    with monkeypatch.context() as patch:
        patch.setattr(files, "incomplete_stream", Mock(side_effect=OSError("temporary read failure")))
        patch.setattr(joblib, "load", Mock(side_effect=AssertionError("未检查提交状态")))
        assert models.list_model_records() == []
        joblib.load.assert_not_called()
    assert models.list_model_records()[0]["metrics"] == {"score": 0.3}


@pytest.mark.skipif(os.name == "nt", reason="Windows 不允许替换打开的文件")
def test_registry_uses_checked_handle_if_path_replaced_after_header(candidate, monkeypatch):
    replacement = candidate.with_suffix(".tmp")
    replacement.write_bytes(b"\x00partial")
    check = files.incomplete_stream
    loaded = []
    load = joblib.load

    def check_then_swap(stream):
        pending = check(stream)
        if not pending:
            replacement.replace(candidate)
        return pending

    def record_load(source):
        artifact = load(source)
        loaded.append(artifact)
        return artifact

    monkeypatch.setattr(files, "incomplete_stream", check_then_swap)
    monkeypatch.setattr(joblib, "load", record_load)
    assert models.list_model_records() == []
    assert loaded == [{"metrics": {"score": 0.3}}]
    assert candidate.read_bytes() == b"\x00partial"


def test_internal_symlink_cannot_alias_or_delete_candidate(candidate, monkeypatch):
    alias = candidate.with_name("alias.joblib")
    alias.symlink_to(candidate)
    monkeypatch.setattr(mlops_retrains, "is_publishing", lambda _: True)
    record, = models.list_model_records()
    assert record["model_id"] == f"manual:{candidate.stem}"
    with pytest.raises(HTTPException) as error:
        asyncio.run(models.delete_model("manual:alias"))
    assert error.value.status_code == 404
    assert candidate.exists() and alias.is_symlink()
    with pytest.raises(HTTPException):
        models._load_artifact({**record, "artifact_path": str(alias)})


@pytest.mark.parametrize("change", ["in_place", "replacement", "symlink", "pending", "removed"])
def test_delete_preserves_baseline_and_other_files_when_waiting_for_queue(candidate, monkeypatch, change):
    monkeypatch.setattr(models, "_file_version", _coarse_version)
    model_id = f"manual:{candidate.stem}"
    baseline = models.baseline_path(model_id)
    baseline.write_bytes(b"original baseline")
    other = candidate.with_name("incumbent.joblib")
    joblib.dump({"metrics": {"score": 0.8}}, other)
    expected = other.read_bytes()
    assert len(expected) == candidate.stat().st_size

    def replace_while_checking(job_id):
        assert job_id == "a" * 32
        if change == "in_place":
            with candidate.open("r+b") as stream:
                stream.write(expected)
        elif change == "replacement":
            new = candidate.with_suffix(".tmp")
            new.write_bytes(expected)
            new.replace(candidate)
        elif change == "pending":
            with candidate.open("r+b") as stream:
                stream.write(b"\x00")
        else:
            candidate.unlink()
            if change == "symlink":
                candidate.symlink_to(other)
        return False

    monkeypatch.setattr(mlops_retrains, "is_publishing", replace_while_checking)
    with pytest.raises(HTTPException) as error:
        asyncio.run(models.delete_model(model_id))
    assert error.value.status_code == 409
    assert baseline.read_bytes() == b"original baseline"
    assert other.read_bytes() == expected
    if change == "pending":
        assert candidate.read_bytes().startswith(b"\x00")
    elif change == "removed":
        assert not candidate.exists()
    else:
        assert candidate.read_bytes() == expected
        assert candidate.is_symlink() == (change == "symlink")
