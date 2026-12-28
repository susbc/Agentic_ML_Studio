"""真实进程退出后，重训只核实结果并清理能确认归属的残留文件。"""

import asyncio
import errno
import multiprocessing
import os
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import joblib
import pytest
from apscheduler.schedulers.asyncio import AsyncIOScheduler

from backend import scheduler as tasks
from backend.api import models, training
from backend.services import auto_retrain, manual_training_results
from backend.services import mlops_retrains as retrains
from backend.services.manual_training_results import file_signature
from tests.test_auto_retrain import _manual, retrain_env as retrain_env

MODEL = "manual:old"
CRASH = 73


def _model_snapshot():
    return {
        path: (path.stat(), file_signature(path))
        for path in training.ARTIFACT_DIR.glob("[!.]*.joblib")
    }


def _assert_models_preserved(snapshot):
    current = _model_snapshot()
    assert current.keys() == snapshot.keys()
    for path, (original, expected) in snapshot.items():
        info, actual = current[path]
        assert os.path.samestat(original, info)
        if original.st_nlink == 2:
            # 强退时 model.tmp 与正式模型可能仍是硬链接。清除临时别名会更新 ctime。
            assert info.st_nlink == 1
            expected = {**expected, "ctime_ns": info.st_ctime_ns}
            snapshot[path] = (info, actual)  # 之后再次恢复时，ctime 也不应再改变。
        assert actual == expected
    assert not list(training.ARTIFACT_DIR.glob(".retrain-*"))


def _inject_publication_fault(root, phase, method):
    """在子进程模拟文件系统能力，仍由真实发布操作完成文件提交。"""
    link = Path.hardlink_to

    def crash_at_publication(source, target, publish):
        assert source.is_file() and not target.exists()
        if phase == "before_replace":
            os._exit(CRASH)
        result = publish()
        assert target.is_file()
        if phase == "after_replace":
            os._exit(CRASH)
        return result

    def attempt_link(target, source):
        if target.parent != training.ARTIFACT_DIR or not target.name.startswith("manual_training_"):
            return link(target, source)
        if method != "hardlink":
            raise OSError(errno.EOPNOTSUPP, "模型目录不支持硬链接")
        return crash_at_publication(source, target, lambda: link(target, source))

    Path.hardlink_to = attempt_link
    if method != "hardlink":
        rename = manual_training_results._rename_noreplace

        def attempt_rename(source, destination):
            # 在独立进程留下调用证明，覆盖登记后和回执清理前才退出的场景。
            (root / "rename_attempt").touch(exist_ok=False)
            if method == "copy":
                raise OSError(errno.EOPNOTSUPP, "模型目录不支持独占重命名")
            return crash_at_publication(source, destination, lambda: rename(source, destination))

        manual_training_results._rename_noreplace = attempt_rename
    if method == "copy":
        copy = manual_training_results._copy_exclusive
        copy_bytes = shutil.copyfileobj

        def partial_copy(src, dst, *args, **kwargs):
            if phase == "before_header_commit":
                # 已达到预期大小，提交首字节前退出仍不能视为发布成功。
                copy_bytes(src, dst, *args, **kwargs)
                assert dst.tell() == os.fstat(src.fileno()).st_size
            else:
                chunk = src.read(64)
                assert len(chunk) == 64
                dst.write(chunk)
            dst.flush()
            os.fsync(dst.fileno())
            os._exit(CRASH)

        def attempt_copy(source, destination, signature, *args):
            (root / "copy_attempt").touch(exist_ok=False)
            if phase in ("during_copy", "before_header_commit"):
                shutil.copyfileobj = partial_copy
            if phase == "after_header_commit":
                sync = os.fsync

                def crash_before_final_sync(fd):
                    if (os.path.samestat(os.fstat(fd), destination.stat())
                            and not manual_training_results.incomplete_candidate(destination)):
                        os._exit(CRASH)
                    return sync(fd)

                os.fsync = crash_before_final_sync
            return crash_at_publication(source, destination, lambda: copy(source, destination, signature, *args))

        manual_training_results._copy_exclusive = attempt_copy


def _publish_and_crash(root, phase, method):
    assert training.PROJECT_ROOT == root and retrains.runtime_state.root == root / "state"
    tasks.send_alert = AsyncMock()
    # 真正执行训练、留出集复评和 joblib 序列化。os._exit 避开异常回滚与 finally。
    _inject_publication_fault(root, phase, method)
    if phase == "during_dump":
        dump = joblib.dump

        def interrupted_dump(value, stream, *args, **kwargs):
            if not isinstance(value, dict) or not value.get("retrain_attempt_id"):
                return dump(value, stream, *args, **kwargs)

            class PartialWriter:
                def __getattr__(self, name):
                    return getattr(stream, name)

                def write(self, data):
                    count = stream.write(data[:64 - stream.tell()])
                    if stream.tell() == 64:
                        stream.flush()
                        os.fsync(stream.fileno())
                        os._exit(CRASH)
                    return count

            return dump(value, PartialWriter(), *args, **kwargs)

        joblib.dump = interrupted_dump
    elif phase == "after_fit":
        # 训练任务已经完成，但候选模型还没有复评，更没有登记为可用模型。
        auto_retrain.compare_on_holdout = lambda *_: os._exit(CRASH)
    elif phase == "not_improved":
        record = retrains.record_evaluation

        def crash_after_comparison(attempt_id, job_id, comparison, **kwargs):
            assert not comparison["improved"]
            record(attempt_id, job_id, comparison, **kwargs)
            os._exit(CRASH)

        retrains.record_evaluation = crash_after_comparison
    elif phase == "after_registration":
        tasks.monitoring.health_status = lambda _: ("需重训", {
            "inspection_id": "review", "sampling": {"source": "prediction_log"},
            "summary": {"critical_features": 1, "needs_retrain": True},
        })
        tasks.monitoring.write_baseline_for_saved_model = lambda *_: os._exit(CRASH)
    tasks.restore_retrains()
    job, = tasks.scheduler.get_jobs()
    tasks.scheduler.remove_job(job.id)
    asyncio.run(job.func(*job.args, **job.kwargs))
    raise AssertionError(f"未到达预期退出点 {phase}，重训记录 {retrains.snapshot([])}")


def _run_until_crash(target, *args):
    process = multiprocessing.get_context("spawn").Process(target=target, args=args)
    process.start()
    try:
        process.join(timeout=45)
        assert process.exitcode == CRASH
    finally:
        if process.is_alive():
            process.kill()
            process.join(timeout=5)
        process.close()


def _interrupted_job(retrain_env, monkeypatch, phase, *, method):
    store, root = retrain_env
    _manual(retrain_env, match=phase == "not_improved")
    for key, value in {
        "ML_ARTIFACT_ROOT": root, "ML_RUNTIME_STATE_DIR": store.root,
        "DATABASE_CONNECTIONS_PATH": root / "connections.json",
        "FEISHU_WEBHOOK": "", "ALERT_EMAIL": "", "UPDATE_CHECK_ENABLED": "false",
    }.items():
        monkeypatch.setenv(key, str(value))
    monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
    monkeypatch.setattr(retrains, "runtime_state", store)
    if phase == "after_registration":
        assert asyncio.run(tasks.schedule_auto_retrain(MODEL, inspection_id="inspection"))
    else:
        assert asyncio.run(tasks.schedule_manual_retrain(MODEL, "inspection", {"source": "prediction_log"}))
    original, = tasks.scheduler.get_jobs()
    tasks.scheduler.remove_job(original.id)
    _run_until_crash(_publish_and_crash, root, phase, method)
    assert (root / "rename_attempt").exists() == (method != "hardlink")
    assert (root / "copy_attempt").exists() == (method == "copy")
    return original


@pytest.mark.parametrize(("phase", "method"), [
    ("after_fit", "hardlink"), ("not_improved", "hardlink"), ("during_dump", "hardlink"),
    ("before_replace", "hardlink"), ("after_replace", "hardlink"), ("after_registration", "hardlink"),
    ("before_replace", "rename"), ("after_replace", "rename"), ("after_registration", "rename"),
    ("before_replace", "copy"), ("after_header_commit", "copy"),
    ("after_replace", "copy"), ("after_registration", "copy"),
])
def test_reconcile_retrain_after_process_dies_during_evaluation_or_publication(
    retrain_env, monkeypatch, phase, method,
):
    store, _ = retrain_env
    original = _interrupted_job(retrain_env, monkeypatch, phase, method=method)
    attempt = original.kwargs["attempt"]
    running, = retrains.snapshot([])
    assert running["job_id"] == attempt["job_id"] and running["status"] == "running"
    candidate, = [row for row in store.list(training.JOB_NAMESPACE) if row["job_id"] != "oldjob"]
    assert candidate["status"] == "completed"
    assert running["training_job_id"] == candidate["job_id"] and "_evaluation" not in running
    path, relative = training._manual_artifact_path(candidate["job_id"])
    published = phase in ("after_header_commit", "after_replace", "after_registration")
    assert path.is_file() == published
    assert candidate["artifact_path"] == (relative if phase == "after_registration" else None)
    signatures = _model_snapshot()
    if phase == "during_dump":
        partial, = training.ARTIFACT_DIR.glob(".retrain-*/model.tmp")
        assert partial.stat().st_size == 64
        assert "_evaluation" not in store.get("mlops_retrains", attempt["job_id"])
    elif phase in ("before_replace", "after_header_commit") or (phase == "after_replace" and method != "rename"):
        source, = training.ARTIFACT_DIR.glob(".retrain-*/model.tmp")
        evidence = store.get("mlops_retrains", attempt["job_id"])["_evaluation"]
        assert file_signature(source)["sha256"] == evidence["sha256"]

    # 恢复和陈旧回调都不能反序列化模型、重新训练或改写已发布的文件。
    monkeypatch.setattr(joblib, "load", Mock(side_effect=AssertionError("恢复不应加载模型")))
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(side_effect=AssertionError("重复训练")))
    monkeypatch.setattr(training, "publish_model", Mock(side_effect=AssertionError("重复发布")))
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    training.recover_interrupted_training_jobs()
    for _ in range(2):
        tasks.restore_retrains()
        assert not tasks.scheduler.get_jobs()
        asyncio.run(original.func(*original.args, **original.kwargs))
        _assert_models_preserved(signatures)
        result, = retrains.snapshot([])
        assert result["job_id"] == attempt["job_id"] and result["kind"] == attempt["kind"]
        assert result["training_job_id"] == candidate["job_id"] and "_evaluation" not in result
        job = store.get(training.JOB_NAMESPACE, candidate["job_id"])
        if published:
            assert result["status"] == "retrained"
            assert result["new_model_id"] == f"manual:{path.stem}"
            assert job["artifact_path"] == relative
            comparison = result["comparison"]
            assert comparison["old_model_id"] == MODEL and comparison["improved"] is True
            assert comparison["metric"] == "roc_auc" and comparison["n_samples"] == 60
            assert comparison["old_value"] == 0.5 < comparison["new_value"]
        elif phase == "not_improved":
            assert result["status"] == "not_improved"
            assert not result.get("new_model_id") and not job["artifact_path"]
            comparison = result["comparison"]
            assert comparison["old_model_id"] == MODEL and comparison["improved"] is False
            assert comparison["old_value"] == comparison["new_value"]
        else:
            assert result["status"] == "interrupted"
            assert not result.get("new_model_id") and not job["artifact_path"]
    if phase == "after_registration":
        assert retrains.was_consumed(MODEL, "inspection") and retrains.was_consumed(MODEL, "review")
        assert not asyncio.run(tasks.schedule_auto_retrain(MODEL, inspection_id="review"))
    joblib.load.assert_not_called()
    tasks.run_auto_retrain.assert_not_called()
    training.publish_model.assert_not_called()
    tasks.send_alert.assert_not_awaited()


@pytest.mark.parametrize("phase", ["during_copy", "before_header_commit"])
def test_interrupted_exclusive_copy_never_enters_registry_or_restarts_training(retrain_env, monkeypatch, phase):
    store, _ = retrain_env
    original = _interrupted_job(retrain_env, monkeypatch, phase, method="copy")
    attempt = original.kwargs["attempt"]
    old_path = training.ARTIFACT_DIR / "old.joblib"
    old_signature = file_signature(old_path)
    # 崩溃后即使目标目录里有残片，也不能把它当成模型提供给注册表。
    monkeypatch.setattr(joblib, "load", Mock(wraps=joblib.load))
    assert [record["model_id"] for record in models.list_model_records()] == [MODEL]
    current = store.get("mlops_retrains", attempt["job_id"])
    assert current["status"] == "running"
    candidate = store.get(training.JOB_NAMESPACE, current["training_job_id"])
    assert candidate["status"] == "completed" and candidate["artifact_path"] is None
    path, _ = training._manual_artifact_path(candidate["job_id"])
    temporary, = training.ARTIFACT_DIR.glob(".retrain-*/model.tmp")
    assert file_signature(temporary)["sha256"] == current["_evaluation"]["sha256"]
    assert manual_training_results.incomplete_candidate(path)
    if phase == "during_copy":
        assert 0 < path.stat().st_size < temporary.stat().st_size
    else:
        assert path.stat().st_size == temporary.stat().st_size
    monkeypatch.setattr(tasks, "run_auto_retrain", Mock(side_effect=AssertionError("重复训练")))
    monkeypatch.setattr(training, "publish_model", Mock(side_effect=AssertionError("重复发布")))
    monkeypatch.setattr(tasks, "send_alert", AsyncMock())
    for _ in range(3):
        monkeypatch.setattr(tasks, "scheduler", AsyncIOScheduler())
        training.recover_interrupted_training_jobs()
        tasks.setup_scheduler()
        assert not tasks.active_retrains(tasks.scheduler.get_jobs())
        asyncio.run(original.func(*original.args, **original.kwargs))
        result, = retrains.snapshot([])
        assert result["job_id"] == attempt["job_id"] and result["status"] == "interrupted"
        assert not result.get("new_model_id")
        assert store.get(training.JOB_NAMESPACE, candidate["job_id"]) == candidate
        assert not path.exists() and not temporary.parent.exists()
        assert [record["model_id"] for record in models.list_model_records()] == [MODEL]
        assert file_signature(old_path) == old_signature
    assert all(call.args[0] == old_path for call in joblib.load.call_args_list)
    tasks.run_auto_retrain.assert_not_called()
    training.publish_model.assert_not_called()
    tasks.send_alert.assert_not_awaited()
