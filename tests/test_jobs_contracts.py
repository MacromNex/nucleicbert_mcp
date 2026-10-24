import json
import os
import sys
import time
from pathlib import Path

import pytest

from src.jobs.manager import JobManager


def _wait_for_status(manager, job_id, expected, timeout=8):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = manager.get_job_status(job_id)
        if last.get("status") in expected:
            return last
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} ended as {last}, expected one of {expected}")


def test_manager_uses_sys_executable_and_json_result(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEICBERT_OUTPUT_ROOT", str(tmp_path))
    script = tmp_path / "executable.py"
    script.write_text(
        "import argparse,json,sys\n"
        "p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args()\n"
        "json.dump({'executable':sys.executable,'argv':sys.argv},open(a.output,'w'))\n"
    )
    manager = JobManager(tmp_path / "jobs")
    submitted = manager.submit_job(str(script), {}, job_name="executable")
    status = _wait_for_status(manager, submitted["job_id"], {"completed"})
    result = manager.get_job_result(submitted["job_id"])

    assert status["status"] == "completed"
    assert result["status"] == "success"
    assert result["result"]["executable"] == sys.executable


def test_checkpoint_result_is_not_json_decoded(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEICBERT_OUTPUT_ROOT", str(tmp_path))
    script = tmp_path / "checkpoint.py"
    script.write_text(
        "import argparse\n"
        "p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args()\n"
        "open(a.output,'wb').write(b'\\x80BINARY-CHECKPOINT')\n"
    )
    manager = JobManager(tmp_path / "jobs")
    submitted = manager.submit_job(
        str(script),
        {},
        job_name="checkpoint",
        output_name="model.ckpt",
        result_kind="checkpoint",
    )
    _wait_for_status(manager, submitted["job_id"], {"completed"})
    result = manager.get_job_result(submitted["job_id"])

    assert result["status"] == "success"
    assert result["result"]["kind"] == "checkpoint"
    assert Path(result["result"]["path"]).is_file()


@pytest.mark.parametrize("job_id", ["../escape", "/data1024/absolute", "not-a-job"])
def test_job_id_path_traversal_is_rejected(tmp_path, job_id):
    manager = JobManager(tmp_path / "jobs")
    assert manager.get_job_status(job_id)["status"] == "error"
    assert manager.get_job_log(job_id)["status"] == "error"
    assert manager.get_job_result(job_id)["status"] == "error"


def test_absolute_job_id_cannot_read_sentinel(tmp_path):
    sentinel_dir = tmp_path / "outside-jobs"
    sentinel_dir.mkdir()
    (sentinel_dir / "job.log").write_text("SENTINEL-READ")
    (sentinel_dir / "metadata.json").write_text(
        json.dumps(
            {
                "job_id": str(sentinel_dir),
                "status": "completed",
                "output_file": str(sentinel_dir / "output.json"),
                "result_kind": "json",
            }
        )
    )
    manager = JobManager(tmp_path / "jobs")

    status = manager.get_job_status(str(sentinel_dir))
    log = manager.get_job_log(str(sentinel_dir))

    assert status["status"] == "error"
    assert log["status"] == "error"
    assert "SENTINEL-READ" not in json.dumps(log)


def test_cancellation_is_terminal(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEICBERT_OUTPUT_ROOT", str(tmp_path))
    script = tmp_path / "sleep.py"
    script.write_text("import time\ntime.sleep(30)\n")
    manager = JobManager(tmp_path / "jobs")
    submitted = manager.submit_job(str(script), {}, job_name="cancel")
    _wait_for_status(manager, submitted["job_id"], {"running"})

    assert manager.cancel_job(submitted["job_id"])["status"] == "success"
    time.sleep(1)

    assert manager.get_job_status(submitted["job_id"])["status"] == "cancelled"


def test_restart_reconciles_running_job(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEICBERT_OUTPUT_ROOT", str(tmp_path))
    script = tmp_path / "sleep-restart.py"
    script.write_text("import time\ntime.sleep(30)\n")
    first = JobManager(tmp_path / "jobs")
    submitted = first.submit_job(str(script), {}, job_name="restart")
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        running = first.get_job_status(submitted["job_id"])
        if running.get("status") == "running" and running.get("pid"):
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"job did not expose a running PID: {running}")
    pid = running["pid"]

    try:
        second = JobManager(tmp_path / "jobs")
        status = second.get_job_status(submitted["job_id"])
        assert status["status"] == "failed"
        assert "restart" in status["error"].lower()
        time.sleep(0.2)
        status_after_worker_exit = second.get_job_status(submitted["job_id"])
        assert "restart" in status_after_worker_exit["error"].lower()
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        if pid:
            try:
                os.kill(pid, 15)
            except ProcessLookupError:
                pass


def test_immediate_cancel_does_not_leave_a_running_process(tmp_path, monkeypatch):
    monkeypatch.setenv("NUCLEICBERT_OUTPUT_ROOT", str(tmp_path))
    script = tmp_path / "immediate-cancel.py"
    script.write_text("import time\ntime.sleep(30)\n")
    manager = JobManager(tmp_path / "jobs")

    submitted = manager.submit_job(str(script), {}, job_name="immediate-cancel")
    assert manager.cancel_job(submitted["job_id"])["status"] == "success"
    time.sleep(0.5)
    status = manager.get_job_status(submitted["job_id"])

    assert status["status"] == "cancelled"
    if status.get("pid"):
        with pytest.raises(ProcessLookupError):
            os.kill(status["pid"], 0)


def test_custom_output_root_does_not_break_jobs_without_output_dir(
    tmp_path, monkeypatch
):
    results_root = tmp_path / "separate-results"
    results_root.mkdir()
    monkeypatch.setenv("NUCLEICBERT_OUTPUT_ROOT", str(results_root))
    script = tmp_path / "separate-root.py"
    script.write_text(
        "import argparse,json\n"
        "p=argparse.ArgumentParser(); p.add_argument('--output',required=True); a=p.parse_args()\n"
        "json.dump({'ok':True},open(a.output,'w'))\n"
    )
    manager = JobManager(tmp_path / "jobs")

    submitted = manager.submit_job(str(script), {}, job_name="separate-root")
    status = _wait_for_status(manager, submitted["job_id"], {"completed"})

    assert status["status"] == "completed"


def test_submit_tool_argument_contracts(monkeypatch):
    import src.server as server

    calls = []

    class FakeJobManager:
        def submit_job(self, **kwargs):
            calls.append(kwargs)
            return {"status": "submitted", "job_id": "deadbeef"}

    monkeypatch.setattr(server, "job_manager", FakeJobManager())

    server.submit_batch_analysis.fn(
        model_file="/data1024/model.pt",
        input_files=["/data1024/a.txt", "/data1024/b.txt"],
        analysis_type="general",
    )
    server.submit_train_structure_model.fn(
        input_file="/data1024/train.csv", epochs=1, batch_size=2
    )
    server.submit_pretrain_model.fn(
        input_file="/data1024/train.txt", epochs=1, batch_size=2
    )

    batch, structure, pretrain = calls
    assert Path(batch["script_path"]).name == "batch_analysis.py"
    assert batch["args"]["sequence_files"] == ["/data1024/a.txt", "/data1024/b.txt"]
    assert structure["args"] == {
        "input": "/data1024/train.csv",
        "epochs": 1,
        "batch_size": 2,
        "learning_rate": 5e-5,
    }
    assert structure["output_name"] == "model.ckpt"
    assert structure["result_kind"] == "checkpoint"
    assert pretrain["output_name"] == "model.ckpt"
    assert pretrain["result_kind"] == "checkpoint"
