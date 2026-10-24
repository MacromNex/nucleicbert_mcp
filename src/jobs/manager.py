"""Job management for long-running tasks."""

import json
import os
import re
import signal
import subprocess
import sys
import threading
import uuid
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional


SCRIPT_DIR = Path(__file__).parent.resolve()
MCP_ROOT = SCRIPT_DIR.parent.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
JOB_ID_PATTERN = re.compile(r"^[0-9a-f]{8}$")


class JobStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class JobManager:
    """Manage isolated background jobs with validated result artifacts."""

    def __init__(
        self,
        jobs_dir: Path = None,
        output_root: Path = None,
    ):
        self.jobs_dir = Path(
            jobs_dir or Path(__file__).parent.parent.parent / "jobs"
        ).resolve()
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.output_root = Path(
            output_root
            or os.environ.get("NUCLEICBERT_OUTPUT_ROOT", str(MCP_ROOT.parent.parent))
        ).resolve()
        self._running_jobs: Dict[str, subprocess.Popen] = {}
        self._lock = threading.RLock()
        self._reconcile_orphaned_jobs()

    def submit_job(
        self,
        script_path: str,
        args: Dict[str, Any],
        job_name: str = None,
        output_name: str = "output.json",
        result_kind: str = "json",
        output_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Submit a job and append a validated ``--output`` argument."""
        script_path = Path(script_path).resolve()
        if not script_path.is_file():
            raise FileNotFoundError(f"Script not found: {script_path}")
        if result_kind not in {"json", "checkpoint"}:
            raise ValueError(f"Unsupported result kind: {result_kind}")

        job_id = self._new_job_id()
        job_dir = self._job_dir(job_id)
        job_dir.mkdir(parents=True, exist_ok=False)

        output_base = Path(output_dir).resolve() if output_dir else job_dir
        if output_dir:
            output_base = output_base / job_id
        output_path = self._validate_output_path(output_base / output_name)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        metadata = {
            "job_id": job_id,
            "job_name": job_name or f"job_{job_id}",
            "script": str(script_path),
            "args": args,
            "status": JobStatus.PENDING.value,
            "submitted_at": datetime.now().isoformat(),
            "started_at": None,
            "completed_at": None,
            "error": None,
            "pid": None,
            "interpreter": sys.executable,
            "output_file": str(output_path),
            "result_kind": result_kind,
        }
        self._save_metadata(job_id, metadata)
        self._start_job(job_id, script_path, args, output_path, result_kind)

        return {
            "status": "submitted",
            "job_id": job_id,
            "message": f"Job submitted. Use get_job_status('{job_id}') to check progress.",
        }

    def _new_job_id(self) -> str:
        while True:
            job_id = uuid.uuid4().hex[:8]
            if not (self.jobs_dir / job_id).exists():
                return job_id

    def _start_job(
        self,
        job_id: str,
        script_path: Path,
        args: Dict[str, Any],
        output_path: Path,
        result_kind: str,
    ) -> None:
        def run_job():
            with self._lock:
                metadata = self._load_metadata(job_id)
                if not metadata or metadata.get("status") == JobStatus.CANCELLED.value:
                    return
                metadata["status"] = JobStatus.RUNNING.value
                metadata["started_at"] = datetime.now().isoformat()
                self._save_metadata(job_id, metadata)

            try:
                cmd = [sys.executable, str(script_path)]
                for key, value in args.items():
                    if value is None or value is False:
                        continue
                    if value is True:
                        cmd.append(f"--{key}")
                    elif isinstance(value, (list, tuple)):
                        cmd.append(f"--{key}")
                        cmd.extend(str(item) for item in value)
                    else:
                        cmd.extend([f"--{key}", str(value)])
                cmd.extend(["--output", str(output_path)])

                env = {**os.environ, "PYTHONPATH": str(SCRIPTS_DIR)}
                log_file = self._job_dir(job_id) / "job.log"
                with open(log_file, "w") as log:
                    process = subprocess.Popen(
                        cmd,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        cwd=str(MCP_ROOT),
                        env=env,
                        start_new_session=True,
                    )
                    with self._lock:
                        self._running_jobs[job_id] = process
                        metadata = self._load_metadata(job_id)
                        if metadata:
                            metadata["pid"] = process.pid
                            self._save_metadata(job_id, metadata)
                    if metadata and metadata.get("status") == JobStatus.CANCELLED.value:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                    process.wait()

                self._finish_job(job_id, process.returncode, output_path, result_kind)
            except Exception as exc:
                with self._lock:
                    metadata = self._load_metadata(job_id)
                    if metadata and metadata.get("status") != JobStatus.CANCELLED.value:
                        metadata["status"] = JobStatus.FAILED.value
                        metadata["error"] = str(exc)
                        metadata["completed_at"] = datetime.now().isoformat()
                        self._save_metadata(job_id, metadata)
                    self._running_jobs.pop(job_id, None)

        thread = threading.Thread(target=run_job, daemon=True)
        thread.start()

    def _finish_job(
        self,
        job_id: str,
        returncode: int,
        output_path: Path,
        result_kind: str,
    ) -> None:
        with self._lock:
            metadata = self._load_metadata(job_id)
            if not metadata or metadata.get("status") in {
                JobStatus.CANCELLED.value,
                JobStatus.FAILED.value,
            }:
                self._running_jobs.pop(job_id, None)
                return

            error = None
            if returncode != 0:
                error = f"Process exited with code {returncode}"
            else:
                error = self._artifact_error(output_path, result_kind)

            metadata["status"] = (
                JobStatus.COMPLETED.value if error is None else JobStatus.FAILED.value
            )
            metadata["error"] = error
            metadata["completed_at"] = datetime.now().isoformat()
            self._save_metadata(job_id, metadata)
            self._running_jobs.pop(job_id, None)

    @staticmethod
    def _artifact_error(path: Path, result_kind: str) -> Optional[str]:
        if not path.is_file() or path.stat().st_size <= 0:
            return "Result output file not found or empty"
        if result_kind == "json":
            try:
                with open(path) as handle:
                    json.load(handle)
            except (OSError, ValueError) as exc:
                return f"Invalid JSON result: {exc}"
        return None

    def get_job_status(self, job_id: str) -> Dict[str, Any]:
        """Get status for a validated job identifier."""
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}

        result = {
            "job_id": job_id,
            "job_name": metadata.get("job_name"),
            "status": metadata["status"],
            "submitted_at": metadata.get("submitted_at"),
            "started_at": metadata.get("started_at"),
            "completed_at": metadata.get("completed_at"),
            "pid": metadata.get("pid"),
        }
        if metadata["status"] in {JobStatus.FAILED.value, JobStatus.CANCELLED.value}:
            result["error"] = metadata.get("error")
        return result

    def get_job_result(self, job_id: str) -> Dict[str, Any]:
        """Get a JSON result or checkpoint artifact descriptor."""
        metadata = self._load_metadata(job_id)
        if not metadata:
            return {"status": "error", "error": f"Job {job_id} not found"}
        if metadata["status"] != JobStatus.COMPLETED.value:
            return {
                "status": "error",
                "error": f"Job not completed. Current status: {metadata['status']}",
            }

        output_file = Path(metadata["output_file"])
        error = self._artifact_error(output_file, metadata["result_kind"])
        if error:
            return {"status": "error", "error": error}
        result_kind = metadata["result_kind"]
        if result_kind == "checkpoint":
            return {
                "status": "success",
                "result": {
                    "kind": "checkpoint",
                    "path": str(output_file),
                    "size": output_file.stat().st_size,
                },
            }
        with open(output_file) as handle:
            result = json.load(handle)
        return {"status": "success", "result": result}

    def get_job_log(self, job_id: str, tail: int = 50) -> Dict[str, Any]:
        """Return the requested tail of a job log."""
        job_dir = self._job_dir(job_id)
        if job_dir is None:
            return {"status": "error", "error": f"Invalid job id: {job_id}"}
        if not isinstance(tail, int) or tail < 0:
            return {"status": "error", "error": "tail must be a non-negative integer"}
        log_file = job_dir / "job.log"
        if not log_file.exists():
            return {"status": "error", "error": f"Log not found for job {job_id}"}
        try:
            with open(log_file) as handle:
                lines = handle.readlines()
            return {
                "status": "success",
                "job_id": job_id,
                "log_lines": lines[-tail:] if tail else lines,
                "total_lines": len(lines),
            }
        except Exception as exc:
            return {"status": "error", "error": f"Failed to read log: {exc}"}

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        """Cancel a job and preserve ``cancelled`` as a terminal state."""
        job_dir = self._job_dir(job_id)
        if job_dir is None:
            return {"status": "error", "error": f"Invalid job id: {job_id}"}
        with self._lock:
            metadata = self._load_metadata(job_id)
            if not metadata:
                return {"status": "error", "error": f"Job {job_id} not found"}
            if metadata["status"] == JobStatus.CANCELLED.value:
                return {"status": "success", "message": f"Job {job_id} cancelled"}
            if metadata["status"] in {
                JobStatus.COMPLETED.value,
                JobStatus.FAILED.value,
            }:
                return {
                    "status": "error",
                    "error": f"Job {job_id} is {metadata['status']}, cannot cancel",
                }

            metadata["status"] = JobStatus.CANCELLED.value
            metadata["completed_at"] = datetime.now().isoformat()
            self._save_metadata(job_id, metadata)

            process = self._running_jobs.get(job_id)
            if process and process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            return {"status": "success", "message": f"Job {job_id} cancelled"}

    def list_jobs(self, status: Optional[str] = None) -> Dict[str, Any]:
        """List jobs, optionally filtered by a valid status."""
        valid_statuses = {item.value for item in JobStatus}
        if status is not None and status not in valid_statuses:
            return {"status": "error", "error": f"Unknown job status: {status}"}
        jobs = []
        try:
            for job_dir in self.jobs_dir.iterdir():
                if not job_dir.is_dir() or not JOB_ID_PATTERN.fullmatch(job_dir.name):
                    continue
                metadata = self._load_metadata(job_dir.name)
                if metadata and (status is None or metadata["status"] == status):
                    jobs.append(
                        {
                            "job_id": metadata["job_id"],
                            "job_name": metadata.get("job_name"),
                            "status": metadata["status"],
                            "submitted_at": metadata.get("submitted_at"),
                            "started_at": metadata.get("started_at"),
                            "completed_at": metadata.get("completed_at"),
                        }
                    )
            jobs.sort(key=lambda item: item.get("submitted_at", ""), reverse=True)
            return {"status": "success", "jobs": jobs, "total": len(jobs)}
        except Exception as exc:
            return {"status": "error", "error": f"Failed to list jobs: {exc}"}

    def _job_dir(self, job_id: str) -> Optional[Path]:
        if not isinstance(job_id, str) or not JOB_ID_PATTERN.fullmatch(job_id):
            return None
        return self.jobs_dir / job_id

    def _validate_output_path(self, path: Path) -> Path:
        resolved = Path(path).expanduser().resolve()
        allowed_roots = (self.output_root, self.jobs_dir)
        if not any(resolved.is_relative_to(root) for root in allowed_roots):
            raise ValueError(
                "Output path must remain under an approved root: "
                f"{resolved}"
            )
        return resolved

    def _reconcile_orphaned_jobs(self) -> None:
        for job_dir in self.jobs_dir.iterdir():
            if not job_dir.is_dir() or not JOB_ID_PATTERN.fullmatch(job_dir.name):
                continue
            metadata = self._load_metadata(job_dir.name)
            if not metadata or metadata.get("status") not in {
                JobStatus.PENDING.value,
                JobStatus.RUNNING.value,
            }:
                continue
            pid = metadata.get("pid")
            if pid and self._pid_matches_job(pid, metadata):
                try:
                    os.killpg(pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            metadata["status"] = JobStatus.FAILED.value
            metadata["error"] = "Server restarted before job completion"
            metadata["completed_at"] = datetime.now().isoformat()
            self._save_metadata(job_dir.name, metadata)

    @staticmethod
    def _pid_matches_job(pid: int, metadata: Dict[str, Any]) -> bool:
        cmdline_path = Path(f"/proc/{pid}/cmdline")
        if not cmdline_path.exists():
            return False
        try:
            cmdline = cmdline_path.read_bytes().replace(b"\0", b" ").decode(
                errors="replace"
            )
        except OSError:
            return False
        return (
            str(metadata.get("script")) in cmdline
            and str(metadata.get("output_file")) in cmdline
        )

    def _save_metadata(self, job_id: str, metadata: Dict) -> None:
        job_dir = self._job_dir(job_id)
        if job_dir is None:
            raise ValueError(f"Invalid job id: {job_id}")
        meta_file = job_dir / "metadata.json"
        meta_file.parent.mkdir(parents=True, exist_ok=True)
        temporary = meta_file.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(metadata, indent=2) + "\n")
            temporary.replace(meta_file)
        except Exception as exc:
            print(
                f"Warning: Failed to save metadata for job {job_id}: {exc}",
                file=sys.stderr,
            )
            raise

    def _load_metadata(self, job_id: str) -> Optional[Dict]:
        job_dir = self._job_dir(job_id)
        if job_dir is None:
            return None
        meta_file = job_dir / "metadata.json"
        if not meta_file.exists():
            return None
        try:
            return json.loads(meta_file.read_text())
        except Exception as exc:
            print(
                f"Warning: Failed to load metadata for job {job_id}: {exc}",
                file=sys.stderr,
            )
            return None


job_manager = JobManager()
