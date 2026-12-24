#!/usr/bin/env python3
"""Detached, resumable validation-to-test workflow for reviewer inference.

The workflow is the single process that should be launched with ``nohup`` and
``setsid``.  It runs the split supervisors as child process groups, freezes the
validation evidence, materializes the locked test matrix, runs test exactly
once under that identity, and refuses to generate the report unless every
contract check succeeds.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


if __package__ in {None, ""}:
    REPO_ROOT = Path(__file__).resolve().parents[4]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

from biosynergy.task.analysis.reviewer_inference.contract import (
    SCHEMA_VERSION,
    ContractError,
    atomic_write_json,
    atomic_write_text,
    read_json,
)
from biosynergy.task.analysis.reviewer_inference.protocol import (
    load_protocol,
    lock_protocol,
    make_jobs,
    validate_jobs_document,
    validate_lock_evidence,
)
from biosynergy.task.analysis.reviewer_inference.report import build_report


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


class ReviewerWorkflow:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.candidate_path = args.candidate.expanduser().resolve()
        self.candidate_document, self.protocol = load_protocol(
            self.candidate_path, require_state="candidate"
        )
        self.protocol_hash = str(self.candidate_document["protocol_hash"])
        self.validation_jobs_path = args.validation_jobs.expanduser().resolve()
        self.validation_jobs = validate_jobs_document(
            self.validation_jobs_path, protocol_hash=self.protocol_hash
        )
        if self.validation_jobs.get("split") != "valid":
            raise ContractError("--validation-jobs must describe the valid split")
        embedded_protocol = Path(str(self.validation_jobs.get("protocol_file", ""))).resolve()
        if embedded_protocol != self.candidate_path:
            raise ContractError("Validation jobs do not point to the supplied candidate")
        evaluator_pythons = {
            str(job["command"][0]) for job in self.validation_jobs["jobs"]
        }
        if len(evaluator_pythons) != 1:
            raise ContractError("Validation jobs use more than one evaluator Python")
        self.evaluator_python = args.evaluator_python or next(iter(evaluator_pythons))
        self.run_dir = self.candidate_path.parents[1]
        self.logs_dir = self.run_dir / "logs"
        self.supervisor_manifest_path = self.run_dir / "manifest.json"
        self.locked_protocol_path = self.candidate_path.parent / "protocol_lock.json"
        self.test_jobs_path = self.candidate_path.parent / "jobs.test.json"
        self.workflow_manifest_path = self.run_dir / "workflow_manifest.json"
        self.workflow_heartbeat_path = self.run_dir / "workflow_heartbeat.json"
        self.workflow_event_log = self.logs_dir / "workflow_stages.log"
        self._file_lock: Any = None
        self._state_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._child: subprocess.Popen[Any] | None = None
        self.manifest = self._initial_manifest()

    def _initial_manifest(self) -> dict[str, Any]:
        if self.workflow_manifest_path.is_file():
            manifest = read_json(self.workflow_manifest_path)
            if manifest.get("protocol_hash") != self.protocol_hash:
                raise ContractError("Existing workflow manifest belongs to another protocol")
        else:
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "run_id": self.protocol["run_id"],
                "protocol_hash": self.protocol_hash,
                "created_at_utc": utc_now(),
                "stages": {},
            }
        manifest.update(
            {
                "updated_at_utc": utc_now(),
                "state": "initializing",
                "pid": os.getpid(),
                "pgid": os.getpgrp(),
                "candidate": str(self.candidate_path),
                "validation_jobs": str(self.validation_jobs_path),
                "locked_protocol": str(self.locked_protocol_path),
                "test_jobs": str(self.test_jobs_path),
                "supervisor_manifest": str(self.supervisor_manifest_path),
                "jobs_per_gpu": int(self.args.jobs_per_gpu),
            }
        )
        return manifest

    def _acquire_lock(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.run_dir / "workflow.lock"
        self._file_lock = lock_path.open("a+")
        try:
            fcntl.flock(self._file_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ContractError(f"Another workflow holds {lock_path}") from exc
        self._file_lock.seek(0)
        self._file_lock.truncate()
        self._file_lock.write(
            f"pid={os.getpid()} pgid={os.getpgrp()} at={utc_now()}\n"
        )
        self._file_lock.flush()

    def _write_manifest(self) -> None:
        with self._state_lock:
            self.manifest["updated_at_utc"] = utc_now()
            atomic_write_json(self.workflow_manifest_path, self.manifest)

    def _log(self, message: str) -> None:
        line = f"[{utc_now()}] {message}"
        print(line, flush=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with self.workflow_event_log.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    def _stage_start(
        self,
        name: str,
        *,
        command: Sequence[str] | None = None,
        log: Path | None = None,
    ) -> None:
        with self._state_lock:
            stage = self.manifest.setdefault("stages", {}).setdefault(name, {})
            attempts = int(stage.get("attempts", 0)) + 1
            stage.update(
                {
                    "state": "running",
                    "attempts": attempts,
                    "started_at_utc": utc_now(),
                    "command": list(command) if command is not None else None,
                    "log": str(log) if log is not None else None,
                }
            )
            self.manifest["state"] = "running"
            self.manifest["current_stage"] = name
            self._write_manifest()
        self._log(f"START {name}")

    def _stage_end(self, name: str, *, state: str, **details: Any) -> None:
        with self._state_lock:
            stage = self.manifest.setdefault("stages", {}).setdefault(name, {})
            stage.update(state=state, ended_at_utc=utc_now(), **details)
            self._write_manifest()
        self._log(f"{state.upper()} {name}")

    def _heartbeat(self) -> None:
        while not self._stop_event.wait(float(self.args.heartbeat_seconds)):
            with self._state_lock:
                child = self._child
                payload = {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": self.protocol["run_id"],
                    "protocol_hash": self.protocol_hash,
                    "pid": os.getpid(),
                    "pgid": os.getpgrp(),
                    "updated_at_utc": utc_now(),
                    "state": self.manifest.get("state"),
                    "current_stage": self.manifest.get("current_stage"),
                    "jobs_per_gpu": int(self.args.jobs_per_gpu),
                    "child_pid": child.pid if child is not None else None,
                    "child_running": child is not None and child.poll() is None,
                }
            atomic_write_json(self.workflow_heartbeat_path, payload)

    def _signal(self, signum: int, _frame: Any) -> None:
        self._log(f"SIGNAL {signum}; forwarding to active stage")
        self._stop_event.set()
        with self._state_lock:
            child = self._child
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def _supervisor_command(self, jobs_path: Path) -> list[str]:
        command = [
            sys.executable,
            "-m",
            "biosynergy.task.analysis.reviewer_inference.supervisor",
            "--jobs",
            str(jobs_path),
            "--gpus",
            str(self.args.gpus),
            "--jobs-per-gpu",
            str(self.args.jobs_per_gpu),
            "--cpu-affinity",
            str(self.args.cpu_affinity),
            "--cpu-quota",
            str(self.args.cpu_quota),
            "--min-free-mib",
            str(self.args.min_free_mib),
            "--gpu-poll-seconds",
            str(self.args.gpu_poll_seconds),
            "--gpu-wait-timeout",
            str(self.args.gpu_wait_timeout),
            "--heartbeat-seconds",
            str(self.args.heartbeat_seconds),
        ]
        if self.args.skip_input_checksums:
            command.append("--skip-input-checksums")
        return command

    def _run_supervisor(self, split: str, jobs_path: Path) -> None:
        command = self._supervisor_command(jobs_path)
        log_path = self.logs_dir / f"master.{split}.log"
        stage_name = f"supervisor_{split}"
        self._stage_start(stage_name, command=command, log=log_path)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab", buffering=0) as handle:
            handle.write(
                f"\n[{utc_now()}] workflow attempt\n"
                f"command={json.dumps(command, ensure_ascii=False)}\n".encode("utf-8")
            )
            child = subprocess.Popen(
                command,
                cwd=Path(self.protocol["repository_root"]),
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            with self._state_lock:
                self._child = child
            return_code = int(child.wait())
            with self._state_lock:
                self._child = None
        if return_code != 0:
            self._stage_end(stage_name, state="failed", return_code=return_code)
            raise ContractError(f"{split} supervisor failed with return code {return_code}")
        self._stage_end(stage_name, state="succeeded", return_code=return_code)

    def _load_or_create_lock(self) -> tuple[dict[str, Any], Mapping[str, Any]]:
        stage = "lock_protocol"
        self._stage_start(stage)
        if self.locked_protocol_path.is_file():
            document, protocol = load_protocol(
                self.locked_protocol_path, require_state="locked"
            )
            if document["protocol_hash"] != self.protocol_hash:
                raise ContractError("Existing protocol lock differs from candidate")
            validate_lock_evidence(document)
            self._stage_end(stage, state="succeeded", resumed_existing=True)
            return document, protocol
        path = lock_protocol(
            self.candidate_path,
            validation_jobs_path=self.validation_jobs_path,
            supervisor_manifest_path=self.supervisor_manifest_path,
            output=self.locked_protocol_path,
        )
        document, protocol = load_protocol(path, require_state="locked")
        validate_lock_evidence(document)
        self._stage_end(stage, state="succeeded", resumed_existing=False)
        return document, protocol

    def _load_or_create_test_jobs(self) -> Path:
        stage = "materialize_test_jobs"
        self._stage_start(stage)
        if self.test_jobs_path.is_file():
            jobs = validate_jobs_document(
                self.test_jobs_path, protocol_hash=self.protocol_hash
            )
            if jobs.get("split") != "test":
                raise ContractError("Existing jobs.test.json does not describe test")
            if Path(str(jobs.get("protocol_file", ""))).resolve() != self.locked_protocol_path:
                raise ContractError("Existing test jobs do not point to protocol_lock.json")
            resumed = True
        else:
            make_jobs(
                self.locked_protocol_path,
                split="test",
                python=str(self.evaluator_python),
                output=self.test_jobs_path,
            )
            resumed = False
        self._stage_end(stage, state="succeeded", resumed_existing=resumed)
        return self.test_jobs_path

    def dry_run(self) -> int:
        plan = {
            "run_dir": str(self.run_dir),
            "candidate": str(self.candidate_path),
            "validation_jobs": str(self.validation_jobs_path),
            "locked_protocol": str(self.locked_protocol_path),
            "test_jobs": str(self.test_jobs_path),
            "evaluator_python": str(self.evaluator_python),
            "jobs_per_gpu": int(self.args.jobs_per_gpu),
            "stages": [
                {
                    "stage": "supervisor_valid",
                    "command": self._supervisor_command(self.validation_jobs_path),
                },
                {"stage": "lock_protocol"},
                {"stage": "materialize_test_jobs"},
                {
                    "stage": "supervisor_test",
                    "command": self._supervisor_command(self.test_jobs_path),
                },
                {"stage": "report_test"},
            ],
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    def run(self) -> int:
        self._acquire_lock()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.run_dir / "workflow.pid", f"{os.getpid()}\n")
        atomic_write_text(self.run_dir / "workflow.pgid", f"{os.getpgrp()}\n")
        signal.signal(signal.SIGTERM, self._signal)
        signal.signal(signal.SIGINT, self._signal)
        self.manifest["state"] = "running"
        self._write_manifest()
        heartbeat = threading.Thread(
            target=self._heartbeat, name="workflow-heartbeat", daemon=True
        )
        heartbeat.start()
        try:
            if self.locked_protocol_path.is_file():
                document, _ = load_protocol(
                    self.locked_protocol_path, require_state="locked"
                )
                if document["protocol_hash"] != self.protocol_hash:
                    raise ContractError("Existing protocol lock differs from candidate")
                validate_lock_evidence(document)
                self._stage_end(
                    "supervisor_valid",
                    state="succeeded",
                    resumed_from_locked_evidence=True,
                )
            else:
                self._run_supervisor("valid", self.validation_jobs_path)
            self._load_or_create_lock()
            test_jobs = self._load_or_create_test_jobs()
            self._run_supervisor("test", test_jobs)
            report_stage = "report_test"
            self._stage_start(report_stage)
            report_path = build_report(
                protocol_path=self.locked_protocol_path,
                jobs_path=test_jobs,
                supervisor_manifest_path=self.supervisor_manifest_path,
                split="test",
            )
            self._stage_end(
                report_stage, state="succeeded", report_path=str(report_path)
            )
            with self._state_lock:
                self.manifest.update(
                    state="succeeded",
                    current_stage=None,
                    completed_at_utc=utc_now(),
                    report_path=str(report_path),
                )
                self._write_manifest()
            self._log(f"WORKFLOW SUCCEEDED report={report_path}")
            return 0
        except Exception as exc:
            with self._state_lock:
                self.manifest.update(
                    state="failed",
                    failed_at_utc=utc_now(),
                    error=f"{type(exc).__name__}: {exc}",
                )
                current = self.manifest.get("current_stage")
                if current:
                    stage = self.manifest.setdefault("stages", {}).setdefault(
                        str(current), {}
                    )
                    if stage.get("state") == "running":
                        stage.update(state="failed", ended_at_utc=utc_now())
                self._write_manifest()
            self._log(f"WORKFLOW FAILED {type(exc).__name__}: {exc}")
            if isinstance(exc, ContractError):
                return 2
            raise
        finally:
            self._stop_event.set()
            heartbeat.join(timeout=2)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--validation-jobs", type=Path, required=True)
    parser.add_argument("--evaluator-python")
    parser.add_argument("--gpus", default="1,3")
    parser.add_argument(
        "--jobs-per-gpu",
        type=int,
        choices=(1, 2),
        default=1,
        help="Concurrent evaluator slots per physical GPU (default: 1).",
    )
    parser.add_argument("--cpu-affinity", default="8-11;12-15")
    parser.add_argument("--cpu-quota", type=int, default=300)
    parser.add_argument("--min-free-mib", type=int, default=60 * 1024)
    parser.add_argument("--gpu-poll-seconds", type=float, default=30.0)
    parser.add_argument("--gpu-wait-timeout", type=float, default=0.0)
    parser.add_argument("--heartbeat-seconds", type=float, default=60.0)
    parser.add_argument("--skip-input-checksums", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        workflow = ReviewerWorkflow(args)
        return workflow.dry_run() if args.dry_run else workflow.run()
    except ContractError as exc:
        print(f"[reviewer-workflow] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
