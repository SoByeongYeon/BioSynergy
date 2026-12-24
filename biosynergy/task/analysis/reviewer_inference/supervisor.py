#!/usr/bin/env python3
"""Resumable two-GPU FIFO supervisor for reviewer inference jobs.

This process is designed to be launched as ``nohup setsid ... run``.  Each
physical GPU receives one independent single-GPU worker; CUDA is remapped so
the evaluator always sees the selected device as ``cuda:0``.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import json
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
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
    success_marker_issue,
    verify_artifact,
)
from biosynergy.task.analysis.reviewer_inference.protocol import (
    load_protocol,
    validate_lock_evidence,
    validate_jobs_document,
)


OOM_PATTERN = re.compile(
    r"CUDA out of memory|torch\.OutOfMemoryError|CUDNN_STATUS_ALLOC_FAILED",
    flags=re.IGNORECASE,
)
QUOTA_FAILURE_PATTERN = re.compile(
    r"Failed to connect to bus|Failed to start transient scope|not been booted with systemd",
    flags=re.IGNORECASE,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _parse_csv_ints(raw: str, *, name: str) -> list[int]:
    try:
        values = [int(part.strip()) for part in raw.split(",") if part.strip()]
    except ValueError as exc:
        raise ContractError(f"{name} must be comma-separated integers") from exc
    if not values or len(values) != len(set(values)) or any(value < 0 for value in values):
        raise ContractError(f"{name} must contain distinct non-negative integers")
    return values


def _parse_affinities(raw: str, expected: int) -> list[str]:
    values = [part.strip() for part in raw.split(";") if part.strip()]
    if len(values) != expected:
        raise ContractError(
            f"Expected {expected} semicolon-separated CPU affinities, got {values!r}"
        )
    if any(not re.fullmatch(r"[0-9,-]+", value) for value in values):
        raise ContractError(f"Invalid taskset CPU affinity: {values!r}")
    return values


def _parse_jobs_per_gpu(value: int) -> int:
    parsed = int(value)
    if parsed not in {1, 2}:
        raise ContractError("jobs-per-gpu must be 1 or 2")
    return parsed


def _tail(path: Path, max_bytes: int = 256 * 1024) -> str:
    try:
        with path.open("rb") as handle:
            handle.seek(0, os.SEEK_END)
            size = handle.tell()
            handle.seek(max(0, size - max_bytes))
            return handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _replace_option(command: list[str], option: str, value: int) -> list[str]:
    updated = list(command)
    try:
        index = updated.index(option)
    except ValueError:
        updated.extend([option, str(value)])
    else:
        if index + 1 >= len(updated):
            raise ContractError(f"Command option has no value: {option}")
        updated[index + 1] = str(value)
    return updated


def _option_int(command: list[str], option: str, default: int) -> int:
    try:
        index = command.index(option)
        return int(command[index + 1])
    except (ValueError, IndexError):
        return default


class Supervisor:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.jobs_path = args.jobs.resolve()
        self.jobs_document = validate_jobs_document(self.jobs_path)
        self.protocol_path = Path(self.jobs_document["protocol_file"]).resolve()
        self.protocol_document, self.protocol = load_protocol(self.protocol_path)
        if self.jobs_document["protocol_hash"] != self.protocol_document["protocol_hash"]:
            raise ContractError("Jobs and protocol hashes differ")
        if self.jobs_document["split"] == "test" and self.protocol_document.get("state") != "locked":
            raise ContractError("Test execution requires protocol_lock.json with state=locked")
        if self.jobs_document["split"] == "test":
            validate_lock_evidence(self.protocol_document)
        self.run_dir = self.protocol_path.parents[1]
        self.logs_dir = self.run_dir / "logs"
        self.manifest_path = self.run_dir / "manifest.json"
        self.status_path = self.run_dir / "status.tsv"
        self.heartbeat_path = self.run_dir / "heartbeat.json"
        self.gpus = _parse_csv_ints(args.gpus, name="gpus")
        self.affinities = _parse_affinities(args.cpu_affinity, len(self.gpus))
        self.jobs_per_gpu = _parse_jobs_per_gpu(args.jobs_per_gpu)
        self.stop_event = threading.Event()
        self.state_lock = threading.RLock()
        self.active: dict[tuple[int, int], dict[str, Any]] = {}
        self.gpu_admission_locks = {gpu: threading.Lock() for gpu in self.gpus}
        self.queue: queue.PriorityQueue[tuple[int, int, dict[str, Any]]] = queue.PriorityQueue()
        self.manifest = self._initial_manifest()
        self._lock_handle: Any = None

    def _initial_manifest(self) -> dict[str, Any]:
        existing: dict[str, Any] | None = None
        if self.manifest_path.is_file():
            existing = read_json(self.manifest_path)
            if existing.get("protocol_hash") != self.jobs_document["protocol_hash"]:
                raise ContractError("Existing manifest belongs to a different protocol")
        manifest = existing or {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.jobs_document["run_id"],
            "protocol_hash": self.jobs_document["protocol_hash"],
            "created_at_utc": utc_now(),
            "jobs": {},
            "warnings": [],
        }
        manifest["updated_at_utc"] = utc_now()
        manifest["supervisor"] = {
            "pid": os.getpid(),
            "pgid": os.getpgrp(),
            "jobs_file": str(self.jobs_path),
            "physical_gpus": self.gpus,
            "jobs_per_gpu": self.jobs_per_gpu,
            "worker_capacity": len(self.gpus) * self.jobs_per_gpu,
            "cpu_affinities": self.affinities,
            "cpu_quota_percent": int(self.args.cpu_quota),
            "state": "initializing",
        }
        statuses = manifest.setdefault("jobs", {})
        for job in self.jobs_document["jobs"]:
            current = statuses.get(job["job_id"], {})
            statuses[job["job_id"]] = {
                "job_id": job["job_id"],
                "run_hash": job["run_hash"],
                "analysis": job["analysis"],
                "split": job["split"],
                "dataset": job["dataset"],
                "task": job["task"],
                "model_label": job["model_label"],
                "output_dir": job["output_dir"],
                "state": current.get("state", "pending"),
                "attempts": current.get("attempts", []),
            }
        return manifest

    def _acquire_lock(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.run_dir / "supervisor.lock"
        self._lock_handle = lock_path.open("a+")
        try:
            fcntl.flock(self._lock_handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ContractError(f"Another supervisor holds {lock_path}") from exc
        self._lock_handle.seek(0)
        self._lock_handle.truncate()
        self._lock_handle.write(f"pid={os.getpid()} pgid={os.getpgrp()} at={utc_now()}\n")
        self._lock_handle.flush()

    def _write_state(self) -> None:
        with self.state_lock:
            self.manifest["updated_at_utc"] = utc_now()
            atomic_write_json(self.manifest_path, self.manifest)
            rows = [
                "job_id\tstate\tphysical_gpu\tgpu_slot\tchild_pid\tattempts\t"
                "return_code\tupdated_at_utc"
            ]
            for job_id in sorted(self.manifest["jobs"]):
                status = self.manifest["jobs"][job_id]
                attempts = status.get("attempts", [])
                return_code = attempts[-1].get("return_code", "") if attempts else ""
                rows.append(
                    "\t".join(
                        [
                            job_id,
                            str(status.get("state", "")),
                            str(status.get("physical_gpu", "")),
                            str(status.get("gpu_slot", "")),
                            str(status.get("child_pid", "")),
                            str(len(attempts)),
                            str(return_code),
                            str(status.get("updated_at_utc", "")),
                        ]
                    )
                )
            atomic_write_text(self.status_path, "\n".join(rows) + "\n")

    @staticmethod
    def _parent_pid(pid: int) -> int | None:
        """Read PPID from procfs without depending on psutil."""

        try:
            raw = Path(f"/proc/{int(pid)}/stat").read_text(encoding="utf-8")
            fields = raw[raw.rfind(")") + 2 :].split()
            return int(fields[1]) if len(fields) > 1 else None
        except (OSError, ValueError):
            return None

    @staticmethod
    def _pid_run_hash(pid: int) -> str | None:
        try:
            values = Path(f"/proc/{int(pid)}/environ").read_bytes().split(b"\0")
        except OSError:
            return None
        prefix = b"BIOSYNERGY_RUN_HASH="
        for value in values:
            if value.startswith(prefix):
                return value[len(prefix) :].decode("ascii", errors="ignore") or None
        return None

    def _pid_belongs_to_record(self, pid: int, record: Mapping[str, Any]) -> bool:
        process = record["process"]
        root_pid = int(process.pid)
        if int(pid) == root_pid:
            return True
        try:
            if os.getpgid(int(pid)) == root_pid:
                return True
        except (OSError, ProcessLookupError):
            pass
        current = int(pid)
        visited: set[int] = set()
        for _ in range(64):
            if current == root_pid:
                return True
            if current <= 1 or current in visited:
                break
            visited.add(current)
            parent = self._parent_pid(current)
            if parent is None:
                break
            current = parent
        run_hash = self._pid_run_hash(int(pid))
        return bool(run_hash and run_hash == record.get("run_hash"))

    def _active_records(self, physical_gpu: int | None = None) -> list[dict[str, Any]]:
        with self.state_lock:
            return [
                record
                for (gpu, _slot), record in self.active.items()
                if physical_gpu is None or gpu == physical_gpu
            ]

    def _classify_compute_pids(
        self, physical_gpu: int, pids: Sequence[int]
    ) -> tuple[list[int], list[int]]:
        records = self._active_records(physical_gpu)
        owned: list[int] = []
        external: list[int] = []
        for pid in sorted({int(value) for value in pids}):
            if any(self._pid_belongs_to_record(pid, record) for record in records):
                owned.append(pid)
            else:
                external.append(pid)
        return owned, external

    def _heartbeat_payload(self) -> dict[str, Any]:
        gpu_status: dict[str, Any] = {}
        for gpu in self.gpus:
            try:
                uuid, free_mib, pids = self._gpu_snapshot(gpu)
                owned, external = self._classify_compute_pids(gpu, pids)
                gpu_status[str(gpu)] = {
                    "uuid": uuid,
                    "free_mib": free_mib,
                    "compute_pids": pids,
                    "owned_compute_pids": owned,
                    "external_compute_pids": external,
                    "active_slots": len(self._active_records(gpu)),
                }
            except Exception as exc:  # monitoring must not stop active jobs
                gpu_status[str(gpu)] = {"error": f"{type(exc).__name__}: {exc}"}
        with self.state_lock:
            active = {
                f"{gpu}:{slot}": {
                    "physical_gpu": gpu,
                    "gpu_slot": slot,
                    "pid": int(record["process"].pid),
                    "running": record["process"].poll() is None,
                    "job_id": record["job_id"],
                    "run_hash": record["run_hash"],
                    "started_at_utc": record["started_at_utc"],
                }
                for (gpu, slot), record in self.active.items()
            }
            states: dict[str, int] = {}
            for status in self.manifest["jobs"].values():
                state = str(status.get("state", "unknown"))
                states[state] = states.get(state, 0) + 1
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.jobs_document["run_id"],
            "protocol_hash": self.jobs_document["protocol_hash"],
            "pid": os.getpid(),
            "pgid": os.getpgrp(),
            "updated_at_utc": utc_now(),
            "jobs_per_gpu": self.jobs_per_gpu,
            "worker_capacity": len(self.gpus) * self.jobs_per_gpu,
            "active": active,
            "gpus": gpu_status,
            "job_states": states,
        }

    def _heartbeat(self) -> None:
        while not self.stop_event.wait(float(self.args.heartbeat_seconds)):
            atomic_write_json(self.heartbeat_path, self._heartbeat_payload())

    def _validate_inputs_once(self) -> None:
        seen: set[str] = set()
        for job in self.jobs_document["jobs"]:
            for record in job["inputs"].values():
                key = str(record["sha256"])
                if key in seen:
                    continue
                verify_artifact(record, verify_checksum=not self.args.skip_input_checksums)
                seen.add(key)

    def _gpu_snapshot(self, physical_gpu: int) -> tuple[str, int, list[int]]:
        query = subprocess.run(
            [
                "nvidia-smi",
                "-i",
                str(physical_gpu),
                "--query-gpu=uuid,memory.free",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        line = query.stdout.strip().splitlines()
        if len(line) != 1 or "," not in line[0]:
            raise ContractError(f"Unexpected nvidia-smi output for GPU {physical_gpu}")
        uuid, free_raw = [part.strip() for part in line[0].split(",", 1)]
        compute = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=gpu_uuid,pid",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        pids: list[int] = []
        for raw in compute.stdout.splitlines():
            if "," not in raw:
                continue
            app_uuid, pid_raw = [part.strip() for part in raw.split(",", 1)]
            if app_uuid == uuid:
                try:
                    pids.append(int(pid_raw))
                except ValueError:
                    continue
        return uuid, int(float(free_raw)), pids

    def _wait_for_gpu(self, physical_gpu: int) -> tuple[str, int]:
        started = time.monotonic()
        while not self.stop_event.is_set():
            try:
                uuid, free_mib, pids = self._gpu_snapshot(physical_gpu)
            except (OSError, subprocess.CalledProcessError) as exc:
                raise ContractError(f"nvidia-smi failed for GPU {physical_gpu}: {exc}") from exc
            owned, external = self._classify_compute_pids(physical_gpu, pids)
            if not external and free_mib >= int(self.args.min_free_mib):
                return uuid, free_mib
            timeout = float(self.args.gpu_wait_timeout)
            if timeout > 0 and time.monotonic() - started >= timeout:
                raise ContractError(
                    f"Timed out waiting for GPU {physical_gpu}: free={free_mib} MiB, "
                    f"owned_pids={owned}, external_pids={external}"
                )
            print(
                f"[GPU-WAIT] gpu={physical_gpu} free_mib={free_mib} "
                f"owned_pids={owned} external_pids={external}",
                flush=True,
            )
            self.stop_event.wait(float(self.args.gpu_poll_seconds))
        raise ContractError("Supervisor stopping while waiting for GPU")

    def _wait_for_slot_gpu_registration(
        self,
        physical_gpu: int,
        slot_key: tuple[int, int],
        process: subprocess.Popen[Any],
    ) -> bool:
        """Hold GPU admission until this exact slot is visible to nvidia-smi.

        This removes the race where both slots observe pre-allocation free
        memory and start together.  If an evaluator exits before opening CUDA,
        the admission lock is released and its normal failure path handles it.
        """

        if self.jobs_per_gpu == 1:
            return True
        while not self.stop_event.is_set() and process.poll() is None:
            try:
                _uuid, _free_mib, pids = self._gpu_snapshot(physical_gpu)
            except (OSError, subprocess.CalledProcessError, ContractError):
                self.stop_event.wait(1.0)
                continue
            with self.state_lock:
                record = self.active.get(slot_key)
            if record is not None and any(
                self._pid_belongs_to_record(pid, record) for pid in pids
            ):
                return True
            self.stop_event.wait(1.0)
        return False

    def _base_prefix(self, affinity: str, *, quota: bool) -> list[str]:
        prefix: list[str] = []
        if quota:
            prefix.extend(
                [
                    "systemd-run",
                    "--user",
                    "--scope",
                    "--quiet",
                    "--collect",
                    "-p",
                    f"CPUQuota={int(self.args.cpu_quota)}%",
                ]
            )
        prefix.extend(["taskset", "-c", affinity, "nice", "-n", "10", "ionice", "-c", "3"])
        return prefix

    def _attempt(
        self,
        job: dict[str, Any],
        *,
        physical_gpu: int,
        gpu_slot: int,
        affinity: str,
        command: list[str],
        attempt_number: int,
        use_quota: bool,
    ) -> tuple[int, Path, float, dict[str, Any]]:
        log_path = self.logs_dir / f"{job['job_id']}.attempt{attempt_number}.log"
        env = os.environ.copy()
        env.update({str(key): str(value) for key, value in job.get("environment", {}).items()})
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": str(physical_gpu),
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "NUMEXPR_NUM_THREADS": "1",
                "HDF5_USE_FILE_LOCKING": "FALSE",
                "PYTHONUNBUFFERED": "1",
            }
        )
        wrapped = self._base_prefix(affinity, quota=use_quota) + command
        started = time.monotonic()
        slot_key = (physical_gpu, gpu_slot)
        launch: dict[str, Any] = {}
        with log_path.open("ab", buffering=0) as log_handle:
            # Only launch admission is serialized per physical GPU.  Once the
            # new evaluator has registered its own CUDA PID, the next slot may
            # independently re-check external PIDs and the 60 GiB guard.
            with self.gpu_admission_locks[physical_gpu]:
                gpu_uuid, free_mib = self._wait_for_gpu(physical_gpu)
                with self.state_lock:
                    if slot_key in self.active:
                        raise ContractError(f"GPU slot is already active: {slot_key}")
                header = (
                    f"\n[{utc_now()}] attempt={attempt_number} physical_gpu={physical_gpu} "
                    f"gpu_slot={gpu_slot} gpu_uuid={gpu_uuid} free_mib={free_mib} "
                    f"affinity={affinity} quota={use_quota}\n"
                    f"command={json.dumps(wrapped, ensure_ascii=False)}\n"
                ).encode("utf-8")
                log_handle.write(header)
                process = subprocess.Popen(
                    wrapped,
                    cwd=Path(self.protocol["repository_root"]),
                    env=env,
                    stdin=subprocess.DEVNULL,
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                active_record = {
                    "process": process,
                    "job_id": job["job_id"],
                    "run_hash": job["run_hash"],
                    "started_at_utc": utc_now(),
                }
                try:
                    with self.state_lock:
                        self.active[slot_key] = active_record
                        status = self.manifest["jobs"][job["job_id"]]
                        status.update(
                            state="running",
                            physical_gpu=physical_gpu,
                            gpu_slot=gpu_slot,
                            gpu_uuid=gpu_uuid,
                            free_mib_at_start=free_mib,
                            child_pid=process.pid,
                            updated_at_utc=utc_now(),
                        )
                        self._write_state()
                    registered = self._wait_for_slot_gpu_registration(
                        physical_gpu, slot_key, process
                    )
                except Exception:
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            process.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            process.wait()
                    with self.state_lock:
                        current = self.active.get(slot_key)
                        if current is not None and current.get("process") is process:
                            self.active.pop(slot_key, None)
                    raise
                launch = {
                    "physical_gpu": physical_gpu,
                    "gpu_slot": gpu_slot,
                    "gpu_uuid": gpu_uuid,
                    "free_mib_at_start": free_mib,
                    "child_pid": int(process.pid),
                    "gpu_registration_observed": bool(registered),
                }
            try:
                while process.poll() is None and not self.stop_event.wait(1.0):
                    pass
                if self.stop_event.is_set() and process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                return_code = int(process.wait())
            finally:
                with self.state_lock:
                    current = self.active.get(slot_key)
                    if current is not None and current.get("process") is process:
                        self.active.pop(slot_key, None)
                    status = self.manifest["jobs"][job["job_id"]]
                    if status.get("child_pid") == process.pid:
                        status["child_pid"] = None
                    status["updated_at_utc"] = utc_now()
                    self._write_state()
        return return_code, log_path, time.monotonic() - started, launch

    def _run_job(
        self, job: dict[str, Any], physical_gpu: int, gpu_slot: int, affinity: str
    ) -> None:
        status = self.manifest["jobs"][job["job_id"]]
        existing_issue = success_marker_issue(
            Path(job["output_dir"]), str(job["run_hash"]), verify_checksums=True
        )
        if existing_issue is None:
            with self.state_lock:
                status.update(state="succeeded", skipped_existing=True, updated_at_utc=utc_now())
                self._write_state()
            print(f"[SKIP] {job['job_id']} already complete", flush=True)
            return

        command = list(job["command"])
        max_attempts = 2
        use_quota = bool(self.args.cpu_quota) and shutil.which("systemd-run") is not None
        quota_fallback_used = False
        with self.state_lock:
            status.update(
                state="waiting_for_gpu",
                physical_gpu=physical_gpu,
                gpu_slot=gpu_slot,
                child_pid=None,
                started_at_utc=utc_now(),
                updated_at_utc=utc_now(),
            )
            self._write_state()

        attempt_number = 1
        while attempt_number <= max_attempts and not self.stop_event.is_set():
            with self.state_lock:
                status.update(
                    state="waiting_for_gpu", child_pid=None, updated_at_utc=utc_now()
                )
                self._write_state()
            return_code, log_path, elapsed, launch = self._attempt(
                job,
                physical_gpu=physical_gpu,
                gpu_slot=gpu_slot,
                affinity=affinity,
                command=command,
                attempt_number=attempt_number,
                use_quota=use_quota,
            )
            tail = _tail(log_path)
            attempt = {
                "attempt": attempt_number,
                "batch_size": _option_int(command, "--batch-size", 128),
                "num_workers": _option_int(command, "--num-workers", 2),
                "log": str(log_path),
                "return_code": return_code,
                "elapsed_seconds": round(elapsed, 3),
                "ended_at_utc": utc_now(),
                "cpu_quota_applied": use_quota,
                **launch,
            }
            with self.state_lock:
                status["attempts"].append(attempt)
                status["updated_at_utc"] = utc_now()
                self._write_state()

            if return_code == 0:
                marker_issue = success_marker_issue(
                    Path(job["output_dir"]), str(job["run_hash"]), verify_checksums=True
                )
                if marker_issue is None:
                    with self.state_lock:
                        status.update(state="succeeded", ended_at_utc=utc_now(), updated_at_utc=utc_now())
                        self._write_state()
                    print(f"[DONE] {job['job_id']} elapsed={elapsed:.1f}s", flush=True)
                    return
                status["marker_issue"] = marker_issue
                break

            if use_quota and not quota_fallback_used and QUOTA_FAILURE_PATTERN.search(tail):
                quota_fallback_used = True
                use_quota = False
                with self.state_lock:
                    self.manifest["warnings"].append(
                        f"CPUQuota scope unavailable for {job['job_id']}; taskset remains enforced"
                    )
                # Infrastructure fallback is not a scientific attempt and does not
                # consume the one OOM retry.
                status["attempts"][-1]["infrastructure_fallback"] = "without_systemd_scope"
                continue

            if attempt_number == 1 and OOM_PATTERN.search(tail):
                old_batch = _option_int(command, "--batch-size", 128)
                new_batch = max(1, old_batch // 2)
                command = _replace_option(command, "--batch-size", new_batch)
                status["attempts"][-1]["retry_reason"] = "cuda_oom"
                print(
                    f"[RETRY] {job['job_id']} CUDA OOM: batch {old_batch} -> {new_batch}",
                    flush=True,
                )
                attempt_number += 1
                continue
            break

        with self.state_lock:
            status.update(state="failed", ended_at_utc=utc_now(), updated_at_utc=utc_now())
            self._write_state()
        print(f"[FAILED] {job['job_id']}", flush=True)

    def _worker(self, physical_gpu: int, gpu_slot: int, affinity: str) -> None:
        while not self.stop_event.is_set():
            try:
                _, _, job = self.queue.get_nowait()
            except queue.Empty:
                return
            try:
                self._run_job(job, physical_gpu, gpu_slot, affinity)
            except Exception as exc:  # noqa: BLE001 - durable worker boundary
                with self.state_lock:
                    status = self.manifest["jobs"][job["job_id"]]
                    status.update(
                        state="failed",
                        supervisor_error=f"{type(exc).__name__}: {exc}",
                        ended_at_utc=utc_now(),
                        updated_at_utc=utc_now(),
                    )
                    self._write_state()
                print(f"[FAILED] {job['job_id']}: {exc}", file=sys.stderr, flush=True)
            finally:
                self.queue.task_done()

    def _signal(self, signum: int, _frame: Any) -> None:
        print(f"[SIGNAL] received {signum}; stopping child process groups", flush=True)
        self.stop_event.set()
        with self.state_lock:
            for record in self.active.values():
                process = record["process"]
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass

    def dry_run(self) -> int:
        plan = {
            "run_dir": str(self.run_dir),
            "protocol_state": self.protocol_document.get("state"),
            "split": self.jobs_document["split"],
            "jobs_per_gpu": self.jobs_per_gpu,
            "worker_capacity": len(self.gpus) * self.jobs_per_gpu,
            "workers": [
                {
                    "physical_gpu": gpu,
                    "gpu_slot": slot,
                    "cuda_device": "cuda:0",
                    "cpu_affinity": affinity,
                }
                for gpu, affinity in zip(self.gpus, self.affinities)
                for slot in range(self.jobs_per_gpu)
            ],
            "job_count": len(self.jobs_document["jobs"]),
            "jobs": [
                {
                    "job_id": job["job_id"],
                    "run_hash": job["run_hash"],
                    "output_dir": job["output_dir"],
                    "command": job["command"],
                }
                for job in self.jobs_document["jobs"]
            ],
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0

    def run(self) -> int:
        self._acquire_lock()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_text(self.run_dir / "supervisor.pid", f"{os.getpid()}\n")
        atomic_write_text(self.run_dir / "supervisor.pgid", f"{os.getpgrp()}\n")
        signal.signal(signal.SIGTERM, self._signal)
        signal.signal(signal.SIGINT, self._signal)
        self._validate_inputs_once()

        for job in self.jobs_document["jobs"]:
            self.queue.put((int(job["priority"]), int(job["ordinal"]), copy.deepcopy(job)))
        self.manifest["supervisor"]["state"] = "running"
        self._write_state()
        heartbeat = threading.Thread(target=self._heartbeat, name="heartbeat", daemon=True)
        heartbeat.start()
        workers = [
            threading.Thread(
                target=self._worker,
                args=(gpu, slot, affinity),
                name=f"gpu-{gpu}-slot-{slot}",
                daemon=False,
            )
            for gpu, affinity in zip(self.gpus, self.affinities)
            for slot in range(self.jobs_per_gpu)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join()
        self.stop_event.set()
        heartbeat.join(timeout=2)

        states = [status["state"] for status in self.manifest["jobs"].values()]
        return_code = 0 if states and all(state == "succeeded" for state in states) else 1
        self.manifest["supervisor"].update(
            state="succeeded" if return_code == 0 else "failed",
            ended_at_utc=utc_now(),
            return_code=return_code,
        )
        self._write_state()
        return return_code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--gpus", default="1,3")
    parser.add_argument(
        "--jobs-per-gpu",
        type=int,
        default=1,
        help="Concurrent evaluator slots per physical GPU (1 or 2; default: 1).",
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
        supervisor = Supervisor(args)
        return supervisor.dry_run() if args.dry_run else supervisor.run()
    except ContractError as exc:
        print(f"[reviewer-supervisor] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
