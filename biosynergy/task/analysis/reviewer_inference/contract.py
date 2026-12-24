"""Small, dependency-light contracts shared by the reviewer workflow tools."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping


SCHEMA_VERSION = 1
HASH_PREFIX = "sha256:"
BASE_RAW_COLUMNS = (
    "run_hash",
    "protocol_hash",
    "analysis",
    "split",
    "dataset",
    "task",
    "model_label",
    "subject_id",
    "session_id",
    "time_index",
)


class ContractError(RuntimeError):
    """Raised when a durable workflow artifact does not satisfy its contract."""


def canonical_json(value: Any) -> bytes:
    """Return deterministic UTF-8 JSON bytes used by all embedded hashes."""

    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def sha256_json(value: Any) -> str:
    return HASH_PREFIX + hashlib.sha256(canonical_json(value)).hexdigest()


def sha256_file(path: Path, *, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return HASH_PREFIX + digest.hexdigest()


def validate_hash(value: object, *, field: str) -> str:
    raw = str(value)
    if not raw.startswith(HASH_PREFIX) or len(raw) != len(HASH_PREFIX) + 64:
        raise ContractError(f"{field} must be sha256:<64 lowercase hex>, got {raw!r}")
    try:
        int(raw[len(HASH_PREFIX) :], 16)
    except ValueError as exc:
        raise ContractError(f"{field} is not hexadecimal: {raw!r}") from exc
    if raw != raw.lower():
        raise ContractError(f"{field} must use lowercase hexadecimal")
    return raw


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ContractError(f"Cannot read JSON {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ContractError(f"Expected a JSON object in {path}")
    return value


def atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Atomically replace *path* and fsync both file and containing directory."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
        try:
            directory_fd = os.open(path.parent, os.O_DIRECTORY)
        except (AttributeError, OSError):
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False
    ).encode("utf-8") + b"\n"
    atomic_write_bytes(path, payload)


def atomic_write_text(path: Path, value: str) -> None:
    atomic_write_bytes(path, value.encode("utf-8"))


def artifact_record(path: Path) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise ContractError(f"Required artifact does not exist: {resolved}")
    stat = resolved.stat()
    return {
        "path": str(resolved),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "sha256": sha256_file(resolved),
    }


def verify_artifact(record: Mapping[str, Any], *, verify_checksum: bool = True) -> Path:
    path = Path(str(record.get("path", ""))).expanduser().resolve()
    if not path.is_file():
        raise ContractError(f"Artifact is missing: {path}")
    stat = path.stat()
    expected_size = int(record.get("size_bytes", -1))
    if int(stat.st_size) != expected_size:
        raise ContractError(
            f"Artifact size changed for {path}: {stat.st_size} != {expected_size}"
        )
    expected_hash = validate_hash(record.get("sha256"), field=f"sha256({path})")
    if verify_checksum and sha256_file(path) != expected_hash:
        raise ContractError(f"Artifact checksum changed for {path}")
    return path


def protocol_payload(document: Mapping[str, Any]) -> dict[str, Any]:
    if int(document.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ContractError(
            f"Unsupported protocol schema_version={document.get('schema_version')!r}"
        )
    protocol = document.get("protocol")
    if not isinstance(protocol, dict):
        raise ContractError("Protocol document must contain an object-valued `protocol`")
    expected = validate_hash(document.get("protocol_hash"), field="protocol_hash")
    actual = sha256_json(protocol)
    if actual != expected:
        raise ContractError(f"Embedded protocol_hash mismatch: {expected} != {actual}")
    return protocol


def success_marker_issue(
    output_dir: Path,
    expected_run_hash: str,
    *,
    verify_checksums: bool = True,
) -> str | None:
    """Return ``None`` only for a complete, provenance-matching leaf output."""

    marker_path = output_dir / "_SUCCESS"
    try:
        marker = read_json(marker_path)
        if int(marker.get("schema_version", -1)) != SCHEMA_VERSION:
            return f"unsupported success schema in {marker_path}"
        validate_hash(expected_run_hash, field="expected_run_hash")
        if marker.get("run_hash") != expected_run_hash:
            return (
                f"run_hash mismatch in {marker_path}: "
                f"{marker.get('run_hash')!r} != {expected_run_hash!r}"
            )
        shards = marker.get("shards")
        if not isinstance(shards, list) or not shards:
            return f"success marker has no shards: {marker_path}"
        seen: set[str] = set()
        for shard in shards:
            if not isinstance(shard, dict):
                return f"invalid shard entry in {marker_path}"
            relative = str(shard.get("path", ""))
            candidate = Path(relative)
            if not relative or candidate.is_absolute() or ".." in candidate.parts:
                return f"unsafe shard path {relative!r} in {marker_path}"
            if relative in seen:
                return f"duplicate shard path {relative!r} in {marker_path}"
            seen.add(relative)
            path = output_dir / candidate
            if not path.is_file():
                return f"missing shard {path}"
            if not path.name.endswith(".csv.gz"):
                return f"raw shard must use .csv.gz: {path}"
            stat = path.stat()
            if int(stat.st_size) != int(shard.get("size_bytes", -1)):
                return f"shard size mismatch for {path}"
            expected = validate_hash(shard.get("sha256"), field=f"sha256({path})")
            if verify_checksums and sha256_file(path) != expected:
                return f"shard checksum mismatch for {path}"
            header = read_csv_header(path)
            described_header = shard.get("columns")
            if not isinstance(described_header, list) or list(described_header) != header:
                return f"shard schema mismatch for {path}"
            opener = gzip.open if path.suffix == ".gz" else open
            with opener(path, "rt", encoding="utf-8", newline="") as handle:
                reader = csv.reader(handle)
                next(reader, None)
                first_row = next(reader, None)
            if first_row is None:
                return f"shard contains no data rows: {path}"
            if len(first_row) != len(header):
                return f"shard first row does not match header: {path}"
    except (ContractError, OSError, TypeError, ValueError) as exc:
        return str(exc)
    return None


def validate_success_marker(
    output_dir: Path,
    expected_run_hash: str,
    *,
    verify_checksums: bool = True,
) -> dict[str, Any]:
    issue = success_marker_issue(
        output_dir, expected_run_hash, verify_checksums=verify_checksums
    )
    if issue:
        raise ContractError(issue)
    return read_json(output_dir / "_SUCCESS")


def marker_shards(output_dir: Path, marker: Mapping[str, Any]) -> Iterable[Path]:
    for raw in marker["shards"]:
        yield output_dir / str(raw["path"])


def read_csv_header(path: Path) -> list[str]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        try:
            return next(reader)
        except StopIteration as exc:
            raise ContractError(f"CSV shard is empty: {path}") from exc
