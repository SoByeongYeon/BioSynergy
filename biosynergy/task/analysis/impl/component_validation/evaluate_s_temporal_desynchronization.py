#!/usr/bin/env python3
"""Measure route sensitivity to true, adjacent-window temporal desynchronization.

The evaluator never circularly rolls or pads a window.  It reconstructs a
continuous three-window segment from the processed H5 rows immediately before
and after each anchor, crops a shifted full-length window, and then applies the
same per-channel normalization used by the classification loader.

This script deliberately emits representation-level evidence only.  Full vs
NoMM is obtained by running it once per frozen checkpoint/model label and
pairing the resulting subject summaries; no coordinates are compared directly
between checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch
from tqdm import tqdm

try:
    from . import common as _common
    from . import reviewer_validation_common as _reviewer
except ImportError:  # Direct script execution.
    import common as _common
    import reviewer_validation_common as _reviewer


ANALYSIS_NAME = "s_temporal_desynchronization"
SCHEMA_VERSION = 1
DEFAULT_LAGS_SECONDS = (1.0, 3.0, 5.0)
JOINT_LABEL_TASKS: Dict[str, Tuple[str, ...]] = {
    "physionet2018": ("sleep_stage", "arousal"),
    "dreamt": ("sleep_stage", "hypopnea"),
    "multiphysio_hrc": ("stai_class", "nasa_class"),
}

DEFAULT_RESULTS_ROOT = _common.DEFAULT_RESULTS_ROOT
auto_num_class = _common.auto_num_class
build_pretrained_context = _common.build_pretrained_context
class_names = _common.class_names
compute_components_from_batch = _common.compute_components_from_batch
ensure_dir = _common.ensure_dir
metadata_from_loader_dataset = _common.metadata_from_loader_dataset
pooled_basic_components = _common.pooled_basic_components
require_sequential_loader = _common.require_sequential_loader
resolve_path = _common.resolve_path


@dataclass(frozen=True)
class ConditionSpec:
    condition: str
    target_modality: str
    lag_seconds: float

    @property
    def direction(self) -> int:
        return int(np.sign(self.lag_seconds))


def _parse_lags(raw: Any) -> Tuple[float, ...]:
    if raw is None or raw == "":
        return DEFAULT_LAGS_SECONDS
    if isinstance(raw, (list, tuple)):
        values = [float(x) for x in raw]
    else:
        values = [float(x.strip()) for x in str(raw).replace(" ", ",").split(",") if x.strip()]
    values = sorted({abs(x) for x in values if float(x) > 0.0})
    if not values:
        raise ValueError("--lags-sec must contain at least one positive lag.")
    return tuple(values)


def _build_condition_specs(modalities: Sequence[str], lags: Sequence[float]) -> List[ConditionSpec]:
    specs = [ConditionSpec("aligned", "", 0.0)]
    signed_lags = [direction * float(lag) for lag in lags for direction in (-1, 1)]
    for signed_lag in signed_lags:
        specs.append(ConditionSpec("common", "all", signed_lag))
    for condition in ("relative", "matched_relative"):
        for modality in modalities:
            for signed_lag in signed_lags:
                specs.append(ConditionSpec(condition, str(modality), signed_lag))
    return specs


def _condition_index(specs: Sequence[ConditionSpec]) -> Dict[Tuple[str, str, float], int]:
    return {
        (spec.condition, spec.target_modality, float(spec.lag_seconds)): idx
        for idx, spec in enumerate(specs)
    }


def _sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_protocol(cli: argparse.Namespace) -> Tuple[Dict[str, Any], Optional[Path], str]:
    split = str(cli.split).lower()
    if split == "test" and not cli.protocol_file:
        raise ValueError("test inference requires a locked --protocol-file.")
    if cli.protocol_file and cli.max_samples is not None:
        raise ValueError(
            "Protocol-governed validation/test jobs must evaluate the complete split; "
            "--max-samples is reserved for unlocked smoke runs."
        )

    protocol_path: Optional[Path] = None
    document: Dict[str, Any] = {}
    payload: Dict[str, Any] = {}
    if cli.protocol_file:
        protocol_path = resolve_path(cli.protocol_file)
        environment_hash = os.environ.get("BIOSYNERGY_PROTOCOL_HASH")
        document = _reviewer.load_protocol_lock_document(
            protocol_path,
            expected_hash=environment_hash or None,
            require_locked=split == "test",
        )
        if split != "test" and str(document.get("state", "")) not in {"candidate", "locked"}:
            raise ValueError(
                f"Validation protocol state must be candidate or locked, got {document.get('state')!r}."
            )
        payload = dict(document["protocol"])

        if str(payload.get("run_id", "")) != str(cli.run_id):
            raise ValueError(
                f"Protocol run_id {payload.get('run_id')!r} does not match --run-id={cli.run_id!r}."
            )
        scope = payload.get("scope", {})
        datasets = scope.get("datasets", {}) if isinstance(scope, Mapping) else {}
        configured_tasks = datasets.get(cli.dataset, []) if isinstance(datasets, Mapping) else []
        if str(cli.task) not in {str(task) for task in configured_tasks}:
            raise ValueError(
                f"Protocol does not include dataset/task {cli.dataset}/{cli.task}."
            )
        analyses = scope.get("analyses", {}) if isinstance(scope, Mapping) else {}
        configured_models = analyses.get(ANALYSIS_NAME, []) if isinstance(analyses, Mapping) else []
        if str(cli.analysis_label) not in {str(label) for label in configured_models}:
            raise ValueError(
                f"Protocol does not include {ANALYSIS_NAME}/{cli.analysis_label}."
            )
    cli.protocol_document_run_hash = document.get("run_hash") if document else None

    interventions = payload.get("interventions", {}) if isinstance(payload, Mapping) else {}
    protocol_lags = interventions.get("lags_seconds") if isinstance(interventions, Mapping) else None
    cli_lags = _parse_lags(cli.lags_seconds) if cli.lags_seconds is not None else None
    locked_lags = _parse_lags(protocol_lags) if protocol_lags is not None else None
    if cli_lags is not None and locked_lags is not None and cli_lags != locked_lags:
        raise ValueError(
            f"CLI lags {cli_lags} do not match protocol lags {locked_lags}."
        )
    lags = cli_lags or locked_lags or DEFAULT_LAGS_SECONDS
    cli.resolved_lags_sec = tuple(float(x) for x in lags)

    # Even manual smoke runs receive a syntactically valid provenance hash.
    # The empty-protocol hash is explicit and cannot be confused with a locked
    # validation/test protocol.
    protocol_digest = _reviewer.protocol_hash(payload)
    environment_hash = os.environ.get("BIOSYNERGY_PROTOCOL_HASH")
    if environment_hash and environment_hash != protocol_digest:
        raise ValueError(
            f"BIOSYNERGY_PROTOCOL_HASH mismatch: {environment_hash} != {protocol_digest}"
        )
    return payload, protocol_path, protocol_digest


def _label_at(raw: Any, trial_idx: int) -> int:
    try:
        if isinstance(raw, Mapping):
            value = raw.get(str(trial_idx), raw.get(trial_idx, -1))
        else:
            value = raw[int(trial_idx)]
        if value is None:
            return -1
        return int(value)
    except (IndexError, KeyError, TypeError, ValueError):
        return -1


class AdjacentRawWindowAccessor:
    """Map classification rows back to unnormalized adjacent H5 windows."""

    def __init__(self, loader_dataset: Any, dataset_name: str) -> None:
        self.dataset = loader_dataset
        self.dataset_name = str(dataset_name).lower()
        self.metadata = metadata_from_loader_dataset(loader_dataset)
        self._inners = list(loader_dataset._MultimodalBiosignalDataset__datasets)
        self._locations: List[Tuple[int, int]] = []
        for inner_idx, inner in enumerate(self._inners):
            self._locations.extend((inner_idx, local_idx) for local_idx in range(len(inner)))
        if len(self._locations) != len(self.metadata["session_group"]):
            raise RuntimeError(
                "Dataset row mapping and recovered metadata disagree: "
                f"locations={len(self._locations)} metadata={len(self.metadata['session_group'])}."
            )

        sessions = np.asarray(self.metadata["session_group"]).astype(str)
        times = np.asarray(self.metadata["time_index"], dtype=np.int64)
        lookup: Dict[Tuple[str, int], int] = {}
        for pos, (session, time_idx) in enumerate(zip(sessions, times)):
            key = (str(session), int(time_idx))
            if key in lookup:
                raise RuntimeError(f"Duplicate temporal key in processed split: {key}")
            lookup[key] = int(pos)
        self.previous = np.full(len(sessions), -1, dtype=np.int64)
        self.following = np.full(len(sessions), -1, dtype=np.int64)
        for pos, (session, time_idx) in enumerate(zip(sessions, times)):
            self.previous[pos] = lookup.get((str(session), int(time_idx) - 1), -1)
            self.following[pos] = lookup.get((str(session), int(time_idx) + 1), -1)
        self.eligible = (self.previous >= 0) & (self.following >= 0)
        self.joint_tasks = JOINT_LABEL_TASKS.get(self.dataset_name, tuple())
        self.joint_labels = self._build_joint_labels()
        self.label_stable = self._build_label_stability()

    def _inner_trial(self, position: int) -> Tuple[Any, int]:
        inner_idx, local_idx = self._locations[int(position)]
        inner = self._inners[inner_idx]
        trial_idx = int(inner._global[local_idx][0])
        return inner, trial_idx

    def _build_joint_labels(self) -> np.ndarray:
        tasks = self.joint_tasks
        out = np.full((len(self._locations), len(tasks)), -1, dtype=np.int64)
        if not tasks:
            return out
        labels_by_inner: List[Dict[str, Any]] = []
        for inner in self._inners:
            modality_data = inner._SingleMultimodalBiosignalDataset__modality_data
            first_group = next(iter(modality_data.values()))
            raw = first_group.file.attrs.get("labels", "{}")
            parsed = json.loads(raw) if isinstance(raw, (str, bytes)) else raw
            labels_by_inner.append(parsed if isinstance(parsed, dict) else {})
        for position, (inner_idx, local_idx) in enumerate(self._locations):
            inner = self._inners[inner_idx]
            trial_idx = int(inner._global[local_idx][0])
            labels = labels_by_inner[inner_idx]
            for task_idx, task in enumerate(tasks):
                out[position, task_idx] = _label_at(labels.get(task, []), trial_idx)
        return out

    def _build_label_stability(self) -> np.ndarray:
        stable = np.zeros(len(self._locations), dtype=bool)
        if self.joint_labels.shape[1] == 0:
            return stable
        eligible_positions = np.flatnonzero(self.eligible)
        for pos in eligible_positions:
            trio = self.joint_labels[[self.previous[pos], pos, self.following[pos]]]
            stable[pos] = bool(np.all(trio >= 0) and np.all(trio[0] == trio[1]) and np.all(trio[1] == trio[2]))
        return stable

    def raw_window(self, position: int, modality: str) -> np.ndarray:
        inner, trial_idx = self._inner_trial(position)
        modality_data = inner._SingleMultimodalBiosignalDataset__modality_data
        if modality not in modality_data:
            raise KeyError(f"Modality {modality!r} is unavailable at row {position}.")
        raw = np.asarray(modality_data[modality][str(trial_idx)])
        time_first = bool(inner._SingleMultimodalBiosignalDataset__time_first)
        if time_first:
            raw = raw.T
        expected = int(inner.seq_len_per_modality[modality])
        if raw.ndim != 2 or int(raw.shape[1]) != expected:
            raise RuntimeError(
                f"Expected one prewindowed [C,{expected}] row for {modality}, got {raw.shape}."
            )
        return raw.astype(np.float32, copy=False)

    def sample_rate(self, position: int, modality: str) -> float:
        inner, _ = self._inner_trial(position)
        rates = inner._SingleMultimodalBiosignalDataset__sfreq_per_modality
        return float(rates[modality])

    def normalized_current(self, positions: np.ndarray, modality: str) -> np.ndarray:
        _previous, current, _following = self.raw_triplet(positions, modality)
        return _reviewer.normalize_channels(current)

    def raw_triplet(
        self,
        positions: np.ndarray,
        modality: str,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Load each adjacent raw H5 row once for a complete anchor batch."""

        previous = np.stack(
            [self.raw_window(int(self.previous[int(pos)]), modality) for pos in positions],
            axis=0,
        )
        current = np.stack(
            [self.raw_window(int(pos), modality) for pos in positions],
            axis=0,
        )
        following = np.stack(
            [self.raw_window(int(self.following[int(pos)]), modality) for pos in positions],
            axis=0,
        )
        return previous, current, following

    def shifted_triplet(
        self,
        triplet: Tuple[np.ndarray, np.ndarray, np.ndarray],
        *,
        sample_rate: float,
        shift_seconds: float,
    ) -> np.ndarray:
        previous, current, following = triplet
        shifted = _reviewer.splice_adjacent_window(
            previous,
            current,
            following,
            shift_seconds=float(shift_seconds),
            sample_rate=float(sample_rate),
        )
        return _reviewer.normalize_channels(shifted)

    def shifted(self, positions: np.ndarray, modality: str, shift_seconds: float) -> np.ndarray:
        triplet = self.raw_triplet(positions, modality)
        rate = self.sample_rate(int(positions[0]), modality)
        return self.shifted_triplet(
            triplet,
            sample_rate=rate,
            shift_seconds=shift_seconds,
        )


def _batch_size(batch: Mapping[str, Any]) -> int:
    labels = batch.get("labels")
    if torch.is_tensor(labels):
        return int(labels.reshape(-1).shape[0])
    timeseries = batch.get("timeseries", {})
    first = next(iter(timeseries.values()))
    return int(first.shape[0])


def _select_batch_rows(batch: Mapping[str, Any], indices: np.ndarray) -> Dict[str, Any]:
    idx = torch.as_tensor(indices, dtype=torch.long)
    batch_n = _batch_size(batch)

    def select(value: Any) -> Any:
        if torch.is_tensor(value) and value.ndim > 0 and int(value.shape[0]) == batch_n:
            return value.index_select(0, idx)
        if isinstance(value, dict):
            return {key: select(item) for key, item in value.items()}
        return value

    selected = {key: select(value) for key, value in batch.items()}
    for value in selected.get("timeseries", {}).values():
        if value.ndim == 4 and int(value.shape[1]) != 1:
            raise RuntimeError(
                "S desynchronization requires finetune_sample_split=True (one window per loader row)."
            )
    return selected


def _condition_batch(
    base_batch: Mapping[str, Any],
    replacements: Mapping[str, np.ndarray],
) -> Dict[str, Any]:
    out = dict(base_batch)
    streams = dict(base_batch["timeseries"])
    for modality, array in replacements.items():
        ref = streams[modality]
        value = torch.from_numpy(np.ascontiguousarray(array)).to(dtype=ref.dtype)
        if ref.ndim == 4:
            value = value.unsqueeze(1)
        if tuple(value.shape) != tuple(ref.shape):
            raise RuntimeError(
                f"Replacement shape mismatch for {modality}: {tuple(value.shape)} vs {tuple(ref.shape)}"
            )
        streams[modality] = value
    out["timeseries"] = streams
    return out


def _route_arrays(
    model: torch.nn.Module,
    components: Mapping[str, Any],
    route_names: Sequence[str],
) -> Dict[str, np.ndarray]:
    pooled = pooled_basic_components(model, dict(components))
    arrays: Dict[str, np.ndarray] = {}
    for route in route_names:
        if route not in pooled:
            raise KeyError(f"Route {route!r} missing from pooled components: {sorted(pooled)}")
        arrays[route] = pooled[route].detach().float().cpu().numpy().astype(np.float32, copy=False)
    return arrays


def _distance_rows(clean: np.ndarray, changed: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    cosine = _reviewer.cosine_distance_rows(clean, changed, eps=eps)
    clean64 = np.asarray(clean, dtype=np.float64)
    changed64 = np.asarray(changed, dtype=np.float64)
    denom = np.maximum(np.linalg.norm(clean64, axis=1), eps)
    normalized_l2 = np.linalg.norm(changed64 - clean64, axis=1) / denom
    return (
        np.asarray(cosine, dtype=np.float32),
        np.asarray(normalized_l2, dtype=np.float32),
    )


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    ensure_dir(path.parent)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with tmp.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _existing_shards(shard_dir: Path, run_hash: str, resume: bool) -> Tuple[List[Path], set[int]]:
    shards = sorted(shard_dir.glob("part-*.npz")) if shard_dir.exists() else []
    if shards and not resume:
        raise RuntimeError(
            f"Found {len(shards)} existing shard(s) in {shard_dir}; use --resume or a new output directory."
        )
    processed: set[int] = set()
    for path in shards:
        with np.load(path, allow_pickle=False) as payload:
            shard_hash = str(np.asarray(payload["run_hash"]).item())
            if shard_hash != run_hash:
                raise RuntimeError(
                    f"Existing shard run hash mismatch at {path}: {shard_hash} != {run_hash}"
                )
            positions = np.asarray(payload["anchor_position"], dtype=np.int64)
        overlap = processed.intersection(int(x) for x in positions)
        if overlap:
            raise RuntimeError(f"Duplicate anchor positions across resume shards: {sorted(overlap)[:8]}")
        processed.update(int(x) for x in positions)
    return shards, processed


def _moments_add(store: MutableMapping[Tuple[Any, ...], np.ndarray], key: Tuple[Any, ...], values: np.ndarray) -> None:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return
    stats = store.setdefault(key, np.zeros(3, dtype=np.float64))
    stats[0] += float(finite.size)
    stats[1] += float(finite.sum())
    stats[2] += float(np.square(finite).sum())


def _mean_std(stats: Optional[np.ndarray]) -> Tuple[int, float, float]:
    if stats is None or stats[0] <= 0:
        return 0, float("nan"), float("nan")
    n = int(stats[0])
    mean = float(stats[1] / stats[0])
    variance = max(0.0, float(stats[2] / stats[0] - mean * mean))
    return n, mean, math.sqrt(variance)


def _summarize_shards(
    shard_paths: Sequence[Path],
    *,
    cli: argparse.Namespace,
    specs: Sequence[ConditionSpec],
    route_names: Sequence[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    scalar_cos: Dict[Tuple[Any, ...], np.ndarray] = {}
    scalar_l2: Dict[Tuple[Any, ...], np.ndarray] = {}
    subject_cos: Dict[Tuple[Any, ...], np.ndarray] = {}
    subject_l2: Dict[Tuple[Any, ...], np.ndarray] = {}
    index = _condition_index(specs)

    for shard_path in shard_paths:
        with np.load(shard_path, allow_pickle=False) as payload:
            cosine = np.asarray(payload["cosine_drift"], dtype=np.float32)
            norm_l2 = np.asarray(payload["normalized_l2"], dtype=np.float32)
            stable = np.asarray(payload["label_stable"], dtype=bool)
            subjects = np.asarray(payload["subject_id"]).astype(str)

        cohort_masks = {"all": np.ones(stable.shape[0], dtype=bool), "label_stable": stable}
        for cohort, cohort_mask in cohort_masks.items():
            if not np.any(cohort_mask):
                continue
            for route_idx, route in enumerate(route_names):
                for case_idx, spec in enumerate(specs):
                    key = (cohort, route, spec.condition, spec.target_modality, spec.lag_seconds, spec.direction)
                    cos_values = cosine[cohort_mask, case_idx, route_idx]
                    l2_values = norm_l2[cohort_mask, case_idx, route_idx]
                    _moments_add(scalar_cos, key, cos_values)
                    _moments_add(scalar_l2, key, l2_values)
                    cohort_subjects = subjects[cohort_mask]
                    for subject in np.unique(cohort_subjects):
                        subject_mask = cohort_subjects == subject
                        subject_key = (subject,) + key
                        _moments_add(subject_cos, subject_key, cos_values[subject_mask])
                        _moments_add(subject_l2, subject_key, l2_values[subject_mask])

                for condition in ("relative", "matched_relative"):
                    for modality in [str(x) for x in cli.shift_modalities]:
                        for signed_lag in [d * lag for lag in cli.resolved_lags_sec for d in (-1, 1)]:
                            case_idx = index[(condition, modality, float(signed_lag))]
                            common_idx = index[("common", "all", float(signed_lag))]
                            contrast = f"{condition}_minus_common"
                            key = (cohort, route, contrast, modality, float(signed_lag), int(np.sign(signed_lag)))
                            cos_values = (
                                cosine[cohort_mask, case_idx, route_idx]
                                - cosine[cohort_mask, common_idx, route_idx]
                            )
                            l2_values = (
                                norm_l2[cohort_mask, case_idx, route_idx]
                                - norm_l2[cohort_mask, common_idx, route_idx]
                            )
                            _moments_add(scalar_cos, key, cos_values)
                            _moments_add(scalar_l2, key, l2_values)
                            cohort_subjects = subjects[cohort_mask]
                            for subject in np.unique(cohort_subjects):
                                subject_mask = cohort_subjects == subject
                                subject_key = (subject,) + key
                                _moments_add(subject_cos, subject_key, cos_values[subject_mask])
                                _moments_add(subject_l2, subject_key, l2_values[subject_mask])

    common_fields = {
        "run_hash": cli.resolved_run_hash,
        "protocol_hash": cli.protocol_hash,
        "analysis": ANALYSIS_NAME,
        "split": cli.split,
        "dataset": cli.dataset,
        "task": cli.task,
        "model_label": cli.model_label,
        "subject_id": "__all__",
        "session_id": "__all__",
        "time_index": -1,
        "variant": cli.variant,
        "analysis_label": cli.analysis_label,
    }
    scalar_rows: List[Dict[str, Any]] = []
    for key in sorted(scalar_cos, key=lambda x: tuple(str(v) for v in x)):
        cohort, route, condition, target, lag, direction = key
        n, cos_mean, cos_std = _mean_std(scalar_cos.get(key))
        n_l2, l2_mean, l2_std = _mean_std(scalar_l2.get(key))
        if n_l2 != n:
            raise RuntimeError(f"Metric count mismatch for {key}: cosine={n}, l2={n_l2}")
        scalar_rows.append(
            {
                **common_fields,
                "cohort": cohort,
                "route": route,
                "condition": condition,
                "target_modality": target,
                "lag_seconds": float(lag),
                "direction": int(direction),
                "n": n,
                "mean_cosine_drift": cos_mean,
                "std_cosine_drift": cos_std,
                "mean_normalized_l2": l2_mean,
                "std_normalized_l2": l2_std,
            }
        )

    subject_rows: List[Dict[str, Any]] = []
    for subject_key in sorted(subject_cos, key=lambda x: tuple(str(v) for v in x)):
        subject, cohort, route, condition, target, lag, direction = subject_key
        n, cos_mean, _ = _mean_std(subject_cos.get(subject_key))
        n_l2, l2_mean, _ = _mean_std(subject_l2.get(subject_key))
        if n_l2 != n:
            raise RuntimeError(f"Subject metric count mismatch for {subject_key}")
        subject_rows.append(
            {
                **common_fields,
                "subject_id": subject,
                "session_id": "__subject_aggregate__",
                "time_index": -1,
                "cohort": cohort,
                "route": route,
                "condition": condition,
                "target_modality": target,
                "lag_seconds": float(lag),
                "direction": int(direction),
                "n": n,
                "mean_cosine_drift": cos_mean,
                "mean_normalized_l2": l2_mean,
            }
        )
    return scalar_rows, subject_rows


def _write_csv_gzip(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write an empty summary: {path}")
    _reviewer.write_gzip_csv_atomic(path, rows, fieldnames=list(rows[0].keys()))


def _write_npz_manifest(path: Path, shard_paths: Sequence[Path], output_dir: Path) -> None:
    rows: List[Dict[str, Any]] = []
    for shard in shard_paths:
        with np.load(shard, allow_pickle=False) as payload:
            n_anchor = int(np.asarray(payload["anchor_position"]).shape[0])
            shard_hash = str(np.asarray(payload["run_hash"]).item())
        rows.append(
            {
                "path": str(shard.resolve().relative_to(output_dir.resolve())),
                "run_hash": shard_hash,
                "n_anchor": n_anchor,
                "size_bytes": int(shard.stat().st_size),
                "sha256": _reviewer.file_sha256(shard),
            }
        )
    _reviewer.write_gzip_csv_atomic(path, rows, fieldnames=list(rows[0].keys()))


def _validate_npz_manifest(path: Path, output_dir: Path, expected_run_hash: str) -> None:
    if not path.is_file():
        raise RuntimeError(f"Dense-shard manifest is missing: {path}")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"Dense-shard manifest is empty: {path}")
    for row in rows:
        relative = Path(str(row["path"]))
        if relative.is_absolute() or ".." in relative.parts:
            raise RuntimeError(f"Unsafe NPZ path in manifest: {relative}")
        shard = output_dir / relative
        if not shard.is_file():
            raise RuntimeError(f"Manifest NPZ is missing: {shard}")
        if str(row["run_hash"]) != expected_run_hash:
            raise RuntimeError(f"Manifest NPZ run hash mismatch: {shard}")
        if int(row["size_bytes"]) != int(shard.stat().st_size):
            raise RuntimeError(f"Manifest NPZ size mismatch: {shard}")
        if str(row["sha256"]) != _reviewer.file_sha256(shard):
            raise RuntimeError(f"Manifest NPZ checksum mismatch: {shard}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", default="sleep_stage")
    parser.add_argument("--specific-task", default=None)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--analysis-label", "--model-label", dest="analysis_label", required=True)
    parser.add_argument("--split", default="valid", choices=["valid", "validation", "test"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--class-names", default="")
    parser.add_argument(
        "--lags-seconds",
        "--lags-sec",
        dest="lags_seconds",
        default=None,
        help="Positive comma-separated lags; default 1,3,5.",
    )
    parser.add_argument(
        "--shift-modalities",
        default=None,
        help="Comma-separated modalities to shift individually; default all model modalities.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--run-id", default="manual")
    parser.add_argument("--protocol-file", default=None)
    parser.add_argument("--run-hash", default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--parity-atol", type=float, default=2e-5)
    return parser.parse_args(argv)


@torch.no_grad()
def main(argv: Optional[Sequence[str]] = None) -> None:
    cli = parse_args(argv)
    cli.specific_task = cli.specific_task or cli.task
    cli.model_label = str(cli.analysis_label)
    cli.num_class = int(cli.num_class or auto_num_class(cli.dataset, cli.task))
    _ = class_names(cli.num_class, cli.class_names)
    protocol, protocol_path, protocol_digest = _resolve_protocol(cli)

    dataset_task = f"{cli.dataset}_{cli.task}"
    out_dir = (
        resolve_path(cli.output_dir)
        if cli.output_dir
        else DEFAULT_RESULTS_ROOT / ANALYSIS_NAME / dataset_task / cli.variant / cli.model_label
    )
    shard_dir = ensure_dir(out_dir / "shards")

    ctx = build_pretrained_context(cli, split=cli.split)
    model = ctx.model
    device = ctx.device
    require_sequential_loader(ctx.loader, analysis_name=f"{ANALYSIS_NAME}:{cli.split}")
    modalities = [str(modality).lower() for modality in getattr(model, "modalities", [])]
    if len(modalities) < 2:
        raise RuntimeError(f"S desynchronization requires multiple modalities, got {modalities}")
    cli.modalities = modalities
    shift_modalities = (
        [x.strip().lower() for x in str(cli.shift_modalities).replace(",", " ").split() if x.strip()]
        if cli.shift_modalities
        else list(modalities)
    )
    unknown_shift = sorted(set(shift_modalities) - set(modalities))
    if unknown_shift:
        raise ValueError(f"Unknown --shift-modalities {unknown_shift}; model modalities={modalities}")
    if not shift_modalities:
        raise ValueError("--shift-modalities resolved to an empty set.")
    if protocol:
        expected_shift = [
            str(value).lower()
            for value in protocol.get("interventions", {}).get("s_shift_modalities", [])
        ]
        if not expected_shift or shift_modalities != expected_shift:
            raise _reviewer.ProtocolValidationError(
                f"S shift modalities differ from protocol: {shift_modalities} != {expected_shift}"
            )
    cli.shift_modalities = shift_modalities
    accessor = AdjacentRawWindowAccessor(ctx.loader.dataset, cli.dataset)

    max_lag = max(cli.resolved_lags_sec)
    for modality in modalities:
        eligible_positions = np.flatnonzero(accessor.eligible)
        if eligible_positions.size == 0:
            raise RuntimeError("No anchors have both true adjacent windows.")
        duration = accessor.raw_window(int(eligible_positions[0]), modality).shape[1] / accessor.sample_rate(
            int(eligible_positions[0]), modality
        )
        if max_lag >= duration:
            raise ValueError(f"Lag {max_lag}s must be shorter than {modality} window duration {duration}s.")

    specs = _build_condition_specs(shift_modalities, cli.resolved_lags_sec)
    spec_index = _condition_index(specs)
    route_names = ["R", "S"] + [f"U_{modality}" for modality in modalities]

    config_sha = "sha256:" + _sha256_file(ctx.config)
    checkpoint_sha = "sha256:" + _sha256_file(ctx.checkpoint)
    expected_config_sha = os.environ.get("BIOSYNERGY_EXPECTED_CONFIG_SHA256", "").strip()
    expected_checkpoint_sha = os.environ.get(
        "BIOSYNERGY_EXPECTED_CHECKPOINT_SHA256", ""
    ).strip()
    if expected_config_sha and config_sha != expected_config_sha:
        raise RuntimeError(
            f"Generated config SHA256 mismatch: {config_sha} != {expected_config_sha}"
        )
    if expected_checkpoint_sha and checkpoint_sha != expected_checkpoint_sha:
        raise RuntimeError(
            f"Checkpoint SHA256 mismatch: {checkpoint_sha} != {expected_checkpoint_sha}"
        )
    run_spec = {
        "schema_version": SCHEMA_VERSION,
        "analysis": ANALYSIS_NAME,
        "dataset": cli.dataset,
        "task": cli.task,
        "split": cli.split,
        "variant": cli.variant,
        "model_label": cli.model_label,
        "config_sha256": config_sha,
        "checkpoint_sha256": checkpoint_sha,
        "protocol_hash": protocol_digest,
        "lags_seconds": list(cli.resolved_lags_sec),
        "conditions": [spec.__dict__ for spec in specs],
        "modalities": modalities,
        "shift_modalities": shift_modalities,
        "max_samples": cli.max_samples,
        "normalization": "per-channel window z-score eps=1e-6",
        "splicing": "true previous/current/following H5 rows; no roll/pad",
    }
    scientific_spec_hash = _reviewer.make_run_hash(run_spec)
    supplied_run_hash = _reviewer.resolve_run_hash(
        cli.run_hash,
        fallback_spec=run_spec,
    )
    locked_run_hash = getattr(cli, "protocol_document_run_hash", None)
    if supplied_run_hash and locked_run_hash and supplied_run_hash != locked_run_hash:
        raise ValueError(
            f"Supplied run hash does not match the protocol lock: "
            f"{supplied_run_hash} != {locked_run_hash}"
        )
    run_hash = supplied_run_hash
    cli.resolved_run_hash = run_hash
    cli.protocol_hash = protocol_digest
    success_path = out_dir / "_SUCCESS"
    if cli.resume and success_path.exists():
        _reviewer.validate_success_marker(out_dir, expected_run_hash=run_hash)
        _validate_npz_manifest(
            out_dir / "s_temporal_desynchronization_npz_manifest.csv.gz",
            out_dir,
            run_hash,
        )
        print(f"[SKIP] validated completed run at {out_dir} ({run_hash})")
        return

    existing, processed = _existing_shards(shard_dir, run_hash, cli.resume)
    if cli.max_samples is not None and len(processed) > int(cli.max_samples):
        raise RuntimeError(
            f"Resume shards contain {len(processed)} anchors, exceeding --max-samples={cli.max_samples}."
        )

    metadata = {
        **run_spec,
        "run_hash": run_hash,
        "scientific_spec_hash": scientific_spec_hash,
        "run_id": cli.run_id,
        "analysis_label": cli.analysis_label,
        "config": str(ctx.config),
        "checkpoint": str(ctx.checkpoint),
        "protocol_file": str(protocol_path) if protocol_path else None,
        "protocol": protocol,
        "n_dataset_rows": int(len(accessor.eligible)),
        "n_adjacent_eligible": int(accessor.eligible.sum()),
        "joint_label_tasks": list(accessor.joint_tasks),
    }
    _reviewer.write_run_metadata(
        out_dir,
        run_hash=run_hash,
        metadata=metadata,
        protocol_hash_value=protocol_digest,
    )

    produced = len(processed)
    cursor = 0
    next_part = len(existing)
    parity_checked = False
    progress = tqdm(ctx.loader, desc=f"S desync:{dataset_task}:{cli.model_label}:{cli.split}")
    for batch in progress:
        batch_n = _batch_size(batch)
        batch_positions = np.arange(cursor, cursor + batch_n, dtype=np.int64)
        cursor += batch_n
        local_mask = accessor.eligible[batch_positions]
        if processed:
            local_mask &= np.asarray([int(pos) not in processed for pos in batch_positions], dtype=bool)
        metadata_missing = batch.get("metadata", {}).get("modality_missing_mask", {})
        for modality in modalities:
            missing = metadata_missing.get(modality) if isinstance(metadata_missing, dict) else None
            if torch.is_tensor(missing) and int(missing.numel()) == batch_n:
                local_mask &= ~missing.detach().cpu().numpy().astype(bool).reshape(-1)
        local_indices = np.flatnonzero(local_mask)
        if local_indices.size == 0:
            continue
        if cli.max_samples is not None:
            remaining = int(cli.max_samples) - produced
            if remaining <= 0:
                break
            local_indices = local_indices[:remaining]
        positions = batch_positions[local_indices]
        selected = _select_batch_rows(batch, local_indices)

        clean_components, labels, availability = compute_components_from_batch(model, selected, device)
        if not bool(torch.all(availability > 0).item()):
            raise RuntimeError("An eligible S anchor unexpectedly has an unavailable modality.")
        clean_routes = _route_arrays(model, clean_components, route_names)
        n_anchor = int(positions.shape[0])
        cosine = np.full((n_anchor, len(specs), len(route_names)), np.nan, dtype=np.float32)
        normalized_l2 = np.full_like(cosine, np.nan)
        cosine[:, spec_index[("aligned", "", 0.0)], :] = 0.0
        normalized_l2[:, spec_index[("aligned", "", 0.0)], :] = 0.0

        # HDF5 is the main shared-server bottleneck.  Load the three real rows
        # once per modality/batch and derive every lag crop in memory.
        raw_triplets = {
            modality: accessor.raw_triplet(positions, modality) for modality in modalities
        }
        sample_rates = {
            modality: accessor.sample_rate(int(positions[0]), modality) for modality in modalities
        }
        current_raw = {
            modality: _reviewer.normalize_channels(raw_triplets[modality][1])
            for modality in modalities
        }
        if not parity_checked:
            for modality in modalities:
                loader_value = selected["timeseries"][modality]
                if loader_value.ndim == 4:
                    loader_value = loader_value[:, 0]
                loader_np = loader_value.detach().cpu().numpy().astype(np.float32, copy=False)
                max_abs = float(np.max(np.abs(loader_np - current_raw[modality])))
                if not np.isfinite(max_abs) or max_abs > float(cli.parity_atol):
                    raise RuntimeError(
                        f"Raw-splicer clean parity failed for {modality}: max_abs={max_abs:.6g}, "
                        f"atol={cli.parity_atol}."
                    )
            parity_checked = True

        for lag_abs in cli.resolved_lags_sec:
            shifted: Dict[Tuple[str, int], np.ndarray] = {}
            for modality in modalities:
                shifted[(modality, -1)] = accessor.shifted_triplet(
                    raw_triplets[modality],
                    sample_rate=sample_rates[modality],
                    shift_seconds=-float(lag_abs),
                )
                shifted[(modality, 1)] = accessor.shifted_triplet(
                    raw_triplets[modality],
                    sample_rate=sample_rates[modality],
                    shift_seconds=float(lag_abs),
                )

            for direction in (-1, 1):
                signed_lag = float(direction * lag_abs)
                cases: List[Tuple[ConditionSpec, Dict[str, np.ndarray]]] = []
                cases.append(
                    (
                        ConditionSpec("common", "all", signed_lag),
                        {modality: shifted[(modality, direction)] for modality in modalities},
                    )
                )
                for target in shift_modalities:
                    cases.append(
                        (
                            ConditionSpec("relative", target, signed_lag),
                            {
                                modality: shifted[(modality, direction)] if modality == target else current_raw[modality]
                                for modality in modalities
                            },
                        )
                    )
                    cases.append(
                        (
                            ConditionSpec("matched_relative", target, signed_lag),
                            {
                                modality: shifted[(modality, direction)]
                                if modality == target
                                else shifted[(modality, -direction)]
                                for modality in modalities
                            },
                        )
                    )

                for spec, replacements in cases:
                    changed_batch = _condition_batch(selected, replacements)
                    changed_components, changed_labels, changed_availability = compute_components_from_batch(
                        model, changed_batch, device
                    )
                    if not torch.equal(labels, changed_labels):
                        raise RuntimeError("Labels changed during a representation-only temporal intervention.")
                    if not torch.equal(availability, changed_availability):
                        raise RuntimeError("Availability changed during a temporal intervention.")
                    changed_routes = _route_arrays(model, changed_components, route_names)
                    case_idx = spec_index[(spec.condition, spec.target_modality, spec.lag_seconds)]
                    for route_idx, route in enumerate(route_names):
                        cosine[:, case_idx, route_idx], normalized_l2[:, case_idx, route_idx] = _distance_rows(
                            clean_routes[route], changed_routes[route]
                        )

        if not np.all(np.isfinite(cosine)) or not np.all(np.isfinite(normalized_l2)):
            raise RuntimeError("Non-finite route drift encountered; refusing to write a shard.")
        meta = accessor.metadata
        shard_path = shard_dir / f"part-{next_part:06d}-{int(positions[0]):09d}-{int(positions[-1]):09d}.npz"
        _atomic_npz(
            shard_path,
            run_hash=np.asarray(run_hash),
            anchor_position=positions.astype(np.int64),
            subject_id=np.asarray(meta["subject_group"])[positions].astype(str),
            session_id=np.asarray(meta["session_group"])[positions].astype(str),
            subject_raw=np.asarray(meta["subject_raw"])[positions].astype(str),
            time_index=np.asarray(meta["time_index"])[positions].astype(np.int64),
            label=labels.detach().cpu().numpy().astype(np.int64),
            label_stable=accessor.label_stable[positions].astype(bool),
            route=np.asarray(route_names),
            condition=np.asarray([spec.condition for spec in specs]),
            target_modality=np.asarray([spec.target_modality for spec in specs]),
            lag_seconds=np.asarray([spec.lag_seconds for spec in specs], dtype=np.float32),
            direction=np.asarray([spec.direction for spec in specs], dtype=np.int8),
            cosine_drift=cosine,
            normalized_l2=normalized_l2,
        )
        existing.append(shard_path)
        processed.update(int(x) for x in positions)
        produced += n_anchor
        next_part += 1
        progress.set_postfix(anchors=produced)
        if cli.max_samples is not None and produced >= int(cli.max_samples):
            break

    if not existing:
        raise RuntimeError("No eligible adjacent-window anchors were evaluated.")

    scalar_rows, subject_rows = _summarize_shards(
        existing,
        cli=cli,
        specs=specs,
        route_names=route_names,
    )
    scalar_path = out_dir / "s_temporal_desynchronization_scalar.csv.gz"
    subject_path = out_dir / "s_temporal_desynchronization_subject.csv.gz"
    manifest_path = out_dir / "s_temporal_desynchronization_npz_manifest.csv.gz"
    _write_csv_gzip(scalar_path, scalar_rows)
    _write_csv_gzip(subject_path, subject_rows)
    _write_npz_manifest(manifest_path, existing, out_dir)
    _validate_npz_manifest(manifest_path, out_dir, run_hash)

    metadata.update(
        {
            "n_processed": int(len(processed)),
            "n_label_stable": int(accessor.label_stable[np.asarray(sorted(processed), dtype=np.int64)].sum()),
            "n_shards": len(existing),
            "scalar_csv": str(scalar_path),
            "subject_csv": str(subject_path),
            "npz_manifest_csv": str(manifest_path),
            "representation_only": True,
            "downstream_head_interface": (
                "Not evaluated here. Join frozen-head predictions downstream by anchor_position; "
                "the representation shards are the canonical S-analysis interface."
            ),
        }
    )
    _reviewer.write_run_metadata(
        out_dir,
        run_hash=run_hash,
        metadata=metadata,
        protocol_hash_value=protocol_digest,
    )
    # The common completion contract validates gzip CSV shards.  Dense NPZ
    # checksums are captured by the gzip manifest, which is itself checksummed
    # in _SUCCESS alongside the scalar and subject-level analysis tables.
    artifacts = [scalar_path, subject_path, manifest_path]
    _reviewer.mark_success(
        out_dir,
        run_hash=run_hash,
        shard_paths=artifacts,
        metadata={
            "protocol_hash": protocol_digest,
            "analysis": ANALYSIS_NAME,
            "split": cli.split,
            "dataset": cli.dataset,
            "task": cli.task,
            "model_label": cli.model_label,
            "n_processed": len(processed),
            "scientific_spec_hash": scientific_spec_hash,
            "config_sha256": config_sha,
            "checkpoint_sha256": checkpoint_sha,
        },
    )
    print(
        f"[OK] wrote {len(existing)} NPZ shard(s), {scalar_path}, {subject_path}, "
        f"and {manifest_path}"
    )


if __name__ == "__main__":
    main()
