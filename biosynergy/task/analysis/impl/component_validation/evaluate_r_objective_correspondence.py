#!/usr/bin/env python3
"""Reviewer-facing R objective-correspondence diagnostic.

The evaluator compares the shared route from a full input with shared routes
from modality subsets.  A metadata-matched, temporally distant window provides
the negative reference.  All comparisons are within one frozen checkpoint;
raw coordinates are never compared across Full/NoRloss checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import torch
from tqdm import tqdm

try:
    from . import common as _common
    from . import reviewer_validation_common as _reviewer
except ImportError:  # Direct script execution.
    import common as _common
    import reviewer_validation_common as _reviewer


SCHEMA_VERSION = 1
DEFAULT_SUBSETS = (
    "no_ecg",
    "no_eeg",
    "no_emg",
    "ecg_only",
    "eeg_only",
    "emg_only",
)
JOINT_TASKS = {
    "physionet2018": ("sleep_stage", "arousal"),
    "dreamt": ("sleep_stage", "hypopnea"),
    "multiphysio_hrc": ("stai_class", "nasa_class"),
}


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint-path", default=None)
    p.add_argument("--dataset", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--variant", required=True)
    p.add_argument("--analysis-label", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--run-hash", default=None)
    p.add_argument("--protocol-file", default=None)
    p.add_argument("--split", default="valid")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--num-class", type=int, default=None)
    p.add_argument("--specific-task", default=None)
    p.add_argument("--subsets", default=",".join(DEFAULT_SUBSETS))
    p.add_argument("--min-donor-gap-seconds", type=float, default=60.0)
    p.add_argument("--donor-permutations", type=int, default=5)
    p.add_argument("--analysis-seed", type=int, default=2027)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def _sha256_text(payload: Mapping[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _resolve_contract(
    cli: argparse.Namespace,
    *,
    analysis: str,
    fallback_spec: Mapping[str, Any],
) -> tuple[str, str]:
    """Resolve the per-job hash and enforce the validation-to-test protocol gate."""

    run_hash = _reviewer.resolve_run_hash(cli.run_hash, fallback_spec=fallback_spec)
    if cli.protocol_file:
        document = _reviewer.load_protocol_lock_document(
            cli.protocol_file,
            require_locked=str(cli.split) == "test",
        )
        protocol = document["protocol"]
        if str(protocol.get("run_id")) != str(cli.run_id):
            raise _reviewer.ProtocolValidationError(
                f"protocol run_id={protocol.get('run_id')!r} does not match {cli.run_id!r}"
            )
        scoped_tasks = protocol.get("scope", {}).get("datasets", {}).get(cli.dataset, [])
        if cli.task not in scoped_tasks:
            raise _reviewer.ProtocolValidationError(
                f"{cli.dataset}/{cli.task} is not present in the locked paper scope"
            )
        scoped_models = protocol.get("scope", {}).get("analyses", {}).get(analysis, [])
        if cli.analysis_label not in scoped_models:
            raise _reviewer.ProtocolValidationError(
                f"{analysis}/{cli.analysis_label} is not present in the protocol matrix"
            )
        interventions = protocol.get("interventions", {})
        if analysis in {"r_objective_correspondence", "u_donor_selectivity"}:
            expected_gap = float(interventions.get("donor_min_gap_seconds"))
            expected_donors = int(interventions.get("donors_per_anchor"))
            expected_seed = int(interventions.get("donor_seed"))
            if not math.isclose(
                float(fallback_spec["min_donor_gap_seconds"]),
                expected_gap,
                rel_tol=0.0,
                abs_tol=1e-9,
            ):
                raise _reviewer.ProtocolValidationError(
                    "donor minimum gap differs from the protocol"
                )
            if int(fallback_spec["donor_permutations"]) != expected_donors:
                raise _reviewer.ProtocolValidationError(
                    "donors-per-anchor differs from the protocol"
                )
            if int(fallback_spec["analysis_seed"]) != expected_seed:
                raise _reviewer.ProtocolValidationError("donor seed differs from the protocol")
        if analysis == "r_objective_correspondence":
            expected_subsets = [str(value) for value in interventions.get("r_subsets", [])]
            actual_subsets = [str(value) for value in fallback_spec["subsets"]]
            if not expected_subsets or actual_subsets != expected_subsets:
                raise _reviewer.ProtocolValidationError(
                    f"R subsets differ from protocol: {actual_subsets} != {expected_subsets}"
                )
        if fallback_spec.get("max_samples") is not None:
            raise _reviewer.ProtocolValidationError(
                "locked/candidate protocol jobs must not use --max-samples"
            )
        split_contract = protocol.get("splits", {})
        expected_split = (
            split_contract.get("locked_evaluation")
            if str(cli.split) == "test"
            else split_contract.get("protocol_selection")
        )
        if str(expected_split) != str(cli.split):
            raise _reviewer.ProtocolValidationError(
                f"protocol split contract expects {expected_split!r}, got {cli.split!r}"
            )
        protocol_digest = str(document["protocol_hash"])
        environment_digest = os.environ.get("BIOSYNERGY_PROTOCOL_HASH", "").strip()
        if environment_digest and environment_digest != protocol_digest:
            raise _reviewer.ProtocolValidationError(
                "BIOSYNERGY_PROTOCOL_HASH does not match the supplied protocol document"
            )
    else:
        if str(cli.split) == "test":
            raise _reviewer.ProtocolValidationError(
                "test inference requires a locked --protocol-file"
            )
        protocol_digest = _reviewer.protocol_hash(
            {
                "state": "ad_hoc_validation_smoke",
                "run_id": cli.run_id,
                "analysis": analysis,
            }
        )
    return run_hash, protocol_digest


def _cosine_rows(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    y64 = np.asarray(y, dtype=np.float64)
    denom = np.linalg.norm(x64, axis=1) * np.linalg.norm(y64, axis=1)
    out = np.full(x64.shape[0], np.nan, dtype=np.float64)
    good = denom > eps
    out[good] = np.sum(x64[good] * y64[good], axis=1) / denom[good]
    return out


def _dataset_metadata(loader_dataset: Any) -> tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    meta = _common.metadata_from_loader_dataset(loader_dataset)
    try:
        inners = list(loader_dataset._MultimodalBiosignalDataset__datasets)
    except Exception as exc:  # pragma: no cover - real loader contract guard.
        raise RuntimeError("R diagnostic requires the canonical multimodal dataset wrapper.") from exc
    if len(inners) != 1:
        raise RuntimeError(f"Expected one downstream dataset, got {len(inners)}")
    inner = inners[0]
    modality_data = inner._SingleMultimodalBiosignalDataset__modality_data
    first_group = next(iter(modality_data.values()))
    raw_labels = json.loads(first_group.file.attrs["labels"])
    labels = {str(k): np.asarray(v, dtype=np.int64) for k, v in raw_labels.items()}
    n = len(meta["subject_raw"])
    bad = {key: value.shape for key, value in labels.items() if value.shape[0] != n}
    if bad:
        raise RuntimeError(f"Joint-label arrays do not align with metadata n={n}: {bad}")
    return meta, labels


def _time_axis_audit(
    loader_dataset: Any,
    metadata: Mapping[str, np.ndarray],
    runtime_args: Any,
) -> Dict[str, Any]:
    """Verify that integer suffix gaps can be converted to physical seconds."""

    inners = list(loader_dataset._MultimodalBiosignalDataset__datasets)
    h5_windows: List[float] = []
    for inner in inners:
        modality_data = inner._SingleMultimodalBiosignalDataset__modality_data
        first_group = next(iter(modality_data.values()))
        value = first_group.file.attrs.get("window_size_sec")
        if value is None:
            raise RuntimeError("H5 input lacks required window_size_sec provenance")
        h5_windows.append(float(np.asarray(value).reshape(-1)[0]))
    configured_window = float(getattr(runtime_args, "window_duration_sec"))
    configured_stride = float(getattr(runtime_args, "stride_sec"))
    if not math.isclose(configured_window, configured_stride, rel_tol=0.0, abs_tol=1e-9):
        raise RuntimeError(
            "Reviewer donor analysis requires non-overlapping prewindowed data "
            f"(window={configured_window}, stride={configured_stride})"
        )
    if any(
        not math.isclose(value, configured_window, rel_tol=0.0, abs_tol=1e-9)
        for value in h5_windows
    ):
        raise RuntimeError(
            f"H5 window_size_sec={sorted(set(h5_windows))} differs from config "
            f"window_duration_sec={configured_window}"
        )
    raw_ids = np.asarray(metadata["subject_raw"]).astype(str)
    suffix_ok = np.asarray(
        [bool(re.fullmatch(r".*_[0-9]+", raw)) for raw in raw_ids],
        dtype=bool,
    )
    if not bool(np.all(suffix_ok)):
        raise RuntimeError(
            f"Window-ordinal suffix parsing failed for {int((~suffix_ok).sum())} rows"
        )
    sessions = np.asarray(metadata["session_group"]).astype(str)
    times = np.asarray(metadata["time_index"], dtype=np.int64)
    pairs = {(session, int(time)) for session, time in zip(sessions, times)}
    if len(pairs) != len(times):
        raise RuntimeError("Duplicate (session,time_index) rows make donor gaps ambiguous")
    adjacent = 0
    possible = 0
    for session in np.unique(sessions):
        ordered = np.sort(times[sessions == session])
        if ordered.size > 1:
            diffs = np.diff(ordered)
            adjacent += int(np.sum(diffs == 1))
            possible += int(diffs.size)
    return {
        "time_index_unit": "window_ordinal",
        "window_duration_sec": configured_window,
        "stride_sec": configured_stride,
        "h5_window_size_sec": sorted(set(h5_windows)),
        "suffix_parse_coverage": float(suffix_ok.mean()),
        "adjacent_pair_coverage": float(adjacent / possible) if possible else 0.0,
        "n_unique_session_time": len(pairs),
    }


def _donor_matrix(
    *,
    subject: Sequence[Any] | None = None,
    session: Sequence[Any],
    time_index: np.ndarray,
    joint_labels: np.ndarray,
    gap_windows: int,
    permutations: int,
    seed: int,
) -> np.ndarray:
    """Return [N, P] deterministic same-session/joint-label donor indices."""
    subjects = session if subject is None else subject
    return _reviewer.build_joint_label_donor_map(
        subjects,
        session,
        time_index,
        joint_labels,
        n_donors=int(permutations),
        min_gap=float(gap_windows),
        seed=int(seed),
        missing_label=-1,
    )


def _atomic_gzip_rows(path: Path, rows: Iterable[Dict[str, Any]], fields: Sequence[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    count = 0
    try:
        with gzip.open(tmp, "wt", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)
                count += 1
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return count


def _hierarchical_subject_effect_rows(
    shard_paths: Sequence[Path],
    *,
    analysis: str,
    primary_condition: str | None,
    cli: argparse.Namespace,
    run_hash: str,
    protocol_hash: str,
) -> List[Dict[str, Any]]:
    """Build equal-anchor subject effects without donor-coverage weighting.

    The hierarchy is donor mean within (anchor, source/subset modality), then
    modality mean within anchor, then anchor mean within subject.  This is the
    paired-bootstrap estimand; raw donor rows remain available for audit.
    """

    cells: Dict[tuple[str, int, str], List[float]] = {}
    subject_donor_rows: Dict[str, int] = {}
    subject_eligibility: Dict[str, set[tuple[int, str, int, int]]] = {}
    for path in shard_paths:
        with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if primary_condition is not None and row.get("condition") != primary_condition:
                    continue
                expected = {
                    "run_hash": run_hash,
                    "protocol_hash": protocol_hash,
                    "analysis": analysis,
                    "split": str(cli.split),
                    "dataset": str(cli.dataset),
                    "task": str(cli.task),
                    "model_label": str(cli.analysis_label),
                }
                if any(str(row.get(key)) != value for key, value in expected.items()):
                    raise RuntimeError(f"Raw identity mismatch while aggregating {path}")
                value = float(row["effect_value"])
                if not math.isfinite(value):
                    raise RuntimeError(f"Non-finite effect_value while aggregating {path}")
                key = (
                    str(row["subject_id"]),
                    int(row["sample_index"]),
                    str(row["modality"]),
                )
                stats = cells.setdefault(key, [0.0, 0.0])
                stats[0] += value
                stats[1] += 1.0
                subject_donor_rows[key[0]] = subject_donor_rows.get(key[0], 0) + 1
                eligibility_key = (
                    key[1],
                    key[2],
                    int(row["donor_id"]),
                    int(row["donor_sample_index"]),
                )
                subject_keys = subject_eligibility.setdefault(key[0], set())
                if eligibility_key in subject_keys:
                    raise RuntimeError(
                        f"Duplicate donor eligibility key for subject={key[0]}: {eligibility_key}"
                    )
                subject_keys.add(eligibility_key)
    if not cells:
        raise RuntimeError(f"No primary rows available for {analysis} subject aggregation")

    anchors: Dict[tuple[str, int], List[float]] = {}
    for (subject, sample_index, _modality), (total, count) in cells.items():
        stats = anchors.setdefault((subject, sample_index), [0.0, 0.0])
        stats[0] += total / count
        stats[1] += 1.0
    subjects: Dict[str, List[float]] = {}
    subject_cell_counts: Dict[str, int] = {}
    for (subject, _sample_index), (total, count) in anchors.items():
        stats = subjects.setdefault(subject, [0.0, 0.0])
        stats[0] += total / count
        stats[1] += 1.0
        subject_cell_counts[subject] = subject_cell_counts.get(subject, 0) + int(count)

    rows: List[Dict[str, Any]] = []
    for subject in sorted(subjects):
        total, n_anchors = subjects[subject]
        rows.append(
            {
                "run_hash": run_hash,
                "protocol_hash": protocol_hash,
                "analysis": analysis,
                "split": cli.split,
                "dataset": cli.dataset,
                "task": cli.task,
                "model_label": cli.analysis_label,
                "subject_id": subject,
                "session_id": "__subject_aggregate__",
                "time_index": -1,
                "condition": primary_condition or "primary",
                "effect_value": float(total / n_anchors),
                "n_anchors": int(n_anchors),
                "n_anchor_modality_cells": int(subject_cell_counts[subject]),
                "n_donor_rows": int(subject_donor_rows[subject]),
                "eligibility_sha256": _reviewer.make_run_hash(
                    {"keys": sorted(subject_eligibility[subject])}
                ),
            }
        )
    return rows


def _iter_rows(
    *,
    embeddings: Mapping[str, np.ndarray],
    donors: np.ndarray,
    metadata: Mapping[str, np.ndarray],
    task_labels: np.ndarray,
    joint_labels: np.ndarray,
    cli: argparse.Namespace,
    run_hash: str,
    protocol_hash: str,
) -> Iterable[Dict[str, Any]]:
    full = embeddings["full"]
    n = full.shape[0]
    for subset, values in embeddings.items():
        if subset == "full":
            continue
        same = _cosine_rows(full, values)
        subset_type = "leave_one_out" if subset.startswith("no_") else "single_only"
        modality = subset.removeprefix("no_").removesuffix("_only")
        for i in range(n):
            for donor_id, donor in enumerate(donors[i]):
                if donor < 0:
                    continue
                if not np.isfinite(same[i]):
                    raise RuntimeError(
                        f"Non-finite same-window R similarity at sample={i}, subset={subset}"
                    )
                donor_cos = float(_cosine_rows(full[i : i + 1], values[donor : donor + 1])[0])
                if not np.isfinite(donor_cos):
                    raise RuntimeError(
                        f"Non-finite donor R similarity at sample={i}, donor={donor}, subset={subset}"
                    )
                yield {
                    "schema_version": SCHEMA_VERSION,
                    "run_hash": run_hash,
                    "protocol_hash": protocol_hash,
                    "run_id": cli.run_id,
                    "analysis": "r_objective_correspondence",
                    "dataset": cli.dataset,
                    "task": cli.task,
                    "split": cli.split,
                    "model_label": cli.analysis_label,
                    "sample_index": i,
                    "subject_id": str(metadata["subject_group"][i]),
                    "session_id": str(metadata["session_group"][i]),
                    "time_index": int(metadata["time_index"][i]),
                    "label": int(task_labels[i]),
                    "joint_labels": json.dumps(joint_labels[i].tolist(), separators=(",", ":")),
                    "route": "R",
                    "condition": subset_type,
                    "modality": modality,
                    "donor_id": donor_id,
                    "donor_sample_index": int(donor),
                    "same_similarity": float(same[i]),
                    "donor_similarity": donor_cos,
                    "effect_value": float(same[i] - donor_cos),
                }


@torch.no_grad()
def main() -> None:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    cli = _parse_args()
    cli.specific_task = cli.specific_task or cli.task
    cli.num_class = int(cli.num_class or _common.auto_num_class(cli.dataset, cli.task))
    out_dir = _common.resolve_path(cli.output_dir)
    success = out_dir / "_SUCCESS"
    fallback_spec = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "r_objective_correspondence",
        "run_id": cli.run_id,
        "dataset": cli.dataset,
        "task": cli.task,
        "split": cli.split,
        "model_label": cli.analysis_label,
        "config": str(_common.resolve_path(cli.config)),
        "checkpoint": str(_common.resolve_path(cli.checkpoint_path)) if cli.checkpoint_path else None,
        "subsets": _common.parse_list(cli.subsets),
        "min_donor_gap_seconds": float(cli.min_donor_gap_seconds),
        "donor_permutations": int(cli.donor_permutations),
        "analysis_seed": int(cli.analysis_seed),
        "max_samples": cli.max_samples,
    }
    run_hash, protocol_digest = _resolve_contract(
        cli,
        analysis="r_objective_correspondence",
        fallback_spec=fallback_spec,
    )
    if cli.resume and success.is_file():
        _reviewer.validate_success_marker(out_dir, expected_run_hash=run_hash)
        print(f"[RESUME] verified complete output exists: {out_dir}")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = _common.build_pretrained_context(cli)
    config_digest = _reviewer.file_sha256(ctx.config)
    checkpoint_digest = _reviewer.file_sha256(ctx.checkpoint)
    expected_config_digest = os.environ.get("BIOSYNERGY_EXPECTED_CONFIG_SHA256", "").strip()
    expected_checkpoint_digest = os.environ.get(
        "BIOSYNERGY_EXPECTED_CHECKPOINT_SHA256", ""
    ).strip()
    if expected_config_digest and config_digest != expected_config_digest:
        raise RuntimeError(
            f"Generated config SHA256 mismatch: {config_digest} != {expected_config_digest}"
        )
    if expected_checkpoint_digest and checkpoint_digest != expected_checkpoint_digest:
        raise RuntimeError(
            f"Checkpoint SHA256 mismatch: {checkpoint_digest} != {expected_checkpoint_digest}"
        )
    _common.require_sequential_loader(ctx.loader, analysis_name="r_objective_correspondence")
    meta, all_labels = _dataset_metadata(ctx.loader.dataset)
    time_axis = _time_axis_audit(ctx.loader.dataset, meta, ctx.args)
    tasks = JOINT_TASKS.get(cli.dataset, (cli.task,))
    missing_tasks = [task for task in tasks if task not in all_labels]
    if missing_tasks:
        raise KeyError(f"Missing joint labels for {cli.dataset}: {missing_tasks}")
    joint = np.stack([all_labels[task] for task in tasks], axis=1)
    task_labels = all_labels[cli.task]
    max_n = len(task_labels) if cli.max_samples is None else min(len(task_labels), int(cli.max_samples))
    for key in list(meta):
        value = np.asarray(meta[key])
        if value.ndim and value.shape[0] == len(task_labels):
            meta[key] = value[:max_n]
    joint = joint[:max_n]
    task_labels = task_labels[:max_n]

    subsets = [x for x in _common.parse_list(cli.subsets) if x != "full"]
    if not subsets or len(subsets) != len(set(subsets)):
        raise ValueError("--subsets must contain a non-empty, duplicate-free ordered list")
    chunks: Dict[str, List[np.ndarray]] = {"full": [], **{name: [] for name in subsets}}
    produced = 0
    for batch in tqdm(ctx.loader, desc=f"R objective:{cli.dataset}:{cli.analysis_label}:{cli.split}"):
        full_components, _labels, availability = _common.compute_components_from_batch(
            ctx.model, batch, ctx.device
        )
        if not bool(torch.all(availability > 0).item()):
            raise RuntimeError(
                "R objective analysis requires every anchor modality to be valid; "
                "encountered a missing-modality row"
            )
        full_r = _common.pooled_basic_components(ctx.model, full_components)["R"]
        take = min(int(full_r.shape[0]), max_n - produced)
        if take <= 0:
            break
        chunks["full"].append(full_r[:take].float().cpu().numpy())
        for subset in subsets:
            avail = _common.availability_for_intervention(ctx.model, availability, subset)
            components, _labels_sub, _ = _common.compute_components_from_batch(
                ctx.model, batch, ctx.device, availability_override=avail
            )
            r = _common.pooled_basic_components(ctx.model, components)["R"]
            chunks[subset].append(r[:take].float().cpu().numpy())
        produced += take
        if produced >= max_n:
            break
    embeddings = {key: np.concatenate(parts, axis=0) for key, parts in chunks.items() if parts}
    if set(embeddings) != {"full", *subsets}:
        raise RuntimeError(f"Incomplete R extraction: {sorted(embeddings)}")
    if any(value.shape[0] != produced for value in embeddings.values()):
        raise RuntimeError("R subset arrays are not row-aligned.")

    stride_sec = float(getattr(ctx.args, "stride_sec", getattr(ctx.args, "window_duration_sec", 30.0)))
    gap_windows = max(1, int(math.ceil(float(cli.min_donor_gap_seconds) / stride_sec)))
    donors = _donor_matrix(
        subject=meta["subject_group"][:produced],
        session=meta["session_group"][:produced],
        time_index=np.asarray(meta["time_index"][:produced]),
        joint_labels=joint[:produced],
        gap_windows=gap_windows,
        permutations=int(cli.donor_permutations),
        seed=int(cli.analysis_seed),
    )
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "run_id": cli.run_id,
        "analysis": "r_objective_correspondence",
        "dataset": cli.dataset,
        "task": cli.task,
        "split": cli.split,
        "model_label": cli.analysis_label,
        "checkpoint": str(ctx.checkpoint),
        "checkpoint_size": ctx.checkpoint.stat().st_size,
        "checkpoint_sha256": checkpoint_digest,
        "config": str(ctx.config),
        "config_sha256": config_digest,
        "subsets": subsets,
        "joint_tasks": list(tasks),
        "min_donor_gap_seconds": float(cli.min_donor_gap_seconds),
        "gap_windows": gap_windows,
        "donor_permutations": int(cli.donor_permutations),
        "analysis_seed": int(cli.analysis_seed),
        "modality_validity_policy": "require_all_modalities",
        "n_invalid_modality_anchors": 0,
        "time_axis": time_axis,
        "n_extracted": int(produced),
        "donor_coverage": _reviewer.donor_coverage(donors),
    }
    provenance["run_hash"] = run_hash
    provenance["protocol_hash"] = protocol_digest
    fields = [
        "schema_version", "run_hash", "protocol_hash", "run_id", "analysis", "dataset", "task",
        "split", "model_label", "sample_index", "subject_id", "session_id",
        "time_index", "label", "joint_labels", "route", "condition", "modality",
        "donor_id", "donor_sample_index", "same_similarity", "donor_similarity",
        "effect_value",
    ]
    raw_path = out_dir / "parts" / "part-00000.csv.gz"
    shard = _reviewer.write_gzip_csv_atomic(
        raw_path,
        _iter_rows(
            embeddings=embeddings,
            donors=donors,
            metadata=meta,
            task_labels=task_labels,
            joint_labels=joint,
            cli=cli,
            run_hash=run_hash,
            protocol_hash=protocol_digest,
        ),
        fieldnames=fields,
    )
    n_rows = int(shard["row_count"])
    if n_rows <= 0:
        raise RuntimeError("R objective diagnostic produced no donor-matched rows.")
    provenance["n_raw_rows"] = n_rows
    subject_path = out_dir / "r_objective_correspondence_subject_effects.csv.gz"
    subject_rows = _hierarchical_subject_effect_rows(
        [raw_path],
        analysis="r_objective_correspondence",
        primary_condition="leave_one_out",
        cli=cli,
        run_hash=run_hash,
        protocol_hash=protocol_digest,
    )
    _reviewer.write_gzip_csv_atomic(
        subject_path,
        subject_rows,
        fieldnames=list(subject_rows[0].keys()),
    )
    provenance["n_subjects"] = len(subject_rows)
    _reviewer.write_run_metadata(
        out_dir,
        run_hash=run_hash,
        protocol_hash_value=protocol_digest,
        metadata=provenance,
    )
    _reviewer.mark_success(
        out_dir,
        run_hash=run_hash,
        shard_paths=[raw_path, subject_path],
        metadata={
            "protocol_hash": protocol_digest,
            "analysis": "r_objective_correspondence",
            "n_rows": n_rows,
            "donor_coverage": provenance["donor_coverage"],
            "config_sha256": config_digest,
            "checkpoint_sha256": checkpoint_digest,
        },
    )
    print(f"[OK] wrote {raw_path} rows={n_rows}")


if __name__ == "__main__":
    main()
