#!/usr/bin/env python3
"""Aggregate the frozen Full-model R partial-view correspondence diagnostic.

This is a CPU-only, post-inference aggregation over the three locked Full test
shards produced by ``evaluate_r_objective_correspondence.py``.  It deliberately
does not load a model or compare checkpoints.

The estimand is constructed in this order:

1. average matched donors within each (anchor, omitted modality) cell;
2. average the three leave-one-out modality cells within each anchor;
3. average anchors within each participant;
4. average participants within each dataset; and
5. average the three dataset estimates with equal dataset weight.

Repeating ``same_similarity`` once per donor is intentional in the raw schema.
Consequently, averaging raw rows directly would incorrectly give anchors with
more eligible donors more weight; this script explicitly prevents that error.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


THIS_FILE = Path(__file__).resolve()
REPO_ROOT = THIS_FILE.parents[5]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biosynergy.task.analysis.reviewer_inference.contract import (  # noqa: E402
    marker_shards,
    validate_success_marker,
)


SCHEMA_VERSION = 1
RUN_ID = "reviewer_p0_bootstrap_20260831_v1"
ANALYSIS = "r_objective_correspondence"
MODEL_LABEL = "Full"
SPLIT = "test"
MODALITIES = ("ecg", "eeg", "emg")
DATASET_JOBS = (
    ("physionet2018", "sleep_stage", "physionet2018_sleep_stage"),
    ("dreamt", "sleep_stage", "dreamt_sleep_stage"),
    ("multiphysio_hrc", "stai_class", "multiphysio_hrc_stai_class"),
)
REQUIRED_COLUMNS = {
    "schema_version",
    "run_hash",
    "protocol_hash",
    "run_id",
    "analysis",
    "dataset",
    "task",
    "split",
    "model_label",
    "sample_index",
    "subject_id",
    "session_id",
    "time_index",
    "label",
    "joint_labels",
    "route",
    "condition",
    "modality",
    "donor_id",
    "donor_sample_index",
    "same_similarity",
    "donor_similarity",
    "effect_value",
}
FLOAT_TOLERANCE = 1e-10


@dataclass
class CellAccumulator:
    subject_id: str
    session_id: str
    sample_index: int
    time_index: int
    modality: str
    same_similarity: float
    donor_similarity_sum: float = 0.0
    effect_sum: float = 0.0
    donor_count: int = 0


@dataclass
class SubjectModalityAccumulator:
    same_sum: float = 0.0
    donor_sum: float = 0.0
    delta_sum: float = 0.0
    n_anchors: int = 0
    n_donor_rows: int = 0


@dataclass
class AnchorAccumulator:
    subject_id: str
    session_id: str
    sample_index: int
    time_index: int
    same_sum: float = 0.0
    donor_sum: float = 0.0
    delta_sum: float = 0.0
    modality_mask: int = 0
    n_modalities: int = 0
    n_donor_rows: int = 0
    donor_samples: tuple[int, ...] | None = None


def _parse_args() -> argparse.Namespace:
    default_run_root = (
        REPO_ROOT
        / "biosynergy"
        / "reports"
        / "reviewer_inference"
        / RUN_ID
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=default_run_root)
    parser.add_argument("--bootstrap-repetitions", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=2027)
    parser.add_argument("--confidence", type=float, default=0.95)
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Explicitly replace this script's three outputs if they already exist.",
    )
    return parser.parse_args()


def _finite_float(raw: Any, *, field: str, row_number: int) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"row {row_number}: invalid {field}={raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"row {row_number}: non-finite {field}={value!r}")
    return value


def _integer(raw: Any, *, field: str, row_number: int) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"row {row_number}: invalid {field}={raw!r}") from exc
    return value


def _scope_seed(base_seed: int, scope: str) -> int:
    digest = hashlib.sha256(
        json.dumps(
            {"base_seed": int(base_seed), "scope": str(scope)},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def _bootstrap_subject_means(
    values: np.ndarray,
    *,
    repetitions: int,
    seed: int,
) -> np.ndarray:
    """Jointly bootstrap [same, donor, delta] participant means."""

    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 3 or array.shape[0] < 2:
        raise ValueError(f"bootstrap values must have shape [N>=2,3], got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("bootstrap values contain a non-finite number")
    rng = np.random.default_rng(int(seed))
    output = np.empty((int(repetitions), 3), dtype=np.float64)
    chunk_size = max(1, min(int(repetitions), 200_000 // len(array)))
    for start in range(0, int(repetitions), chunk_size):
        stop = min(int(repetitions), start + chunk_size)
        indices = rng.integers(0, len(array), size=(stop - start, len(array)))
        output[start:stop] = array[indices].mean(axis=1)
    return output


def _bootstrap_dataset_equal(
    values_by_dataset: Mapping[str, np.ndarray],
    *,
    repetitions: int,
    seed: int,
) -> np.ndarray:
    """Resample participants within each dataset, then weight datasets 1/3."""

    if tuple(values_by_dataset) != tuple(item[0] for item in DATASET_JOBS):
        raise ValueError("dataset order/content differs from the fixed three-dataset scope")
    arrays = [np.asarray(values_by_dataset[name], dtype=np.float64) for name in values_by_dataset]
    if any(array.ndim != 2 or array.shape[1] != 3 or len(array) < 2 for array in arrays):
        raise ValueError("each dataset must provide at least two [same, donor, delta] rows")
    if any(not np.isfinite(array).all() for array in arrays):
        raise ValueError("dataset-equal bootstrap values contain a non-finite number")

    rng = np.random.default_rng(int(seed))
    output = np.empty((int(repetitions), 3), dtype=np.float64)
    chunk_size = 500
    for start in range(0, int(repetitions), chunk_size):
        stop = min(int(repetitions), start + chunk_size)
        combined = np.zeros((stop - start, 3), dtype=np.float64)
        for array in arrays:
            indices = rng.integers(0, len(array), size=(stop - start, len(array)))
            combined += array[indices].mean(axis=1)
        output[start:stop] = combined / len(arrays)
    return output


def _interval(draws: np.ndarray, confidence: float) -> tuple[np.ndarray, np.ndarray]:
    alpha = (1.0 - float(confidence)) / 2.0
    low, high = np.quantile(draws, [alpha, 1.0 - alpha], axis=0)
    return low, high


def _load_run_contract(output_dir: Path, dataset: str, task: str) -> tuple[Path, dict[str, Any]]:
    metadata_path = output_dir / "run_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"missing run metadata: {metadata_path}")
    document = json.loads(metadata_path.read_text(encoding="utf-8"))
    if int(document.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ValueError(f"unsupported run metadata schema: {metadata_path}")
    metadata = document.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"run metadata lacks object-valued metadata: {metadata_path}")
    expected = {
        "run_id": RUN_ID,
        "analysis": ANALYSIS,
        "dataset": dataset,
        "task": task,
        "split": SPLIT,
        "model_label": MODEL_LABEL,
    }
    for field, value in expected.items():
        if str(metadata.get(field)) != value:
            raise ValueError(
                f"run metadata {field} mismatch in {metadata_path}: "
                f"{metadata.get(field)!r} != {value!r}"
            )
    run_hash = str(document.get("run_hash", ""))
    protocol_hash = str(document.get("protocol_hash", ""))
    if not run_hash.startswith("sha256:") or not protocol_hash.startswith("sha256:"):
        raise ValueError(f"run metadata lacks valid hashes: {metadata_path}")

    marker = validate_success_marker(output_dir, run_hash, verify_checksums=True)
    raw_candidates = [
        path
        for path in marker_shards(output_dir, marker)
        if path.parent.name == "parts" and path.name.endswith(".csv.gz")
    ]
    if len(raw_candidates) != 1:
        raise ValueError(
            f"expected exactly one marker-listed raw part in {output_dir}, "
            f"found {raw_candidates}"
        )
    return raw_candidates[0], {
        "run_hash": run_hash,
        "protocol_hash": protocol_hash,
        "metadata": metadata,
    }


def _aggregate_dataset(
    raw_path: Path,
    *,
    dataset: str,
    task: str,
    run_hash: str,
    protocol_hash: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Stream one raw shard and return participant×modality summaries."""

    subject_cells: dict[tuple[str, str], SubjectModalityAccumulator] = {}
    anchor_cells: dict[tuple[str, int], AnchorAccumulator] = {}
    completed_cells: set[tuple[str, int, str]] = set()
    current_key: tuple[str, int, str] | None = None
    current: CellAccumulator | None = None
    current_donor_ids: set[int] = set()
    current_donor_samples: set[int] = set()
    n_scanned = 0
    n_primary = 0
    n_effect_mismatch = 0

    def finalize_cell() -> None:
        nonlocal current_key, current, current_donor_ids, current_donor_samples
        if current_key is None or current is None:
            return
        if current.donor_count <= 0 or current.donor_count > 5:
            raise ValueError(f"invalid donor count for cell {current_key}: {current.donor_count}")
        if current_key in completed_cells:
            raise ValueError(f"duplicate/non-contiguous anchor-modality cell: {current_key}")
        completed_cells.add(current_key)
        donor_mean = current.donor_similarity_sum / current.donor_count
        delta_mean = current.effect_sum / current.donor_count
        expected_delta = current.same_similarity - donor_mean
        if not math.isclose(delta_mean, expected_delta, rel_tol=0.0, abs_tol=FLOAT_TOLERANCE):
            raise ValueError(
                f"cell effect mismatch {current_key}: {delta_mean} != {expected_delta}"
            )
        accumulator = subject_cells.setdefault(
            (current.subject_id, current.modality), SubjectModalityAccumulator()
        )
        accumulator.same_sum += current.same_similarity
        accumulator.donor_sum += donor_mean
        accumulator.delta_sum += delta_mean
        accumulator.n_anchors += 1
        accumulator.n_donor_rows += current.donor_count

        anchor_key = (current.subject_id, current.sample_index)
        anchor = anchor_cells.setdefault(
            anchor_key,
            AnchorAccumulator(
                subject_id=current.subject_id,
                session_id=current.session_id,
                sample_index=current.sample_index,
                time_index=current.time_index,
            ),
        )
        if (anchor.session_id, anchor.time_index) != (current.session_id, current.time_index):
            raise ValueError(f"anchor identity changes across modalities: {anchor_key}")
        bit = 1 << MODALITIES.index(current.modality)
        if anchor.modality_mask & bit:
            raise ValueError(f"duplicate modality cell for anchor: {anchor_key}/{current.modality}")
        donor_signature = tuple(sorted(current_donor_samples))
        if anchor.donor_samples is None:
            anchor.donor_samples = donor_signature
        elif anchor.donor_samples != donor_signature:
            raise ValueError(f"donor set changes across modalities for anchor: {anchor_key}")
        anchor.same_sum += current.same_similarity
        anchor.donor_sum += donor_mean
        anchor.delta_sum += delta_mean
        anchor.modality_mask |= bit
        anchor.n_modalities += 1
        anchor.n_donor_rows += current.donor_count

        current_key = None
        current = None
        current_donor_ids = set()
        current_donor_samples = set()

    expected_identity = {
        "schema_version": str(SCHEMA_VERSION),
        "run_hash": run_hash,
        "protocol_hash": protocol_hash,
        "run_id": RUN_ID,
        "analysis": ANALYSIS,
        "dataset": dataset,
        "task": task,
        "split": SPLIT,
        "model_label": MODEL_LABEL,
        "route": "R",
    }
    with gzip.open(raw_path, "rt", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header = set(reader.fieldnames or [])
        missing = REQUIRED_COLUMNS - header
        if missing:
            raise ValueError(f"raw shard missing columns {sorted(missing)}: {raw_path}")
        for row_number, row in enumerate(reader, start=2):
            n_scanned += 1
            for field, value in expected_identity.items():
                if str(row.get(field)) != value:
                    raise ValueError(
                        f"row {row_number}: {field} mismatch "
                        f"{row.get(field)!r} != {value!r}"
                    )
            condition = str(row["condition"])
            if condition not in {"leave_one_out", "single_only"}:
                raise ValueError(f"row {row_number}: unknown condition {condition!r}")
            if condition != "leave_one_out":
                continue
            n_primary += 1

            modality = str(row["modality"]).lower()
            if modality not in MODALITIES:
                raise ValueError(f"row {row_number}: invalid modality {modality!r}")
            subject_id = str(row["subject_id"])
            session_id = str(row["session_id"])
            if not subject_id or not session_id:
                raise ValueError(f"row {row_number}: empty subject/session identity")
            sample_index = _integer(row["sample_index"], field="sample_index", row_number=row_number)
            time_index = _integer(row["time_index"], field="time_index", row_number=row_number)
            donor_id = _integer(row["donor_id"], field="donor_id", row_number=row_number)
            donor_sample = _integer(
                row["donor_sample_index"], field="donor_sample_index", row_number=row_number
            )
            if sample_index < 0 or donor_sample < 0 or donor_sample == sample_index:
                raise ValueError(f"row {row_number}: invalid/self donor sample index")
            if donor_id < 0 or donor_id >= 5:
                raise ValueError(f"row {row_number}: donor_id outside [0,4]: {donor_id}")

            try:
                joint_labels = json.loads(str(row["joint_labels"]))
            except json.JSONDecodeError as exc:
                raise ValueError(f"row {row_number}: malformed joint_labels") from exc
            if (
                not isinstance(joint_labels, list)
                or len(joint_labels) != 2
                or any(value is None or int(value) < 0 for value in joint_labels)
            ):
                raise ValueError(f"row {row_number}: invalid joint_labels={joint_labels!r}")
            if _integer(row["label"], field="label", row_number=row_number) != int(joint_labels[0]):
                raise ValueError(f"row {row_number}: representative label differs from joint_labels[0]")

            same = _finite_float(row["same_similarity"], field="same_similarity", row_number=row_number)
            donor = _finite_float(
                row["donor_similarity"], field="donor_similarity", row_number=row_number
            )
            effect = _finite_float(row["effect_value"], field="effect_value", row_number=row_number)
            if not math.isclose(effect, same - donor, rel_tol=0.0, abs_tol=FLOAT_TOLERANCE):
                n_effect_mismatch += 1
                raise ValueError(
                    f"row {row_number}: effect_value != same_similarity-donor_similarity"
                )

            key = (subject_id, sample_index, modality)
            if key != current_key:
                finalize_cell()
                if key in completed_cells:
                    raise ValueError(f"duplicate/non-contiguous anchor-modality cell: {key}")
                current_key = key
                current = CellAccumulator(
                    subject_id=subject_id,
                    session_id=session_id,
                    sample_index=sample_index,
                    time_index=time_index,
                    modality=modality,
                    same_similarity=same,
                )
            assert current is not None
            if current.session_id != session_id or current.time_index != time_index:
                raise ValueError(f"row {row_number}: identity changes inside cell {key}")
            if not math.isclose(
                current.same_similarity, same, rel_tol=0.0, abs_tol=FLOAT_TOLERANCE
            ):
                raise ValueError(f"row {row_number}: same_similarity changes inside cell {key}")
            if donor_id in current_donor_ids or donor_sample in current_donor_samples:
                raise ValueError(f"row {row_number}: duplicate donor inside cell {key}")
            current_donor_ids.add(donor_id)
            current_donor_samples.add(donor_sample)
            current.donor_similarity_sum += donor
            current.effect_sum += effect
            current.donor_count += 1
            if n_scanned % 1_000_000 == 0:
                print(
                    f"[progress] {dataset}: scanned={n_scanned:,} primary={n_primary:,}",
                    flush=True,
                )
    finalize_cell()

    expected_mask = (1 << len(MODALITIES)) - 1
    incomplete = [
        key
        for key, anchor in anchor_cells.items()
        if anchor.modality_mask != expected_mask or anchor.n_modalities != len(MODALITIES)
    ]
    if incomplete:
        raise ValueError(f"anchors lacking all three leave-one-out cells: {incomplete[:5]}")

    # Literal modality-within-anchor, then anchor-within-subject aggregation for
    # the headline `modality=all` rows.  This is algebraically equivalent to an
    # average of subject×modality means only because the complete three-cell
    # anchor grid was enforced above, but keeping the explicit hierarchy makes
    # the intended estimand auditable.
    subject_anchor_values: dict[str, SubjectModalityAccumulator] = {}
    for anchor in anchor_cells.values():
        if not math.isclose(
            anchor.delta_sum / anchor.n_modalities,
            anchor.same_sum / anchor.n_modalities - anchor.donor_sum / anchor.n_modalities,
            rel_tol=0.0,
            abs_tol=FLOAT_TOLERANCE,
        ):
            raise ValueError(
                f"anchor aggregate identity fails: {anchor.subject_id}/{anchor.sample_index}"
            )
        accumulator = subject_anchor_values.setdefault(
            anchor.subject_id, SubjectModalityAccumulator()
        )
        accumulator.same_sum += anchor.same_sum / anchor.n_modalities
        accumulator.donor_sum += anchor.donor_sum / anchor.n_modalities
        accumulator.delta_sum += anchor.delta_sum / anchor.n_modalities
        accumulator.n_anchors += 1
        accumulator.n_donor_rows += anchor.n_donor_rows

    subjects = sorted({subject for subject, _ in subject_cells})
    rows: list[dict[str, Any]] = []
    for subject in subjects:
        modality_rows: list[dict[str, Any]] = []
        expected_anchor_count: int | None = None
        for modality in MODALITIES:
            accumulator = subject_cells.get((subject, modality))
            if accumulator is None or accumulator.n_anchors <= 0:
                raise ValueError(f"subject {subject!r} lacks modality {modality!r}")
            if expected_anchor_count is None:
                expected_anchor_count = accumulator.n_anchors
            elif accumulator.n_anchors != expected_anchor_count:
                raise ValueError(f"subject {subject!r} has unequal anchor counts across modalities")
            row = {
                "schema_version": SCHEMA_VERSION,
                "run_id": RUN_ID,
                "protocol_hash": protocol_hash,
                "split": SPLIT,
                "dataset": dataset,
                "task": task,
                "model_label": MODEL_LABEL,
                "subject_id": subject,
                "modality": modality,
                "same_similarity": accumulator.same_sum / accumulator.n_anchors,
                "donor_similarity": accumulator.donor_sum / accumulator.n_anchors,
                "delta": accumulator.delta_sum / accumulator.n_anchors,
                "n_anchors": accumulator.n_anchors,
                "n_donor_rows": accumulator.n_donor_rows,
            }
            if not math.isclose(
                float(row["delta"]),
                float(row["same_similarity"]) - float(row["donor_similarity"]),
                rel_tol=0.0,
                abs_tol=FLOAT_TOLERANCE,
            ):
                raise ValueError(f"subject/modality aggregate identity fails: {subject}/{modality}")
            rows.append(row)
            modality_rows.append(row)

        anchor_accumulator = subject_anchor_values.get(subject)
        if anchor_accumulator is None or anchor_accumulator.n_anchors != expected_anchor_count:
            raise ValueError(f"literal anchor hierarchy count mismatch for subject {subject!r}")
        overall = {
            "schema_version": SCHEMA_VERSION,
            "run_id": RUN_ID,
            "protocol_hash": protocol_hash,
            "split": SPLIT,
            "dataset": dataset,
            "task": task,
            "model_label": MODEL_LABEL,
            "subject_id": subject,
            "modality": "all",
            "same_similarity": anchor_accumulator.same_sum / anchor_accumulator.n_anchors,
            "donor_similarity": anchor_accumulator.donor_sum / anchor_accumulator.n_anchors,
            "delta": anchor_accumulator.delta_sum / anchor_accumulator.n_anchors,
            "n_anchors": anchor_accumulator.n_anchors,
            "n_donor_rows": anchor_accumulator.n_donor_rows,
        }
        if not math.isclose(
            float(overall["delta"]),
            float(overall["same_similarity"]) - float(overall["donor_similarity"]),
            rel_tol=0.0,
            abs_tol=FLOAT_TOLERANCE,
        ):
            raise ValueError(f"subject aggregate identity fails: {subject}")
        rows.append(overall)

    audit = {
        "dataset": dataset,
        "task": task,
        "raw_path": str(raw_path),
        "n_rows_scanned": n_scanned,
        "n_primary_rows": n_primary,
        "n_effect_mismatch": n_effect_mismatch,
        "n_subjects": len(subjects),
        "n_eligible_anchors": len(anchor_cells),
        "n_anchor_modality_cells": len(completed_cells),
    }
    return rows, audit


def _values(subject_rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray(
        [
            [float(row["same_similarity"]), float(row["donor_similarity"]), float(row["delta"])]
            for row in subject_rows
        ],
        dtype=np.float64,
    )


def _summary_row(
    *,
    level: str,
    dataset: str,
    task: str,
    modality: str,
    subject_rows: Sequence[Mapping[str, Any]],
    draws: np.ndarray,
    repetitions: int,
    seed: int,
    confidence: float,
) -> dict[str, Any]:
    values = _values(subject_rows)
    point = values.mean(axis=0)
    low, high = _interval(draws, confidence)
    if not math.isclose(point[2], point[0] - point[1], rel_tol=0.0, abs_tol=FLOAT_TOLERANCE):
        raise ValueError(f"summary identity fails for {dataset}/{modality}")
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": RUN_ID,
        "split": SPLIT,
        "level": level,
        "dataset": dataset,
        "task": task,
        "modality": modality,
        "n_subjects": len(subject_rows),
        "n_anchors": int(sum(int(row["n_anchors"]) for row in subject_rows)),
        "n_donor_rows": int(sum(int(row["n_donor_rows"]) for row in subject_rows)),
        "same_similarity": float(point[0]),
        "same_ci_low": float(low[0]),
        "same_ci_high": float(high[0]),
        "donor_similarity": float(point[1]),
        "donor_ci_low": float(low[1]),
        "donor_ci_high": float(high[1]),
        "delta": float(point[2]),
        "delta_ci_low": float(low[2]),
        "delta_ci_high": float(high[2]),
        "positive_subjects": int(sum(float(row["delta"]) > 0.0 for row in subject_rows)),
        "bootstrap_repetitions": int(repetitions),
        "bootstrap_seed": int(seed),
        "confidence": float(confidence),
        "aggregation": "donor_then_modality_then_anchor_then_subject",
    }


def _write_csv_atomic(path: Path, rows: Sequence[Mapping[str, Any]], *, replace: bool) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty CSV: {path}")
    if path.exists() and not replace:
        raise FileExistsError(f"output already exists; use --replace explicitly: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _write_text_atomic(path: Path, text: str, *, replace: bool) -> None:
    if path.exists() and not replace:
        raise FileExistsError(f"output already exists; use --replace explicitly: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _markdown(summary_rows: Sequence[Mapping[str, Any]], audits: Sequence[Mapping[str, Any]]) -> str:
    lines = [
        "# Full-only R partial-view preservation",
        "",
        "Frozen final-K4 Full representations on the locked test split were aggregated "
        "without a downstream head. `same` is the cosine similarity between full-input R "
        "and leave-one-modality-out R from the same window; `matched distant` uses a real "
        "window from the same subject, session, and two-task label stratum at least 60 s away.",
        "",
        "Donors were averaged first, followed by equal weighting of omitted modalities and "
        "anchors within each subject. Dataset rows are subject-equal; the final row gives "
        "each dataset one-third weight. Intervals are 10,000-replicate subject-bootstrap "
        "percentile intervals.",
        "",
        "| Scope | Omitted modality | N subject | Same | Matched distant | Difference (95% CI) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        scope = "Equal-weight overall" if row["dataset"] == "all_datasets" else str(row["dataset"])
        lines.append(
            "| {scope} | {modality} | {n} | {same:.4f} | {donor:.4f} | "
            "{delta:.4f} [{low:.4f}, {high:.4f}] |".format(
                scope=scope,
                modality=row["modality"],
                n=int(row["n_subjects"]),
                same=float(row["same_similarity"]),
                donor=float(row["donor_similarity"]),
                delta=float(row["delta"]),
                low=float(row["delta_ci_low"]),
                high=float(row["delta_ci_high"]),
            )
        )
    lines.extend(
        [
            "",
            "## Validation",
            "",
            "| Dataset | Scanned raw rows | Primary rows | Eligible anchors | Subjects |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for audit in audits:
        lines.append(
            "| {dataset} | {scanned:,} | {primary:,} | {anchors:,} | {subjects:,} |".format(
                dataset=audit["dataset"],
                scanned=int(audit["n_rows_scanned"]),
                primary=int(audit["n_primary_rows"]),
                anchors=int(audit["n_eligible_anchors"]),
                subjects=int(audit["n_subjects"]),
            )
        )
    lines.extend(
        [
            "",
            "All marker-listed input checksums, raw identities, required columns, row-level "
            "effect identities, donor uniqueness, and complete three-modality anchor cells "
            "were validated before output was committed.",
            "",
            "The positive difference supports window-specific full-to-partial-view "
            "correspondence of R beyond the matched background control. It is not evidence "
            "of formal PID redundancy, a modality-invariant sufficient statistic, or "
            "downstream missing-sensor robustness. Confidence intervals condition on one "
            "pretraining seed; MultiPhysio-HRC contains only five test participants.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    global RUN_ID
    cli = _parse_args()
    if cli.bootstrap_repetitions <= 0:
        raise ValueError("--bootstrap-repetitions must be positive")
    if not 0.0 < cli.confidence < 1.0:
        raise ValueError("--confidence must lie strictly between 0 and 1")

    run_root = cli.run_root.expanduser().resolve()
    # A relocated checkout creates a new locked run; never stamp fresh outputs
    # with the historical run identifier merely because it was the old default.
    RUN_ID = run_root.name
    output_dir = run_root / "summary" / SPLIT
    summary_path = output_dir / "r_full_only_partial_view_preservation_summary.csv"
    subjects_path = output_dir / "r_full_only_partial_view_preservation_subject_level.csv"
    markdown_path = output_dir / "r_full_only_partial_view_preservation.md"
    for path in (summary_path, subjects_path, markdown_path):
        if path.exists() and not cli.replace:
            raise FileExistsError(f"output already exists; use --replace explicitly: {path}")

    all_subject_rows: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    protocol_hash: str | None = None
    input_root = run_root / "raw" / SPLIT / ANALYSIS
    for dataset, task, job_tag in DATASET_JOBS:
        leaf = input_root / job_tag / MODEL_LABEL
        raw_path, contract = _load_run_contract(leaf, dataset, task)
        if protocol_hash is None:
            protocol_hash = str(contract["protocol_hash"])
        elif protocol_hash != str(contract["protocol_hash"]):
            raise ValueError("Full test inputs do not share one locked protocol hash")
        print(f"[read] {dataset}: {raw_path}", flush=True)
        subject_rows, audit = _aggregate_dataset(
            raw_path,
            dataset=dataset,
            task=task,
            run_hash=str(contract["run_hash"]),
            protocol_hash=str(contract["protocol_hash"]),
        )
        all_subject_rows.extend(subject_rows)
        audits.append(audit)

    summary_rows: list[dict[str, Any]] = []
    dataset_overall_values: dict[str, np.ndarray] = {}
    for dataset, task, _job_tag in DATASET_JOBS:
        dataset_rows = [row for row in all_subject_rows if row["dataset"] == dataset]
        for modality in (*MODALITIES, "all"):
            selected = [row for row in dataset_rows if row["modality"] == modality]
            draws = _bootstrap_subject_means(
                _values(selected),
                repetitions=cli.bootstrap_repetitions,
                seed=_scope_seed(cli.bootstrap_seed, f"{dataset}:{modality}"),
            )
            summary_rows.append(
                _summary_row(
                    level="dataset_overall" if modality == "all" else "dataset_modality",
                    dataset=dataset,
                    task=task,
                    modality=modality,
                    subject_rows=selected,
                    draws=draws,
                    repetitions=cli.bootstrap_repetitions,
                    seed=cli.bootstrap_seed,
                    confidence=cli.confidence,
                )
            )
            if modality == "all":
                dataset_overall_values[dataset] = _values(selected)

    overall_draws = _bootstrap_dataset_equal(
        dataset_overall_values,
        repetitions=cli.bootstrap_repetitions,
        seed=_scope_seed(cli.bootstrap_seed, "all_datasets:all"),
    )
    dataset_point_rows: list[dict[str, Any]] = []
    for dataset, _task, _job_tag in DATASET_JOBS:
        values = dataset_overall_values[dataset]
        point = values.mean(axis=0)
        dataset_point_rows.append(
            {
                "same_similarity": float(point[0]),
                "donor_similarity": float(point[1]),
                "delta": float(point[2]),
                "n_anchors": int(
                    sum(
                        int(row["n_anchors"])
                        for row in all_subject_rows
                        if row["dataset"] == dataset and row["modality"] == "all"
                    )
                ),
                "n_donor_rows": int(
                    sum(
                        int(row["n_donor_rows"])
                        for row in all_subject_rows
                        if row["dataset"] == dataset and row["modality"] == "all"
                    )
                ),
            }
        )
    overall_low, overall_high = _interval(overall_draws, cli.confidence)
    overall_point = np.asarray(
        [
            np.mean([row["same_similarity"] for row in dataset_point_rows]),
            np.mean([row["donor_similarity"] for row in dataset_point_rows]),
            np.mean([row["delta"] for row in dataset_point_rows]),
        ],
        dtype=np.float64,
    )
    if not math.isclose(
        float(overall_point[2]),
        float(overall_point[0] - overall_point[1]),
        rel_tol=0.0,
        abs_tol=FLOAT_TOLERANCE,
    ):
        raise ValueError("dataset-equal point estimate identity fails")
    overall_subject_rows = [row for row in all_subject_rows if row["modality"] == "all"]
    summary_rows.append(
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": RUN_ID,
            "split": SPLIT,
            "level": "dataset_equal_overall",
            "dataset": "all_datasets",
            "task": "representative_jobs",
            "modality": "all",
            "n_subjects": len(overall_subject_rows),
            "n_anchors": int(sum(row["n_anchors"] for row in overall_subject_rows)),
            "n_donor_rows": int(sum(row["n_donor_rows"] for row in overall_subject_rows)),
            "same_similarity": float(overall_point[0]),
            "same_ci_low": float(overall_low[0]),
            "same_ci_high": float(overall_high[0]),
            "donor_similarity": float(overall_point[1]),
            "donor_ci_low": float(overall_low[1]),
            "donor_ci_high": float(overall_high[1]),
            "delta": float(overall_point[2]),
            "delta_ci_low": float(overall_low[2]),
            "delta_ci_high": float(overall_high[2]),
            "positive_subjects": int(sum(float(row["delta"]) > 0.0 for row in overall_subject_rows)),
            "bootstrap_repetitions": int(cli.bootstrap_repetitions),
            "bootstrap_seed": int(cli.bootstrap_seed),
            "confidence": float(cli.confidence),
            "aggregation": "subject_equal_within_dataset_then_equal_weight_across_datasets",
        }
    )

    _write_csv_atomic(subjects_path, all_subject_rows, replace=cli.replace)
    _write_csv_atomic(summary_path, summary_rows, replace=cli.replace)
    _write_text_atomic(markdown_path, _markdown(summary_rows, audits), replace=cli.replace)
    print(f"[ok] wrote {subjects_path}")
    print(f"[ok] wrote {summary_path}")
    print(f"[ok] wrote {markdown_path}")


if __name__ == "__main__":
    main()
