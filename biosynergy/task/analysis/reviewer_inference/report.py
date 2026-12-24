#!/usr/bin/env python3
"""Validate P0 reviewer outputs and build subject-paired summaries/report."""

from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


if __package__ in {None, ""}:
    REPO_ROOT = Path(__file__).resolve().parents[4]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

from biosynergy.task.analysis.reviewer_inference.contract import (
    SCHEMA_VERSION,
    ContractError,
    atomic_write_json,
    atomic_write_text,
    marker_shards,
    read_json,
    validate_hash,
    validate_success_marker,
)
from biosynergy.task.analysis.reviewer_inference.protocol import (
    ANALYSIS_MODELS,
    DATASETS,
    load_protocol,
    validate_lock_evidence,
    validate_jobs_document,
)


ANALYSIS_LABELS = {
    "s_temporal_desynchronization": "S: temporal desynchronization",
    "r_objective_correspondence": "R: subset correspondence",
    "u_donor_selectivity": "U: donor selectivity",
}
SHORT_LABELS = {
    "s_temporal_desynchronization": "S",
    "r_objective_correspondence": "R",
    "u_donor_selectivity": "U",
}
DATASET_LABELS = {
    "physionet2018": "PhysioNet2018",
    "dreamt": "DREAMT",
    "multiphysio_hrc": "MultiPhysio-HRC",
    "all_datasets": "Equal-weight overall",
}
TASK_LABELS = {
    "sleep_stage": "Sleep Stage",
    "arousal": "Arousal",
    "hypopnea": "Hypopnea",
    "stai_class": "STAI",
    "nasa_class": "NASA-TLX",
}
DONOR_ANALYSES = {"r_objective_correspondence", "u_donor_selectivity"}
DONOR_COVERAGE_FIELDS = (
    "n_rows",
    "n_rows_with_any_donor",
    "n_rows_with_all_donors",
    "row_coverage_any",
    "row_coverage_all",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _normalize_columns(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    aliases: list[str] = []
    replacements = {
        "subject_group": "subject_id",
        "session_group": "session_id",
        "variant_label": "model_label",
    }
    rename: dict[str, str] = {}
    for source, target in replacements.items():
        if target not in frame.columns and source in frame.columns:
            rename[source] = target
            aliases.append(f"{source}->{target}")
    return frame.rename(columns=rename), aliases


def _read_csv_shard(path: Path) -> pd.DataFrame:
    if not (path.name.endswith(".csv.gz") or path.suffix == ".csv"):
        raise ContractError(f"Marker enumerates a non-CSV raw shard: {path}")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:  # pandas exposes several parser exception types
        raise ContractError(f"Cannot read raw shard {path}: {exc}") from exc
    if frame.empty:
        raise ContractError(f"Raw shard contains no data rows: {path}")
    return frame


def _validate_donor_coverage(
    value: object,
    *,
    source: Path,
) -> dict[str, int | float]:
    if not isinstance(value, dict) or set(DONOR_COVERAGE_FIELDS) - set(value):
        raise ContractError(f"Incomplete donor_coverage in {source}")
    counts: dict[str, int] = {}
    for field in DONOR_COVERAGE_FIELDS[:3]:
        raw = value[field]
        if isinstance(raw, bool):
            raise ContractError(f"Invalid donor_coverage {field} in {source}")
        try:
            parsed = int(raw)
        except (TypeError, ValueError) as exc:
            raise ContractError(f"Invalid donor_coverage {field} in {source}") from exc
        if parsed < 0 or float(raw) != float(parsed):
            raise ContractError(f"Invalid donor_coverage {field} in {source}")
        counts[field] = parsed
    n_rows = counts["n_rows"]
    n_any = counts["n_rows_with_any_donor"]
    n_all = counts["n_rows_with_all_donors"]
    if n_rows <= 0 or not 0 <= n_all <= n_any <= n_rows:
        raise ContractError(f"Impossible donor_coverage counts in {source}")
    rates: dict[str, float] = {}
    for field in DONOR_COVERAGE_FIELDS[3:]:
        try:
            parsed = float(value[field])
        except (TypeError, ValueError) as exc:
            raise ContractError(f"Invalid donor_coverage {field} in {source}") from exc
        if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
            raise ContractError(f"Invalid donor_coverage {field} in {source}")
        rates[field] = parsed
    if not math.isclose(rates["row_coverage_any"], n_any / n_rows, abs_tol=1e-12):
        raise ContractError(f"donor_coverage any count/rate mismatch in {source}")
    if not math.isclose(rates["row_coverage_all"], n_all / n_rows, abs_tol=1e-12):
        raise ContractError(f"donor_coverage all count/rate mismatch in {source}")
    return {**counts, **rates}


def _load_and_validate_run_metadata(
    output_dir: Path,
    marker: Mapping[str, Any],
    job: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, int | float] | None]:
    """Validate evaluator provenance and return its donor eligibility summary."""

    path = output_dir / "run_metadata.json"
    document = read_json(path)
    if int(document.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ContractError(f"Unsupported run_metadata schema in {path}")
    if document.get("run_hash") != job["run_hash"]:
        raise ContractError(f"run_metadata run_hash mismatch in {path}")
    expected_protocol = str(job["identity"]["protocol_hash"])
    if document.get("protocol_hash") != expected_protocol:
        raise ContractError(f"run_metadata protocol_hash mismatch in {path}")
    metadata = document.get("metadata")
    if not isinstance(metadata, dict):
        raise ContractError(f"run_metadata lacks object-valued metadata in {path}")
    expected_identity = {
        "analysis": str(job["analysis"]),
        "dataset": str(job["dataset"]),
        "task": str(job["task"]),
        "split": str(job["split"]),
        "model_label": str(job["model_label"]),
    }
    for field, expected in expected_identity.items():
        if str(metadata.get(field)) != expected:
            raise ContractError(
                f"run_metadata {field} mismatch in {path}: "
                f"{metadata.get(field)!r} != {expected!r}"
            )
    config_sha = validate_hash(
        metadata.get("config_sha256"), field=f"run_metadata.config_sha256({path})"
    )
    checkpoint_sha = validate_hash(
        metadata.get("checkpoint_sha256"),
        field=f"run_metadata.checkpoint_sha256({path})",
    )
    marker_metadata = marker.get("metadata")
    if not isinstance(marker_metadata, dict):
        raise ContractError(f"_SUCCESS lacks object-valued metadata in {output_dir}")
    if marker_metadata.get("protocol_hash") != expected_protocol:
        raise ContractError(f"_SUCCESS protocol_hash mismatch in {output_dir}")
    if marker_metadata.get("analysis") != job["analysis"]:
        raise ContractError(f"_SUCCESS analysis mismatch in {output_dir}")
    if validate_hash(
        marker_metadata.get("config_sha256"),
        field=f"_SUCCESS.config_sha256({output_dir})",
    ) != config_sha:
        raise ContractError(f"_SUCCESS/run_metadata config hash mismatch in {output_dir}")
    if validate_hash(
        marker_metadata.get("checkpoint_sha256"),
        field=f"_SUCCESS.checkpoint_sha256({output_dir})",
    ) != checkpoint_sha:
        raise ContractError(f"_SUCCESS/run_metadata checkpoint hash mismatch in {output_dir}")

    expected_checkpoint = str(job.get("environment", {}).get(
        "BIOSYNERGY_EXPECTED_CHECKPOINT_SHA256", ""
    )) or str(job.get("inputs", {}).get("checkpoint", {}).get("sha256", ""))
    if not expected_checkpoint or checkpoint_sha != validate_hash(
        expected_checkpoint, field=f"expected_checkpoint_sha256({job['job_id']})"
    ):
        raise ContractError(f"Evaluator checkpoint differs from job input: {job['job_id']}")
    expected_config = str(
        job.get("environment", {}).get("BIOSYNERGY_EXPECTED_CONFIG_SHA256", "")
    )
    if expected_config and config_sha != validate_hash(
        expected_config, field=f"expected_config_sha256({job['job_id']})"
    ):
        raise ContractError(f"Evaluator config differs from locked test input: {job['job_id']}")

    coverage = None
    if job["analysis"] in DONOR_ANALYSES:
        coverage = _validate_donor_coverage(metadata.get("donor_coverage"), source=path)
        marker_coverage = marker_metadata.get("donor_coverage")
        if marker_coverage is not None:
            validated_marker_coverage = _validate_donor_coverage(
                marker_coverage, source=output_dir / "_SUCCESS"
            )
            if validated_marker_coverage != coverage:
                raise ContractError(
                    f"_SUCCESS/run_metadata donor_coverage mismatch in {output_dir}"
                )
    return {
        "path": str(path),
        "schema_version": int(document["schema_version"]),
        "run_hash": str(document["run_hash"]),
        "protocol_hash": str(document["protocol_hash"]),
        "config_sha256": config_sha,
        "checkpoint_sha256": checkpoint_sha,
    }, coverage


def _validate_identity_columns(
    frame: pd.DataFrame,
    job: Mapping[str, Any],
    *,
    path: Path,
) -> None:
    expected = {
        "run_hash": str(job["run_hash"]),
        "protocol_hash": str(job["identity"]["protocol_hash"]),
        "analysis": str(job["analysis"]),
        "split": str(job["split"]),
        "dataset": str(job["dataset"]),
        "task": str(job["task"]),
        "model_label": str(job["model_label"]),
    }
    for column, value in expected.items():
        if column not in frame.columns:
            # Aggregated subject summaries may omit marker-level provenance, but
            # the leaf marker itself has already been hash-validated.  Dataset,
            # task, and model are still mandatory below.
            if column in {"run_hash", "protocol_hash", "analysis"}:
                continue
            raise ContractError(f"Raw shard lacks required {column!r}: {path}")
        unique = {str(item) for item in frame[column].dropna().unique()}
        if unique != {value}:
            raise ContractError(
                f"Raw {column} mismatch in {path}: observed={sorted(unique)!r}, expected={value!r}"
            )


def _subject_effect_from_frame(
    frame: pd.DataFrame,
    job: Mapping[str, Any],
    *,
    path: Path,
) -> pd.DataFrame | None:
    frame, _ = _normalize_columns(frame)
    if "subject_id" not in frame.columns:
        return None
    _validate_identity_columns(frame, job, path=path)
    analysis = str(job["analysis"])
    count_columns = [
        column
        for column in ("n_anchors", "n_anchor_modality_cells", "n_donor_rows")
        if column in frame.columns
    ]
    if analysis == "s_temporal_desynchronization":
        required = {"route", "condition", "mean_cosine_drift"}
        if not required.issubset(frame.columns):
            return None
        mask = (
            frame["route"].astype(str).str.upper().eq("S")
            & frame["condition"].astype(str).eq("relative_minus_common")
        )
        if "cohort" in frame.columns:
            mask &= frame["cohort"].astype(str).eq("all")
        s_columns = ["subject_id", "mean_cosine_drift", *count_columns]
        if "n" in frame.columns and "n_anchors" not in count_columns:
            s_columns.append("n")
        selected = frame.loc[mask, s_columns].rename(
            columns={"mean_cosine_drift": "effect_value"}
        )
        if "n" in selected.columns:
            selected = selected.rename(columns={"n": "n_anchors"})
            count_columns.append("n_anchors")
    elif "effect_value" in frame.columns:
        if analysis in DONOR_ANALYSES and "eligibility_sha256" not in frame.columns:
            # R/U publish a dedicated subject aggregate containing the exact
            # donor-key-set digest.  A row-wise shard alone cannot prove that
            # Full and the ablation used identical anchors/donors.
            return None
        mask = pd.Series(True, index=frame.index)
        if analysis == "r_objective_correspondence":
            if "condition" not in frame.columns:
                raise ContractError(f"R raw shard lacks primary condition column: {path}")
            mask &= frame["condition"].astype(str).eq("leave_one_out")
        selected = frame.loc[
            mask,
            [
                "subject_id",
                "effect_value",
                *count_columns,
                *(["eligibility_sha256"] if analysis in DONOR_ANALYSES else []),
            ],
        ].copy()
    else:
        return None
    if selected.empty:
        return None
    selected["subject_id"] = selected["subject_id"].astype(str)
    selected["effect_value"] = pd.to_numeric(selected["effect_value"], errors="coerce")
    if selected["effect_value"].isna().any() or not np.isfinite(selected["effect_value"]).all():
        raise ContractError(f"Non-finite effect_value in {path}")
    grouped = selected.groupby("subject_id", as_index=False, sort=True)["effect_value"].agg(
        _effect_sum="sum", _effect_count="count"
    )
    grouped["effect_value"] = grouped["_effect_sum"] / grouped["_effect_count"]
    result = grouped
    if analysis in DONOR_ANALYSES:
        eligibility = selected[["subject_id", "eligibility_sha256"]].copy()
        eligibility["eligibility_sha256"] = eligibility["eligibility_sha256"].map(
            lambda value: validate_hash(
                value, field=f"eligibility_sha256({path})"
            )
        )
        uniqueness = eligibility.groupby("subject_id")["eligibility_sha256"].nunique(
            dropna=False
        )
        if (uniqueness != 1).any():
            bad = uniqueness[uniqueness != 1].index.tolist()[:5]
            raise ContractError(
                f"eligibility_sha256 changes within subjects {bad} in {path}"
            )
        eligibility = eligibility.groupby("subject_id", as_index=False).first()
        result = result.merge(
            eligibility, on="subject_id", how="left", validate="one_to_one"
        )
    for column in count_columns:
        numeric = pd.to_numeric(selected[column], errors="coerce")
        if numeric.isna().any() or (numeric < 0).any():
            raise ContractError(f"Invalid {column} in {path}")
        selected_count = pd.DataFrame(
            {"subject_id": selected["subject_id"].astype(str), column: numeric}
        )
        uniqueness = selected_count.groupby("subject_id")[column].nunique(dropna=False)
        if (uniqueness != 1).any():
            bad = uniqueness[uniqueness != 1].index.tolist()[:5]
            raise ContractError(f"Inconsistent {column} within subjects {bad} in {path}")
        per_subject = selected_count.groupby("subject_id", as_index=False)[column].first()
        result = result.merge(per_subject, on="subject_id", how="left", validate="one_to_one")
    result.insert(0, "model_label", str(job["model_label"]))
    result.insert(0, "task", str(job["task"]))
    result.insert(0, "dataset", str(job["dataset"]))
    result.insert(0, "analysis", analysis)
    return result


def _load_job_subject_effects(job: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    output_dir = Path(str(job["output_dir"]))
    marker = validate_success_marker(output_dir, str(job["run_hash"]), verify_checksums=True)
    run_metadata, donor_coverage = _load_and_validate_run_metadata(
        output_dir, marker, job
    )
    candidates: list[tuple[int, pd.DataFrame, Path]] = []
    shard_audit: list[dict[str, Any]] = []
    for path in marker_shards(output_dir, marker):
        frame = _read_csv_shard(path)
        normalized, aliases = _normalize_columns(frame)
        effects = _subject_effect_from_frame(normalized, job, path=path)
        shard_audit.append(
            {
                "path": str(path),
                "rows": int(len(frame)),
                "columns": list(frame.columns),
                "aliases": aliases,
                "usable_for_subject_bootstrap": effects is not None,
            }
        )
        if effects is not None:
            # Prefer an explicitly named subject aggregate over a very large
            # row-wise shard.  Both lead to the same subject-level estimand.
            priority = 0 if "subject" in path.name.lower() else 1
            candidates.append((priority, effects, path))
    if not candidates:
        raise ContractError(
            f"No marker-listed shard provides subject-level effect values for {job['job_id']}"
        )
    candidates.sort(key=lambda item: (item[0], str(item[2])))
    subject_aggregates = [item for item in candidates if item[0] == 0]
    if subject_aggregates:
        if len(subject_aggregates) != 1:
            raise ContractError(
                f"Expected one explicit subject aggregate for {job['job_id']}, "
                f"found {[str(item[2]) for item in subject_aggregates]}"
            )
        selected_items = subject_aggregates
    else:
        selected_items = candidates
    combined = pd.concat([item[1] for item in selected_items], ignore_index=True)
    keys = ["analysis", "dataset", "task", "model_label", "subject_id"]
    combined = (
        combined.groupby(keys, as_index=False, sort=True)[["_effect_sum", "_effect_count"]]
        .sum()
    )
    combined["effect_value"] = combined["_effect_sum"] / combined["_effect_count"]
    combined["n_effect_rows"] = combined["_effect_count"].astype(np.int64)
    for column in ("n_anchors", "n_anchor_modality_cells", "n_donor_rows"):
        if any(column in item[1].columns for item in selected_items):
            if not all(column in item[1].columns for item in selected_items):
                raise ContractError(f"Count column {column} is missing from some selected shards")
            counts = pd.concat(
                [item[1][keys + [column]] for item in selected_items], ignore_index=True
            )
            uniqueness = counts.groupby(keys)[column].nunique(dropna=False)
            if (uniqueness != 1).any():
                raise ContractError(f"Count column {column} changes across selected shards")
            counts = counts.groupby(keys, as_index=False)[column].first()
            combined = combined.merge(counts, on=keys, how="left", validate="one_to_one")
    if str(job["analysis"]) in DONOR_ANALYSES:
        if not all("eligibility_sha256" in item[1].columns for item in selected_items):
            raise ContractError(
                f"R/U subject aggregate lacks eligibility_sha256: {job['job_id']}"
            )
        eligibility = pd.concat(
            [item[1][keys + ["eligibility_sha256"]] for item in selected_items],
            ignore_index=True,
        )
        uniqueness = eligibility.groupby(keys)["eligibility_sha256"].nunique(
            dropna=False
        )
        if (uniqueness != 1).any():
            raise ContractError(
                f"eligibility_sha256 changes across selected shards: {job['job_id']}"
            )
        eligibility = eligibility.groupby(keys, as_index=False)["eligibility_sha256"].first()
        combined = combined.merge(
            eligibility, on=keys, how="left", validate="one_to_one"
        )
    audit = {
        "job_id": job["job_id"],
        "run_hash": job["run_hash"],
        "analysis": job["analysis"],
        "dataset": job["dataset"],
        "task": job["task"],
        "model_label": job["model_label"],
        "selected_shards": [str(item[2]) for item in selected_items],
        "subjects": int(combined["subject_id"].nunique()),
        "run_metadata": run_metadata,
        "donor_coverage": donor_coverage,
        "shards": shard_audit,
    }
    return combined.drop(columns=["_effect_sum", "_effect_count"]), audit


def collect_subject_differences(jobs_document: Mapping[str, Any]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    effects: list[pd.DataFrame] = []
    audit: list[dict[str, Any]] = []
    for job in jobs_document["jobs"]:
        if job["analysis"] not in ANALYSIS_MODELS:
            continue
        frame, item = _load_job_subject_effects(job)
        effects.append(frame)
        audit.append(item)
    if not effects:
        raise ContractError("No mandatory P0 raw outputs were loaded")
    stacked = pd.concat(effects, ignore_index=True)
    duplicate_keys = ["analysis", "dataset", "task", "model_label", "subject_id"]
    if stacked.duplicated(duplicate_keys).any():
        raise ContractError("Multiple mandatory jobs produced the same subject/model effect")

    rows: list[pd.DataFrame] = []
    expected_groups = 0
    for analysis, models in ANALYSIS_MODELS.items():
        full_label, ablation_label = models
        for dataset in DATASETS:
            tasks = sorted(
                {
                    str(job["task"])
                    for job in jobs_document["jobs"]
                    if job["analysis"] == analysis and job["dataset"] == dataset
                }
            )
            for task in tasks:
                expected_groups += 1
                subset = stacked[
                    (stacked["analysis"] == analysis)
                    & (stacked["dataset"] == dataset)
                    & (stacked["task"] == task)
                ]
                pivot = subset.pivot(
                    index="subject_id", columns="model_label", values="effect_value"
                )
                missing_models = set(models) - set(pivot.columns)
                if missing_models:
                    raise ContractError(
                        f"Missing model effects for {analysis}/{dataset}/{task}: {sorted(missing_models)}"
                    )
                before = len(pivot)
                pivot = pivot[[full_label, ablation_label]]
                if pivot.isna().any().any():
                    missing = pivot.index[pivot.isna().any(axis=1)].tolist()[:5]
                    raise ContractError(
                        f"Full/ablation subject eligibility differs for "
                        f"{analysis}/{dataset}/{task}: subjects={missing}"
                    )
                if len(pivot) < 2:
                    raise ContractError(
                        f"Fewer than two paired subjects for {analysis}/{dataset}/{task}"
                    )
                result = pivot.reset_index().rename(
                    columns={full_label: "full_effect", ablation_label: "ablation_effect"}
                )
                result["difference"] = result["full_effect"] - result["ablation_effect"]
                if analysis in DONOR_ANALYSES:
                    if (
                        "eligibility_sha256" not in subset.columns
                        or subset["eligibility_sha256"].isna().any()
                    ):
                        raise ContractError(
                            f"Missing eligibility_sha256 for {analysis}/{dataset}/{task}"
                        )
                    eligibility_pivot = subset.pivot(
                        index="subject_id",
                        columns="model_label",
                        values="eligibility_sha256",
                    ).reindex(pivot.index)
                    if eligibility_pivot[[full_label, ablation_label]].isna().any().any():
                        raise ContractError(
                            f"Missing paired eligibility_sha256 for "
                            f"{analysis}/{dataset}/{task}"
                        )
                    mismatch = (
                        eligibility_pivot[full_label].astype(str).to_numpy()
                        != eligibility_pivot[ablation_label].astype(str).to_numpy()
                    )
                    if mismatch.any():
                        bad = eligibility_pivot.index[mismatch].tolist()[:5]
                        raise ContractError(
                            f"Eligibility hash mismatch for {analysis}/{dataset}/{task}: "
                            f"subjects={bad}"
                        )
                    result["eligibility_sha256"] = eligibility_pivot[
                        full_label
                    ].to_numpy()
                for count_column in (
                    "n_anchors",
                    "n_anchor_modality_cells",
                    "n_donor_rows",
                    "n_effect_rows",
                ):
                    if count_column not in subset.columns or not subset[count_column].notna().any():
                        continue
                    if subset[count_column].isna().any():
                        raise ContractError(
                            f"Partially missing {count_column} for {analysis}/{dataset}/{task}"
                        )
                    count_pivot = subset.pivot(
                        index="subject_id", columns="model_label", values=count_column
                    ).reindex(pivot.index)
                    if count_pivot[[full_label, ablation_label]].isna().any().any():
                        raise ContractError(
                            f"Missing paired {count_column} for {analysis}/{dataset}/{task}"
                        )
                    mismatch = (
                        count_pivot[full_label].to_numpy()
                        != count_pivot[ablation_label].to_numpy()
                    )
                    if mismatch.any():
                        bad = count_pivot.index[mismatch].tolist()[:5]
                        raise ContractError(
                            f"Eligibility mismatch in {count_column} for "
                            f"{analysis}/{dataset}/{task}: subjects={bad}"
                        )
                    result[count_column] = count_pivot[full_label].to_numpy()
                result.insert(0, "task", task)
                result.insert(0, "dataset", dataset)
                result.insert(0, "analysis", analysis)
                result["subjects_before_pairing"] = int(before)
                rows.append(result)
    if len(rows) != expected_groups:
        raise ContractError("Internal subject-pairing group count mismatch")
    return pd.concat(rows, ignore_index=True), audit


def donor_coverage_frame(audit: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for item in audit:
        if item.get("analysis") not in DONOR_ANALYSES:
            continue
        coverage = item.get("donor_coverage")
        if not isinstance(coverage, dict):
            raise ContractError(f"Missing audited donor coverage for {item.get('job_id')}")
        rows.append(
            {
                "analysis": str(item["analysis"]),
                "dataset": str(item["dataset"]),
                "task": str(item["task"]),
                "model_label": str(item["model_label"]),
                **{field: coverage[field] for field in DONOR_COVERAGE_FIELDS},
            }
        )
    expected = len(DONOR_ANALYSES) * len(DATASETS) * 2
    if len(rows) != expected:
        raise ContractError(f"Donor coverage matrix is incomplete: {len(rows)} != {expected}")
    frame = pd.DataFrame(rows)
    for (analysis, dataset, task), group in frame.groupby(
        ["analysis", "dataset", "task"], sort=True
    ):
        expected_models = set(ANALYSIS_MODELS[analysis])
        if set(group["model_label"]) != expected_models:
            raise ContractError(
                f"Donor coverage model matrix differs for {analysis}/{dataset}/{task}"
            )
        reference = group.iloc[0]
        for _, candidate in group.iloc[1:].iterrows():
            for field in DONOR_COVERAGE_FIELDS:
                if not math.isclose(
                    float(candidate[field]), float(reference[field]), abs_tol=1e-12
                ):
                    raise ContractError(
                        f"Full/ablation donor eligibility differs in {field} for "
                        f"{analysis}/{dataset}/{task}"
                    )
    return frame.sort_values(
        ["analysis", "dataset", "model_label"], kind="stable"
    ).reset_index(drop=True)


def _bootstrap_mean(values: np.ndarray, repetitions: int, rng: np.random.Generator) -> np.ndarray:
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ContractError("Bootstrap values must be a finite one-dimensional array of size >=2")
    # Chunk to avoid allocating repetitions x a very large participant cohort.
    output = np.empty(repetitions, dtype=np.float64)
    chunk = max(1, min(repetitions, 2_000_000 // len(values)))
    for start in range(0, repetitions, chunk):
        stop = min(repetitions, start + chunk)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        output[start:stop] = values[indices].mean(axis=1)
    return output


def _interval(samples: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return float(low), float(high)


def summarize_effects(
    subjects: pd.DataFrame,
    *,
    repetitions: int,
    confidence: float,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(seed)
    for (analysis, dataset, task), group in subjects.groupby(
        ["analysis", "dataset", "task"], sort=True
    ):
        values = group["difference"].to_numpy(dtype=np.float64)
        draws = _bootstrap_mean(values, repetitions, rng)
        low, high = _interval(draws, confidence)
        rows.append(
            {
                "analysis": analysis,
                "level": "task",
                "dataset": dataset,
                "task": task,
                "n_subjects": len(values),
                "estimate": float(values.mean()),
                "ci_low": low,
                "ci_high": high,
            }
        )

    for analysis, analysis_frame in subjects.groupby("analysis", sort=True):
        dataset_draws: list[np.ndarray] = []
        positive = 0
        for dataset in DATASETS:
            dataset_frame = analysis_frame[analysis_frame["dataset"] == dataset]
            # The two tasks share participants; average their effects per
            # participant first, then resample participants exactly once.
            by_subject = dataset_frame.groupby("subject_id", sort=True)["difference"].mean()
            values = by_subject.to_numpy(dtype=np.float64)
            draws = _bootstrap_mean(values, repetitions, rng)
            dataset_draws.append(draws)
            estimate = float(values.mean())
            positive += int(estimate > 0.0)
            low, high = _interval(draws, confidence)
            rows.append(
                {
                    "analysis": analysis,
                    "level": "dataset",
                    "dataset": dataset,
                    "task": "macro_over_tasks",
                    "n_subjects": len(values),
                    "estimate": estimate,
                    "ci_low": low,
                    "ci_high": high,
                }
            )
        overall_draws = np.vstack(dataset_draws).mean(axis=0)
        dataset_estimates = [
            float(
                analysis_frame[analysis_frame["dataset"] == dataset]
                .groupby("subject_id")["difference"]
                .mean()
                .mean()
            )
            for dataset in DATASETS
        ]
        low, high = _interval(overall_draws, confidence)
        estimate = float(np.mean(dataset_estimates))
        if low > 0.0 and positive >= 2:
            verdict = "supported"
        elif high < 0.0 or (estimate <= 0.0 and positive <= 1):
            verdict = "unsupported"
        else:
            verdict = "mixed"
        rows.append(
            {
                "analysis": analysis,
                "level": "overall",
                "dataset": "all_datasets",
                "task": "equal_weight_dataset_macro",
                "n_subjects": int(
                    sum(
                        analysis_frame[analysis_frame["dataset"] == dataset]["subject_id"].nunique()
                        for dataset in DATASETS
                    )
                ),
                "estimate": estimate,
                "ci_low": low,
                "ci_high": high,
                "positive_datasets": positive,
                "verdict": verdict,
            }
        )
    return pd.DataFrame(rows)


def _write_csv_atomic(frame: pd.DataFrame, path: Path, *, gzip_compress: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        compression = "gzip" if gzip_compress else None
        frame.to_csv(temporary, index=False, compression=compression)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _render_figure(summary: pd.DataFrame, output_dir: Path) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    displayed = summary[summary["level"].isin(["dataset", "overall"])].copy()
    order = [*DATASETS, "all_datasets"]
    palette = {"dataset": "#2F6B9A", "overall": "#D8872F"}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.4), constrained_layout=True)
    for axis, analysis in zip(axes, ANALYSIS_MODELS):
        panel = displayed[displayed["analysis"] == analysis].set_index("dataset").reindex(order)
        if panel["estimate"].isna().any():
            raise ContractError(f"Figure summary is incomplete for {analysis}")
        y = np.arange(len(order))
        estimates = panel["estimate"].to_numpy(float)
        lower = estimates - panel["ci_low"].to_numpy(float)
        upper = panel["ci_high"].to_numpy(float) - estimates
        for index, level in enumerate(panel["level"]):
            axis.errorbar(
                estimates[index],
                y[index],
                xerr=np.asarray([[lower[index]], [upper[index]]]),
                fmt="o",
                color=palette[str(level)],
                ecolor=palette[str(level)],
                capsize=3,
                markersize=6 if level == "overall" else 5,
                linewidth=1.4,
            )
        axis.axvline(0.0, color="#4A4A4A", linewidth=1.0, linestyle="--")
        axis.set_yticks(y, [DATASET_LABELS[item] for item in order])
        axis.invert_yaxis()
        axis.set_title(ANALYSIS_LABELS[analysis], fontsize=10, color="#222222")
        axis.set_xlabel("Full minus objective ablation (95% subject bootstrap CI)", fontsize=8)
        axis.grid(axis="x", color="#D9D9D9", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(labelsize=8)
    fig.suptitle("Reviewer inference: objective-correspondence effects", fontsize=12)
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / "reviewer_rus_effects_3panel.png"
    pdf = output_dir / "reviewer_rus_effects_3panel.pdf"
    fig.savefig(png, dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png, pdf


def _format_effect(value: Any) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{numeric:+.4f}" if math.isfinite(numeric) else "—"


def _markdown_table(rows: pd.DataFrame) -> str:
    lines = [
        "| 분석 | 범위 | N | 효과(Full−ablation) | 95% CI | 판정 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for _, row in rows.iterrows():
        scope = DATASET_LABELS.get(str(row["dataset"]), str(row["dataset"]))
        verdict = str(row.get("verdict", "")) if row["level"] == "overall" else "—"
        lines.append(
            "| {analysis} | {scope} | {n} | {estimate} | [{low}, {high}] | {verdict} |".format(
                analysis=SHORT_LABELS[str(row["analysis"])],
                scope=scope,
                n=int(row["n_subjects"]),
                estimate=_format_effect(row["estimate"]),
                low=_format_effect(row["ci_low"]),
                high=_format_effect(row["ci_high"]),
                verdict=verdict,
            )
        )
    return "\n".join(lines)


def _coverage_markdown(coverage: pd.DataFrame) -> str:
    lines = [
        "| 분석 | 데이터셋 | 모델 | 후보 anchor | donor ≥1 | donor 5/5 |",
        "|---|---|---|---:|---:|---:|",
    ]
    for _, row in coverage.iterrows():
        n_rows = int(row["n_rows"])
        n_any = int(row["n_rows_with_any_donor"])
        n_all = int(row["n_rows_with_all_donors"])
        lines.append(
            "| {analysis} | {dataset} | {model} | {rows:,} | "
            "{any_n:,}/{rows:,} ({any_rate:.2%}) | "
            "{all_n:,}/{rows:,} ({all_rate:.2%}) |".format(
                analysis=SHORT_LABELS[str(row["analysis"])],
                dataset=DATASET_LABELS[str(row["dataset"])],
                model=str(row["model_label"]),
                rows=n_rows,
                any_n=n_any,
                any_rate=float(row["row_coverage_any"]),
                all_n=n_all,
                all_rate=float(row["row_coverage_all"]),
            )
        )
    return "\n".join(lines)


def _within_model_effect_markdown(subjects: pd.DataFrame) -> str:
    """Show the scalar computed inside each model before the paired contrast."""

    means = (
        subjects.groupby(["analysis", "dataset"], as_index=False, sort=False)[
            ["full_effect", "ablation_effect", "difference"]
        ]
        .mean()
        .set_index(["analysis", "dataset"])
    )
    lines = [
        "| 분석 | 데이터셋 | Full 내부 지표 | 비교 ablation | Ablation 내부 지표 | Full−ablation |",
        "|---|---|---:|---|---:|---:|",
    ]
    for analysis, models in ANALYSIS_MODELS.items():
        ablation = models[1]
        for dataset in DATASETS:
            row = means.loc[(analysis, dataset)]
            lines.append(
                "| {analysis} | {dataset} | {full} | {ablation} | {abl_value} | {difference} |".format(
                    analysis=SHORT_LABELS[analysis],
                    dataset=DATASET_LABELS[dataset],
                    full=_format_effect(row["full_effect"]),
                    ablation=ablation,
                    abl_value=_format_effect(row["ablation_effect"]),
                    difference=_format_effect(row["difference"]),
                )
            )
    return "\n".join(lines)


def _dataset_setup_markdown(
    protocol: Mapping[str, Any],
    audit: Sequence[Mapping[str, Any]],
) -> str:
    """Render dataset scope plus runtime facts recovered from validated metadata."""

    runtime: dict[str, dict[str, Any]] = {dataset: {} for dataset in DATASETS}
    for item in audit:
        dataset = str(item.get("dataset", ""))
        if dataset not in runtime or str(item.get("model_label")) != "Full":
            continue
        metadata_record = item.get("run_metadata", {})
        metadata_path = Path(str(metadata_record.get("path", "")))
        if not metadata_path.is_file():
            continue
        metadata = read_json(metadata_path).get("metadata", {})
        if not isinstance(metadata, dict):
            continue
        if item.get("analysis") == "r_objective_correspondence":
            time_axis = metadata.get("time_axis")
            if isinstance(time_axis, dict):
                runtime[dataset]["time_axis"] = time_axis
        elif item.get("analysis") == "s_temporal_desynchronization":
            runtime[dataset]["n_dataset_rows"] = metadata.get("n_dataset_rows")
            runtime[dataset]["n_adjacent_eligible"] = metadata.get("n_adjacent_eligible")

    scope = protocol.get("scope", {})
    scoped_datasets = scope.get("datasets", {}) if isinstance(scope, Mapping) else {}
    representatives = (
        scope.get("representative_tasks", {}) if isinstance(scope, Mapping) else {}
    )
    lines = [
        "| 데이터셋 | donor matching에 사용한 두 label | 대표 job task | window / stride | S 인접-window 적격 |",
        "|---|---|---|---:|---:|",
    ]
    for dataset in DATASETS:
        tasks = scoped_datasets.get(dataset, []) if isinstance(scoped_datasets, Mapping) else []
        task_text = " + ".join(
            TASK_LABELS.get(str(task), str(task)) for task in tasks
        ) or "—"
        representative = (
            representatives.get(dataset) if isinstance(representatives, Mapping) else None
        )
        representative_text = TASK_LABELS.get(str(representative), str(representative or "—"))
        time_axis = runtime[dataset].get("time_axis", {})
        if isinstance(time_axis, dict) and time_axis.get("window_duration_sec") is not None:
            window = float(time_axis["window_duration_sec"])
            stride = float(time_axis.get("stride_sec", window))
            window_text = f"{window:g}초 / {stride:g}초"
        else:
            window_text = "—"
        n_rows = runtime[dataset].get("n_dataset_rows")
        n_eligible = runtime[dataset].get("n_adjacent_eligible")
        if n_rows is not None and n_eligible is not None and int(n_rows) > 0:
            coverage_text = (
                f"{int(n_eligible):,}/{int(n_rows):,} "
                f"({int(n_eligible) / int(n_rows):.2%})"
            )
        else:
            coverage_text = "—"
        lines.append(
            f"| {DATASET_LABELS[dataset]} | {task_text} | {representative_text} | "
            f"{window_text} | {coverage_text} |"
        )
    return "\n".join(lines)


def _methodology_markdown(
    *,
    protocol: Mapping[str, Any],
    split: str,
    audit: Sequence[Mapping[str, Any]],
) -> str:
    """Explain the inference-only protocol and estimands for a new reader."""

    scope = protocol.get("scope", {})
    interventions = protocol.get("interventions", {})
    statistics = protocol.get("statistics", {})
    pretrain_seed = int(scope.get("pretrain_seed", 2026)) if isinstance(scope, Mapping) else 2026
    lags = interventions.get("lags_seconds", [1.0, 3.0, 5.0])
    lag_text = ", ".join(f"±{float(value):g}초" for value in lags)
    donor_gap = float(interventions.get("donor_min_gap_seconds", 60.0))
    donor_count = int(interventions.get("donors_per_anchor", 5))
    donor_seed = int(interventions.get("donor_seed", 2027))
    repetitions = int(statistics.get("bootstrap_repetitions", 10_000))
    confidence = float(statistics.get("confidence_level", 0.95)) * 100.0
    split_jobs = len(audit)
    workflow_jobs = split_jobs * 2 if split == "test" else split_jobs
    dataset_table = _dataset_setup_markdown(protocol, audit)

    return f"""## 처음 보는 독자를 위한 실험 설계

### 무엇을 검증한 실험인가

BioSynergy는 같은 멀티모달 입력에서 공통 경로 `R`, 상호작용 경로 `S`, modality별 경로 `U_ECG`, `U_EEG`, `U_EMG`를 만든다. 이 분석의 질문은 **각 경로가 이름만 다르게 분리되어 있는가, 아니면 해당 학습 objective가 의도한 입력 변화에 실제로 대응하는가**이다.

이 실험은 분류 정확도나 downstream 성능을 다시 측정하지 않는다. 학습이 끝난 SSL checkpoint를 `evaluation` 상태로 고정하고 gradient 없이 representation만 추출한 **inference-only 진단**이다. 가중치, linear probe, threshold를 새로 학습하거나 조정하지 않았다. Protocol에 기록된 downstream head seed 2026/2027/2028도 이 P0 분석에서는 사용되지 않는다.

각 route가 여러 token을 내놓는 경우 token 축을 평균하여 sample당 하나의 벡터로 만든다. 서로 독립적으로 학습된 Full과 ablation의 벡터 좌표를 직접 빼지 않고, **각 checkpoint 내부에서 먼저 하나의 scalar 지표를 계산한 다음 동일 subject의 scalar끼리 비교**한다.

| 경로 | 의도한 성질 | Full 비교 대상 | 최종 주 효과가 묻는 것 |
|---|---|---|---|
| `S` | modality 사이의 상대적 시간 coordination | `NoMM` | MM+swap 학습 패키지가 상대적 비동기화 민감도를 더 만들었는가 |
| `R` | modality 일부가 없어도 유지되는 shared correspondence | `NoRloss` | `L_R`이 같은 window의 subset correspondence를 더 만들었는가 |
| `U_m` | 입력 modality `m`에 선택적으로 반응하는 경로 | `NoUloss` | `L_U`가 architecture 자체를 넘어 modality selectivity를 더 만들었는가 |

`Full−ablation > 0`은 Full이 사전에 정한 방향의 특성을 더 강하게 보였다는 뜻이다. 이는 해당 경로가 형식적 PID redundancy/uniqueness/synergy와 동일하다는 증명이나 downstream 성능 향상의 증거는 아니다.

### 데이터, 모델, 실행 단위

- 모델은 최종 K4 Full과 objective-matched ablation이며 pretraining seed는 `{pretrain_seed}` 하나다.
- 논문 보고 범위인 PhysioNet2018, DREAMT, MultiPhysio-HRC를 사용했고 HMC는 제외했다.
- Representation은 downstream task head와 무관하므로 데이터셋마다 대표 task 이름으로 한 번만 추출했다. 다만 donor를 고를 때는 그 데이터셋의 두 task label을 모두 사용했다.
- S는 실제 이전·현재·다음 window가 같은 session 안에 연속으로 존재하고 ECG/EEG/EMG가 모두 유효한 anchor만 사용했다. R/U도 세 modality가 모두 유효한 anchor를 요구했다.

{dataset_table}

여기서 `S 인접-window 적격`은 전체 split window 가운데 실제 직전·직후 window가 모두 있어 raw splice가 가능한 비율이다. 대표 task는 job identity와 loader 설정을 위한 이름이지, 여섯 downstream task의 예측 성능을 각각 측정했다는 뜻이 아니다.

### Validation에서 고정한 뒤 Test를 한 번 실행한 순서

1. 동일한 {split_jobs}개 P0 job을 validation split에서 먼저 실행했다.
2. lag, donor 규칙, seed, 모델/config/checkpoint SHA256, bootstrap 설정과 전체 validation 성공 증거를 `protocol_lock.json`에 고정했다.
3. 고정된 protocol로 test job {split_jobs}개를 생성하고 조건 변경 없이 한 번 실행했다.
4. Full과 ablation의 subject eligibility를 맞춘 뒤 paired 효과와 bootstrap CI를 계산했다.

따라서 현재 test 보고서까지 포함한 전체 완료 행렬은 validation {split_jobs}개 + test {split_jobs}개 = {workflow_jobs}개다. Validation은 유리한 test 조건을 고르기 위한 성능 탐색이 아니라, 실행 계약과 데이터 처리 규칙을 test 전에 잠그기 위한 단계였다.

### 공통 용어와 수치 단위

| 용어 | 뜻 |
|---|---|
| anchor | 효과를 측정할 기준 window |
| donor | anchor를 교란하거나 음성 대조로 사용할 실제 다른 window |
| joint label | 한 데이터셋의 두 task label을 묶은 값; 두 값이 모두 donor와 같아야 함 |
| cosine similarity | 두 벡터 방향의 유사도. 1에 가까울수록 유사함 |
| cosine drift/distance | `1 − cosine similarity`. 0이면 방향이 같고 클수록 표현이 많이 변함 |
| 내부 지표 `CSI_S`, `G_R`, `G_U` | 한 checkpoint의 자체 좌표계 안에서 계산한 경로 특성 |
| 주 효과 | 동일 subject에서 계산한 `Full 내부 지표 − ablation 내부 지표` |
| `N` | window 수가 아니라 Full과 ablation에 공통으로 남은 paired subject 수 |
| 95% CI | subject를 다시 뽑아 만든 bootstrap 효과 분포의 가운데 {confidence:.0f}% 구간 |

모든 지표는 무차원 scalar이며 정확도나 백분율이 아니다. Raw cosine drift는 원칙적으로 0에서 2 사이지만, drift끼리 뺀 `CSI_S`·`G_U`나 similarity끼리 뺀 `G_R`, 그리고 최종 Full−ablation 효과는 음수가 될 수 있다.

## 분석별 입력 조작과 지표

### S: 상대적 시간 비동기화 민감도

**질문:** 모든 modality가 함께 같은 시간만큼 이동했을 때보다 한 modality만 어긋났을 때 `S`가 더 크게 변하며, 그 차이가 NoMM보다 Full에서 더 큰가?

Circular roll이나 zero padding은 사용하지 않았다. 동일 session의 실제 이전·현재·다음 raw H5 window를 시간순으로 연결한 뒤 원래와 같은 길이의 구간을 잘랐다. `+3초`라면 현재 window의 처음 3초를 버리고 다음 실제 window의 처음 3초를 뒤에 붙이며, `−3초`라면 이전 window의 끝 3초를 앞에 붙인다. 사용한 lag는 `{lag_text}`다. Splice가 끝난 뒤 각 channel을 해당 window의 시간축에서 `(x−평균)/max(표준편차, 10⁻⁶)`로 다시 정규화했다. 최초 batch에서는 새 splicer의 clean 입력과 기존 loader 입력이 허용 오차 안에서 같은지도 검사했다.

| 조건 | 입력 구성 | 역할 |
|---|---|---|
| `Aligned` | ECG·EEG·EMG 모두 원래 current window | 거리 0의 기준 입력 |
| `Common` | 세 modality를 같은 방향·lag로 이동 | 내용과 절대 시각은 바뀌지만 modality 간 정렬은 유지하는 대조군 |
| `Relative` | target modality 하나만 이동하고 나머지는 current 유지 | 한 modality의 상대적 어긋남 |
| `Matched-relative` | target은 한 방향, 나머지는 같은 크기의 반대 방향으로 이동 | 모든 modality를 움직이는 보조 대조군; 상대 차이는 `2×lag` |

Aligned `S`와 조건 `c`의 cosine drift를 `d_S(c)`라 하면, 각 target modality·lag·방향에서 다음 값을 계산했다.

`CSI_S = d_S(Relative) − d_S(Common)`

- `CSI_S > 0`: 한 modality만 어긋난 조건이 공통 이동보다 S를 더 크게 바꿈
- `CSI_S ≈ 0`: 두 이동에 대한 S의 민감도가 비슷함
- `CSI_S < 0`: Relative보다 Common 이동이 S를 더 크게 바꿈

Subject별로 ECG/EEG/EMG 3개 target × 1/3/5초 3개 lag × 과거/미래 2개 방향, 총 18개 `CSI_S` cell을 동일 가중 평균했다. 최종 주 효과는 `E_S = CSI_S(Full) − CSI_S(NoMM)`이다.

현재 headline은 route=`S`, cohort=`all`, condition=`relative_minus_common`, cosine drift만 사용한다. `Matched-relative`, 이전·현재·다음의 두 label이 모두 동일한 `label-stable` cohort, 다른 route의 drift, normalized L2는 raw 산출물에 저장된 보조 진단이며 현재 판정에는 포함하지 않았다. 또한 Full−NoMM은 MM objective와 swap이 함께 달라지는 패키지 비교이므로 둘 중 하나의 단독 효과로 해석하지 않는다.

### R: modality-subset correspondence

**질문:** 같은 window에서 modality 하나를 빼도 shared route `R`이 원래 Full-input `R`과 대응하며, 그 대응이 단순히 같은 사람·같은 label이어서 생긴 유사성보다 큰가?

Full 입력과 `no_ecg`, `no_eeg`, `no_emg` 세 leave-one-out 입력에서 R을 추출했다. `ecg_only`, `eeg_only`, `emg_only`도 실행·저장했지만 보조 조건이며 최종 주 효과에는 포함하지 않았다. Subset은 raw 값을 0으로 덮는 방식이 아니라 모델의 modality availability mask로 구성했다.

Anchor `i`, subset `q`, distant donor `p`에 대해 다음 scalar를 계산했다.

`g_R(i,q,p) = sim(R_full(i), R_q(i)) − sim(R_full(i), R_q(donor_p))`

첫 항은 **같은 생리 구간**의 Full R과 subset R 유사도이고, 둘째 항은 같은 subject/session/joint-label이지만 60초 이상 떨어진 donor의 subset R 유사도다. 따라서 값이 클수록 개인·label 수준의 배경 유사성을 넘어 같은 window에 특이적인 subset correspondence가 강하다는 뜻이다.

최대 {donor_count}개 donor를 먼저 평균하고, 세 leave-one-out modality를 anchor 안에서 동일 가중한 뒤 anchor와 subject 순서로 평균해 `G_R`을 만들었다. 최종 주 효과는 `E_R = G_R(Full) − G_R(NoRloss)`이다. 양수이면 `L_R`이 없는 architecture만으로 얻는 값보다 Full의 correspondence가 더 강하다는 근거가 된다.

### U: 실제 modality donor에 대한 선택성

**질문:** ECG만 실제 다른 ECG window로 교체하면 `U_ECG`가 `U_EEG`, `U_EMG`보다 더 많이 변하며, 그 선택성이 NoUloss보다 Full에서 더 강한가?

Anchor의 modality `m` 하나와 그 input mask만 donor의 실제 값으로 교체하고 다른 두 modality는 그대로 두었다. 각 `U_j`에서 clean 표현과 교체 후 표현의 cosine drift `d(U_j | x_m 교체)`를 계산했다.

`g_U(i,m,p) = d(U_m | x_m 교체) − mean[d(U_j | x_m 교체), j ≠ m]`

- 앞의 항은 교체한 modality와 대응하는 `U_m`의 **diagonal drift**다.
- 뒤의 항은 교체하지 않은 modality에 대응하는 U route들의 **off-diagonal drift 평균**이다.
- `g_U > 0`이면 입력 `m`의 변화가 다른 U보다 대응 U를 선택적으로 더 많이 움직였다는 뜻이다.

Donor, source modality, anchor, subject 순서로 동일 가중 평균하여 `G_U`를 만들고, 최종 주 효과 `E_U = G_U(Full) − G_U(NoUloss)`를 계산했다. Full의 `G_U` 자체가 양수인 것만으로는 `L_U`의 효과라고 판정하지 않는다. Architecture가 modality별 U를 인덱싱하는 것만으로도 선택성이 생길 수 있기 때문에 반드시 NoUloss 대비 증가분을 본다. 첫 batch에서는 자기 자신의 modality를 다시 넣는 no-op 교체가 route를 바꾸지 않는지도 확인했으며 최대 허용 drift는 `10⁻⁵`였다.

### R/U의 실제 donor 선정 규칙

Donor는 synthetic noise나 zero vector가 아니라 실제 다른 window다. Anchor와 같은 subject·같은 recording/session·같은 두 joint label을 만족하고, 자기 자신이 아니며 시간 차이가 최소 {donor_gap:g}초여야 한다. Label 중 하나라도 `-1`이면 제외한다. Anchor당 중복 없이 최대 {donor_count}개를 seed {donor_seed}로 결정론적으로 고른다. 30초 window인 PhysioNet2018/DREAMT에서는 최소 2-window, 10초 window인 HRC에서는 최소 6-window 간격이다.

후보가 {donor_count}개보다 적으면 존재하는 donor만 평균하고, 하나도 없으면 그 anchor는 donor 효과에서 제외한다. Full과 ablation의 donor index·anchor·modality cell·row 수가 subject별로 정확히 같을 때만 paired 비교에 포함했다.

## Subject 평균, bootstrap, 판정 규칙

많은 연속 window를 독립 표본처럼 세면 같은 사람의 반복 측정이 표본 수를 부풀린다. 이를 피하기 위해 window가 아니라 subject를 최종 통계 단위로 삼았다.

1. S는 subject 안에서 anchor를 평균한 각 조건 cell을 만들고 18개 primary cell을 동일 가중했다.
2. R/U는 같은 anchor×modality의 donor를 먼저 평균하고, modality → anchor → subject 순서로 동일 가중했다.
3. 동일 subject의 Full과 ablation 값을 짝지어 `Full−ablation`을 계산했다.
4. 데이터셋 안에서 subject를 복원추출하여 {repetitions:,}회 평균하고 percentile {confidence:.0f}% CI를 만들었다.
5. Overall은 모든 subject를 한데 합친 평균이 아니라 PhysioNet2018, DREAMT, HRC의 bootstrap 평균을 각각 1/3로 합친 값이다.

따라서 overall 표의 `N=236`은 221+10+5 paired subject의 합을 알려주는 기술적 수치일 뿐, PhysioNet2018에 221/236의 가중치를 준다는 뜻이 아니다.

사전 판정 규칙은 다음과 같다.

- `supported`: overall CI 하한이 0보다 크고 세 데이터셋 중 최소 2개가 양수
- `unsupported`: overall CI 상한이 0보다 작거나, overall 추정치가 0 이하이면서 양수 데이터셋이 1개 이하
- `mixed`: 위 두 조건 어디에도 해당하지 않음

CI가 0을 포함한다는 것은 이 subject 표본과 단일 checkpoint seed 아래에서 효과 방향이 확정적이지 않다는 뜻이다. 95% CI가 “참값이 95% 확률로 이 구간에 있다”는 Bayesian 확률 진술은 아니며, pretraining seed 간 변동도 포함하지 않는다.
"""


def _report_markdown(
    *,
    protocol: Mapping[str, Any],
    protocol_hash: str,
    split: str,
    summary: pd.DataFrame,
    subjects: pd.DataFrame,
    figure_path: Path,
    report_path: Path,
    audit: list[dict[str, Any]],
    donor_coverage: pd.DataFrame,
) -> str:
    overall = summary[summary["level"] == "overall"].copy()
    dataset_rows = summary[summary["level"] == "dataset"].copy()
    task_rows = summary[summary["level"] == "task"].copy()
    methodology = _methodology_markdown(protocol=protocol, split=split, audit=audit)
    within_model_table = _within_model_effect_markdown(subjects)
    relative_figure = figure_path.relative_to(report_path.parent)
    verdict_ko = {
        "supported": "지지",
        "mixed": "혼합",
        "unsupported": "미지지",
    }
    findings: list[str] = []
    for _, row in overall.iterrows():
        verdict = str(row["verdict"])
        findings.append(
            f"- **{SHORT_LABELS[str(row['analysis'])]}**: {verdict_ko.get(verdict, verdict)} "
            f"(효과 {_format_effect(row['estimate'])}, 95% CI "
            f"[{_format_effect(row['ci_low'])}, {_format_effect(row['ci_high'])}], "
            f"양의 방향 데이터셋 {int(row['positive_datasets'])}/3)."
        )
    pnet_coverage = donor_coverage[
        donor_coverage["dataset"] == "physionet2018"
    ]
    pnet_all_min = float(pnet_coverage["row_coverage_all"].min())
    pnet_all_max = float(pnet_coverage["row_coverage_all"].max())
    coverage_caveat = (
        "- PhysioNet2018의 5/5 donor coverage는 "
        f"{pnet_all_min:.2%}–{pnet_all_max:.2%}다. joint-label `-1` 제외, 동일 "
        "subject/session/joint-label, 60초 gap 제약을 모두 만족하지 못한 anchor는 "
        "donor 효과 추정에 포함되지 않으므로 이를 전체 window 결과로 해석하지 않는다."
    )
    hrc_rows = dataset_rows[dataset_rows["dataset"] == "multiphysio_hrc"]
    hrc_subject_counts = sorted({int(value) for value in hrc_rows["n_subjects"]})
    hrc_observed = ", ".join(str(value) for value in hrc_subject_counts)
    hrc_expected = 2 if split == "valid" else 5
    hrc_caveat = (
        f"- MultiPhysio-HRC `{split}`은 protocol coverage audit 기준 participant "
        f"{hrc_expected}명(효과표 관측 N: {hrc_observed})으로 매우 작다. 따라서 CI와 "
        "방향성은 탐색적 근거이며 강한 일반화 근거로 사용하지 않는다."
    )
    generated = utc_now()
    return f"""# BioSynergy 리뷰 대응용 신규 Inference 분석

작성 시각: {generated}  
분석 split: `{split}`  
run ID: `{protocol['run_id']}`  
protocol hash: `{protocol_hash}`

## 결론

아래 판정은 사전에 고정한 subject-paired bootstrap과 세 데이터셋 동일 가중 규칙을 그대로 적용한 결과다. 효과의 양수는 Full이 해당 objective ablation보다 의도한 경로 특성을 더 강하게 보였음을 뜻한다.

{chr(10).join(findings)}

Full–NoMM 차이는 **일반 MM objective와 swap을 함께 포함한 학습 패키지의 효과**로만 해석한다. Swap 단독 개선이나 인과적 PID 분해를 주장하지 않는다.

{methodology}

## 주 효과

아래 표의 효과는 각 데이터셋에서 subject별 `Full 내부 지표−ablation 내부 지표`를 계산한 뒤 평균한 값이다. 점선 0의 오른쪽이면 Full이 사전에 정한 방향의 경로 특성을 더 강하게 보였고, 왼쪽이면 그렇지 않았다는 뜻이다.

{_markdown_table(pd.concat([overall, dataset_rows], ignore_index=True))}

![R/U/S objective-correspondence effects]({relative_figure.as_posix()})

그림에서 파란 점은 각 데이터셋 효과, 주황 점은 세 데이터셋 동일 가중 overall 효과, 가로선은 95% subject-bootstrap CI다. 세로 점선은 효과 0이며 오른쪽이 사전 지지 방향이다. 패널마다 x축 범위가 다르므로 패널 사이의 시각적 선 길이를 직접 비교하지 말고 표의 수치를 사용해야 한다.

### Full과 ablation 안에서 먼저 계산된 지표

최종 차이가 어디서 생겼는지 확인할 수 있도록 각 checkpoint 내부 지표의 subject-equal 평균을 함께 적는다. S 열은 `CSI_S`, R 열은 `G_R`, U 열은 `G_U`다. 이 내부값끼리 직접 좌표를 비교한 것이 아니라, 이미 scalar로 환산된 값을 비교했다. CI와 공식 판정은 위의 paired `Full−ablation` 효과에 적용된다.

{within_model_table}

## 데이터셋별 상세 결과(대표 task job 기준)

현재 protocol은 representation을 데이터셋마다 한 번 추출하므로 아래의 task 이름은 대표 job identity다. 같은 데이터셋의 두 downstream task 성능을 따로 평가한 표가 아니다.

{_markdown_table(task_rows)}

## 실행 무결성과 donor coverage

- 이 `{split}` 보고서의 필수 job {len(audit)}개가 모두 `_SUCCESS` 상태다.
- 최초 report 생성과 최종 완료 감사에서 marker가 열거한 raw shard의 크기·schema·SHA256을 재검증했다.
- 각 job의 run hash, protocol hash, dataset/task/model label, config SHA256, checkpoint SHA256을 `jobs.{split}.json`, `run_metadata.json`, `_SUCCESS` 사이에서 교차 확인했다.
- Test는 validation evidence가 첨부된 immutable `protocol_lock.json` 없이는 실행·보고할 수 없도록 차단했다.

### R/U donor coverage

아래 coverage는 각 evaluator의 `run_metadata.json`을 `_SUCCESS`와 교차 검증해 집계했다.

- `후보 anchor`: 해당 split에서 donor 검색을 시도한 전체 window 수
- `donor ≥1`: 조건을 만족하는 donor가 하나 이상 있어 실제 donor 효과 계산이 가능한 anchor 수
- `donor 5/5`: 사전 고정한 donor 5개를 모두 확보한 anchor 수
- donor가 1–4개이면 확보된 donor만 평균하며, 0개이면 효과 계산에서 제외

Full과 해당 ablation의 eligibility hash 및 anchor/cell/donor-row 수가 subject별 정확히 같을 때만 paired 효과를 계산했다.

{_coverage_markdown(donor_coverage)}

## 해석 한계

- SSL checkpoint seed가 하나이므로 pretraining seed 간 불확실성은 포함하지 않는다.
- 이 P0 분석에는 downstream head가 들어가지 않으므로 세 head seed의 예측 변동도 대상이 아니다.
- 이 분석은 frozen representation의 objective correspondence를 검증하며, component가 형식적 PID의 redundancy/uniqueness/synergy와 동일하다는 증명은 아니다.
- S의 Full–NoMM 비교는 MM+swap 패키지 효과다. Swap 안정화 효과는 이 보고서의 필수 판정 범위가 아니다.
- S의 Common은 세 modality를 바꾸고 Relative는 하나만 바꾸므로, `CSI_S`에는 상대적 정렬뿐 아니라 변경된 입력량 차이도 반영될 수 있다. 주효과는 `all` cohort이며 label transition 인접 구간도 포함한다.
- R의 modality subset은 availability-mask intervention이므로 정상적인 full-input inference 분포와 다르다.
- U는 실제 donor를 사용하지만 서로 다른 시점의 modality를 한 입력으로 합친 counterfactual이며, joint label matching이 모든 잠재 생리 상태를 통제하지는 않는다.
- Participant 수가 적은 데이터셋의 CI는 넓을 수 있으며, window 수를 독립 표본처럼 취급하지 않았다.
{coverage_caveat}
{hrc_caveat}

## 재현 산출물

- `protocol/protocol_lock.json`
- `protocol/jobs.{split}.json`
- `summary/{split}/subject_effects.csv.gz`
- `summary/{split}/effect_summary.csv`
- `summary/{split}/validation_audit.json`
- `figures/reviewer_rus_effects_3panel.png`
"""


def build_report(
    *,
    protocol_path: Path,
    jobs_path: Path,
    supervisor_manifest_path: Path,
    split: str,
) -> Path:
    document, protocol = load_protocol(protocol_path)
    if split == "test" and document.get("state") != "locked":
        raise ContractError("Refusing to report test results from an unlocked protocol")
    if split == "test":
        validate_lock_evidence(document)
    jobs_document = validate_jobs_document(
        jobs_path, protocol_hash=str(document["protocol_hash"])
    )
    if jobs_document.get("split") != split:
        raise ContractError(f"Jobs split is {jobs_document.get('split')!r}, expected {split!r}")
    manifest = read_json(supervisor_manifest_path)
    if manifest.get("protocol_hash") != document["protocol_hash"]:
        raise ContractError("Supervisor manifest protocol_hash mismatch")
    statuses = manifest.get("jobs")
    if not isinstance(statuses, dict):
        raise ContractError("Supervisor manifest lacks job statuses")
    for job in jobs_document["jobs"]:
        status = statuses.get(job["job_id"])
        if not isinstance(status, dict) or status.get("state") != "succeeded":
            raise ContractError(f"Mandatory job is not succeeded: {job['job_id']}")

    expected_count = sum(
        len(models)
        for models in ANALYSIS_MODELS.values()
        for dataset in DATASETS
    )
    mandatory = [job for job in jobs_document["jobs"] if job["analysis"] in ANALYSIS_MODELS]
    if len(mandatory) != expected_count:
        raise ContractError(
            f"Mandatory job matrix is incomplete: {len(mandatory)} != {expected_count}"
        )

    subjects, audit = collect_subject_differences(jobs_document)
    donor_coverage = donor_coverage_frame(audit)
    statistics = protocol["statistics"]
    summary = summarize_effects(
        subjects,
        repetitions=int(statistics["bootstrap_repetitions"]),
        confidence=float(statistics["confidence_level"]),
        seed=int(statistics["bootstrap_seed"]),
    )
    run_dir = protocol_path.resolve().parents[1]
    summary_dir = run_dir / "summary" / split
    _write_csv_atomic(subjects, summary_dir / "subject_effects.csv.gz", gzip_compress=True)
    _write_csv_atomic(summary, summary_dir / "effect_summary.csv")
    _write_csv_atomic(donor_coverage, summary_dir / "donor_coverage.csv")
    atomic_write_json(
        summary_dir / "validation_audit.json",
        {
            "schema_version": SCHEMA_VERSION,
            "run_id": protocol["run_id"],
            "protocol_hash": document["protocol_hash"],
            "split": split,
            "created_at_utc": utc_now(),
            "donor_coverage": donor_coverage.to_dict(orient="records"),
            "jobs": audit,
        },
    )
    figure, _ = _render_figure(summary, run_dir / "figures")
    report_path = run_dir / "biosynergy_reviewer_inference_results_ko.md"
    report = _report_markdown(
        protocol=protocol,
        protocol_hash=str(document["protocol_hash"]),
        split=split,
        summary=summary,
        subjects=subjects,
        figure_path=figure,
        report_path=report_path,
        audit=audit,
        donor_coverage=donor_coverage,
    )
    atomic_write_text(report_path, report)
    return report_path


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-file", type=Path, required=True)
    parser.add_argument("--jobs", type=Path, required=True)
    parser.add_argument("--supervisor-manifest", type=Path, required=True)
    parser.add_argument("--split", choices=("valid", "test"), default="test")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        path = build_report(
            protocol_path=args.protocol_file,
            jobs_path=args.jobs,
            supervisor_manifest_path=args.supervisor_manifest,
            split=args.split,
        )
    except ContractError as exc:
        print(f"[reviewer-report] ERROR: {exc}", file=sys.stderr)
        return 2
    print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
