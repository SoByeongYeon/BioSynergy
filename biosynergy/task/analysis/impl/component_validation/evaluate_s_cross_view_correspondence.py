#!/usr/bin/env python3
"""Reviewer-facing S cross-view correspondence diagnostic.

For each complete-modality anchor, this evaluator compares its pooled ``S``
route with the ``S`` route obtained from the *same* window under each
leave-one-modality-out availability mask.  A window from the same subject,
session, and joint-label stratum, at least 60 seconds away, supplies the
matched negative:

    G_S^view = cos(S_full,i, S_pair,i) - cos(S_full,i, S_pair,p)

The raw coordinates are only compared within one frozen checkpoint.  Full and
NoMDrop are compared later through their subject-level scalar effects, never by
aligning embeddings from different checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Any, Dict, Iterable, List, Mapping, Sequence

import numpy as np
import torch
from tqdm import tqdm

try:
    from . import common as _common
    from . import reviewer_validation_common as _reviewer
    from .evaluate_r_objective_correspondence import (
        JOINT_TASKS,
        SCHEMA_VERSION,
        _cosine_rows,
        _dataset_metadata,
        _donor_matrix,
        _hierarchical_subject_effect_rows,
        _resolve_contract as _resolve_base_contract,
        _time_axis_audit,
    )
except ImportError:  # Direct script execution.
    import common as _common
    import reviewer_validation_common as _reviewer
    from evaluate_r_objective_correspondence import (
        JOINT_TASKS,
        SCHEMA_VERSION,
        _cosine_rows,
        _dataset_metadata,
        _donor_matrix,
        _hierarchical_subject_effect_rows,
        _resolve_contract as _resolve_base_contract,
        _time_axis_audit,
    )


ANALYSIS_NAME = "s_cross_view_correspondence"
DEFAULT_SUBSETS = ("no_ecg", "no_eeg", "no_emg")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--analysis-label", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-hash", default=None)
    parser.add_argument("--protocol-file", default=None)
    parser.add_argument("--split", default="valid")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--specific-task", default=None)
    parser.add_argument("--subsets", default=",".join(DEFAULT_SUBSETS))
    parser.add_argument("--min-donor-gap-seconds", type=float, default=60.0)
    parser.add_argument("--donor-permutations", type=int, default=5)
    parser.add_argument("--analysis-seed", type=int, default=2027)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _validate_pair_subsets(
    subsets: Sequence[str], modalities: Sequence[str]
) -> List[str]:
    """Validate the ordered leave-one-out intervention contract."""

    ordered = [str(value).strip().lower() for value in subsets]
    if not ordered or len(ordered) != len(set(ordered)):
        raise ValueError("S view subsets must be a non-empty, duplicate-free list")
    known = [str(value).strip().lower() for value in modalities]
    expected = {f"no_{modality}" for modality in known}
    actual = set(ordered)
    if actual != expected:
        raise ValueError(
            "S cross-view correspondence requires exactly one leave-one-out "
            f"condition per modality: {sorted(actual)} != {sorted(expected)}"
        )
    return ordered


def _resolve_contract(
    cli: argparse.Namespace,
    *,
    fallback_spec: Mapping[str, Any],
) -> tuple[str, str]:
    """Apply the shared split/matrix gate plus S-specific donor conditions."""

    run_hash, protocol_hash = _resolve_base_contract(
        cli,
        analysis=ANALYSIS_NAME,
        fallback_spec=fallback_spec,
    )
    if not cli.protocol_file:
        return run_hash, protocol_hash

    document = _reviewer.load_protocol_lock_document(
        cli.protocol_file,
        require_locked=str(cli.split) == "test",
    )
    interventions = document["protocol"].get("interventions", {})
    required = {
        "donor_min_gap_seconds",
        "donors_per_anchor",
        "donor_seed",
        "s_view_subsets",
    }
    missing = sorted(required.difference(interventions))
    if missing:
        raise _reviewer.ProtocolValidationError(
            "S-view protocol lacks required interventions: " + ", ".join(missing)
        )
    expected_gap = float(interventions.get("donor_min_gap_seconds"))
    expected_donors = int(interventions.get("donors_per_anchor"))
    expected_seed = int(interventions.get("donor_seed"))
    expected_subsets = [
        str(value).strip().lower()
        for value in interventions.get("s_view_subsets", [])
    ]
    actual_subsets = [str(value).strip().lower() for value in fallback_spec["subsets"]]
    if not math.isclose(
        float(fallback_spec["min_donor_gap_seconds"]),
        expected_gap,
        rel_tol=0.0,
        abs_tol=1e-9,
    ):
        raise _reviewer.ProtocolValidationError(
            "S-view donor minimum gap differs from the protocol"
        )
    if int(fallback_spec["donor_permutations"]) != expected_donors:
        raise _reviewer.ProtocolValidationError(
            "S-view donors-per-anchor differs from the protocol"
        )
    if int(fallback_spec["analysis_seed"]) != expected_seed:
        raise _reviewer.ProtocolValidationError(
            "S-view donor seed differs from the protocol"
        )
    if not expected_subsets or actual_subsets != expected_subsets:
        raise _reviewer.ProtocolValidationError(
            f"S-view subsets differ from protocol: {actual_subsets} != {expected_subsets}"
        )
    return run_hash, protocol_hash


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
    n = int(full.shape[0])
    for subset, pair_values in embeddings.items():
        if subset == "full":
            continue
        same = _cosine_rows(full, pair_values)
        removed_modality = subset.removeprefix("no_")
        for anchor in range(n):
            if not np.isfinite(same[anchor]):
                raise RuntimeError(
                    "Non-finite same-window S similarity at "
                    f"sample={anchor}, subset={subset}"
                )
            for donor_id, donor in enumerate(donors[anchor]):
                if donor < 0:
                    continue
                donor_similarity = float(
                    _cosine_rows(
                        full[anchor : anchor + 1],
                        pair_values[donor : donor + 1],
                    )[0]
                )
                if not np.isfinite(donor_similarity):
                    raise RuntimeError(
                        "Non-finite donor S similarity at "
                        f"sample={anchor}, donor={donor}, subset={subset}"
                    )
                yield {
                    "schema_version": SCHEMA_VERSION,
                    "run_hash": run_hash,
                    "protocol_hash": protocol_hash,
                    "run_id": cli.run_id,
                    "analysis": ANALYSIS_NAME,
                    "dataset": cli.dataset,
                    "task": cli.task,
                    "split": cli.split,
                    "model_label": cli.analysis_label,
                    "sample_index": anchor,
                    "subject_id": str(metadata["subject_group"][anchor]),
                    "session_id": str(metadata["session_group"][anchor]),
                    "time_index": int(metadata["time_index"][anchor]),
                    "label": int(task_labels[anchor]),
                    "joint_labels": json.dumps(
                        joint_labels[anchor].tolist(), separators=(",", ":")
                    ),
                    "route": "S",
                    "condition": "pair_view",
                    "modality": removed_modality,
                    "subset": subset,
                    "donor_id": donor_id,
                    "donor_sample_index": int(donor),
                    "same_similarity": float(same[anchor]),
                    "donor_similarity": donor_similarity,
                    "effect_value": float(same[anchor] - donor_similarity),
                }


@torch.no_grad()
def main() -> None:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    cli = _parse_args()
    cli.specific_task = cli.specific_task or cli.task
    cli.num_class = int(cli.num_class or _common.auto_num_class(cli.dataset, cli.task))
    out_dir = _common.resolve_path(cli.output_dir)
    success = out_dir / "_SUCCESS"
    requested_subsets = _common.parse_list(cli.subsets)
    fallback_spec = {
        "schema_version": SCHEMA_VERSION,
        "analysis": ANALYSIS_NAME,
        "run_id": cli.run_id,
        "dataset": cli.dataset,
        "task": cli.task,
        "split": cli.split,
        "model_label": cli.analysis_label,
        "config": str(_common.resolve_path(cli.config)),
        "checkpoint": (
            str(_common.resolve_path(cli.checkpoint_path))
            if cli.checkpoint_path
            else None
        ),
        "subsets": requested_subsets,
        "min_donor_gap_seconds": float(cli.min_donor_gap_seconds),
        "donor_permutations": int(cli.donor_permutations),
        "analysis_seed": int(cli.analysis_seed),
        "max_samples": cli.max_samples,
    }
    run_hash, protocol_digest = _resolve_contract(
        cli,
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
    expected_config_digest = os.environ.get(
        "BIOSYNERGY_EXPECTED_CONFIG_SHA256", ""
    ).strip()
    expected_checkpoint_digest = os.environ.get(
        "BIOSYNERGY_EXPECTED_CHECKPOINT_SHA256", ""
    ).strip()
    if expected_config_digest and config_digest != expected_config_digest:
        raise RuntimeError(
            f"Generated config SHA256 mismatch: {config_digest} != {expected_config_digest}"
        )
    if expected_checkpoint_digest and checkpoint_digest != expected_checkpoint_digest:
        raise RuntimeError(
            "Checkpoint SHA256 mismatch: "
            f"{checkpoint_digest} != {expected_checkpoint_digest}"
        )

    _common.require_sequential_loader(
        ctx.loader, analysis_name=ANALYSIS_NAME
    )
    metadata, all_labels = _dataset_metadata(ctx.loader.dataset)
    time_axis = _time_axis_audit(ctx.loader.dataset, metadata, ctx.args)
    tasks = JOINT_TASKS.get(cli.dataset, (cli.task,))
    missing_tasks = [task for task in tasks if task not in all_labels]
    if missing_tasks:
        raise KeyError(f"Missing joint labels for {cli.dataset}: {missing_tasks}")
    joint_labels = np.stack([all_labels[task] for task in tasks], axis=1)
    task_labels = all_labels[cli.task]
    max_n = (
        len(task_labels)
        if cli.max_samples is None
        else min(len(task_labels), int(cli.max_samples))
    )
    for key in list(metadata):
        value = np.asarray(metadata[key])
        if value.ndim and value.shape[0] == len(task_labels):
            metadata[key] = value[:max_n]
    task_labels = task_labels[:max_n]
    joint_labels = joint_labels[:max_n]

    modalities = [str(value).lower() for value in getattr(ctx.model, "modalities", [])]
    subsets = _validate_pair_subsets(requested_subsets, modalities)
    chunks: Dict[str, List[np.ndarray]] = {
        "full": [],
        **{subset: [] for subset in subsets},
    }
    produced = 0
    for batch in tqdm(
        ctx.loader,
        desc=f"S cross-view:{cli.dataset}:{cli.analysis_label}:{cli.split}",
    ):
        full_components, _labels, availability = _common.compute_components_from_batch(
            ctx.model, batch, ctx.device
        )
        if not bool(torch.all(availability > 0).item()):
            raise RuntimeError(
                "S cross-view correspondence requires every anchor modality to "
                "be valid; encountered a missing-modality row"
            )
        full_s = _common.pooled_basic_components(ctx.model, full_components)["S"]
        take = min(int(full_s.shape[0]), max_n - produced)
        if take <= 0:
            break
        chunks["full"].append(full_s[:take].float().cpu().numpy())
        for subset in subsets:
            subset_availability = _common.availability_for_intervention(
                ctx.model, availability, subset
            )
            subset_components, _subset_labels, _ = _common.compute_components_from_batch(
                ctx.model,
                batch,
                ctx.device,
                availability_override=subset_availability,
            )
            subset_s = _common.pooled_basic_components(ctx.model, subset_components)["S"]
            chunks[subset].append(subset_s[:take].float().cpu().numpy())
        produced += take
        if produced >= max_n:
            break

    embeddings = {
        key: np.concatenate(values, axis=0)
        for key, values in chunks.items()
        if values
    }
    if set(embeddings) != {"full", *subsets}:
        raise RuntimeError(f"Incomplete S extraction: {sorted(embeddings)}")
    if any(value.shape[0] != produced for value in embeddings.values()):
        raise RuntimeError("S full/pair arrays are not row-aligned")

    stride_seconds = float(
        getattr(
            ctx.args,
            "stride_sec",
            getattr(ctx.args, "window_duration_sec", 30.0),
        )
    )
    gap_windows = max(
        1,
        int(math.ceil(float(cli.min_donor_gap_seconds) / stride_seconds)),
    )
    donors = _donor_matrix(
        subject=metadata["subject_group"][:produced],
        session=metadata["session_group"][:produced],
        time_index=np.asarray(metadata["time_index"][:produced]),
        joint_labels=joint_labels[:produced],
        gap_windows=gap_windows,
        permutations=int(cli.donor_permutations),
        seed=int(cli.analysis_seed),
    )
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "run_id": cli.run_id,
        "analysis": ANALYSIS_NAME,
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
        "estimand": (
            "donor mean within anchor/subset; subset mean within anchor; "
            "anchor mean within subject"
        ),
    }
    provenance["run_hash"] = run_hash
    provenance["protocol_hash"] = protocol_digest
    fields = [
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
        "subset",
        "donor_id",
        "donor_sample_index",
        "same_similarity",
        "donor_similarity",
        "effect_value",
    ]
    raw_path = out_dir / "parts" / "part-00000.csv.gz"
    shard = _reviewer.write_gzip_csv_atomic(
        raw_path,
        _iter_rows(
            embeddings=embeddings,
            donors=donors,
            metadata=metadata,
            task_labels=task_labels,
            joint_labels=joint_labels,
            cli=cli,
            run_hash=run_hash,
            protocol_hash=protocol_digest,
        ),
        fieldnames=fields,
    )
    n_rows = int(shard["row_count"])
    if n_rows <= 0:
        raise RuntimeError("S cross-view diagnostic produced no donor-matched rows")
    provenance["n_raw_rows"] = n_rows

    subject_path = out_dir / "s_cross_view_correspondence_subject_effects.csv.gz"
    subject_rows = _hierarchical_subject_effect_rows(
        [raw_path],
        analysis=ANALYSIS_NAME,
        primary_condition="pair_view",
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
            "analysis": ANALYSIS_NAME,
            "n_rows": n_rows,
            "donor_coverage": provenance["donor_coverage"],
            "config_sha256": config_digest,
            "checkpoint_sha256": checkpoint_digest,
        },
    )
    print(f"[OK] wrote {raw_path} rows={n_rows}")


if __name__ == "__main__":
    main()
