#!/usr/bin/env python3
"""Reviewer-facing U modality-selectivity diagnostic using real raw donors."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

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
        _resolve_contract,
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
        _resolve_contract,
        _time_axis_audit,
    )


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
    p.add_argument("--min-donor-gap-seconds", type=float, default=60.0)
    p.add_argument("--donor-permutations", type=int, default=5)
    p.add_argument("--analysis-seed", type=int, default=2027)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--output-dir", required=True)
    return p.parse_args()


def _batch_size(batch: Mapping[str, Any]) -> int:
    values = next(iter(batch["timeseries"].values()))
    return int(values.shape[0])


def _replacement_batch(
    batch: Mapping[str, Any],
    *,
    modality: str,
    donor_items: Sequence[Any],
) -> Dict[str, Any]:
    """Clone one modality in a canonical [B,1,C,T] classification batch."""
    timeseries = dict(batch["timeseries"])
    target = timeseries[modality].clone()
    donor_values = torch.stack(
        [
            item.timeseries[modality]
            if torch.is_tensor(item.timeseries[modality])
            else torch.as_tensor(item.timeseries[modality])
            for item in donor_items
        ],
        dim=0,
    ).to(dtype=target.dtype)
    if target.ndim == 4 and target.shape[1] == 1:
        target[:, 0] = donor_values
    elif target.ndim == 3:
        target[:] = donor_values
    else:
        raise ValueError(f"Unexpected batch tensor shape for {modality}: {tuple(target.shape)}")
    timeseries[modality] = target

    masks = dict(batch.get("input_mask", {}))
    if modality in masks:
        target_mask = masks[modality].clone()
        donor_masks = []
        for item in donor_items:
            mask = item.input_mask[modality]
            donor_masks.append(mask if torch.is_tensor(mask) else torch.as_tensor(mask))
        donor_mask = torch.stack(donor_masks, dim=0).to(dtype=target_mask.dtype)
        if target_mask.ndim == 3 and target_mask.shape[1] == 1:
            target_mask[:, 0] = donor_mask
        elif target_mask.ndim == 2:
            target_mask[:] = donor_mask
        else:
            raise ValueError(f"Unexpected input-mask shape for {modality}: {tuple(target_mask.shape)}")
        masks[modality] = target_mask
    return {
        "timeseries": timeseries,
        "labels": batch.get("labels"),
        "input_mask": masks,
        "metadata": batch.get("metadata", {}),
    }


def _atomic_part(path: Path, rows: Sequence[Dict[str, Any]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with gzip.open(tmp, "wt", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _validate_resume_part(
    path: Path,
    *,
    start: int,
    stop: int,
    run_hash: str,
    protocol_hash: str,
) -> None:
    """Reject a partial shard unless it belongs to this exact anchor range/job."""

    _reviewer.inspect_gzip_csv(path, require_rows=True)
    with gzip.open(path, "rt", newline="", encoding="utf-8") as handle:
        rows = csv.DictReader(handle)
        found = False
        for row in rows:
            found = True
            sample = int(row["sample_index"])
            if not start <= sample < stop:
                raise RuntimeError(
                    f"Resume shard {path} contains sample {sample} outside [{start}, {stop})"
                )
            if row.get("run_hash") != run_hash or row.get("protocol_hash") != protocol_hash:
                raise RuntimeError(f"Resume shard provenance mismatch: {path}")
        if not found:
            raise RuntimeError(f"Resume shard is empty: {path}")


@torch.no_grad()
def main() -> None:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    cli = _parse_args()
    cli.specific_task = cli.specific_task or cli.task
    cli.num_class = int(cli.num_class or _common.auto_num_class(cli.dataset, cli.task))
    out_dir = _common.resolve_path(cli.output_dir)
    parts_dir = out_dir / "parts"
    success = out_dir / "_SUCCESS"
    fallback_spec = {
        "schema_version": SCHEMA_VERSION,
        "analysis": "u_donor_selectivity",
        "run_id": cli.run_id,
        "dataset": cli.dataset,
        "task": cli.task,
        "split": cli.split,
        "model_label": cli.analysis_label,
        "config": str(_common.resolve_path(cli.config)),
        "checkpoint": str(_common.resolve_path(cli.checkpoint_path)) if cli.checkpoint_path else None,
        "min_donor_gap_seconds": float(cli.min_donor_gap_seconds),
        "donor_permutations": int(cli.donor_permutations),
        "analysis_seed": int(cli.analysis_seed),
        "max_samples": cli.max_samples,
    }
    run_hash, protocol_digest = _resolve_contract(
        cli,
        analysis="u_donor_selectivity",
        fallback_spec=fallback_spec,
    )
    if cli.resume and success.is_file():
        _reviewer.validate_success_marker(out_dir, expected_run_hash=run_hash)
        print(f"[RESUME] verified complete output exists: {out_dir}")
        return
    parts_dir.mkdir(parents=True, exist_ok=True)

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
    _common.require_sequential_loader(ctx.loader, analysis_name="u_donor_selectivity")
    metadata, all_labels = _dataset_metadata(ctx.loader.dataset)
    time_axis = _time_axis_audit(ctx.loader.dataset, metadata, ctx.args)
    tasks = JOINT_TASKS.get(cli.dataset, (cli.task,))
    missing_tasks = [task for task in tasks if task not in all_labels]
    if missing_tasks:
        raise KeyError(f"Missing joint labels for {cli.dataset}: {missing_tasks}")
    joint = np.stack([all_labels[task] for task in tasks], axis=1)
    task_labels = all_labels[cli.task]
    n_total = len(task_labels)
    max_n = n_total if cli.max_samples is None else min(n_total, int(cli.max_samples))
    stride_sec = float(getattr(ctx.args, "stride_sec", getattr(ctx.args, "window_duration_sec", 30.0)))
    gap_windows = max(1, int(math.ceil(float(cli.min_donor_gap_seconds) / stride_sec)))
    donors_all = _donor_matrix(
        subject=metadata["subject_group"],
        session=metadata["session_group"],
        time_index=np.asarray(metadata["time_index"]),
        joint_labels=joint,
        gap_windows=gap_windows,
        permutations=int(cli.donor_permutations),
        seed=int(cli.analysis_seed),
    )
    modalities = [str(x) for x in getattr(ctx.model, "modalities", [])]
    if len(modalities) < 2:
        raise RuntimeError(f"U selectivity needs at least two modalities, got {modalities}")
    provenance = {
        "schema_version": SCHEMA_VERSION,
        "run_id": cli.run_id,
        "analysis": "u_donor_selectivity",
        "dataset": cli.dataset,
        "task": cli.task,
        "split": cli.split,
        "model_label": cli.analysis_label,
        "checkpoint": str(ctx.checkpoint),
        "checkpoint_size": ctx.checkpoint.stat().st_size,
        "checkpoint_sha256": checkpoint_digest,
        "config": str(ctx.config),
        "config_sha256": config_digest,
        "modalities": modalities,
        "joint_tasks": list(tasks),
        "min_donor_gap_seconds": float(cli.min_donor_gap_seconds),
        "gap_windows": gap_windows,
        "donor_permutations": int(cli.donor_permutations),
        "analysis_seed": int(cli.analysis_seed),
        "modality_validity_policy": "require_all_modalities",
        "n_invalid_modality_anchors": 0,
        "time_axis": time_axis,
        "n_planned_anchors": int(max_n),
        "donor_coverage": _reviewer.donor_coverage(donors_all[:max_n]),
    }
    provenance["run_hash"] = run_hash
    provenance["protocol_hash"] = protocol_digest

    fields = [
        "schema_version", "run_hash", "protocol_hash", "run_id", "analysis", "dataset", "task",
        "split", "model_label", "sample_index", "subject_id", "session_id",
        "time_index", "label", "joint_labels", "route", "condition", "modality",
        "donor_id", "donor_sample_index", "diagonal_drift", "offdiagonal_mean_drift",
        "effect_value", *[f"drift_U_{m}" for m in modalities],
    ]
    dataset_obj = ctx.loader.dataset
    cursor = 0
    total_rows = 0
    no_op_max = None
    used_parts: List[Path] = []
    for batch_index, batch in enumerate(
        tqdm(ctx.loader, desc=f"U donor:{cli.dataset}:{cli.analysis_label}:{cli.split}")
    ):
        bsz = _batch_size(batch)
        take = min(bsz, max_n - cursor)
        if take <= 0:
            break
        part_path = parts_dir / f"part-{cursor:09d}-{cursor + take - 1:09d}.csv.gz"
        # Recompute the first visited batch so the no-op parity guard is always
        # executed, even when a previous process wrote every raw part but died
        # before publishing the completion marker.
        if cli.resume and part_path.is_file() and no_op_max is not None:
            _validate_resume_part(
                part_path,
                start=cursor,
                stop=cursor + take,
                run_hash=run_hash,
                protocol_hash=protocol_digest,
            )
            used_parts.append(part_path)
            cursor += take
            continue

        clean_components, _labels, _availability = _common.compute_components_from_batch(
            ctx.model, batch, ctx.device
        )
        if not bool(torch.all(_availability > 0).item()):
            raise RuntimeError(
                "U donor analysis requires every anchor modality to be valid; "
                "encountered a missing-modality row"
            )
        clean_pooled = _common.pooled_basic_components(ctx.model, clean_components)
        clean_u = {
            mod: clean_pooled[f"U_{mod}"][:take].float().cpu().numpy()
            for mod in modalities
        }
        anchor_positions = np.arange(cursor, cursor + take, dtype=np.int64)
        donor_block = donors_all[anchor_positions]
        valid_donors = sorted({int(x) for x in donor_block.reshape(-1) if int(x) >= 0})
        item_cache = {index: dataset_obj[index] for index in valid_donors}

        if no_op_max is None:
            current_items = [dataset_obj[int(i)] for i in anchor_positions]
            if take < bsz:
                current_items.extend(
                    dataset_obj[int(cursor + i)] for i in range(take, bsz)
                )
            noop_batch = _replacement_batch(batch, modality=modalities[0], donor_items=current_items)
            noop_components, _noop_labels, _ = _common.compute_components_from_batch(
                ctx.model, noop_batch, ctx.device
            )
            noop_pooled = _common.pooled_basic_components(ctx.model, noop_components)
            no_op_max = max(
                float(np.nanmax(1.0 - _cosine_rows(clean_u[mod], noop_pooled[f"U_{mod}"][:take].float().cpu().numpy())))
                for mod in modalities
            )
            if no_op_max > 1e-5:
                raise RuntimeError(f"No-op donor changed U routes: max cosine drift={no_op_max}")

        rows: List[Dict[str, Any]] = []
        for source_mod in modalities:
            for donor_id in range(int(cli.donor_permutations)):
                indices = donor_block[:, donor_id]
                valid_local = np.flatnonzero(indices >= 0)
                if valid_local.size == 0:
                    continue
                # Preserve batch alignment for the encoder. Rows without a valid
                # donor receive their own current item and are excluded below.
                donor_items = [
                    item_cache[int(indices[i])] if int(indices[i]) >= 0 else dataset_obj[int(anchor_positions[i])]
                    for i in range(take)
                ]
                if take < bsz:
                    donor_items.extend(dataset_obj[int(cursor + i)] for i in range(take, bsz))
                for donor_item in donor_items:
                    donor_mask = donor_item.input_mask[source_mod]
                    donor_mask_tensor = (
                        donor_mask if torch.is_tensor(donor_mask) else torch.as_tensor(donor_mask)
                    )
                    if not bool(torch.all(donor_mask_tensor > 0).item()):
                        raise RuntimeError(
                            f"Donor modality {source_mod} contains an invalid input mask"
                        )
                replaced = _replacement_batch(batch, modality=source_mod, donor_items=donor_items)
                components, _replaced_labels, _ = _common.compute_components_from_batch(
                    ctx.model, replaced, ctx.device
                )
                pooled = _common.pooled_basic_components(ctx.model, components)
                drift = {
                    mod: 1.0
                    - _cosine_rows(
                        clean_u[mod],
                        pooled[f"U_{mod}"][:take].float().cpu().numpy(),
                    )
                    for mod in modalities
                }
                for local_i in valid_local:
                    diagonal = float(drift[source_mod][local_i])
                    off_values = [float(drift[mod][local_i]) for mod in modalities if mod != source_mod]
                    off_mean = float(np.mean(off_values))
                    if not math.isfinite(diagonal) or not math.isfinite(off_mean):
                        raise RuntimeError(
                            f"Non-finite U drift at sample={int(anchor_positions[local_i])}, "
                            f"source={source_mod}, donor_id={donor_id}"
                        )
                    global_i = int(anchor_positions[local_i])
                    row = {
                        "schema_version": SCHEMA_VERSION,
                        "run_hash": run_hash,
                        "protocol_hash": protocol_digest,
                        "run_id": cli.run_id,
                        "analysis": "u_donor_selectivity",
                        "dataset": cli.dataset,
                        "task": cli.task,
                        "split": cli.split,
                        "model_label": cli.analysis_label,
                        "sample_index": global_i,
                        "subject_id": str(metadata["subject_group"][global_i]),
                        "session_id": str(metadata["session_group"][global_i]),
                        "time_index": int(metadata["time_index"][global_i]),
                        "label": int(task_labels[global_i]),
                        "joint_labels": json.dumps(joint[global_i].tolist(), separators=(",", ":")),
                        "route": f"U_{source_mod}",
                        "condition": "same_subject_session_joint_label_donor",
                        "modality": source_mod,
                        "donor_id": donor_id,
                        "donor_sample_index": int(indices[local_i]),
                        "diagonal_drift": diagonal,
                        "offdiagonal_mean_drift": off_mean,
                        "effect_value": diagonal - off_mean,
                    }
                    for mod in modalities:
                        row[f"drift_U_{mod}"] = float(drift[mod][local_i])
                    rows.append(row)
        if rows:
            _reviewer.write_gzip_csv_atomic(
                part_path,
                rows,
                fieldnames=fields,
            )
            used_parts.append(part_path)
            total_rows += len(rows)
        cursor += take
        if cursor >= max_n:
            break

    completed_parts = sorted(set(used_parts))
    if not completed_parts:
        raise RuntimeError("U donor diagnostic produced no donor-matched rows.")
    provenance.update(
        {
            "n_processed_anchors": int(cursor),
            "n_parts": len(completed_parts),
            "n_rows_last_invocation": int(total_rows),
            "no_op_max_cosine_drift": float(no_op_max or 0.0),
        }
    )
    subject_path = out_dir / "u_donor_selectivity_subject_effects.csv.gz"
    subject_rows = _hierarchical_subject_effect_rows(
        completed_parts,
        analysis="u_donor_selectivity",
        primary_condition=None,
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
        shard_paths=[*completed_parts, subject_path],
        metadata={
            "protocol_hash": protocol_digest,
            "analysis": "u_donor_selectivity",
            "n_parts": len(completed_parts),
            "donor_coverage": provenance["donor_coverage"],
            "config_sha256": config_digest,
            "checkpoint_sha256": checkpoint_digest,
        },
    )
    print(f"[OK] wrote {len(completed_parts)} U donor parts under {parts_dir}")


if __name__ == "__main__":
    main()
