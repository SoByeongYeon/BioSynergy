#!/usr/bin/env python3
"""Frozen-head missing-modality robustness for Full versus NoMDrop.

One invocation evaluates one dataset/task/model-label leaf.  The model and its
three already-trained linear-probe heads stay frozen while the availability
mask is changed to full, leave-one-out, and single-modality conditions.  Raw
window logits and probabilities are retained so a later report can compute a
subject-paired difference-in-differences without treating head seeds as
independent observations.

This evaluator never trains a model or a head.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import types
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    auc as sklearn_auc,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from tqdm import tqdm


THIS_FILE = Path(__file__).resolve()
CLEAR_ROOT = THIS_FILE.parents[4]
REPO_ROOT = CLEAR_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from .evaluate_modality_ablation import (
        _active_modalities,
        _load_downstream_checkpoint,
        _normalize_intervention,
        _parse_checkpoint_map,
        _parse_list,
        _prepare_classification_task,
        _resolve,
    )
except ImportError:  # Direct script execution.
    from evaluate_modality_ablation import (  # type: ignore
        _active_modalities,
        _load_downstream_checkpoint,
        _normalize_intervention,
        _parse_checkpoint_map,
        _parse_list,
        _prepare_classification_task,
        _resolve,
    )

from biosynergy.task.analysis.impl.component_validation import common as _common  # noqa: E402
from biosynergy.task.analysis.impl.component_validation import (  # noqa: E402
    reviewer_validation_common as _reviewer,
)
from biosynergy.utils.config import load_yaml as load_run_yaml  # noqa: E402
from biosynergy.utils.train_utils import dtype_map  # noqa: E402


SCHEMA_VERSION = 1
ANALYSIS_NAME = "mdrop_missing_modality_robustness"
DEFAULT_INTERVENTIONS = (
    "full",
    "no_ecg",
    "no_eeg",
    "no_emg",
    "ecg_only",
    "eeg_only",
    "emg_only",
)
RAW_FIELDS = (
    "schema_version",
    "run_hash",
    "protocol_hash",
    "run_id",
    "analysis",
    "split",
    "dataset",
    "task",
    "model_label",
    "subject_id",
    "session_id",
    "time_index",
    "sample_index",
    "sample_uid",
    "window_id",
    "head_seed",
    "condition",
    "condition_group",
    "active_modalities",
    "label",
    "prediction",
    "correct",
    "true_probability",
    "positive_probability",
    "logits_json",
    "probabilities_json",
)
SUMMARY_FIELDS = (
    "schema_version",
    "run_hash",
    "protocol_hash",
    "run_id",
    "analysis",
    "split",
    "dataset",
    "task",
    "model_label",
    "subject_id",
    "session_id",
    "time_index",
    "aggregation_level",
    "head_seed",
    "condition",
    "condition_group",
    "active_modalities",
    "n_samples",
    "accuracy",
    "balanced_accuracy",
    "f1_macro",
    "roc_auc",
    "pr_auc",
    "mean_true_probability",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--analysis-label", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-hash", default=None)
    parser.add_argument("--protocol-file", default=None)
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument(
        "--checkpoint-map",
        required=True,
        help="JSON object mapping each head seed to an exact frozen LP checkpoint.",
    )
    parser.add_argument("--split", default="valid")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--specific-task", default=None)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--class-names", default="")
    parser.add_argument("--interventions", default=",".join(DEFAULT_INTERVENTIONS))
    parser.add_argument(
        "--anchor-policy",
        default="require_all_modalities",
        choices=("require_all_modalities",),
        help="Keep a paired complete-case cohort before applying interventions.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", required=True)
    return parser.parse_args()


def _condition_group(condition: str) -> str:
    value = _normalize_intervention(condition)
    if value == "full":
        return "full"
    if value.startswith("no_"):
        return "leave_one_out"
    if value.endswith("_only"):
        return "single_modality"
    return "custom_subset"


def robustness_difference_in_differences(
    *,
    full_model_clean: float,
    full_model_subset: float,
    nomdrop_clean: float,
    nomdrop_subset: float,
) -> float:
    """Return ``L_NoMDrop - L_Full``; positive means Full retains more metric.

    Here ``L_v(q) = M_v(full) - M_v(q)``.  The helper is intentionally pure so
    the sign convention can be regression-tested without inference data.
    """

    return float(
        (float(nomdrop_clean) - float(nomdrop_subset))
        - (float(full_model_clean) - float(full_model_subset))
    )


def _metric_bundle(labels: np.ndarray, probabilities: np.ndarray) -> Dict[str, float]:
    labels = np.asarray(labels, dtype=np.int64)
    probs = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or probs.ndim != 2 or probs.shape[0] != labels.shape[0]:
        raise ValueError("labels/probabilities must have shapes [N] and [N,C]")
    if labels.size == 0:
        raise ValueError("cannot calculate metrics for zero rows")
    if probs.shape[1] < 2:
        raise ValueError("reviewer tasks require a two-or-more-class softmax head")
    if not np.isfinite(probs).all():
        raise ValueError("probabilities contain non-finite values")
    row_sums = probs.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0):
        raise ValueError("probability rows must have positive mass")
    probs = probs / row_sums
    predictions = probs.argmax(axis=1)
    result = {
        "accuracy": float(np.mean(predictions == labels)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1_macro": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "roc_auc": float("nan"),
        "pr_auc": float("nan"),
        "mean_true_probability": float(np.mean(probs[np.arange(len(labels)), labels])),
    }
    unique = np.unique(labels)
    try:
        if probs.shape[1] == 2 and unique.size >= 2:
            positive = probs[:, 1]
            result["roc_auc"] = float(roc_auc_score(labels, positive))
            precision, recall, _ = precision_recall_curve(labels, positive)
            result["pr_auc"] = float(sklearn_auc(recall, precision))
        elif unique.size >= 2 and unique.size == probs.shape[1]:
            result["roc_auc"] = float(
                roc_auc_score(
                    labels,
                    probs,
                    multi_class="ovr",
                    average="weighted",
                    labels=np.arange(probs.shape[1]),
                )
            )
    except ValueError:
        pass
    return result


def _json_float_list(values: np.ndarray) -> str:
    return json.dumps(
        [float(value) for value in np.asarray(values).reshape(-1)],
        separators=(",", ":"),
        allow_nan=False,
    )


def _slice_batch_rows(batch: Mapping[str, Any], positions: torch.Tensor) -> Dict[str, Any]:
    """Slice model-facing batch tensors while leaving opaque metadata untouched."""

    result = dict(batch)
    for key in ("timeseries", "input_mask"):
        value = batch.get(key)
        if isinstance(value, dict):
            result[key] = {
                modality: tensor.index_select(0, positions)
                for modality, tensor in value.items()
            }
        elif isinstance(value, torch.Tensor):
            result[key] = value.index_select(0, positions)
    labels = batch.get("labels")
    if isinstance(labels, torch.Tensor):
        result["labels"] = labels.index_select(0, positions)
    return result


def _install_availability_intervention(model: torch.nn.Module, condition: str):
    """Patch one forward while preserving each row's original availability."""

    original_forward = model.forward
    normalized = _normalize_intervention(condition)
    if normalized == "full":
        return original_forward
    modalities = [str(value) for value in getattr(model, "modalities", [])]
    active = set(_active_modalities(normalized, modalities))

    def forward_with_availability(self, batch, patch_mask_ratio: float = 0.0, **kwargs):
        del kwargs
        streams, actual_indices, availability, input_masks = self._unpack_inputs(batch)
        override = _common.availability_for_intervention(self, availability, normalized)
        kept_streams = []
        kept_indices = []
        kept_masks = []
        for stream, modality_index, input_mask in zip(streams, actual_indices, input_masks):
            modality_name = str(self.modalities[int(modality_index)])
            if modality_name in active:
                kept_streams.append(stream)
                kept_indices.append(int(modality_index))
                kept_masks.append(input_mask)
        if not kept_streams:
            raise ValueError(f"Condition {normalized!r} leaves no modality stream")
        components = self.compute_components(
            streams=kept_streams,
            actual_modality_indices=kept_indices,
            availability=override,
            input_masks=kept_masks,
            patch_mask_ratio=patch_mask_ratio,
        )
        return {"logits": self.head(components), "components": components}

    model.forward = types.MethodType(forward_with_availability, model)
    return original_forward


def _combined_checkpoint_hash(head_hashes: Mapping[int, str]) -> str:
    return _reviewer.make_run_hash(
        {"head_checkpoint_sha256": {str(seed): head_hashes[seed] for seed in sorted(head_hashes)}}
    )


def _expected_hash_map_from_environment() -> Dict[int, str]:
    raw = os.environ.get("BIOSYNERGY_EXPECTED_HEAD_CHECKPOINT_SHA256_MAP", "").strip()
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "BIOSYNERGY_EXPECTED_HEAD_CHECKPOINT_SHA256_MAP must be JSON"
        ) from exc
    if not isinstance(payload, dict):
        raise RuntimeError("Expected head-checkpoint hash map must be a JSON object")
    return {int(seed): str(digest) for seed, digest in payload.items()}


def _resolve_contract(
    cli: argparse.Namespace,
    *,
    fallback_spec: Mapping[str, Any],
    interventions: Sequence[str],
    seeds: Sequence[int],
) -> tuple[str, str]:
    run_hash = _reviewer.resolve_run_hash(cli.run_hash, fallback_spec=fallback_spec)
    if cli.protocol_file:
        document = _reviewer.load_protocol_lock_document(
            cli.protocol_file,
            require_locked=str(cli.split) == "test",
        )
        protocol = document["protocol"]
        if str(protocol.get("run_id")) != str(cli.run_id):
            raise _reviewer.ProtocolValidationError("protocol run_id differs from --run-id")
        scoped_tasks = protocol.get("scope", {}).get("datasets", {}).get(cli.dataset, [])
        if cli.task not in scoped_tasks:
            raise _reviewer.ProtocolValidationError(
                f"{cli.dataset}/{cli.task} is outside the protocol scope"
            )
        labels = protocol.get("scope", {}).get("analyses", {}).get(ANALYSIS_NAME, [])
        if cli.analysis_label not in labels:
            raise _reviewer.ProtocolValidationError(
                f"{ANALYSIS_NAME}/{cli.analysis_label} is outside the protocol matrix"
            )
        protocol_interventions = protocol.get("interventions", {})
        expected_conditions = protocol_interventions.get(
            "missing_modality_conditions",
            protocol_interventions.get("mdrop_conditions"),
        )
        if expected_conditions is not None and list(map(str, expected_conditions)) != list(interventions):
            raise _reviewer.ProtocolValidationError("missing-modality conditions differ from protocol")
        expected_policy = protocol_interventions.get(
            "missing_modality_anchor_policy",
            protocol_interventions.get("mdrop_anchor_policy"),
        )
        if expected_policy is not None and str(expected_policy) != str(cli.anchor_policy):
            raise _reviewer.ProtocolValidationError("anchor policy differs from protocol")
        expected_seeds = protocol.get("scope", {}).get("head_seeds")
        if expected_seeds is not None and [int(value) for value in expected_seeds] != list(seeds):
            raise _reviewer.ProtocolValidationError("head seeds differ from protocol")
        if cli.max_samples is not None:
            raise _reviewer.ProtocolValidationError(
                "protocol-governed jobs must not use --max-samples"
            )
        split_contract = protocol.get("splits", {})
        wanted = (
            split_contract.get("locked_evaluation")
            if str(cli.split) == "test"
            else split_contract.get("protocol_selection")
        )
        if str(wanted) != str(cli.split):
            raise _reviewer.ProtocolValidationError(
                f"protocol split expects {wanted!r}, got {cli.split!r}"
            )
        protocol_digest = str(document["protocol_hash"])
        environment_digest = os.environ.get("BIOSYNERGY_PROTOCOL_HASH", "").strip()
        if environment_digest and environment_digest != protocol_digest:
            raise _reviewer.ProtocolValidationError(
                "BIOSYNERGY_PROTOCOL_HASH differs from protocol document"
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
                "analysis": ANALYSIS_NAME,
            }
        )
    return run_hash, protocol_digest


@torch.no_grad()
def _infer_seed(
    *,
    config_path: Path,
    checkpoint_path: Path,
    seed: int,
    cli: argparse.Namespace,
    interventions: Sequence[str],
) -> tuple[Dict[str, Any], Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    task, _run_cfg, _class_cfg = _prepare_classification_task(
        config_path=config_path,
        seed=int(seed),
        device=str(cli.device),
        batch_size=cli.batch_size,
        num_workers=cli.num_workers,
        specific_task=cli.specific_task,
        num_class=cli.num_class,
    )
    _load_downstream_checkpoint(task, checkpoint_path)
    loader, resolved_split = task._resolve_eval_loader(str(cli.split))
    _common.require_sequential_loader(loader, analysis_name=ANALYSIS_NAME)
    metadata = _common.metadata_from_loader_dataset(loader.dataset)
    base_model = task.model.module if hasattr(task.model, "module") else task.model
    original_forward = base_model.forward
    logits_chunks: Dict[str, list[np.ndarray]] = {condition: [] for condition in interventions}
    labels_chunks: list[np.ndarray] = []
    index_chunks: list[np.ndarray] = []
    source_cursor = 0
    produced = 0
    complete_seen = 0

    for batch in tqdm(
        loader,
        desc=f"MDrop robustness:{cli.dataset}:{cli.task}:{cli.analysis_label}:seed{seed}:{cli.split}",
    ):
        batch = task._reshape_batch_for_model(batch)
        batch = task._apply_input_modality_drop(batch)
        batch = task._move_batch_to_device(batch)
        labels = batch["labels"]
        _streams, _indices, availability, _masks = base_model._unpack_inputs(batch)
        batch_size = int(labels.shape[0])
        source_indices = np.arange(source_cursor, source_cursor + batch_size, dtype=np.int64)
        source_cursor += batch_size
        valid = (labels >= 0) & (labels < int(task.num_class))
        complete = torch.all(availability > 0, dim=1)
        keep = torch.nonzero(valid & complete, as_tuple=False).reshape(-1)
        complete_seen += int(keep.numel())
        if keep.numel() == 0:
            continue
        if cli.max_samples is not None:
            remaining = int(cli.max_samples) - produced
            if remaining <= 0:
                break
            keep = keep[:remaining]
        selected = _slice_batch_rows(batch, keep)
        selected_labels = selected["labels"]
        selected_source = source_indices[keep.detach().cpu().numpy()]
        labels_chunks.append(selected_labels.detach().cpu().numpy().astype(np.int64))
        index_chunks.append(selected_source)

        for condition in interventions:
            _install_availability_intervention(base_model, condition)
            try:
                device_type = task.device.type if isinstance(task.device, torch.device) else "cpu"
                use_amp = bool(task.args.use_amp) and device_type == "cuda"
                with torch.autocast(
                    device_type=device_type,
                    dtype=dtype_map(task.args.torch_dtype),
                    enabled=use_amp,
                ):
                    output = task.model(selected)
                    logits = output["logits"]
            finally:
                base_model.forward = original_forward
            if logits.ndim != 2 or logits.shape[0] != keep.numel():
                raise RuntimeError(
                    f"Unexpected logits shape for {condition}: {tuple(logits.shape)}"
                )
            logits_chunks[condition].append(logits.float().cpu().numpy())
        produced += int(keep.numel())
        if cli.max_samples is not None and produced >= int(cli.max_samples):
            break

    if produced <= 0:
        raise RuntimeError("No valid complete-case anchors were produced")
    if cli.max_samples is None and source_cursor != len(metadata["subject_raw"]):
        raise RuntimeError(
            f"Loader/metadata row mismatch: loader={source_cursor}, metadata={len(metadata['subject_raw'])}"
        )
    labels_array = np.concatenate(labels_chunks, axis=0)
    sample_indices = np.concatenate(index_chunks, axis=0)
    selected_meta = _common.metadata_slice_for_positions(metadata, sample_indices)
    arrays: Dict[str, np.ndarray] = {
        "labels": labels_array,
        "sample_index": sample_indices,
        **selected_meta,
    }
    condition_outputs: Dict[str, np.ndarray] = {}
    for condition, chunks in logits_chunks.items():
        if not chunks:
            raise RuntimeError(f"No logits produced for condition={condition}")
        values = np.concatenate(chunks, axis=0)
        if values.shape[0] != produced:
            raise RuntimeError(f"Condition row mismatch for {condition}")
        condition_outputs[condition] = values
    audit = {
        "resolved_split": str(resolved_split),
        "n_dataset_rows": int(len(metadata["subject_raw"])),
        "n_complete_valid_seen": int(complete_seen),
        "n_evaluated": int(produced),
        "n_subjects": int(len(np.unique(selected_meta["subject_group"].astype(str)))),
        "complete_case_coverage": float(produced / source_cursor) if source_cursor else 0.0,
    }
    return audit, arrays, condition_outputs


def _raw_rows(
    *,
    cli: argparse.Namespace,
    seed: int,
    arrays: Mapping[str, np.ndarray],
    logits_by_condition: Mapping[str, np.ndarray],
    run_hash: str,
    protocol_hash: str,
    modalities: Sequence[str],
) -> Iterable[Dict[str, Any]]:
    labels = np.asarray(arrays["labels"], dtype=np.int64)
    for condition, logits in logits_by_condition.items():
        probabilities = torch.softmax(torch.from_numpy(logits).double(), dim=1).numpy()
        predictions = probabilities.argmax(axis=1)
        active = _active_modalities(condition, modalities)
        for index in range(len(labels)):
            sample_index = int(arrays["sample_index"][index])
            window_id = str(arrays["subject_raw"][index])
            sample_uid = _reviewer.make_run_hash(
                {
                    "dataset": cli.dataset,
                    "task": cli.task,
                    "split": cli.split,
                    "sample_index": sample_index,
                    "window_id": window_id,
                }
            )
            label = int(labels[index])
            yield {
                "schema_version": SCHEMA_VERSION,
                "run_hash": run_hash,
                "protocol_hash": protocol_hash,
                "run_id": cli.run_id,
                "analysis": ANALYSIS_NAME,
                "split": cli.split,
                "dataset": cli.dataset,
                "task": cli.task,
                "model_label": cli.analysis_label,
                "subject_id": str(arrays["subject_group"][index]),
                "session_id": str(arrays["session_group"][index]),
                "time_index": int(arrays["time_index"][index]),
                "sample_index": sample_index,
                "sample_uid": sample_uid,
                "window_id": window_id,
                "head_seed": int(seed),
                "condition": condition,
                "condition_group": _condition_group(condition),
                "active_modalities": "+".join(active),
                "label": label,
                "prediction": int(predictions[index]),
                "correct": int(predictions[index] == label),
                "true_probability": float(probabilities[index, label]),
                "positive_probability": (
                    float(probabilities[index, 1]) if probabilities.shape[1] == 2 else ""
                ),
                "logits_json": _json_float_list(logits[index]),
                "probabilities_json": _json_float_list(probabilities[index]),
            }


def _summary_rows(
    *,
    cli: argparse.Namespace,
    seed: int,
    arrays: Mapping[str, np.ndarray],
    logits_by_condition: Mapping[str, np.ndarray],
    run_hash: str,
    protocol_hash: str,
    modalities: Sequence[str],
) -> list[Dict[str, Any]]:
    labels = np.asarray(arrays["labels"], dtype=np.int64)
    subjects = np.asarray(arrays["subject_group"]).astype(str)
    rows: list[Dict[str, Any]] = []
    groups = [("__all__", np.arange(len(labels), dtype=np.int64))]
    groups.extend(
        (subject, np.flatnonzero(subjects == subject)) for subject in sorted(np.unique(subjects))
    )
    for condition, logits in logits_by_condition.items():
        probabilities = torch.softmax(torch.from_numpy(logits).double(), dim=1).numpy()
        active = "+".join(_active_modalities(condition, modalities))
        for subject, positions in groups:
            metrics = _metric_bundle(labels[positions], probabilities[positions])
            rows.append(
                {
                    "schema_version": SCHEMA_VERSION,
                    "run_hash": run_hash,
                    "protocol_hash": protocol_hash,
                    "run_id": cli.run_id,
                    "analysis": ANALYSIS_NAME,
                    "split": cli.split,
                    "dataset": cli.dataset,
                    "task": cli.task,
                    "model_label": cli.analysis_label,
                    "subject_id": subject,
                    "session_id": "__aggregate__",
                    "time_index": -1,
                    "aggregation_level": "global" if subject == "__all__" else "subject",
                    "head_seed": int(seed),
                    "condition": condition,
                    "condition_group": _condition_group(condition),
                    "active_modalities": active,
                    "n_samples": int(len(positions)),
                    **metrics,
                }
            )
    return rows


def main() -> None:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    cli = _parse_args()
    cli.specific_task = cli.specific_task or cli.task
    cli.num_class = int(cli.num_class or _common.auto_num_class(cli.dataset, cli.task))
    seeds = [int(value) for value in _parse_list(cli.seeds)]
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("--seeds must be a non-empty duplicate-free list")
    checkpoint_map_raw = _parse_checkpoint_map(cli.checkpoint_map)
    if set(checkpoint_map_raw) != set(seeds):
        raise ValueError(
            f"--checkpoint-map seeds {sorted(checkpoint_map_raw)} != requested {sorted(seeds)}"
        )
    checkpoint_map = {seed: _resolve(path) for seed, path in checkpoint_map_raw.items()}
    missing = [str(path) for path in checkpoint_map.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing downstream checkpoints: {missing}")
    interventions = [_normalize_intervention(value) for value in _parse_list(cli.interventions)]
    if interventions != list(DEFAULT_INTERVENTIONS):
        if "full" not in interventions or len(interventions) != len(set(interventions)):
            raise ValueError("--interventions must be duplicate-free and contain full")
    fallback_spec = {
        "schema_version": SCHEMA_VERSION,
        "analysis": ANALYSIS_NAME,
        "run_id": cli.run_id,
        "dataset": cli.dataset,
        "task": cli.task,
        "split": cli.split,
        "model_label": cli.analysis_label,
        "config": str(_resolve(cli.config)),
        "seeds": seeds,
        "checkpoints": {str(seed): str(checkpoint_map[seed]) for seed in seeds},
        "interventions": interventions,
        "anchor_policy": cli.anchor_policy,
        "max_samples": cli.max_samples,
    }
    run_hash, protocol_digest = _resolve_contract(
        cli,
        fallback_spec=fallback_spec,
        interventions=interventions,
        seeds=seeds,
    )
    output_dir = _resolve(cli.output_dir)
    if cli.resume and (output_dir / "_SUCCESS").is_file():
        _reviewer.validate_success_marker(output_dir, expected_run_hash=run_hash)
        print(f"[RESUME] verified complete output exists: {output_dir}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)

    config_path = _resolve(cli.config)
    config_digest = _reviewer.file_sha256(config_path)
    expected_config = os.environ.get("BIOSYNERGY_EXPECTED_CONFIG_SHA256", "").strip()
    if expected_config and config_digest != expected_config:
        raise RuntimeError(f"Config SHA256 mismatch: {config_digest} != {expected_config}")
    run_config = load_run_yaml(config_path)
    pretrain_checkpoint_raw = run_config.get("pretrain_checkpoint")
    if not pretrain_checkpoint_raw:
        raise RuntimeError(f"Generated downstream config lacks pretrain_checkpoint: {config_path}")
    pretrain_checkpoint = _resolve(str(pretrain_checkpoint_raw))
    if not pretrain_checkpoint.is_file():
        raise FileNotFoundError(f"Pretrain checkpoint is missing: {pretrain_checkpoint}")
    pretrain_checkpoint_digest = _reviewer.file_sha256(pretrain_checkpoint)
    expected_pretrain = os.environ.get("BIOSYNERGY_EXPECTED_CHECKPOINT_SHA256", "").strip()
    if expected_pretrain and pretrain_checkpoint_digest != expected_pretrain:
        raise RuntimeError(
            f"Pretrain checkpoint SHA256 mismatch: "
            f"{pretrain_checkpoint_digest} != {expected_pretrain}"
        )
    head_hashes = {seed: _reviewer.file_sha256(path) for seed, path in checkpoint_map.items()}
    expected_head_hashes = _expected_hash_map_from_environment()
    if expected_head_hashes and expected_head_hashes != head_hashes:
        raise RuntimeError(
            f"Head checkpoint SHA256 map mismatch: {head_hashes} != {expected_head_hashes}"
        )
    head_checkpoint_set_digest = _combined_checkpoint_hash(head_hashes)

    shard_paths: list[Path] = []
    summary_rows: list[Dict[str, Any]] = []
    seed_audits: Dict[str, Any] = {}
    reference_identity: np.ndarray | None = None
    modalities: Sequence[str] | None = None
    for seed in seeds:
        audit, arrays, condition_logits = _infer_seed(
            config_path=config_path,
            checkpoint_path=checkpoint_map[seed],
            seed=seed,
            cli=cli,
            interventions=interventions,
        )
        identity = np.asarray(
            [
                f"{int(index)}|{window}"
                for index, window in zip(arrays["sample_index"], arrays["subject_raw"])
            ],
            dtype=object,
        )
        if reference_identity is None:
            reference_identity = identity
        elif not np.array_equal(reference_identity, identity):
            raise RuntimeError(f"Dataset row identity changed across head seeds at seed={seed}")
        if modalities is None:
            # All final models use the same ordered modality contract.
            modalities = tuple(
                value.removesuffix("_only")
                for value in interventions
                if value.endswith("_only")
            )
        seed_path = output_dir / "parts" / f"predictions.seed{seed}.csv.gz"
        _reviewer.write_gzip_csv_atomic(
            seed_path,
            _raw_rows(
                cli=cli,
                seed=seed,
                arrays=arrays,
                logits_by_condition=condition_logits,
                run_hash=run_hash,
                protocol_hash=protocol_digest,
                modalities=modalities,
            ),
            fieldnames=RAW_FIELDS,
        )
        shard_paths.append(seed_path)
        summary_rows.extend(
            _summary_rows(
                cli=cli,
                seed=seed,
                arrays=arrays,
                logits_by_condition=condition_logits,
                run_hash=run_hash,
                protocol_hash=protocol_digest,
                modalities=modalities,
            )
        )
        seed_audits[str(seed)] = audit

    summary_path = output_dir / "condition_subject_metrics.csv.gz"
    _reviewer.write_gzip_csv_atomic(
        summary_path,
        summary_rows,
        fieldnames=SUMMARY_FIELDS,
    )
    shard_paths.append(summary_path)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "analysis": ANALYSIS_NAME,
        "run_id": cli.run_id,
        "dataset": cli.dataset,
        "task": cli.task,
        "split": cli.split,
        "model_label": cli.analysis_label,
        "config": str(config_path),
        "config_sha256": config_digest,
        "pretrain_checkpoint": str(pretrain_checkpoint),
        "checkpoint_sha256": pretrain_checkpoint_digest,
        "head_checkpoints": {str(seed): str(checkpoint_map[seed]) for seed in seeds},
        "head_checkpoint_sha256": {str(seed): head_hashes[seed] for seed in seeds},
        "head_checkpoint_set_sha256": head_checkpoint_set_digest,
        "head_seeds": seeds,
        "interventions": interventions,
        "anchor_policy": cli.anchor_policy,
        "primary_estimand": "D_robust=(M_NoMDrop(full)-M_NoMDrop(q))-(M_Full(full)-M_Full(q))",
        "positive_direction": "Full retains more metric under the subset condition",
        "bootstrap_contract": (
            "resample subject_id clusters; average the three head seeds inside each draw; "
            "recompute BA or trapezoidal PR-AUC from raw probabilities"
        ),
        "seed_audits": seed_audits,
    }
    _reviewer.write_run_metadata(
        output_dir,
        run_hash=run_hash,
        protocol_hash_value=protocol_digest,
        metadata=metadata,
    )
    _reviewer.mark_success(
        output_dir,
        run_hash=run_hash,
        shard_paths=shard_paths,
        metadata={
            "protocol_hash": protocol_digest,
            "analysis": ANALYSIS_NAME,
            "config_sha256": config_digest,
            "checkpoint_sha256": pretrain_checkpoint_digest,
            "head_checkpoint_set_sha256": head_checkpoint_set_digest,
            "head_checkpoint_sha256": metadata["head_checkpoint_sha256"],
            "head_seeds": seeds,
            "interventions": interventions,
            "n_prediction_rows": int(
                sum(audit["n_evaluated"] for audit in seed_audits.values())
                * len(interventions)
            ),
        },
    )
    print(f"[OK] wrote {output_dir}")


if __name__ == "__main__":
    main()
