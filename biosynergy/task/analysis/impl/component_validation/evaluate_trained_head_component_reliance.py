#!/usr/bin/env python3
"""Trained-head component reliance analysis for BioSynergy.

This diagnostic asks a narrower question than component probes:

    Does the already trained downstream head computationally rely on
    R / S / U_m at inference time?

It keeps the downstream checkpoint fixed, treats the components as leaf
tensors immediately before the trained classification head, and computes
component-wise Grad x Activation attribution.  It also runs cheap
counterfactual component shuffles, most importantly S-shuffle, while keeping
the other components from the same sample fixed.

This is an analysis-only script.  It does not train or update any parameter.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from tqdm import tqdm

try:
    from .common import (
        DEFAULT_RESULTS_ROOT,
        ensure_dir,
        metadata_from_loader_dataset,
        metadata_slice_for_positions,
        parse_list,
        require_sequential_loader,
        write_json,
    )
except ImportError:  # Direct script execution.
    from common import (
        DEFAULT_RESULTS_ROOT,
        ensure_dir,
        metadata_from_loader_dataset,
        metadata_slice_for_positions,
        parse_list,
        require_sequential_loader,
        write_json,
    )


THIS_FILE = Path(__file__).resolve()
ANALYSIS_DIR = THIS_FILE.parents[1]
CLEAR_ROOT = THIS_FILE.parents[4]
COMPONENT_INTERVENTION_DIR = ANALYSIS_DIR / "component_intervention"
EMBEDDING_PROBE_DIR = ANALYSIS_DIR / "embedding_probe"
if str(COMPONENT_INTERVENTION_DIR) not in sys.path:
    sys.path.insert(0, str(COMPONENT_INTERVENTION_DIR))
if str(EMBEDDING_PROBE_DIR) not in sys.path:
    sys.path.insert(0, str(EMBEDDING_PROBE_DIR))

try:
    from ..component_intervention.evaluate_component_zeroout import (
        _class_names,
        _find_checkpoint,
        _load_downstream_checkpoint,
        _prepare_classification_task,
        _resolve,
    )
    from ..embedding_probe.extract_embeddings import _flatten_labels
except ImportError:  # Direct script execution.
    from evaluate_component_zeroout import (  # noqa: E402
        _class_names,
        _find_checkpoint,
        _load_downstream_checkpoint,
        _prepare_classification_task,
        _resolve,
    )
    from extract_embeddings import _flatten_labels  # noqa: E402


DEFAULT_COUNTERFACTUALS = [
    "shuffle_S",
    "shuffle_R",
    "shuffle_U_all",
]

PAIRING_COUNTERFACTUALS = [
    "pairing_shuffle_R",
    "pairing_shuffle_S",
    "pairing_shuffle_U_all",
]


def _mode_tokens(readout_mode: str) -> Tuple[str, str]:
    value = str(readout_mode).strip().lower()
    if value in {"fine_tune", "finetune", "ft"}:
        return "fine_tune", "fine_tune"
    if value in {"linear_probing", "linear_probe", "lp"}:
        return "linear_probing", "linear_probing"
    raise ValueError(f"Unsupported readout_mode={readout_mode!r}")


def _parse_checkpoint_map(raw: Optional[str]) -> Dict[int, str]:
    if not raw:
        return {}
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--checkpoint-map must be a JSON object: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("--checkpoint-map must be a JSON object keyed by seed.")
    mapping: Dict[int, str] = {}
    for seed_raw, path_raw in payload.items():
        seed = int(seed_raw)
        path = str(path_raw).strip()
        if not path:
            raise ValueError(f"--checkpoint-map has an empty path for seed={seed}.")
        if seed in mapping:
            raise ValueError(f"--checkpoint-map contains duplicate seed={seed}.")
        mapping[seed] = path
    return mapping


def _checkpoint_score(path: Path, *, mode_dir: str, mode_token: str, variant: str) -> Tuple[int, int, int, str]:
    text = str(path).lower()
    variant_key = str(variant).lower()
    return (
        0 if f"/{mode_dir}/" in text else 1,
        0 if mode_token in text else 1,
        0 if variant_key in text else 1,
        text,
    )


def _find_checkpoint_for_readout_mode(
    *,
    run_cfg: Dict[str, Any],
    class_cfg: Dict[str, Any],
    seed: int,
    explicit: Optional[str],
    specific_task: Optional[str],
    dataset: str,
    task_name: str,
    variant: str,
    readout_mode: str,
) -> Path:
    if explicit:
        return _find_checkpoint(run_cfg, class_cfg, seed=seed, explicit=explicit, specific_task=specific_task)

    mode_token, mode_dir = _mode_tokens(readout_mode)
    dataset_task = f"{dataset}_{task_name}"
    variant_key = str(variant).lower()
    expected_model = str(class_cfg.get("model_name", variant)).lower()
    variant_slug = variant_key
    runs_root = CLEAR_ROOT / "outputs" / "runs"
    candidates: List[Path] = []

    candidates.extend(
        sorted(
            (
                runs_root
                / "downstream_matrix"
                / dataset_task
                / f"biosynergy_{variant_slug}"
                / mode_dir
            ).glob(f"**/*seed{seed}*best_checkpoint.pth")
        )
    )
    candidates.extend(sorted(runs_root.glob(f"**/{dataset_task}/**/*seed{seed}*best_checkpoint.pth")))

    filtered = []
    for path in candidates:
        text = str(path).lower()
        if mode_token not in text:
            continue
        compact_text = "".join(ch for ch in text if ch.isalnum())
        compact_model = "".join(ch for ch in expected_model if ch.isalnum())
        if compact_model and compact_model not in compact_text:
            continue
        # Avoid accidentally selecting analysis-head checkpoints when the
        # requested final downstream head is the standard LP/FT head.
        if "global_gated" in text or "gated_concat" in text:
            continue
        filtered.append(path)

    seen = set()
    unique = []
    for path in sorted(filtered, key=lambda p: _checkpoint_score(p, mode_dir=mode_dir, mode_token=mode_token, variant=variant)):
        if path in seen:
            continue
        seen.add(path)
        if path.exists() and path.is_file():
            unique.append(path)

    if unique:
        return unique[0]

    fallback = _find_checkpoint(
        run_cfg,
        class_cfg,
        seed=seed,
        explicit=None,
        specific_task=specific_task,
    )
    text = str(fallback).lower()
    compact_text = "".join(ch for ch in text if ch.isalnum())
    compact_model = "".join(ch for ch in expected_model if ch.isalnum())
    required = [mode_token, dataset_task.lower()]
    if any(token not in text for token in required) or (
        compact_model and compact_model not in compact_text
    ):
        raise FileNotFoundError(
            f"Mode-aware checkpoint search failed for {dataset_task} {variant} "
            f"{readout_mode} seed={seed}; fallback did not match mode, dataset/task, "
            f"and model={expected_model!r}: {fallback}"
        )
    return fallback


def _leaf_components(
    components: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str], List[torch.Tensor]]:
    """Clone R/S/U tensors as leaf tensors for head-level gradients."""
    leaves: Dict[str, Any] = dict(components)
    names: List[str] = []
    tensors: List[torch.Tensor] = []

    r = components["R"].detach().clone().requires_grad_(True)
    s = components["S"].detach().clone().requires_grad_(True)
    leaves["R"] = r
    leaves["S"] = s
    names.extend(["R", "S"])
    tensors.extend([r, s])

    u_leaf: List[torch.Tensor] = []
    for idx, u in enumerate(list(components.get("U", []))):
        leaf = u.detach().clone().requires_grad_(True)
        u_leaf.append(leaf)
        names.append(f"U_{idx}")
        tensors.append(leaf)
    leaves["U"] = u_leaf

    # Keep masks/provenance detached.  The trained head uses availability masks
    # but should not receive gradients through them in this diagnostic.
    if "availability" in components and torch.is_tensor(components["availability"]):
        leaves["availability"] = components["availability"].detach()
    return leaves, names, tensors


def _rename_u_indices(model: torch.nn.Module, raw_names: Sequence[str]) -> List[str]:
    modalities = [str(m) for m in getattr(model, "modalities", [])]
    renamed: List[str] = []
    for name in raw_names:
        if name.startswith("U_") and name[2:].isdigit():
            idx = int(name[2:])
            mod = modalities[idx] if idx < len(modalities) else str(idx)
            renamed.append(f"U_{mod}")
        else:
            renamed.append(name)
    return renamed


def _attribution_vector(tensor: torch.Tensor, grad: Optional[torch.Tensor]) -> torch.Tensor:
    if grad is None:
        return torch.zeros(tensor.shape[0], device=tensor.device, dtype=torch.float32)
    value = (tensor.float() * grad.float()).abs()
    if value.dim() == 1:
        return value
    return value.reshape(value.shape[0], -1).sum(dim=1)


def _select_objective(
    logits: torch.Tensor,
    labels: torch.Tensor,
    target: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return per-sample objective, predictions, and selected classes."""
    preds = torch.argmax(logits, dim=-1)
    target = str(target).strip().lower()
    if target in {"pred", "predicted", "predicted_logit", "logit"}:
        selected = preds
        obj = logits.gather(1, selected.view(-1, 1)).squeeze(1)
        return obj, preds, selected
    if target in {"true", "label", "true_logit"}:
        valid = (labels >= 0) & (labels < logits.shape[1])
        selected = torch.where(valid, labels.long(), preds)
        obj = logits.gather(1, selected.view(-1, 1)).squeeze(1)
        return obj, preds, selected
    if target in {"loss", "ce", "cross_entropy"}:
        valid = (labels >= 0) & (labels < logits.shape[1])
        safe_labels = torch.where(valid, labels.long(), preds)
        obj = F.cross_entropy(logits.float(), safe_labels, reduction="none")
        return obj, preds, safe_labels
    raise ValueError(
        f"Unsupported attribution target={target!r}. Expected predicted_logit, true_logit, or loss."
    )


def _groupwise_perm(
    group_values: np.ndarray,
    *,
    generator: torch.Generator,
) -> torch.Tensor:
    groups = np.asarray(group_values).astype(str).reshape(-1)
    bsz = int(groups.shape[0])
    perm = torch.arange(bsz, dtype=torch.long)
    for group in np.unique(groups):
        idx_np = np.nonzero(groups == group)[0]
        if int(idx_np.size) <= 1:
            continue
        idx = torch.as_tensor(idx_np, dtype=torch.long)
        shuffled = idx[torch.randperm(int(idx.numel()), generator=generator)]
        if torch.equal(shuffled, idx):
            shuffled = torch.roll(shuffled, shifts=1, dims=0)
        perm[idx] = shuffled
    return perm


def _make_perm(
    labels: torch.Tensor,
    *,
    mode: str,
    seed: int,
    device: torch.device,
    subject_ids: Optional[np.ndarray] = None,
) -> torch.Tensor:
    mode = str(mode).strip().lower()
    labels_cpu = labels.detach().cpu().long().reshape(-1)
    bsz = int(labels_cpu.numel())
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    if bsz <= 1:
        return torch.arange(bsz, dtype=torch.long, device=device)
    if mode in {"global", "batch", "random", "shuffle"}:
        perm = torch.randperm(bsz, generator=gen)
        if torch.equal(perm, torch.arange(bsz)):
            perm = torch.roll(perm, shifts=1, dims=0)
        return perm.to(device=device, dtype=torch.long)
    if mode in {"same_label", "label"}:
        return _groupwise_perm(labels_cpu.numpy(), generator=gen).to(device=device, dtype=torch.long)
    if mode in {"same_subject", "subject", "subject_internal", "within_subject"}:
        if subject_ids is None:
            raise ValueError("same_subject shuffle requires subject_ids from dataset metadata.")
        if len(subject_ids) != bsz:
            raise ValueError(
                f"same_subject subject_ids length mismatch: got {len(subject_ids)}, expected {bsz}"
            )
        return _groupwise_perm(np.asarray(subject_ids), generator=gen).to(device=device, dtype=torch.long)
    raise ValueError(
        f"Unsupported shuffle mode={mode!r}. Expected global, same_label, or same_subject."
    )


def _copy_detached_components(components: Dict[str, Any]) -> Dict[str, Any]:
    copied: Dict[str, Any] = {}
    for key, value in components.items():
        if key == "U":
            copied[key] = [u.detach() if torch.is_tensor(u) else u for u in value]
        elif torch.is_tensor(value):
            copied[key] = value.detach()
        else:
            copied[key] = value
    return copied


def _shuffle_component(
    model: torch.nn.Module,
    components: Dict[str, Any],
    intervention: str,
    perm: torch.Tensor,
    *,
    random_seed: int,
) -> Dict[str, Any]:
    intervention = str(intervention).strip()
    mixed = _copy_detached_components(components)
    modalities = [str(m) for m in getattr(model, "modalities", [])]
    if intervention in {"none", "baseline"}:
        return mixed
    if intervention == "shuffle_R":
        mixed["R"] = mixed["R"][perm]
        return mixed
    if intervention == "shuffle_S":
        mixed["S"] = mixed["S"][perm]
        return mixed
    if intervention == "shuffle_U_all":
        mixed["U"] = [u[perm] for u in mixed.get("U", [])]
        return mixed
    if intervention.startswith("shuffle_U_"):
        mod = intervention[len("shuffle_U_") :]
        if mod not in modalities:
            raise ValueError(f"Unknown modality={mod!r}; available={modalities}")
        idx = modalities.index(mod)
        u_list = list(mixed.get("U", []))
        if idx >= len(u_list):
            raise ValueError(f"No U component for modality={mod!r}")
        u_list[idx] = u_list[idx][perm]
        mixed["U"] = u_list
        return mixed
    if intervention == "random_S":
        gen = torch.Generator(device="cpu")
        gen.manual_seed(int(random_seed))
        s = mixed["S"]
        noise = torch.randn(s.shape, generator=gen, dtype=torch.float32)
        noise = noise.to(device=s.device, dtype=s.dtype)
        # Match the batch-level scale of S to avoid an obviously out-of-scale
        # random counterfactual.
        s_std = s.float().reshape(s.shape[0], -1).std(dim=1).mean().clamp_min(1e-6)
        mixed["S"] = noise * s_std.to(device=s.device, dtype=s.dtype)
        return mixed
    raise ValueError(f"Unsupported counterfactual={intervention!r}")


def _replace_from_mispaired(
    model: torch.nn.Module,
    normal: Dict[str, Any],
    mispaired: Dict[str, Any],
    intervention: str,
) -> Dict[str, Any]:
    """Replace one component after breaking cross-modal token pairing."""
    name = str(intervention).removeprefix("pairing_")
    mixed = _copy_detached_components(normal)
    if name == "shuffle_R":
        mixed["R"] = mispaired["R"].detach()
        return mixed
    if name == "shuffle_S":
        mixed["S"] = mispaired["S"].detach()
        return mixed
    if name == "shuffle_U_all":
        mixed["U"] = [value.detach() for value in mispaired.get("U", [])]
        return mixed
    if name.startswith("shuffle_U_"):
        modality = name[len("shuffle_U_") :]
        modalities = [str(value) for value in getattr(model, "modalities", [])]
        if modality not in modalities:
            raise ValueError(f"Unknown modality={modality!r}; available={modalities}")
        index = modalities.index(modality)
        unique = list(mixed.get("U", []))
        unique[index] = mispaired["U"][index].detach()
        mixed["U"] = unique
        return mixed
    raise ValueError(f"Unsupported pairing counterfactual={intervention!r}")


def _pairing_anchor_index(model: torch.nn.Module, raw: str) -> int:
    modalities = [str(value) for value in getattr(model, "modalities", [])]
    value = str(raw).strip()
    if value in {"", "first"}:
        return 0
    if value.isdigit():
        index = int(value)
    elif value in modalities:
        index = modalities.index(value)
    else:
        raise ValueError(f"Unknown pairing anchor={raw!r}; modalities={modalities}")
    if not 0 <= index < len(modalities):
        raise ValueError(f"Pairing anchor index {index} is outside modalities={modalities}")
    return index


def _kl_divergence(p: torch.Tensor, q: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    p = p.clamp_min(eps)
    q = q.clamp_min(eps)
    return (p * (p.log() - q.log())).sum(dim=1)


def _safe_float(x: Any) -> float:
    try:
        value = float(x)
        if math.isfinite(value):
            return value
    except Exception:
        pass
    return float("nan")


def _summarize_component_rows(sample_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not sample_rows:
        return []
    components = sorted({row["component"] for row in sample_rows})
    out: List[Dict[str, Any]] = []
    for comp in components:
        rows = [row for row in sample_rows if row["component"] == comp]
        alpha = np.asarray([_safe_float(row["alpha"]) for row in rows], dtype=np.float64)
        raw = np.asarray([_safe_float(row["raw_attribution"]) for row in rows], dtype=np.float64)
        rank = np.asarray([_safe_float(row["rank"]) for row in rows], dtype=np.float64)
        out.append(
            {
                "component": comp,
                "n_samples": int(alpha.size),
                "mean_alpha": float(np.nanmean(alpha)),
                "median_alpha": float(np.nanmedian(alpha)),
                "std_alpha": float(np.nanstd(alpha)),
                "q25_alpha": float(np.nanquantile(alpha, 0.25)),
                "q75_alpha": float(np.nanquantile(alpha, 0.75)),
                "fraction_alpha_gt_0_05": float(np.nanmean(alpha > 0.05)),
                "fraction_alpha_gt_0_10": float(np.nanmean(alpha > 0.10)),
                "fraction_alpha_gt_0_20": float(np.nanmean(alpha > 0.20)),
                "mean_raw_attribution": float(np.nanmean(raw)),
                "median_raw_attribution": float(np.nanmedian(raw)),
                "mean_rank": float(np.nanmean(rank)),
                "rank1_fraction": float(np.nanmean(rank == 1)),
                "rank2_or_better_fraction": float(np.nanmean(rank <= 2)),
            }
        )
    return out


def _summarize_counterfactual_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not rows:
        return []
    groups = sorted(
        {
            (
                row["counterfactual"],
                row["shuffle_mode"],
                int(row["permutation_id"]),
                row.get("pairing_anchor", "none"),
            )
            for row in rows
        }
    )
    out: List[Dict[str, Any]] = []
    for counterfactual, shuffle_mode, permutation_id, pairing_anchor in groups:
        subset = [
            row
            for row in rows
            if row["counterfactual"] == counterfactual
            and row["shuffle_mode"] == shuffle_mode
            and int(row["permutation_id"]) == permutation_id
            and row.get("pairing_anchor", "none") == pairing_anchor
        ]
        if not subset:
            continue
        flip = np.asarray([int(row["pred_flip"]) for row in subset], dtype=np.float64)
        changed = np.asarray([int(row.get("permutation_changed", 1)) for row in subset], dtype=np.float64)
        kl = np.asarray([_safe_float(row["kl_full_to_counterfactual"]) for row in subset], dtype=np.float64)
        pred_logit_drop = np.asarray([_safe_float(row["pred_logit_drop"]) for row in subset], dtype=np.float64)
        true_logit_drop = np.asarray([_safe_float(row["true_logit_drop"]) for row in subset], dtype=np.float64)
        true_prob_drop = np.asarray([_safe_float(row["true_prob_drop"]) for row in subset], dtype=np.float64)
        labels = np.asarray([int(row["label"]) for row in subset], dtype=np.int64)
        baseline_pred = np.asarray([int(row["pred"]) for row in subset], dtype=np.int64)
        counterfactual_pred = np.asarray(
            [int(row["counterfactual_pred"]) for row in subset], dtype=np.int64
        )
        valid = labels >= 0
        baseline_accuracy = float(accuracy_score(labels[valid], baseline_pred[valid])) if np.any(valid) else float("nan")
        counterfactual_accuracy = (
            float(accuracy_score(labels[valid], counterfactual_pred[valid]))
            if np.any(valid)
            else float("nan")
        )
        baseline_balanced = (
            float(balanced_accuracy_score(labels[valid], baseline_pred[valid]))
            if np.any(valid)
            else float("nan")
        )
        counterfactual_balanced = (
            float(balanced_accuracy_score(labels[valid], counterfactual_pred[valid]))
            if np.any(valid)
            else float("nan")
        )
        out.append(
            {
                "counterfactual": counterfactual,
                "shuffle_mode": shuffle_mode,
                "permutation_id": int(permutation_id),
                "pairing_anchor": pairing_anchor,
                "n_samples": int(len(subset)),
                "permutation_changed_fraction": float(np.nanmean(changed)),
                "flip_rate": float(np.nanmean(flip)),
                "mean_kl_full_to_counterfactual": float(np.nanmean(kl)),
                "mean_pred_logit_drop": float(np.nanmean(pred_logit_drop)),
                "mean_true_logit_drop": float(np.nanmean(true_logit_drop)),
                "mean_true_prob_drop": float(np.nanmean(true_prob_drop)),
                "baseline_accuracy": baseline_accuracy,
                "counterfactual_accuracy": counterfactual_accuracy,
                "delta_accuracy": counterfactual_accuracy - baseline_accuracy,
                "baseline_balanced_accuracy": baseline_balanced,
                "counterfactual_balanced_accuracy": counterfactual_balanced,
                "delta_balanced_accuracy": counterfactual_balanced - baseline_balanced,
            }
        )
    return out


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    ensure_dir(path.parent)
    if fieldnames is None:
        keys: List[str] = []
        for row in rows:
            for key in row:
                if key not in keys:
                    keys.append(key)
        fieldnames = keys
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[OK] wrote {path} ({len(rows)} rows)")


def evaluate_seed(
    *,
    config_path: Path,
    seed: int,
    checkpoint: Optional[str],
    split: str,
    device: str,
    batch_size: Optional[int],
    num_workers: Optional[int],
    specific_task: Optional[str],
    num_class_override: Optional[int],
    target: str,
    counterfactuals: Sequence[str],
    shuffle_modes: Sequence[str],
    permutations: int,
    max_samples: Optional[int],
    save_per_sample: bool,
    dataset: str,
    task_name: str,
    variant: str,
    readout_mode: str,
    pairing_anchor: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    task_obj, run_cfg, class_cfg = _prepare_classification_task(
        config_path=config_path,
        seed=seed,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        specific_task=specific_task,
        num_class=num_class_override,
    )
    checkpoint_path = _find_checkpoint_for_readout_mode(
        run_cfg=run_cfg,
        class_cfg=class_cfg,
        seed=seed,
        explicit=checkpoint,
        specific_task=specific_task,
        dataset=dataset,
        task_name=task_name,
        variant=variant,
        readout_mode=readout_mode,
    )
    print(f"[INFO] seed={seed} checkpoint={checkpoint_path}")
    _load_downstream_checkpoint(task_obj, checkpoint_path)
    loader, resolved_split = task_obj._resolve_eval_loader(split)
    base_model = task_obj.model.module if hasattr(task_obj.model, "module") else task_obj.model
    base_model.eval()
    num_class = int(task_obj.num_class)
    class_names = _class_names(num_class, "")
    shuffle_modes_l = [str(m).strip().lower() for m in shuffle_modes]
    pairing_requested = any(str(value).startswith("pairing_") for value in counterfactuals)
    anchor_index = _pairing_anchor_index(base_model, pairing_anchor) if pairing_requested else 0
    modalities = [str(value) for value in getattr(base_model, "modalities", [])]
    anchor_name = modalities[anchor_index] if pairing_requested else "none"
    needs_subject_shuffle = any(
        mode in {"same_subject", "subject", "subject_internal", "within_subject"}
        for mode in shuffle_modes_l
    )
    dataset_meta = None
    if needs_subject_shuffle:
        require_sequential_loader(loader, analysis_name="trained_head_component_reliance:same_subject")
        dataset_meta = metadata_from_loader_dataset(loader.dataset)

    sample_rows: List[Dict[str, Any]] = []
    counter_rows: List[Dict[str, Any]] = []
    total_seen = 0
    cursor = 0
    n_correct = 0
    n_valid = 0

    for batch_idx, batch in enumerate(tqdm(loader, desc=f"seed={seed} reliance", file=sys.stderr)):
        batch = task_obj._reshape_batch_for_model(batch)
        batch = task_obj._apply_input_modality_drop(batch)
        batch_dev = task_obj._move_batch_to_device(batch)

        with torch.no_grad():
            streams, actual_indices, availability, input_masks = base_model._unpack_inputs(batch_dev)
            components = base_model.compute_components(
                streams=streams,
                actual_modality_indices=actual_indices,
                availability=availability,
                input_masks=input_masks,
                patch_mask_ratio=0.0,
            )

        bsz = int(components["R"].shape[0])
        batch_positions = np.arange(cursor, cursor + bsz, dtype=np.int64)
        labels = _flatten_labels(batch_dev, bsz).to(device=components["R"].device)
        if max_samples is not None:
            remaining = int(max_samples) - total_seen
            if remaining <= 0:
                break
            if bsz > remaining:
                # Keep the last partial batch simple by slicing component tensors.
                labels = labels[:remaining]
                for key in ("R", "S", "fused_T", "fused_C", "availability"):
                    if key in components and torch.is_tensor(components[key]):
                        components[key] = components[key][:remaining]
                if "U" in components:
                    components["U"] = [u[:remaining] for u in components["U"]]
                bsz = remaining
                batch_positions = batch_positions[:remaining]

        batch_subject_ids = None
        if dataset_meta is not None:
            meta = metadata_slice_for_positions(dataset_meta, batch_positions)
            batch_subject_ids = np.asarray(meta["subject_id"])

        leaves, raw_names, tensors = _leaf_components(components)
        comp_names = _rename_u_indices(base_model, raw_names)
        logits = base_model.head(leaves)
        probs = torch.softmax(logits.float(), dim=-1)
        objective, preds, selected = _select_objective(logits, labels, target)
        grads = torch.autograd.grad(
            objective.float().sum(),
            tensors,
            retain_graph=False,
            allow_unused=True,
        )
        raw_attr = torch.stack(
            [_attribution_vector(tensor, grad) for tensor, grad in zip(tensors, grads)],
            dim=1,
        )
        denom = raw_attr.sum(dim=1, keepdim=True).clamp_min(1e-12)
        alpha = raw_attr / denom
        ranks = torch.argsort(torch.argsort(-alpha, dim=1), dim=1) + 1

        valid = (labels >= 0) & (labels < num_class)
        n_valid += int(valid.sum().item())
        n_correct += int(((preds == labels) & valid).sum().item())

        if save_per_sample:
            for local_i in range(bsz):
                global_i = total_seen + local_i
                for comp_j, comp in enumerate(comp_names):
                    row = {
                        "dataset": dataset,
                        "task": task_name,
                        "dataset_task": f"{dataset}_{task_name}",
                        "variant": variant,
                        "readout_mode": readout_mode,
                        "seed": seed,
                        "split": resolved_split,
                        "target": target,
                        "sample_index": global_i,
                        "label": int(labels[local_i].detach().cpu().item()),
                        "pred": int(preds[local_i].detach().cpu().item()),
                        "selected_class": int(selected[local_i].detach().cpu().item()),
                        "component": comp,
                        "raw_attribution": float(raw_attr[local_i, comp_j].detach().cpu().item()),
                        "alpha": float(alpha[local_i, comp_j].detach().cpu().item()),
                        "rank": int(ranks[local_i, comp_j].detach().cpu().item()),
                    }
                    sample_rows.append(row)
        else:
            # Summary-only mode still keeps a compact component row per sample
            # in memory so aggregation remains exact.
            for local_i in range(bsz):
                for comp_j, comp in enumerate(comp_names):
                    sample_rows.append(
                        {
                            "component": comp,
                            "raw_attribution": float(raw_attr[local_i, comp_j].detach().cpu().item()),
                            "alpha": float(alpha[local_i, comp_j].detach().cpu().item()),
                            "rank": int(ranks[local_i, comp_j].detach().cpu().item()),
                        }
                    )

        full_pred = preds.detach()
        full_probs = probs.detach()
        full_logits = logits.detach()
        true_idx = torch.where(valid, labels.long(), full_pred)
        full_pred_logit = full_logits.gather(1, full_pred.view(-1, 1)).squeeze(1)
        full_true_logit = full_logits.gather(1, true_idx.view(-1, 1)).squeeze(1)
        full_true_prob = full_probs.gather(1, true_idx.view(-1, 1)).squeeze(1)

        if counterfactuals:
            with torch.no_grad():
                for mode in shuffle_modes_l:
                    for permutation_id in range(int(permutations)):
                        perm_seed = (
                            int(seed) * 1_000_000
                            + int(batch_idx) * 10_000
                            + int(permutation_id) * 101
                            + sum(ord(ch) for ch in str(mode))
                        )
                        perm = _make_perm(
                            labels,
                            mode=mode,
                            seed=perm_seed,
                            device=full_logits.device,
                            subject_ids=batch_subject_ids,
                        )
                        perm_changed = (perm != torch.arange(bsz, device=perm.device)).float()
                        mispaired_components = None
                        pairing_changed = torch.zeros(bsz, device=full_logits.device)
                        if pairing_requested:
                            token_perms: List[Optional[torch.Tensor]] = []
                            for local_index, modality_index in enumerate(actual_indices):
                                if int(modality_index) == int(anchor_index):
                                    token_perms.append(None)
                                    continue
                                token_perm = _make_perm(
                                    labels,
                                    mode=mode,
                                    seed=perm_seed + (local_index + 1) * 7919,
                                    device=full_logits.device,
                                    subject_ids=batch_subject_ids,
                                )
                                token_perms.append(token_perm)
                                pairing_changed = torch.maximum(
                                    pairing_changed,
                                    (token_perm != torch.arange(bsz, device=token_perm.device)).float(),
                                )
                            sliced_streams = [value[:bsz] for value in streams]
                            sliced_masks = [
                                value[:bsz] if torch.is_tensor(value) else value
                                for value in input_masks
                            ]
                            mispaired_components = base_model.compute_components(
                                streams=sliced_streams,
                                actual_modality_indices=actual_indices,
                                availability=availability[:bsz],
                                input_masks=sliced_masks,
                                patch_mask_ratio=0.0,
                                token_shuffle_perms=token_perms,
                            )
                        for intervention in counterfactuals:
                            is_pairing = str(intervention).startswith("pairing_")
                            if is_pairing:
                                if mispaired_components is None:
                                    raise RuntimeError("Pairing components were not computed.")
                                mixed = _replace_from_mispaired(
                                    base_model,
                                    components,
                                    mispaired_components,
                                    intervention,
                                )
                            else:
                                mixed = _shuffle_component(
                                    base_model,
                                    components,
                                    intervention,
                                    perm,
                                    random_seed=perm_seed + sum(ord(ch) for ch in str(intervention)),
                                )
                            if is_pairing:
                                changed_mask = pairing_changed
                            elif str(intervention) == "random_S":
                                changed_mask = torch.ones_like(perm_changed)
                            elif str(intervention) in {"none", "baseline"}:
                                changed_mask = torch.zeros_like(perm_changed)
                            else:
                                changed_mask = perm_changed
                            cf_logits = base_model.head(mixed)
                            cf_probs = torch.softmax(cf_logits.float(), dim=-1)
                            cf_pred = torch.argmax(cf_logits, dim=-1)
                            cf_pred_logit = cf_logits.gather(1, full_pred.view(-1, 1)).squeeze(1)
                            cf_true_logit = cf_logits.gather(1, true_idx.view(-1, 1)).squeeze(1)
                            cf_true_prob = cf_probs.gather(1, true_idx.view(-1, 1)).squeeze(1)
                            kl = _kl_divergence(full_probs, cf_probs)
                            for local_i in range(bsz):
                                counter_rows.append(
                                    {
                                        "dataset": dataset,
                                        "task": task_name,
                                        "dataset_task": f"{dataset}_{task_name}",
                                        "variant": variant,
                                        "readout_mode": readout_mode,
                                        "seed": seed,
                                        "split": resolved_split,
                                        "sample_index": total_seen + local_i,
                                        "label": int(labels[local_i].detach().cpu().item()),
                                        "pred": int(full_pred[local_i].detach().cpu().item()),
                                        "counterfactual_pred": int(cf_pred[local_i].detach().cpu().item()),
                                        "counterfactual": intervention,
                                        "shuffle_mode": mode,
                                        "permutation_id": int(permutation_id),
                                        "pairing_anchor": (
                                            anchor_name
                                            if str(intervention).startswith("pairing_")
                                            else "none"
                                        ),
                                        "permutation_changed": int(changed_mask[local_i].item() > 0.5),
                                        "pred_flip": int(cf_pred[local_i].item() != full_pred[local_i].item()),
                                        "kl_full_to_counterfactual": float(kl[local_i].detach().cpu().item()),
                                        "pred_logit_drop": float(
                                            (full_pred_logit[local_i] - cf_pred_logit[local_i]).detach().cpu().item()
                                        ),
                                        "true_logit_drop": float(
                                            (full_true_logit[local_i] - cf_true_logit[local_i]).detach().cpu().item()
                                        ),
                                        "true_prob_drop": float(
                                            (full_true_prob[local_i] - cf_true_prob[local_i]).detach().cpu().item()
                                        ),
                                    }
                                )

        total_seen += bsz
        cursor += int(batch_positions.shape[0])
        if max_samples is not None and total_seen >= int(max_samples):
            break

    component_summary = _summarize_component_rows(sample_rows)
    for row in component_summary:
        row.update(
            {
                "dataset": dataset,
                "task": task_name,
                "dataset_task": f"{dataset}_{task_name}",
                "variant": variant,
                "readout_mode": readout_mode,
                "seed": seed,
                "split": resolved_split,
                "target": target,
                "checkpoint": str(checkpoint_path),
                "head_variant": str(getattr(base_model.head, "variant", "")),
                "accuracy": float(n_correct / max(n_valid, 1)),
            }
        )

    counter_summary = _summarize_counterfactual_rows(counter_rows)
    for row in counter_summary:
        row.update(
            {
                "dataset": dataset,
                "task": task_name,
                "dataset_task": f"{dataset}_{task_name}",
                "variant": variant,
                "readout_mode": readout_mode,
                "seed": seed,
                "split": resolved_split,
                "checkpoint": str(checkpoint_path),
                "head_variant": str(getattr(base_model.head, "variant", "")),
            }
        )

    meta = {
        "dataset": dataset,
        "task": task_name,
        "variant": variant,
        "readout_mode": readout_mode,
        "seed": seed,
        "split": resolved_split,
        "target": target,
        "checkpoint": str(checkpoint_path),
        "head_variant": str(getattr(base_model.head, "variant", "")),
        "num_class": num_class,
        "class_names": class_names,
        "n_samples": int(total_seen),
        "n_valid": int(n_valid),
        "accuracy": float(n_correct / max(n_valid, 1)),
        "counterfactuals": list(counterfactuals),
        "shuffle_modes": list(shuffle_modes),
        "same_subject_shuffle": bool(needs_subject_shuffle),
        "shuffle_scope": "batch_local",
        "shuffle_scope_note": (
            "Counterfactual permutations are generated within each evaluation batch; "
            "changed_fraction reports singleton/unmoved rows and results can depend on "
            "batch size and order."
        ),
        "pairing_anchor": anchor_name,
        "pairing_counterfactuals": [
            value for value in counterfactuals if str(value).startswith("pairing_")
        ],
        "permutations": int(permutations),
        "method": (
            "Grad x Activation over trained downstream head leaf components, component shuffles, "
            "and optional component replacement after cross-modal token mispairing."
        ),
    }
    return component_summary, sample_rows, counter_summary, {"meta": meta, "counterfactual_rows": counter_rows}


def write_outputs(
    *,
    output_dir: Path,
    component_summary: List[Dict[str, Any]],
    sample_rows: List[Dict[str, Any]],
    counter_summary: List[Dict[str, Any]],
    counter_rows: List[Dict[str, Any]],
    meta: Dict[str, Any],
    save_per_sample: bool,
) -> None:
    ensure_dir(output_dir)
    component_fields = [
        "dataset",
        "task",
        "dataset_task",
        "variant",
        "readout_mode",
        "seed",
        "split",
        "target",
        "component",
        "n_samples",
        "mean_alpha",
        "median_alpha",
        "std_alpha",
        "q25_alpha",
        "q75_alpha",
        "fraction_alpha_gt_0_05",
        "fraction_alpha_gt_0_10",
        "fraction_alpha_gt_0_20",
        "mean_raw_attribution",
        "median_raw_attribution",
        "mean_rank",
        "rank1_fraction",
        "rank2_or_better_fraction",
        "accuracy",
        "head_variant",
        "checkpoint",
    ]
    counter_fields = [
        "dataset",
        "task",
        "dataset_task",
        "variant",
        "readout_mode",
        "seed",
        "split",
        "counterfactual",
        "shuffle_mode",
        "permutation_id",
        "pairing_anchor",
        "n_samples",
        "permutation_changed_fraction",
        "flip_rate",
        "mean_kl_full_to_counterfactual",
        "mean_pred_logit_drop",
        "mean_true_logit_drop",
        "mean_true_prob_drop",
        "baseline_accuracy",
        "counterfactual_accuracy",
        "delta_accuracy",
        "baseline_balanced_accuracy",
        "counterfactual_balanced_accuracy",
        "delta_balanced_accuracy",
        "head_variant",
        "checkpoint",
    ]
    _write_csv(output_dir / "trained_head_component_attribution_summary.csv", component_summary, component_fields)
    _write_csv(output_dir / "trained_head_component_counterfactual_summary.csv", counter_summary, counter_fields)
    if save_per_sample:
        _write_csv(output_dir / "trained_head_component_attribution_per_sample.csv", sample_rows)
        _write_csv(output_dir / "trained_head_component_counterfactual_per_sample.csv", counter_rows)
    write_json(output_dir / "trained_head_component_reliance_meta.json", meta)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--variant", default="mlppd_patchtst_physio_pw128")
    parser.add_argument("--readout-mode", default="linear_probing", choices=["fine_tune", "linear_probing", "linear_probe"])
    parser.add_argument("--seeds", default="2027")
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint for a single seed.")
    parser.add_argument(
        "--checkpoint-map",
        default=None,
        help='JSON object mapping every requested seed to an exact checkpoint path.',
    )
    parser.add_argument("--split", default="test", choices=["train", "valid", "val", "validation", "test"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--specific-task", default=None)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--target", default="predicted_logit", choices=["predicted_logit", "true_logit", "loss"])
    parser.add_argument("--counterfactuals", default=",".join(DEFAULT_COUNTERFACTUALS))
    parser.add_argument(
        "--pairing-anchor",
        default="first",
        help=(
            "Modality kept fixed for pairing_* counterfactuals: first, a modality name, "
            "or a modality index."
        ),
    )
    parser.add_argument("--shuffle-modes", default="global,same_label,same_subject")
    parser.add_argument("--permutations", type=int, default=3)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--save-per-sample", action="store_true")
    parser.add_argument("--no-save-per-sample", dest="save_per_sample", action="store_false")
    parser.set_defaults(save_per_sample=True)
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_RESULTS_ROOT / "trained_head_component_reliance" / "dreamt_hypopnea" / "mlppd_patchtst_physio_pw128"),
    )
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    cli = parse_args()
    seeds = [int(x) for x in parse_list(cli.seeds)]
    checkpoint_map = _parse_checkpoint_map(cli.checkpoint_map)
    if cli.checkpoint and checkpoint_map:
        raise ValueError("Use either --checkpoint or --checkpoint-map, not both.")
    if cli.checkpoint and len(seeds) != 1:
        raise ValueError("--checkpoint is only supported with a single seed.")
    missing_checkpoint_seeds = [seed for seed in seeds if checkpoint_map and seed not in checkpoint_map]
    if missing_checkpoint_seeds:
        raise ValueError(
            "--checkpoint-map lacks requested seeds: "
            + ", ".join(str(seed) for seed in missing_checkpoint_seeds)
        )

    all_component_summary: List[Dict[str, Any]] = []
    all_sample_rows: List[Dict[str, Any]] = []
    all_counter_summary: List[Dict[str, Any]] = []
    all_counter_rows: List[Dict[str, Any]] = []
    meta_payload: Dict[str, Any] = {"runs": []}
    for seed in seeds:
        component_summary, sample_rows, counter_summary, payload = evaluate_seed(
            config_path=_resolve(cli.config),
            seed=seed,
            checkpoint=cli.checkpoint or checkpoint_map.get(seed),
            split=str(cli.split),
            device=str(cli.device),
            batch_size=cli.batch_size,
            num_workers=cli.num_workers,
            specific_task=cli.specific_task or cli.task,
            num_class_override=cli.num_class,
            target=str(cli.target),
            counterfactuals=parse_list(cli.counterfactuals),
            shuffle_modes=parse_list(cli.shuffle_modes),
            permutations=int(cli.permutations),
            max_samples=cli.max_samples,
            save_per_sample=bool(cli.save_per_sample),
            dataset=str(cli.dataset),
            task_name=str(cli.task),
            variant=str(cli.variant),
            readout_mode=str(cli.readout_mode).replace("linear_probe", "linear_probing"),
            pairing_anchor=str(cli.pairing_anchor),
        )
        all_component_summary.extend(component_summary)
        all_sample_rows.extend(sample_rows)
        all_counter_summary.extend(counter_summary)
        all_counter_rows.extend(payload["counterfactual_rows"])
        meta_payload["runs"].append(payload["meta"])

    write_outputs(
        output_dir=_resolve(cli.output_dir),
        component_summary=all_component_summary,
        sample_rows=all_sample_rows,
        counter_summary=all_counter_summary,
        counter_rows=all_counter_rows,
        meta=meta_payload,
        save_per_sample=bool(cli.save_per_sample),
    )


if __name__ == "__main__":
    main()
