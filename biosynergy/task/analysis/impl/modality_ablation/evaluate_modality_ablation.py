#!/usr/bin/env python3
"""Evaluate a downstream-trained BioSynergy checkpoint under test-time modality removal.

This is an inference-only diagnostic. It keeps the already downstream-trained model and
head fixed, then overrides the  ``availability`` mask during evaluation.
Unlike component zero-out, this probes the model's missing-modality behavior at
the fusion/decomposition level:

  - full
  - no_eeg / no_ecg / no_emg
  - eeg_only / ecg_only / emg_only

For three modalities, ``no_eeg`` is equivalent to ``ecg+emg``. The script still
reports the drop-one names because those are easier to read in a paper table.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, cohen_kappa_score, confusion_matrix, f1_score


THIS_FILE = Path(__file__).resolve()
ANALYSIS_DIR = THIS_FILE.parents[1]
CLEAR_ROOT = THIS_FILE.parents[4]
REPO_ROOT = CLEAR_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from biosynergy.runs.downstream import build_classification_config  # noqa: E402
from biosynergy.task.classification import Classification  # noqa: E402
from biosynergy.utils.config import load_yaml as load_run_yaml  # noqa: E402
from biosynergy.utils.train_utils import (  # noqa: E402
    load_checkpoint,
    load_compatible_state_dict,
    parse_config,
)


DEFAULT_INTERVENTIONS = [
    "full",
    "no_eeg",
    "no_ecg",
    "no_emg",
    "eeg_only",
    "ecg_only",
    "emg_only",
]


def _resolve(raw: str | Path) -> Path:
    path = Path(raw).expanduser()
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def _parse_list(raw: str | Sequence[str]) -> List[str]:
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [x.strip() for x in str(raw).replace(",", " ").split() if x.strip()]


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


def _class_names(num_class: int, raw: str) -> List[str]:
    names = _parse_list(raw)
    if len(names) >= num_class:
        return names[:num_class]
    if num_class == 5:
        return ["W", "N1", "N2", "N3", "REM"]
    return [str(i) for i in range(num_class)]


def _seeded_run_name(base_name: str, seed: int) -> str:
    if f"seed{seed}" in base_name:
        return base_name
    suffix = ""
    stem = base_name
    for known in ("_original_S", "_gated_S"):
        if stem.endswith(known):
            suffix = known
            stem = stem[: -len(known)]
            break
    if re.search(r"seed\d+", stem):
        stem = re.sub(r"seed\d+", f"seed{seed}", stem)
        return f"{stem}{suffix}"
    return f"{stem}_seed{seed}{suffix}"


def _find_checkpoint(
    run_cfg: Dict[str, Any],
    class_cfg: Dict[str, Any],
    seed: int,
    explicit: Optional[str],
    specific_task: Optional[str] = None,
) -> Path:
    if explicit:
        path = _resolve(explicit)
        if not path.exists():
            raise FileNotFoundError(f"Explicit checkpoint not found: {path}")
        return path

    output_dir = _resolve(str(run_cfg.get("output_dir", class_cfg.get("checkpoint_path"))))
    base_name = str(run_cfg.get("experiment_name", class_cfg.get("run_name", "")))
    run_name = _seeded_run_name(base_name, seed)

    candidates = [
        output_dir / run_name / f"{run_name}_best_checkpoint.pth",
        output_dir / f"{run_name}_best_checkpoint.pth",
        output_dir / f"{run_name}_best.pth",
    ]
    candidates.extend(sorted(output_dir.glob(f"**/*seed{seed}*best_checkpoint.pth")))
    candidates.extend(sorted(output_dir.glob(f"**/*seed{seed}*_best.pth")))

    # Recent downstream matrices may override output_dir at orchestration time.
    # Prefer the full dataset-task token (e.g. hmc_sleep_stage) before the
    # generic task token (e.g. sleep_stage), otherwise HMC sleep can match a
    # DREAMT hypopnea run name that still contains "sleep_stage".
    runs_root = CLEAR_ROOT / "outputs" / "runs"
    search_text = " ".join([str(output_dir).lower(), base_name.lower()])
    task_token = str(specific_task or class_cfg.get("specific_task") or "").lower()
    dataset_token = ""
    for candidate in ("multiphysio_hrc", "hmc_sleep", "dreamt", "hmc"):
        if candidate in search_text:
            dataset_token = candidate
            break
    dataset_task_token = f"{dataset_token}_{task_token}" if dataset_token and task_token else ""
    if dataset_task_token:
        matrix_root = runs_root / "downstream_matrix" / dataset_task_token
        candidates.extend(sorted(matrix_root.glob(f"**/*seed{seed}*best_checkpoint.pth")))
        candidates.extend(sorted(matrix_root.glob(f"**/*seed{seed}*_best.pth")))
    if base_name:
        candidates.extend(sorted(runs_root.glob(f"**/{base_name}_seed{seed}*best_checkpoint.pth")))
        candidates.extend(sorted(runs_root.glob(f"**/{base_name}_seed{seed}*_best.pth")))
    candidates.extend(sorted(runs_root.glob(f"**/*seed{seed}*best_checkpoint.pth")))

    output_dir_s = str(output_dir.resolve()).lower()
    # The shared runs tree can contain both FT concat-MLP and LP linear-head
    # checkpoints for the same dataset/task/seed.  Prefer the downstream mode
    # and ablation variant implied by the active config before falling back to
    # broad path matches, otherwise LP analyses may load incompatible FT heads.
    mode_token = ""
    if "linear_probing" in search_text:
        mode_token = "linear_probing"
    elif "fine_tune" in search_text or "finetune" in search_text:
        mode_token = "fine_tune"
    variant_token = ""
    for token in ("mlppd_patchtst_physio_pw128",):
        if token in search_text:
            variant_token = token
            break

    def _rank(path: Path) -> tuple[int, int, int, int, int, int, int, str]:
        text = str(path).lower()
        matrix_segment = f"/downstream_matrix/{dataset_task_token}/" if dataset_task_token else ""
        matrix_rank = 0 if matrix_segment and matrix_segment in text else 1
        dataset_task_rank = 0 if dataset_task_token and dataset_task_token in text else 1
        mode_rank = 0 if mode_token and mode_token in text else 1
        variant_rank = 0 if variant_token and variant_token in text else 1
        output_rank = 0 if text.startswith(output_dir_s) else 1
        task_rank = 0 if task_token and task_token in text else 1
        best_rank = 0 if "best_checkpoint" in text else 1
        return (matrix_rank, dataset_task_rank, mode_rank, variant_rank, output_rank, task_rank, best_rank, text)

    seen = set()
    for path in sorted(candidates, key=_rank):
        if path in seen:
            continue
        seen.add(path)
        if path.exists() and path.is_file():
            return path

    raise FileNotFoundError(
        f"Could not infer checkpoint for seed={seed}. Tried output_dir={output_dir} "
        f"and global runs search. Pass --checkpoint for an explicit file."
    )


def _prepare_classification_task(
    config_path: Path,
    seed: int,
    device: str,
    batch_size: Optional[int],
    num_workers: Optional[int],
    specific_task: Optional[str],
    num_class: Optional[int],
) -> Tuple[Classification, Dict[str, Any], Dict[str, Any]]:
    run_cfg = load_run_yaml(config_path)
    run_cfg = copy.deepcopy(run_cfg)
    run_cfg["seed"] = int(seed)
    if specific_task or num_class is not None:
        cls_cfg = copy.deepcopy(run_cfg.get("classification") or {})
        if specific_task:
            cls_cfg["specific_task"] = str(specific_task)
        if num_class is not None:
            cls_cfg["num_class"] = int(num_class)
        run_cfg["classification"] = cls_cfg
    run_cfg["gpu_ids"] = [int(str(device).split(":")[-1])] if str(device).startswith("cuda:") else [0]
    class_cfg = build_classification_config(run_cfg, config_path)
    class_cfg["eval_only"] = True
    class_cfg["ddp"] = False
    class_cfg["device"] = device
    class_cfg["gpu_id"] = [int(str(device).split(":")[-1])] if str(device).startswith("cuda:") else [0]
    class_cfg["local_rank"] = 0
    if batch_size is not None:
        class_cfg["batch_size"] = int(batch_size)
    if num_workers is not None:
        class_cfg["num_workers"] = int(num_workers)
    if int(class_cfg.get("num_workers", 0) or 0) == 0:
        class_cfg["persistent_workers"] = False
        class_cfg["prefetch_factor"] = None
    class_cfg["shuffle"] = False
    class_cfg["drop_last"] = False

    args = parse_config(class_cfg)
    if isinstance(args.device, str):
        args.device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    task = Classification(args=args)
    task.model.to(task.device)
    return task, run_cfg, class_cfg


def _load_downstream_checkpoint(task: Classification, checkpoint_path: Path) -> None:
    checkpoint = load_checkpoint(checkpoint_path, map_location=task.device)
    load_compatible_state_dict(task.model, checkpoint, context=str(checkpoint_path))
    task.model.to(task.device)
    task.model.eval()


def _normalize_intervention(raw: str) -> str:
    value = str(raw).strip().lower().replace("-", "_")
    aliases = {
        "none": "full",
        "baseline": "full",
        "all": "full",
        "drop_eeg": "no_eeg",
        "drop_ecg": "no_ecg",
        "drop_emg": "no_emg",
        "only_eeg": "eeg_only",
        "only_ecg": "ecg_only",
        "only_emg": "emg_only",
        "eeg": "eeg_only",
        "ecg": "ecg_only",
        "emg": "emg_only",
    }
    return aliases.get(value, value)


def _active_modalities(intervention: str, modalities: Sequence[str]) -> List[str]:
    intervention = _normalize_intervention(intervention)
    mods = [str(m).lower() for m in modalities]
    by_name = {str(m).lower(): str(m) for m in modalities}
    if intervention == "full":
        return [str(m) for m in modalities]
    if intervention.startswith("no_"):
        drop = intervention[len("no_") :].lower()
        if drop not in mods:
            raise ValueError(f"Unknown modality {drop!r}; available={list(modalities)}")
        return [str(m) for m in modalities if str(m).lower() != drop]
    if intervention.endswith("_only"):
        keep = intervention[: -len("_only")].lower()
        if keep not in mods:
            raise ValueError(f"Unknown modality {keep!r}; available={list(modalities)}")
        return [by_name[keep]]
    if "+" in intervention:
        requested = [x.strip().lower() for x in intervention.split("+") if x.strip()]
        unknown = [x for x in requested if x not in mods]
        if unknown:
            raise ValueError(f"Unknown modalities {unknown}; available={list(modalities)}")
        return [by_name[x] for x in requested]
    if "_" in intervention:
        requested = [x.strip().lower() for x in intervention.split("_") if x.strip()]
        if len(requested) > 1 and all(x in mods for x in requested):
            return [by_name[x] for x in requested]
    raise ValueError(f"Unsupported modality intervention={intervention!r}")


def _availability_for(model: torch.nn.Module, intervention: str, B: int, ref: torch.Tensor) -> torch.Tensor:
    modalities = [str(m) for m in getattr(model, "modalities", [])]
    active = set(_active_modalities(intervention, modalities))
    if not active:
        raise ValueError(f"Intervention {intervention!r} leaves no active modalities.")
    A = ref.new_zeros(B, int(getattr(model, "n_modalities", len(modalities))))
    for idx, mod in enumerate(modalities):
        if mod in active:
            A[:, idx] = 1.0
    return A


def _install_modality_ablation(model: torch.nn.Module, intervention: str):
    original_forward = model.forward
    intervention = _normalize_intervention(intervention)
    if intervention == "full":
        model.forward = original_forward
        return original_forward

    def forward_with_modality_mask(self, batch, patch_mask_ratio: float = 0.0, **kwargs):
        del kwargs
        streams, actual_indices, _availability, input_masks = self._unpack_inputs(batch)
        B = int(streams[0].shape[0])
        availability = _availability_for(self, intervention, B, streams[0])
        active = set(_active_modalities(intervention, [str(m) for m in getattr(self, "modalities", [])]))
        kept_streams = []
        kept_indices = []
        kept_input_masks = []
        for stream, mod_idx, mask in zip(streams, actual_indices, input_masks):
            mod_name = str(self.modalities[int(mod_idx)])
            if mod_name in active:
                kept_streams.append(stream)
                kept_indices.append(int(mod_idx))
                kept_input_masks.append(mask)
        if not kept_streams:
            raise ValueError(f"Intervention {intervention!r} leaves no active modality streams.")
        components = self.compute_components(
            streams=kept_streams,
            actual_modality_indices=kept_indices,
            availability=availability,
            input_masks=kept_input_masks,
            patch_mask_ratio=patch_mask_ratio,
        )
        return {"logits": self.head(components), "components": components}

    model.forward = types.MethodType(forward_with_modality_mask, model)
    return original_forward


def _metrics_from_eval(eval_results: Dict[str, Any], num_class: int, class_names: Sequence[str]) -> Dict[str, Any]:
    labels = np.asarray(eval_results["labels"], dtype=np.int64)
    preds = np.asarray(eval_results["predictions"], dtype=np.int64)
    conf = confusion_matrix(labels, preds, labels=np.arange(num_class))
    support = conf.sum(axis=1)
    recall = np.divide(
        np.diag(conf),
        np.maximum(support, 1),
        out=np.zeros_like(support, dtype=np.float64),
        where=support > 0,
    )
    return {
        "loss": float(eval_results["loss"]),
        "accuracy": float((preds == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(labels, preds)),
        "roc_auc": float(eval_results.get("roc_auc", 0.0)),
        "pr_auc": float(eval_results.get("pr_auc", 0.0)),
        "confusion_matrix": conf.astype(int).tolist(),
        "per_class_recall": {class_names[i]: float(recall[i]) for i in range(num_class)},
        "support": {class_names[i]: int(support[i]) for i in range(num_class)},
    }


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
    interventions: Sequence[str],
    class_names_raw: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    task, run_cfg, class_cfg = _prepare_classification_task(
        config_path=config_path,
        seed=seed,
        device=device,
        batch_size=batch_size,
        num_workers=num_workers,
        specific_task=specific_task,
        num_class=num_class_override,
    )
    checkpoint_path = _find_checkpoint(
        run_cfg,
        class_cfg,
        seed=seed,
        explicit=checkpoint,
        specific_task=specific_task,
    )
    print(f"[INFO] seed={seed} checkpoint={checkpoint_path}")
    _load_downstream_checkpoint(task, checkpoint_path)
    loader, resolved_split = task._resolve_eval_loader(split)
    num_class = int(task.num_class)
    class_names = _class_names(num_class, class_names_raw)
    base_model = task.model.module if hasattr(task.model, "module") else task.model

    scalar_rows: List[Dict[str, Any]] = []
    per_class_rows: List[Dict[str, Any]] = []
    original_forward = base_model.forward
    modalities = [str(m) for m in getattr(base_model, "modalities", [])]
    for raw_intervention in interventions:
        intervention = _normalize_intervention(raw_intervention)
        active = _active_modalities(intervention, modalities)
        print(f"[EVAL] seed={seed} split={resolved_split} intervention={intervention} active={active}")
        _install_modality_ablation(base_model, intervention)
        try:
            eval_results = task.validation(loader, return_preds=True)
        finally:
            base_model.forward = original_forward
        metrics = _metrics_from_eval(eval_results, num_class=num_class, class_names=class_names)
        scalar_rows.append(
            {
                "seed": seed,
                "split": resolved_split,
                "intervention": intervention,
                "active_modalities": "+".join(active),
                "checkpoint": str(checkpoint_path),
                "loss": metrics["loss"],
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "f1_weighted": metrics["f1_weighted"],
                "f1_macro": metrics["f1_macro"],
                "cohen_kappa": metrics["cohen_kappa"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
            }
        )
        for class_name, recall in metrics["per_class_recall"].items():
            per_class_rows.append(
                {
                    "seed": seed,
                    "split": resolved_split,
                    "intervention": intervention,
                    "active_modalities": "+".join(active),
                    "class_name": class_name,
                    "recall": recall,
                    "support": metrics["support"][class_name],
                }
            )
        print(
            f"[OK] {intervention}: "
            f"bal={metrics['balanced_accuracy']:.4f} "
            f"macro_f1={metrics['f1_macro']:.4f}"
        )
    return scalar_rows, per_class_rows


def _add_delta_from_full(rows: List[Dict[str, Any]]) -> None:
    by_seed: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for row in rows:
        if row.get("intervention") == "full":
            by_seed[(int(row["seed"]), str(row["split"]))] = row
    for row in rows:
        base = by_seed.get((int(row["seed"]), str(row["split"])))
        for metric in ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "pr_auc"):
            key = f"delta_full_{metric}"
            row[key] = float(row[metric]) - float(base[metric]) if base is not None else float("nan")


def write_outputs(scalar_rows: List[Dict[str, Any]], per_class_rows: List[Dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _add_delta_from_full(scalar_rows)
    scalar_csv = output_dir / "v9_modality_ablation_scalar.csv"
    per_class_csv = output_dir / "v9_modality_ablation_per_class.csv"
    json_path = output_dir / "v9_modality_ablation_results.json"

    scalar_fields = [
        "seed",
        "split",
        "intervention",
        "active_modalities",
        "checkpoint",
        "loss",
        "accuracy",
        "balanced_accuracy",
        "f1_weighted",
        "f1_macro",
        "cohen_kappa",
        "roc_auc",
        "pr_auc",
        "delta_full_accuracy",
        "delta_full_balanced_accuracy",
        "delta_full_f1_macro",
        "delta_full_roc_auc",
        "delta_full_pr_auc",
    ]
    with scalar_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=scalar_fields)
        writer.writeheader()
        writer.writerows(scalar_rows)

    with per_class_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["seed", "split", "intervention", "active_modalities", "class_name", "recall", "support"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_class_rows)

    json_path.write_text(json.dumps({"scalar": scalar_rows, "per_class": per_class_rows}, indent=2), encoding="utf-8")
    print(f"[OK] wrote {scalar_csv}")
    print(f"[OK] wrote {per_class_csv}")
    print(f"[OK] wrote {json_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        required=True,
    )
    parser.add_argument("--seeds", default="2026,2027,2028")
    parser.add_argument("--checkpoint", default=None, help="Explicit checkpoint for single-seed runs.")
    parser.add_argument(
        "--checkpoint-map",
        default=None,
        help='JSON object mapping every requested seed to an exact checkpoint path.',
    )
    parser.add_argument("--split", default="test", choices=["train", "valid", "val", "validation", "test"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--specific-task", default=None, help="Override classification.specific_task.")
    parser.add_argument("--num-class", type=int, default=None, help="Override classification.num_class.")
    parser.add_argument("--interventions", default=",".join(DEFAULT_INTERVENTIONS))
    parser.add_argument("--class-names", default="W,N1,N2,N3,REM")
    parser.add_argument(
        "--output-dir",
        default="biosynergy/results/analysis/input_modality_ablation",
    )
    return parser.parse_args()


def main() -> None:
    os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")
    cli = parse_args()
    seeds = [int(x) for x in _parse_list(cli.seeds)]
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

    all_scalar: List[Dict[str, Any]] = []
    all_per_class: List[Dict[str, Any]] = []
    for seed in seeds:
        scalar, per_class = evaluate_seed(
            config_path=_resolve(cli.config),
            seed=seed,
            checkpoint=cli.checkpoint or checkpoint_map.get(seed),
            split=str(cli.split),
            device=str(cli.device),
            batch_size=cli.batch_size,
            num_workers=cli.num_workers,
            specific_task=cli.specific_task,
            num_class_override=cli.num_class,
            interventions=_parse_list(cli.interventions),
            class_names_raw=str(cli.class_names),
        )
        all_scalar.extend(scalar)
        all_per_class.extend(per_class)

    write_outputs(all_scalar, all_per_class, _resolve(cli.output_dir))


if __name__ == "__main__":
    main()
