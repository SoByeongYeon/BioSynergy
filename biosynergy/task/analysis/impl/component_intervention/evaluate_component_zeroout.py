#!/usr/bin/env python3
"""Evaluate downstream checkpoints with R/S/U component zero-out.

This is an inference-only diagnostic. It loads an already downstream-trained
BioSynergy classification checkpoint, replaces selected component tensors
with zeros immediately before the downstream head, and evaluates the chosen
split with the existing Classification validation loop.

Supported interventions:

  - none
  - zero_R
  - zero_S
  - zero_U_<modality>, e.g. zero_U_eeg
  - zero_U_all

The script deliberately does not intervene on fused_T/fused_C, because the
current downstream head consumes R/S/U. Fused-stream intervention requires
recomputing downstream components after the intervention and is a different,
deeper forward-path ablation.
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
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)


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
    "none",
    "zero_R",
    "zero_S",
    "zero_U_eeg",
    "zero_U_ecg",
    "zero_U_emg",
    "zero_U_all",
]


def _resolve(raw: str | Path) -> Path:
    p = Path(raw).expanduser()
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _parse_list(raw: str) -> List[str]:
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

    # Downstream matrix runs often override output_dir at orchestration time.
    # Search the shared runs tree too. Ranking must prefer the full
    # dataset-task token (e.g. hmc_sleep_stage) before the generic task token
    # (e.g. sleep_stage), otherwise an HMC sleep evaluation can accidentally
    # select a DREAMT hypopnea checkpoint whose run name also contains
    # "sleep_stage".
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
    # The global runs tree contains both FT concat-MLP checkpoints and LP
    # linear-head checkpoints for the same dataset/task/seed.  When a config is
    # task-overridden (e.g. HRC STAI config reused for NASA), the path-based
    # fallback must still prefer the requested downstream mode and variant;
    # otherwise the alphabetic order of "fine_tune" before "linear_probing"
    # can select an incompatible head.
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
        # Prefer exact best_checkpoint names over older *_best aliases.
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
        f"and global runs search. task={task_token or 'unknown'}. "
        "Pass --checkpoint for an explicit file."
    )


def _prepare_classification_task(
    config_path: Path,
    seed: int,
    device: str,
    batch_size: Optional[int],
    num_workers: Optional[int],
    specific_task: Optional[str],
    num_class: Optional[int],
) -> tuple[Classification, Dict[str, Any], Dict[str, Any]]:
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
    value = str(raw).strip()
    aliases = {
        "R": "zero_R",
        "S": "zero_S",
        "U_all": "zero_U_all",
        "all_U": "zero_U_all",
        "none": "none",
        "baseline": "none",
    }
    return aliases.get(value, value)


def _zero_components_in_place(model: torch.nn.Module, components: Dict[str, Any], intervention: str) -> Dict[str, Any]:
    intervention = _normalize_intervention(intervention)
    if intervention == "none":
        return components
    if intervention == "zero_R":
        components["R"] = torch.zeros_like(components["R"])
        return components
    if intervention == "zero_S":
        components["S"] = torch.zeros_like(components["S"])
        return components
    if intervention == "zero_U_all":
        components["U"] = [torch.zeros_like(u) for u in components.get("U", [])]
        return components
    if intervention.startswith("zero_U_"):
        modality = intervention[len("zero_U_") :]
        modalities = [str(m) for m in getattr(model, "modalities", [])]
        if modality not in modalities:
            raise ValueError(
                f"Unknown modality {modality!r} for intervention={intervention}. "
                f"Available modalities: {modalities}"
            )
        idx = modalities.index(modality)
        u_list = list(components.get("U", []))
        if idx >= len(u_list):
            raise ValueError(f"U list has no index {idx} for modality={modality}")
        u_list[idx] = torch.zeros_like(u_list[idx])
        components["U"] = u_list
        return components
    raise ValueError(
        f"Unsupported intervention={intervention!r}. Supported: {DEFAULT_INTERVENTIONS}"
    )


def _install_forward_intervention(model: torch.nn.Module, intervention: str):
    original_forward = model.forward
    intervention = _normalize_intervention(intervention)

    if intervention == "none":
        model.forward = original_forward
        return original_forward

    def forward_with_zero(self, batch, patch_mask_ratio: float = 0.0, **kwargs):
        del kwargs
        streams, actual_indices, availability, input_masks = self._unpack_inputs(batch)
        components = self.compute_components(
            streams=streams,
            actual_modality_indices=actual_indices,
            availability=availability,
            input_masks=input_masks,
            patch_mask_ratio=patch_mask_ratio,
        )
        components = _zero_components_in_place(self, components, intervention)
        return {"logits": self.head(components), "components": components}

    model.forward = types.MethodType(forward_with_zero, model)
    return original_forward


def _metrics_from_eval(eval_results: Dict[str, Any], num_class: int, class_names: Sequence[str]) -> Dict[str, Any]:
    labels = np.asarray(eval_results["labels"], dtype=np.int64)
    preds = np.asarray(eval_results["predictions"], dtype=np.int64)
    scores = eval_results.get("scores", None)
    if scores is None:
        scores = eval_results.get("probabilities", None)
    if scores is None:
        scores = eval_results.get("probs", None)
    if scores is not None:
        scores = np.asarray(scores)
    conf = confusion_matrix(labels, preds, labels=np.arange(num_class))
    support = conf.sum(axis=1)
    recall = np.divide(
        np.diag(conf),
        np.maximum(support, 1),
        out=np.zeros_like(support, dtype=np.float64),
        where=support > 0,
    )
    out = {
        "loss": float(eval_results["loss"]),
        "accuracy": float((preds == labels).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "f1_weighted": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(labels, preds)),
        "roc_auc": float(eval_results.get("roc_auc", 0.0)),
        "pr_auc": float(eval_results.get("pr_auc", 0.0)),
        "confusion_matrix": conf.astype(int).tolist(),
        "per_class_recall": {
            class_names[i]: float(recall[i]) for i in range(num_class)
        },
        "support": {
            class_names[i]: int(support[i]) for i in range(num_class)
        },
    }
    if num_class == 2 and scores is not None and len(np.unique(labels)) >= 2:
        try:
            if scores.ndim == 2 and scores.shape[1] >= 2:
                pos = scores[:, 1]
            else:
                pos = scores.reshape(-1)
            out["pr_auc"] = float(average_precision_score(labels, pos))
            if not out["roc_auc"]:
                out["roc_auc"] = float(roc_auc_score(labels, pos))
        except Exception:
            pass
    return out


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
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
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
    for raw_intervention in interventions:
        intervention = _normalize_intervention(raw_intervention)
        print(f"[EVAL] seed={seed} split={resolved_split} intervention={intervention}")
        _install_forward_intervention(base_model, intervention)
        try:
            eval_results = task.validation(loader, return_preds=True)
        finally:
            base_model.forward = original_forward
        metrics = _metrics_from_eval(eval_results, num_class=num_class, class_names=class_names)
        scalar = {
            "seed": seed,
            "split": resolved_split,
            "intervention": intervention,
            "checkpoint": str(checkpoint_path),
            **{
                k: metrics[k]
                for k in [
                    "loss",
                    "accuracy",
                    "balanced_accuracy",
                    "f1_weighted",
                    "f1_macro",
                    "cohen_kappa",
                    "roc_auc",
                    "pr_auc",
                ]
            },
        }
        scalar_rows.append(scalar)
        for class_name, recall in metrics["per_class_recall"].items():
            per_class_rows.append(
                {
                    "seed": seed,
                    "split": resolved_split,
                    "intervention": intervention,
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
    by_seed: Dict[tuple[int, str], Dict[str, Any]] = {}
    for row in rows:
        if row.get("intervention") == "none":
            by_seed[(int(row["seed"]), str(row["split"]))] = row
    for row in rows:
        base = by_seed.get((int(row["seed"]), str(row["split"])))
        for metric in ("accuracy", "balanced_accuracy", "f1_macro", "roc_auc", "pr_auc"):
            key = f"delta_full_{metric}"
            row[key] = float(row[metric]) - float(base[metric]) if base is not None else float("nan")


def write_outputs(
    scalar_rows: List[Dict[str, Any]],
    per_class_rows: List[Dict[str, Any]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    _add_delta_from_full(scalar_rows)
    scalar_csv = output_dir / "v9_component_zeroout_scalar.csv"
    per_class_csv = output_dir / "v9_component_zeroout_per_class.csv"
    json_path = output_dir / "v9_component_zeroout_results.json"

    with scalar_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "seed",
            "split",
            "intervention",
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
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scalar_rows)

    with per_class_csv.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["seed", "split", "intervention", "class_name", "recall", "support"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_class_rows)

    json_path.write_text(
        json.dumps({"scalar": scalar_rows, "per_class": per_class_rows}, indent=2),
        encoding="utf-8",
    )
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
        default="biosynergy/results/analysis/component_zeroout",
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
