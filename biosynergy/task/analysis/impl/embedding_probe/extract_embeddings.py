#!/usr/bin/env python3
# ruff: noqa: E402  # Direct script execution requires path bootstrap first.
"""BioSynergy embedding helpers used by analysis scripts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from tqdm import tqdm

# Keep this computation engine directly runnable, not only importable through
# the public analysis launcher.
WORKSPACE_ROOT = Path(__file__).resolve().parents[5]
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

from biosynergy.data.loader import build_classification_loader
from biosynergy.model import BioSynergy
from biosynergy.runs.downstream import build_classification_config
from biosynergy.utils.config import load_yaml
from biosynergy.utils.paths import REPO_ROOT
from biosynergy.utils.train_utils import (
    load_checkpoint,
    load_compatible_state_dict,
    parse_config,
)


def _resolve_path(raw: Any, base: Path = REPO_ROOT) -> Path:
    path = Path(str(raw)).expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _device(raw: str) -> torch.device:
    value = str(raw).strip()
    if value.isdigit():
        return torch.device(f"cuda:{value}" if torch.cuda.is_available() else "cpu")
    if value.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; using CPU.")
        return torch.device("cpu")
    return torch.device(value)


def _set_loader_runtime(args: Any, cli: argparse.Namespace) -> None:
    args.ddp = False
    args.local_rank = 0
    args.shuffle = False
    if getattr(cli, "specific_task", None):
        args.specific_task = str(cli.specific_task)
    if getattr(cli, "num_class", None) is not None:
        args.num_class = int(cli.num_class)
    if getattr(cli, "batch_size", None) is not None:
        args.batch_size = int(cli.batch_size)
    if getattr(cli, "num_workers", None) is not None:
        args.num_workers = int(cli.num_workers)
    if int(getattr(args, "num_workers", 0) or 0) == 0:
        args.persistent_workers = False
        args.prefetch_factor = None
    args.pin_memory = bool(getattr(args, "device", torch.device("cpu")).type == "cuda")
    args.drop_last = False


def _move_bios_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = dict(batch)
    if isinstance(batch.get("timeseries"), dict):
        out["timeseries"] = {
            mod: x.float().to(device, non_blocking=True)
            for mod, x in batch["timeseries"].items()
            if torch.is_tensor(x)
        }
    if isinstance(batch.get("input_mask"), dict):
        out["input_mask"] = {
            mod: x.long().to(device, non_blocking=True)
            for mod, x in batch["input_mask"].items()
            if torch.is_tensor(x)
        }
    if torch.is_tensor(batch.get("labels")):
        out["labels"] = batch["labels"].long().to(device, non_blocking=True)
    return out


def _flatten_labels(batch: Dict[str, Any], batch_size: int) -> torch.Tensor:
    labels = batch.get("labels", None)
    if labels is None:
        return torch.full((batch_size,), -1, dtype=torch.long)
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)
    labels = labels.detach().cpu().long()
    if labels.dim() == 0:
        return labels.reshape(1).expand(batch_size)
    if labels.dim() >= 2:
        labels = labels.reshape(-1)
    if int(labels.numel()) == batch_size:
        return labels
    if int(labels.numel()) > batch_size:
        return labels[:batch_size]
    if int(labels.numel()) > 0 and batch_size % int(labels.numel()) == 0:
        return labels.repeat_interleave(batch_size // int(labels.numel()))
    out = torch.full((batch_size,), -1, dtype=torch.long)
    n = min(batch_size, int(labels.numel()))
    if n > 0:
        out[:n] = labels[:n]
    return out


def _pool_tokens(x: torch.Tensor) -> torch.Tensor:
    x = x.float()
    if x.dim() == 1:
        return x.unsqueeze(0)
    if x.dim() == 2:
        return x
    return x.flatten(start_dim=1, end_dim=-2).mean(dim=1)


def _biosynergy_features(model: torch.nn.Module, out: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    comps = out["components"]
    pooled: Dict[str, torch.Tensor] = {
        "X_R": _pool_tokens(comps["R"]),
        "X_S": _pool_tokens(comps["S"]),
        "X_fused_T": _pool_tokens(comps["fused_T"]),
        "X_fused_C": _pool_tokens(comps["fused_C"]),
    }
    u_all = comps.get("U", [])
    c_all = comps.get("C", [])
    t_all = comps.get("T_shared", [])
    state_all = comps.get("h_state", {})
    u_pooled: List[torch.Tensor] = []
    state_pooled: List[torch.Tensor] = []
    for idx, mod in enumerate(model.modalities):
        value = _pool_tokens(u_all[idx]) if idx < len(u_all) else torch.zeros_like(pooled["X_R"])
        pooled[f"X_U_{mod}"] = value
        u_pooled.append(value)
        if idx < len(c_all):
            pooled[f"X_C_{mod}"] = _pool_tokens(c_all[idx])
        if idx < len(t_all):
            pooled[f"X_T_{mod}"] = _pool_tokens(t_all[idx])
        state = state_all.get(idx) if isinstance(state_all, dict) else None
        if torch.is_tensor(state):
            state_value = _pool_tokens(state)
            pooled[f"X_statepool_{mod}"] = state_value
            state_pooled.append(state_value)
    pooled["X_R_plus_S"] = torch.cat([pooled["X_R"], pooled["X_S"]], dim=-1)
    pooled["X_R_plus_U_all"] = torch.cat([pooled["X_R"]] + u_pooled, dim=-1)
    for mod, value in zip(model.modalities, u_pooled):
        pooled[f"X_R_plus_U_{mod}"] = torch.cat([pooled["X_R"], value], dim=-1)
        pooled[f"X_S_plus_U_{mod}"] = torch.cat([pooled["X_S"], value], dim=-1)
    pooled["X_S_plus_U_all"] = torch.cat([pooled["X_S"]] + u_pooled, dim=-1)
    pooled["X_R_S_U_all"] = torch.cat([pooled["X_R"], pooled["X_S"]] + u_pooled, dim=-1)
    if state_pooled:
        pooled["X_statepool_concat"] = torch.cat(state_pooled, dim=-1)
    pooled["X_default"] = pooled["X_R_S_U_all"]
    return pooled


def _load_biosynergy_pretrained(
    model: torch.nn.Module,
    checkpoint_path: Path,
    model_name: str,
    device: torch.device,
) -> Tuple[int, int]:
    _ = model_name
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    load_compatible_state_dict(
        model,
        checkpoint,
        pretrain_transfer=True,
        context=str(checkpoint_path),
    )
    return 0, 0


def _analysis_classification_config(
    run_cfg: Dict[str, Any],
    config_path: Path,
    cli: argparse.Namespace,
) -> Dict[str, Any]:
    """Normalize either a downstream wrapper or a flat pretrain config.

    Public analysis entrypoints generate a flat pretraining YAML.  The normal
    downstream loader consumes a wrapper with ``_biosynergy_config`` instead.
    Supporting both contracts here keeps the computation scripts directly
    runnable and prevents analysis-only config drift.
    """
    if "_biosynergy_config" in run_cfg or "biosynergy_config" in run_cfg:
        cfg = build_classification_config(run_cfg, config_path)
    else:
        cfg = dict(run_cfg)
        checkpoint_root = _resolve_path(cfg.get("checkpoint_path", config_path.parent))
        run_name = str(cfg.get("run_name", ""))
        filename = str(cfg.get("custom_checkpoint_filename", run_name))
        inferred_checkpoint = checkpoint_root / run_name / f"{filename}_last.pth"
        cfg.update(
            {
                "task_name": "classification",
                "downstream_task": "classification",
                "classification_mode": "linear_probe",
                "freeze_modality_encoder": True,
                "freeze_biosynergy_module": True,
                "load_pretrained_modality_encoder": False,
                "finetune_sample_split": True,
                "token_reduce": "mean",
                "head_variant": "current",
                "classification_head_variant": "current",
                "head_hidden_dim": 0,
                "head_dropout": 0.0,
                "pretrained_model_path": str(inferred_checkpoint),
            }
        )

    if getattr(cli, "specific_task", None):
        cfg["specific_task"] = str(cli.specific_task)
    elif getattr(cli, "task", None):
        cfg["specific_task"] = str(cli.task)
    if getattr(cli, "num_class", None) is not None:
        cfg["num_class"] = int(cli.num_class)
    if getattr(cli, "checkpoint_path", None):
        cfg["pretrained_model_path"] = str(_resolve_path(cli.checkpoint_path))
    return cfg


def _save_npz(
    output: Path,
    chunks: Dict[str, List[np.ndarray]],
    meta: Dict[str, Any],
    max_samples: Optional[int],
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    for key, values in chunks.items():
        if values:
            arr = np.concatenate(values, axis=0)
            arrays[key] = arr[:max_samples] if max_samples is not None else arr
    stored_meta = dict(meta)
    stored_meta["max_samples"] = int(max_samples) if max_samples is not None else None
    stored_meta["n_samples"] = int(arrays.get("y", np.empty(0)).shape[0])
    arrays["meta_json"] = np.array(json.dumps(stored_meta, sort_keys=True))
    np.savez_compressed(output, **arrays)
    print(f"[OK] wrote {output}")


def _append_feature_chunks(
    chunks: Dict[str, List[np.ndarray]],
    features: Dict[str, torch.Tensor],
    labels: torch.Tensor,
    valid: torch.Tensor,
) -> int:
    valid_cpu = valid.detach().cpu().bool()
    if int(valid_cpu.sum().item()) == 0:
        return 0
    y_np = labels[valid_cpu].numpy().astype(np.int64, copy=False)
    chunks.setdefault("y", []).append(y_np)
    valid_dev = valid_cpu.to(next(iter(features.values())).device)
    for key, value in features.items():
        arr = value.detach()[valid_dev].float().cpu().numpy().astype(np.float32, copy=False)
        chunks.setdefault(key, []).append(arr)
    return int(y_np.shape[0])


@torch.no_grad()
def extract_biosynergy(cli: argparse.Namespace) -> None:
    config_path = _resolve_path(cli.config)
    run_cfg = load_yaml(config_path)
    pretrain_cfg_raw = run_cfg.get("_biosynergy_config") or run_cfg.get("biosynergy_config")
    if isinstance(pretrain_cfg_raw, dict):
        pretrain_cfg = pretrain_cfg_raw
    elif pretrain_cfg_raw:
        pretrain_cfg = load_yaml(_resolve_path(pretrain_cfg_raw))
    else:
        pretrain_cfg = run_cfg
    class_cfg = _analysis_classification_config(run_cfg, config_path, cli)
    device = _device(cli.device)
    args = parse_config(class_cfg)
    args.device = device
    _set_loader_runtime(args, cli)
    loader = build_classification_loader(args, split=cli.split)

    model = BioSynergy(args).to(device)
    ckpt = _resolve_path(cli.checkpoint_path or class_cfg["pretrained_model_path"])
    missing, unexpected = _load_biosynergy_pretrained(model, ckpt, str(args.model_name), device)
    print(f"[INFO] loaded BioSynergy checkpoint: {ckpt}")
    print(f"[INFO] load_state_dict missing={missing} unexpected={unexpected}")
    model.eval()

    chunks: Dict[str, List[np.ndarray]] = {}
    produced = 0
    for batch in tqdm(loader, desc=f"{cli.name}:{cli.split}"):
        batch_dev = _move_bios_batch(batch, device)
        features = _biosynergy_features(model, model(batch_dev))
        batch_size = int(next(iter(features.values())).shape[0])
        labels = _flatten_labels(batch, batch_size)
        valid = (labels >= 0) & (labels < int(getattr(args, "num_class", 10**9)))
        produced += _append_feature_chunks(chunks, features, labels, valid)
        if cli.max_samples is not None and produced >= int(cli.max_samples):
            break

    checkpoint_stat = ckpt.stat()
    _save_npz(
        _resolve_path(cli.output),
        chunks,
        {
            "cache_schema": 1,
            "name": cli.name,
            "model_type": "biosynergy",
            "model_name": str(args.model_name),
            "config": str(config_path),
            "checkpoint": str(ckpt.resolve()),
            "checkpoint_size_bytes": int(checkpoint_stat.st_size),
            "checkpoint_mtime_ns": int(checkpoint_stat.st_mtime_ns),
            "pretrain_seed": int(
                pretrain_cfg.get(
                    "random_seed",
                    pretrain_cfg.get("seed", getattr(args, "random_seed", -1)),
                )
            ),
            "task": str(cli.task or cli.specific_task or ""),
            "split": cli.split,
            "num_class": int(getattr(args, "num_class", -1)),
            "modalities": list(getattr(model, "modalities", [])),
        },
        cli.max_samples,
    )


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--name", required=True, help="Stable dataset/task/variant identifier.")
    parser.add_argument("--task", default=None)
    parser.add_argument("--specific-task", default=None)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--split", default="test", choices=["train", "valid", "val", "validation", "test"])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output", required=True)
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    extract_biosynergy(parse_args(argv))


if __name__ == "__main__":
    main()
