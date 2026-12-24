#!/usr/bin/env python3
# ruff: noqa: E402  # Direct script execution requires path bootstrap first.
"""Run biosynergy downstream LP/FT from a YAML config."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


import argparse
import os
from datetime import timedelta
from typing import Any, Dict

import torch
import torch.distributed as dist

from biosynergy.task.classification import Classification
from biosynergy.utils.config import (
    build_downstream_config,
    build_pretrain_config,
    load_yaml,
    parse_gpu_ids,
)
from biosynergy.utils.paths import CLEAR_ROOT, DATA_ROOT, REPO_ROOT
from biosynergy.utils.train_utils import (
    control_randomness,
    make_dir_if_not_exists,
    parse_config,
)


def _resolve(raw: Any, base: Path = REPO_ROOT) -> Path:
    p = Path(str(raw)).expanduser()
    if p.is_absolute():
        return p
    return (base / p).resolve()


def _normalize_gpu_ids(raw: Any) -> list[int]:
    ids = parse_gpu_ids(raw)
    return ids if ids else [0]


def _get(cfg: Dict[str, Any], dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _normalize_mode(raw: Any) -> str:
    mode = str(raw or "linear_probe").strip().lower()
    if "linear_prob" in mode:
        return "linear_probe"
    if mode in {"ft", "finetune", "fine-tune", "fine_tuning"}:
        return "fine_tune"
    return mode


def _metric_name(raw: Any) -> str:
    metric = str(raw or "balanced_accuracy").strip().lower()
    aliases = {
        "auroc": "roc_auc",
        "auc": "roc_auc",
        "auprc": "pr_auc",
        "macro_f1": "f1_macro",
        "weighted_f1": "f1_weighted",
        "balanced_acc": "balanced_accuracy",
    }
    return aliases.get(metric, metric)


def build_classification_config(run_cfg: Dict[str, Any], run_cfg_path: Path) -> Dict[str, Any]:
    """Translate a compact downstream runtime config into Classification args."""

    bios_cfg = dict(run_cfg.get("_biosynergy_config") or load_yaml(_resolve(run_cfg["biosynergy_config"])))
    cls = run_cfg.get("classification") or {}
    train = run_cfg.get("train") or {}
    dl = run_cfg.get("dataloader_overrides") or {}

    mode = _normalize_mode(cls.get("mode"))
    num_class = int(cls.get("num_class", 2))
    seed = int(run_cfg.get("seed", 13))
    gpu_ids = _normalize_gpu_ids(run_cfg.get("gpu_ids", run_cfg.get("device", None)))
    experiment_name = str(run_cfg.get("experiment_name", run_cfg_path.stem))
    output_dir = _resolve(run_cfg.get("output_dir", CLEAR_ROOT / "outputs" / "runs" / experiment_name))
    output_dir.mkdir(parents=True, exist_ok=True)
    results_root = _resolve(run_cfg.get("results_dir", CLEAR_ROOT / "results" / "evaluation"))
    results_group = str(run_cfg.get("results_group_name", experiment_name))
    data_dir = _resolve(run_cfg.get("data_dir") or bios_cfg.get("data_dir") or DATA_ROOT)

    cfg = dict(bios_cfg)
    cfg.update(
        {
            "random_seed": seed,
            "seed": seed,
            "baseline": str(run_cfg.get("baseline", "biosynergy")),
            "run_name": experiment_name,
            "notes": f"biosynergy downstream generated from {run_cfg_path}",
            "task_name": "classification",
            "model_name": bios_cfg.get("model_name", "BioSynergy"),
            "use_wandb": bool(run_cfg.get("use_wandb", bios_cfg.get("use_wandb", False))),
            "num_class": num_class,
            "specific_task": cls.get("specific_task"),
            "pretrained_model_path": str(_resolve(run_cfg["pretrain_checkpoint"])),
            "classification_mode": mode,
            "downstream_task": "classification",
            "load_pretrained_modality_encoder": False,
            "finetune_sample_split": bool(cls.get("finetune_sample_split", True)),
            "freeze_modality_encoder": bool(_get(run_cfg, "encoder.freeze", mode == "linear_probe")),
            "freeze_biosynergy_module": mode == "linear_probe",
            "token_reduce": "mean",
            "head_hidden_dim": int(cls.get("head_hidden_dim", 0 if mode == "linear_probe" else 256)),
            "head_dropout": float(cls.get("head_dropout", 0.1)),
            "head_variant": cls.get("head_variant") or cls.get("classification_head_variant") or "current",
            "classification_head_variant": cls.get("classification_head_variant") or cls.get("head_variant") or "current",
            "fused_head_mode": bool(cls.get("fused_head_mode", False)),
            "label_smoothing": float(train.get("label_smoothing", 0.0)),
            "use_class_weights": bool(train.get("use_class_weights", False)),
            "checkpoint_path": str(output_dir),
            "custom_checkpoint_filename": experiment_name,
            "skip_validation": False,
            "best_metric_name": _metric_name(
                train.get("selection_metric", train.get("best_metric_name"))
            ),
            "optimizer_name": "AdamW",
            "init_lr": float(train.get("lr", 1.0e-4)),
            "min_lr": float(train.get("min_lr", 1.0e-6)),
            "weight_decay": float(train.get("weight_decay", 0.01)),
            "max_norm": float(train.get("grad_clip_norm", 5.0)),
            "lr_scheduler_type": "linearwarmupcosinelr",
            "warmup_lr": min(float(train.get("lr", 1.0e-4)), 1.0e-6),
            "warmup_steps": int(train.get("warmup_steps", 100)),
            "max_epoch": int(train.get("max_epochs", 100)),
            "max_opt_steps": int(train.get("max_opt_steps", bios_cfg.get("max_opt_steps", 20000))),
            "early_stopping_patience": int(train.get("patience", 0)),
            "log_interval": int(train.get("log_interval", 50)),
            "checkpoint_interval": int(train.get("checkpoint_interval", 1000)),
            "lr_decay_rate": float(train.get("lr_decay_rate", 1.0)),
            "debug": bool(train.get("debug", False)),
            "use_amp": bool(bios_cfg.get("use_amp", True)),
            "torch_dtype": bios_cfg.get("torch_dtype", "bfloat16"),
            "data_dir": str(data_dir),
            "biosignal_datasets": run_cfg.get("biosignal_datasets"),
            "dataset_names": run_cfg.get("dataset_names"),
            "ddp": len(gpu_ids) > 1,
            "device": ",".join(str(x) for x in gpu_ids) if len(gpu_ids) > 1 else str(gpu_ids[0]),
            "gpu_id": gpu_ids,
            "local_rank": 0,
            "master_port": int(run_cfg.get("master_port", 29504)),
            "results_group_name": str((results_root / results_group).resolve()),
        }
    )

    for key, value in dl.items():
        if value is not None:
            cfg[key] = value

    return cfg


def run_classification_config(
    config_or_path: str | Path | Dict[str, Any],
    gpu_ids: list[int] | None = None,
    ddp: bool | None = None,
    nccl_timeout: int = 10800,
) -> None:
    if isinstance(config_or_path, dict):
        config = dict(config_or_path)
    else:
        config_path = _resolve(config_or_path)
        config = load_yaml(config_path)

    checkpoint_path = _resolve(config.get("checkpoint_path", CLEAR_ROOT / "outputs" / "runs" / "downstream"))
    config["checkpoint_path"] = str(checkpoint_path)
    args = parse_config(config)
    args.gpu_id = _normalize_gpu_ids(gpu_ids if gpu_ids is not None else getattr(args, "device", None))
    args.ddp = (len(args.gpu_id) > 1) if ddp is None else bool(ddp)
    args.local_rank = 0
    control_randomness(int(getattr(args, "seed", getattr(args, "random_seed", 42))))

    if args.ddp:
        if "LOCAL_RANK" not in os.environ:
            raise RuntimeError("DDP is enabled but LOCAL_RANK is not set. Launch with torchrun.")
        if nccl_timeout > 0:
            os.environ["TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC"] = str(nccl_timeout)
        master_port = getattr(args, "master_port", None)
        if master_port is not None and "MASTER_PORT" not in os.environ:
            os.environ["MASTER_PORT"] = str(master_port)
        local_rank = int(os.environ["LOCAL_RANK"])
        actual_gpu_id = args.gpu_id[local_rank] if local_rank < len(args.gpu_id) else local_rank
        torch.cuda.set_device(actual_gpu_id)
        dist.init_process_group(
            backend="nccl",
            timeout=timedelta(seconds=int(nccl_timeout)),
        )
        args.local_rank = local_rank
        args.device = torch.device(f"cuda:{actual_gpu_id}")
    else:
        actual_gpu_id = int(args.gpu_id[0])
        args.device = torch.device(f"cuda:{actual_gpu_id}" if torch.cuda.is_available() else "cpu")

    make_dir_if_not_exists(str(checkpoint_path))
    task_obj = Classification(args=args)
    if (not args.ddp) or args.local_rank == 0:
        task_obj.setup_logger(notes=getattr(args, "notes", "biosynergy downstream"))
    task_obj.train()
    if (not args.ddp) or args.local_rank == 0:
        task_obj.end_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--mode", choices=["linear_probing", "fine_tune"], default="linear_probing")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--pretrain-seed", type=int, default=None)
    parser.add_argument("--master-port", type=int, default=48500)
    parser.add_argument("--gpu-id", default=None, help="Comma-separated GPU ids.")
    parser.add_argument("--ddp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--nccl-timeout", type=int, default=10800)
    args = parser.parse_args()

    public_cfg = load_yaml(args.config)
    gpu_value = _normalize_gpu_ids(args.gpu_id or public_cfg.get("runtime", {}).get("gpu_ids", [0]))
    pretrain_seed = int(args.pretrain_seed or public_cfg.get("runtime", {}).get("pretrain_seed", 2026))
    pretrain_cfg = build_pretrain_config(
        public_cfg,
        dataset=args.dataset,
        seed=pretrain_seed,
        gpu_ids=gpu_value,
        master_port=int(args.master_port) - 100,
    )
    downstream_cfg = build_downstream_config(
        public_cfg,
        pretrain_cfg=pretrain_cfg,
        dataset=args.dataset,
        task_name=args.task,
        mode=args.mode,
        seed=int(args.seed),
        gpu_ids=gpu_value,
        master_port=int(args.master_port),
    )
    cls_cfg = build_classification_config(downstream_cfg, Path(args.config))
    run_classification_config(
        cls_cfg,
        gpu_ids=gpu_value,
        ddp=(len(gpu_value) > 1 if args.ddp is None else args.ddp),
        nccl_timeout=int(args.nccl_timeout),
    )


if __name__ == "__main__":
    main()
