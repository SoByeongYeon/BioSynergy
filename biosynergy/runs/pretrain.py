#!/usr/bin/env python3
# ruff: noqa: E402  # Direct script execution requires path bootstrap first.
"""Run biosynergy pretraining from a YAML config."""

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

from biosynergy.task.pretrain import MultimodalPretrain
from biosynergy.utils.config import build_pretrain_config, load_yaml, parse_gpu_ids
from biosynergy.utils.paths import CLEAR_ROOT, REPO_ROOT
from biosynergy.utils.train_utils import (
    control_randomness,
    make_dir_if_not_exists,
    parse_config,
)


def _resolve(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    return (REPO_ROOT / p).resolve()


def _normalize_gpu_ids(raw: Any) -> list[int]:
    ids = parse_gpu_ids(raw)
    return ids if ids else [0]


def run_pretrain_config(
    config_or_path: str | Path | Dict[str, Any],
    gpu_ids: list[int] | None = None,
    ddp: bool | None = None,
    nccl_timeout: int = 10800,
) -> None:
    if isinstance(config_or_path, dict):
        config = dict(config_or_path)
    else:
        config_path = _resolve(config_or_path)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        config = load_yaml(config_path)

    checkpoint_path = Path(str(config.get("checkpoint_path", CLEAR_ROOT / "checkpoints")))
    if not checkpoint_path.is_absolute():
        checkpoint_path = (REPO_ROOT / checkpoint_path).resolve()
    config["checkpoint_path"] = str(checkpoint_path)

    args = parse_config(config)
    args.gpu_id = _normalize_gpu_ids(gpu_ids if gpu_ids is not None else getattr(args, "device", None))
    args.ddp = (len(args.gpu_id) > 1) if ddp is None else bool(ddp)
    args.local_rank = 0
    control_randomness(int(getattr(args, "seed", getattr(args, "random_seed", 42))))

    if getattr(args, "task_name", None) != "multimodal_pretrain":
        raise ValueError(
            "biosynergy pretraining requires "
            f"task_name='multimodal_pretrain' (got {getattr(args, 'task_name', None)!r})."
        )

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
    task_obj = MultimodalPretrain(args=args)
    if (not args.ddp) or args.local_rank == 0:
        task_obj.setup_logger(notes=getattr(args, "notes", "biosynergy pretraining"))
    task_obj.train()
    if (not args.ddp) or args.local_rank == 0:
        task_obj.end_logger()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="biosynergy YAML.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--master-port", type=int, default=48400)
    parser.add_argument("--gpu-id", default=None, help="Comma-separated GPU ids.")
    parser.add_argument("--ddp", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--nccl-timeout", type=int, default=10800)
    args = parser.parse_args()

    cfg = load_yaml(args.config)
    gpu_value = _normalize_gpu_ids(args.gpu_id or cfg.get("runtime", {}).get("gpu_ids", [0]))
    seed = int(args.seed or cfg.get("runtime", {}).get("pretrain_seed", 2026))
    pretrain_cfg = build_pretrain_config(
        cfg,
        dataset=args.dataset,
        seed=seed,
        gpu_ids=gpu_value,
        master_port=int(args.master_port),
    )
    run_pretrain_config(
        pretrain_cfg,
        gpu_ids=gpu_value,
        ddp=(len(gpu_value) > 1 if args.ddp is None else args.ddp),
        nccl_timeout=int(args.nccl_timeout),
    )


if __name__ == "__main__":
    main()
