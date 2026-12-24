"""Shared config and command helpers for public analysis entrypoints."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from biosynergy.data.registry import task_by_name
from biosynergy.utils.paths import CLEAR_ROOT, REPO_ROOT


ANALYSIS_ROOT = CLEAR_ROOT / "task" / "analysis" / "impl"
COMPONENT_ANALYSIS_ROOT = ANALYSIS_ROOT / "component_validation"
GENERATED_CONFIG_ROOT = CLEAR_ROOT / "outputs" / "configs"


@dataclass(frozen=True)
class AnalysisContext:
    config: Dict[str, Any]
    dataset: str
    task: str
    task_meta: Dict[str, Any]
    variant: str
    gpu_ids: List[int]
    device: str
    pretrain_seed: int
    pretrain_cfg: Dict[str, Any]
    pretrain_config: Path
    checkpoint: Path


def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    require_target: bool = True,
) -> None:
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=require_target)
    parser.add_argument("--task", required=require_target)
    parser.add_argument("--gpu-id", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--pretrain-seed", type=int, default=None)
    parser.add_argument(
        "--pretrain-checkpoint",
        default=None,
        help="Explicit frozen BioSynergy checkpoint for representation analyses.",
    )
    parser.add_argument("--port-base", type=int, default=49400)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument(
        "--run-id",
        default=None,
        help="Reviewer-inference run identifier used to isolate configs and outputs.",
    )
    parser.add_argument("--run-hash", default=None)
    parser.add_argument("--protocol-file", default=None)
    parser.add_argument("--analysis-label", default=None)
    parser.add_argument(
        "--analysis-output-root",
        default=None,
        help=(
            "Base reviewer-inference report root; run.py appends --run-id. "
            "Kept for direct/manual launches."
        ),
    )
    parser.add_argument(
        "--output-root",
        default=None,
        help=(
            "Explicit reviewer-inference run directory. Unlike "
            "--analysis-output-root, --run-id is not appended."
        ),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def _safe_scope(value: Any) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value or "").strip())
    return text.strip("._") or "default"


def _analysis_config_scope(args: argparse.Namespace) -> Path:
    """Optional collision-free namespace for concurrent reviewer analyses."""
    run_id = getattr(args, "run_id", None)
    label = getattr(args, "analysis_label", None)
    analysis = getattr(args, "analysis", None)
    if not run_id and not label:
        return Path()
    return (
        Path("reviewer_inference")
        / _safe_scope(run_id)
        / _safe_scope(analysis or "analysis")
        / _safe_scope(label)
    )


def build_context(args: argparse.Namespace) -> AnalysisContext:
    from biosynergy.utils.config import (
        build_pretrain_config,
        last_checkpoint_path,
        load_yaml,
        parse_gpu_ids,
        write_yaml,
    )

    config = load_yaml(args.config)
    gpu_ids = parse_gpu_ids(args.gpu_id or config.get("runtime", {}).get("gpu_ids", [0]))
    device = args.device or f"cuda:{gpu_ids[0]}"
    pretrain_seed = int(args.pretrain_seed or config.get("runtime", {}).get("pretrain_seed", 2026))
    pretrain_cfg = build_pretrain_config(
        config,
        dataset=args.dataset,
        seed=pretrain_seed,
        gpu_ids=gpu_ids,
        master_port=int(args.port_base),
    )
    pretrain_config = (
        GENERATED_CONFIG_ROOT
        / _analysis_config_scope(args)
        / "pretrain"
        / args.dataset
        / f"tok{pretrain_cfg['num_tokens']}_seed{pretrain_seed}.yaml"
    )
    if not bool(getattr(args, "dry_run", False)):
        write_yaml(pretrain_config, pretrain_cfg)
    if getattr(args, "pretrain_checkpoint", None):
        checkpoint = Path(str(args.pretrain_checkpoint)).expanduser()
        if not checkpoint.is_absolute():
            checkpoint = REPO_ROOT / checkpoint
        checkpoint = checkpoint.resolve()
    else:
        checkpoint = last_checkpoint_path(pretrain_cfg)
    return AnalysisContext(
        config=config,
        dataset=args.dataset,
        task=args.task,
        task_meta=task_by_name(args.dataset, args.task),
        variant=str(config["variant"]),
        gpu_ids=gpu_ids,
        device=device,
        pretrain_seed=pretrain_seed,
        pretrain_cfg=pretrain_cfg,
        pretrain_config=pretrain_config,
        checkpoint=checkpoint,
    )


def configured_seeds(config: Dict[str, Any]) -> str:
    return ",".join(str(x) for x in config.get("runtime", {}).get("seeds", [2026, 2027, 2028]))


def class_names(task_meta: Dict[str, Any]) -> str:
    task = str(task_meta["specific_task"])
    if task == "sleep_stage":
        return "W,N1,N2,N3,REM"
    if task in {"stai_class", "nasa_class"}:
        return "low,mid,high"
    if task == "arousal":
        return "non_arousal,arousal"
    if task == "hypopnea":
        return "normal,hypopnea"
    return ""


def output_dir(analysis_name: str, ctx: AnalysisContext) -> Path:
    return CLEAR_ROOT / "results" / "analysis" / analysis_name / str(ctx.task_meta["result_tag"]) / ctx.variant


def run_command(command: List[str], dry_run: bool) -> None:
    print("[ANALYSIS]", " ".join(command))
    if not dry_run:
        subprocess.run(command, check=True)


def append_optional(command: List[str], name: str, value: Optional[Any]) -> None:
    if value is not None:
        command.extend([name, str(value)])


def pretrain_feature_command(
    script: Path,
    ctx: AnalysisContext,
    args: argparse.Namespace,
    analysis_name: str,
    extra: Optional[List[str]] = None,
) -> List[str]:
    command = [
        sys.executable,
        str(script),
        "--config",
        str(downstream_config(ctx, args, mode="linear_probing")),
        "--checkpoint-path",
        str(ctx.checkpoint),
        "--dataset",
        ctx.dataset,
        "--task",
        ctx.task,
        "--variant",
        ctx.variant,
        "--split",
        str(args.split),
        "--device",
        ctx.device,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--class-names",
        class_names(ctx.task_meta),
        "--output-dir",
        str(output_dir(analysis_name, ctx)),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    append_optional(command, "--max-samples", args.max_samples)
    if extra:
        command.extend(extra)
    return command


def downstream_config_bundle(
    ctx: AnalysisContext,
    args: argparse.Namespace,
    *,
    mode: str = "linear_probing",
    seed: Optional[int] = None,
) -> tuple[Path, Dict[str, Any]]:
    """Build the downstream analysis config and its canonical output path."""

    from biosynergy.utils.config import build_downstream_config

    mode_key = str(mode).strip().lower()
    if mode_key in {"linear_probe", "lp"}:
        mode_key = "linear_probing"
    elif mode_key in {"finetune", "ft", "fine-tune"}:
        mode_key = "fine_tune"
    if mode_key not in {"linear_probing", "fine_tune"}:
        raise ValueError(f"Unsupported downstream mode: {mode!r}")

    run_seed = int(ctx.pretrain_seed if seed is None else seed)
    cfg = build_downstream_config(
        ctx.config,
        pretrain_cfg=ctx.pretrain_cfg,
        dataset=ctx.dataset,
        task_name=ctx.task,
        mode=mode_key,
        seed=run_seed,
        gpu_ids=ctx.gpu_ids,
        master_port=int(args.port_base) + 100,
        biosynergy_config_path=ctx.pretrain_config,
    )
    # Analysis may intentionally point at a released/imported checkpoint rather
    # than the path generated for a new clear-tree pretraining run.
    cfg["pretrain_checkpoint"] = str(ctx.checkpoint)
    out = (
        GENERATED_CONFIG_ROOT
        / _analysis_config_scope(args)
        / "downstream"
        / ctx.dataset
        / f"seed{run_seed}"
        / f"{ctx.task}_{mode_key}.yaml"
    )
    return out, cfg


def downstream_config(
    ctx: AnalysisContext,
    args: argparse.Namespace,
    *,
    mode: str = "linear_probing",
    seed: Optional[int] = None,
) -> Path:
    """Materialize the downstream wrapper config unless this is a dry-run."""

    from biosynergy.utils.config import write_yaml

    out, cfg = downstream_config_bundle(ctx, args, mode=mode, seed=seed)
    if not bool(getattr(args, "dry_run", False)):
        write_yaml(out, cfg)
    return out


def linear_probe_config(ctx: AnalysisContext, args: argparse.Namespace) -> Path:
    """Backward-compatible alias for older analysis wrappers."""

    return downstream_config(ctx, args, mode="linear_probing")


def downstream_probe_command(
    script: Path,
    ctx: AnalysisContext,
    args: argparse.Namespace,
    analysis_name: str,
    seeds: str,
    extra: Optional[List[str]] = None,
    mode: str = "linear_probing",
) -> List[str]:
    command = [
        sys.executable,
        str(script),
        "--config",
        str(downstream_config(ctx, args, mode=mode)),
        "--seeds",
        seeds,
        "--split",
        str(args.split),
        "--device",
        ctx.device,
        "--specific-task",
        ctx.task,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--class-names",
        class_names(ctx.task_meta),
        "--output-dir",
        str(output_dir(analysis_name, ctx)),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    if extra:
        command.extend(extra)
    return command
