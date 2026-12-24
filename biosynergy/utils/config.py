"""YAML and experiment-config helpers for biosynergy."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List

import yaml

from biosynergy.data.registry import DATASETS, task_by_name
from biosynergy.utils.paths import CLEAR_ROOT, DATA_ROOT, REPO_ROOT, resolve_data_dir as _bionas_data_dir, normalize_runtime_config, resolve_runtime_path


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with resolve_runtime_path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"YAML root must be a mapping: {path}")
    return normalize_runtime_config(data)


def write_yaml(path: str | Path, data: Dict[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=False)


def deep_update(base: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = value
    return out


def comma(values: Iterable[int]) -> str:
    return ",".join(str(int(v)) for v in values)


def parse_gpu_ids(raw: Any) -> List[int]:
    if raw is None:
        return [0]
    if isinstance(raw, int):
        return [raw]
    if isinstance(raw, str):
        return [int(x.strip()) for x in raw.split(",") if x.strip()]
    return [int(x) for x in raw]


def last_checkpoint_path(pretrain_cfg: Dict[str, Any]) -> Path:
    """Choose the original final checkpoint, accepting saved clear legacy files."""

    checkpoint_path = Path(str(pretrain_cfg["checkpoint_path"]))
    if not checkpoint_path.is_absolute():
        checkpoint_path = (REPO_ROOT / checkpoint_path).resolve()
    run_dir = checkpoint_path / str(pretrain_cfg["run_name"])
    final = run_dir / f"{pretrain_cfg['custom_checkpoint_filename']}_final.pth"
    legacy = run_dir / f"{pretrain_cfg['custom_checkpoint_filename']}_last.pth"
    return legacy if not final.is_file() and legacy.is_file() else final


def merge_sections(config: Dict[str, Any], *names: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for name in names:
        section = config.get(name, {})
        if section:
            out.update(section)
    return out


def resolve_data_dir(config: Dict[str, Any], fallback: str | Path = DATA_ROOT) -> Path:
    """All training and inference datasets must remain on BioNAS."""
    return _bionas_data_dir(config.get("data_dir", fallback))


def build_pretrain_config(
    config: Dict[str, Any],
    dataset: str,
    seed: int,
    gpu_ids: List[int],
    master_port: int,
) -> Dict[str, Any]:
    ds = DATASETS[dataset]
    merged = merge_sections(config, "route", "size", "loss", "pretrain")
    num_tokens = int(merged["num_tokens"])
    run_stub = f"BioSynergyClear_Pretrain_MLPPDSK_tok{num_tokens}_{dataset}_seed{seed}"
    run_group = str(config.get("run_group", "biosynergy"))

    out: Dict[str, Any] = {}
    out.update(merged)
    out.update(ds)
    out.update(
        {
            "random_seed": int(seed),
            "seed": int(seed),
            "task_name": "multimodal_pretrain",
            "model_name": "BioSynergy",
            "modalities": list(ds["modalities"]),
            "n_modalities": len(ds["modalities"]),
            "data_dir": str(resolve_data_dir(config)),
            "biosignal_datasets": [dataset],
            "dataset_names": [dataset],
            "run_name": run_stub,
            "custom_checkpoint_filename": run_stub,
            "checkpoint_path": str(
                CLEAR_ROOT
                / "checkpoints"
                / run_group
                / "pretrain"
                / dataset
                / f"tok{num_tokens}"
                / f"seed{seed}"
            ),
            "checkpoint_interval": int(merged.get("checkpoint_interval", 5000)),
            "log_interval": int(merged.get("log_interval", 50)),
            "debug": bool(merged.get("debug", False)),
            "lr_decay_rate": float(merged.get("lr_decay_rate", 1.0)),
            "momentum": float(merged.get("momentum", 0.9)),
            "pct_start": float(merged.get("pct_start", 0.3)),
            "use_ema_teacher": bool(merged.get("use_ema_teacher", True)),
            "teacher_ema_decay": float(merged.get("teacher_ema_decay", 0.996)),
            "mask_patch_ratio_teacher": float(merged.get("mask_patch_ratio_teacher", 0.0)),
            "mask_patch_ratio_student": float(merged.get("mask_patch_ratio_student", 0.25)),
            "variable_rate_sampler_type": str(
                merged.get("variable_rate_sampler_type", "independent_chunks")
            ),
            "resume_training": bool(merged.get("resume_training", False)),
            "resume_checkpoint_path": merged.get("resume_checkpoint_path", None),
            "use_wandb": bool(config.get("runtime", {}).get("use_wandb", False)),
            "ddp": len(gpu_ids) > 1,
            "device": comma(gpu_ids),
            "gpu_ids": gpu_ids,
            "master_port": int(master_port),
            "notes": "biosynergy ML-PPDSK pretraining from the provided config.",
        }
    )
    return out


def build_downstream_config(
    config: Dict[str, Any],
    pretrain_cfg: Dict[str, Any],
    dataset: str,
    task_name: str,
    mode: str,
    seed: int,
    gpu_ids: List[int],
    master_port: int,
    biosynergy_config_path: str | Path | None = None,
) -> Dict[str, Any]:
    task = task_by_name(dataset, task_name)
    variant = str(config["variant"])
    num_tokens = int(pretrain_cfg["num_tokens"])
    mode_norm = "linear_probe" if mode == "linear_probing" else "fine_tune"
    mode_dir = "linear_probing" if mode == "linear_probing" else "fine_tune"
    task_tag = str(task["result_tag"])
    downstream = config.get("downstream", {})
    mode_downstream = downstream.get(mode, {})
    if not isinstance(mode_downstream, dict):
        raise TypeError(f"downstream.{mode} must be a mapping")

    def mode_value(key: str, default: Any) -> Any:
        return mode_downstream.get(key, downstream.get(key, default))

    pretrain = config.get("pretrain", {})
    exp_name = f"BioSynergyClear_{dataset}_{task['specific_task']}_{mode}_tok{num_tokens}_seed{seed}"

    out: Dict[str, Any] = {
        "experiment_name": exp_name,
        "baseline": f"biosynergy_{variant}",
        "pretrain_checkpoint": str(last_checkpoint_path(pretrain_cfg)),
        "_biosynergy_config": dict(pretrain_cfg),
        "seed": int(seed),
        "seeds": [int(seed)],
        "gpu_ids": gpu_ids,
        "master_port": int(master_port),
        "output_dir": str(
            CLEAR_ROOT
            / "outputs"
            / "runs"
            / task_tag
            / f"biosynergy_{variant}"
            / mode_dir
            / f"tok{num_tokens}"
            / f"seed{seed}"
        ),
        "results_dir": str(CLEAR_ROOT / "results" / "evaluation"),
        "results_group_name": f"{task_tag}/biosynergy_{variant}/{mode_dir}/tok{num_tokens}",
        "notes": f"biosynergy downstream {task['name']} {mode} seed{seed}.",
        "classification": {
            "num_class": int(task["num_class"]),
            "specific_task": task["specific_task"],
            "mode": mode_norm,
            "finetune_sample_split": True,
            "head_dropout": float(mode_value("head_dropout", 0.1)),
            "head_hidden_dim": int(
                mode_value("head_hidden_dim", 0 if mode == "linear_probing" else 256)
            ),
            "head_variant": str(
                mode_value("head_variant", "current" if mode == "linear_probing" else "concat_mlp")
            ),
            "classification_head_variant": str(
                mode_value(
                    "classification_head_variant",
                    mode_value("head_variant", "current" if mode == "linear_probing" else "concat_mlp"),
                )
            ),
        },
        "encoder": {"freeze": mode == "linear_probing"},
        "train": {
            "max_epochs": int(mode_value("max_epochs", 100)),
            "max_opt_steps": int(mode_value("max_opt_steps", pretrain_cfg.get("max_opt_steps", 20000))),
            "lr": float(mode_value("lr", 1.0e-4)),
            "min_lr": float(mode_value("min_lr", 1.0e-6)),
            "weight_decay": float(mode_value("weight_decay", 0.01)),
            "grad_clip_norm": float(mode_value("grad_clip_norm", 5.0)),
            "use_cosine_scheduler": True,
            "log_interval": int(mode_value("log_interval", 50)),
            "patience": int(mode_value("patience", 10)),
            "label_smoothing": float(mode_value("label_smoothing", 0.05)),
            "use_class_weights": bool(mode_value("use_class_weights", True)),
            "selection_metric": str(mode_value("selection_metric", task["selection_metric"])),
            "warmup_steps": int(
                mode_value("warmup_steps", 100 if mode == "linear_probing" else 500)
            ),
            "checkpoint_interval": int(mode_value("checkpoint_interval", 1000)),
        },
        "dataloader_overrides": {
            "batch_size": int(pretrain.get("batch_size", 256)),
            "sess_per_batch": int(pretrain.get("sess_per_batch", 16)),
            "win_per_sess": int(pretrain.get("win_per_sess", 16)),
            "epoch_size": None,
            "num_workers": int(pretrain.get("num_workers", 4)),
            "pin_memory": True,
            "drop_last": False,
        },
        "data_dir": str(resolve_data_dir(config, pretrain_cfg.get("data_dir", DATA_ROOT))),
        "biosignal_datasets": [dataset],
        "dataset_names": [dataset],
        "use_wandb": bool(config.get("runtime", {}).get("use_wandb", False)),
        "result_dataset_tag": task_tag,
    }
    if biosynergy_config_path is not None:
        out["biosynergy_config"] = str(Path(biosynergy_config_path).resolve())
    return out
