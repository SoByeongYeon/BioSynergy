"""Final BioSynergy dataloader.

The clean repository supports the paper setting only: processed multimodal H5
files with ECG/EEG/EMG modalities.  Two task types are exposed:

- ``multimodal_pretrain``: session/window-aligned self-supervised batches.
- ``classification``: downstream linear probing or fine-tuning batches.
"""

from __future__ import annotations

from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import torch
import torch.distributed as dist
from sklearn.utils import shuffle
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

from biosynergy.data.base import TimeseriesData
from biosynergy.data.variable_rate_multimodal_datasets import MultimodalBiosignalDataset
from biosynergy.data.variable_rate_multimodal_utils import (
    VariableRateIndependentChunkBatchSampler,
    VariableRateMultimodalBatchSampler,
    collate_variable_rate_aligned_sessions,
    collate_variable_rate_classification,
)


def _as_list(value: Any) -> list[str]:
    if value is None or value == "all":
        return []
    if isinstance(value, str):
        return [value]
    return [str(x) for x in value if str(x) not in {"", "all"}]


def _selected_dataset_names(args: Any) -> list[str]:
    names = _as_list(getattr(args, "biosignal_datasets", None))
    if names:
        return names
    return _as_list(getattr(args, "dataset_names", None))


def _case_insensitive_subdir(root: Path, name: str) -> Path | None:
    direct = root / name
    if direct.is_dir():
        return direct
    aliases = {"multiphysiohrc": "multiphysiohrc", "hmcsleep": "hmc"}
    def canonical(value: str) -> str:
        key = value.lower().replace("_", "").replace("-", "")
        return aliases.get(key, key)
    lower = canonical(name)
    for child in root.iterdir() if root.exists() else []:
        if child.is_dir() and canonical(child.name) == lower:
            return child
    return None


def _has_multimodal_metadata(h5_path: Path) -> bool:
    try:
        # Match the long-lived dataset handle. h5py rejects reopening the same
        # file with a different locking flag inside one process.
        with h5py.File(str(h5_path), "r", locking=False) as f:
            has_index = "index" in f and "subjects" in f["index"]
            has_rate = ("sfreq_per_modality" in f.attrs) or ("fs_per_modality" in f.attrs)
            has_channels = "channels_per_modality" in f.attrs
            return bool(has_index and has_rate and has_channels)
    except Exception:
        return False


def _split_aliases(split: str) -> tuple[str, ...]:
    if split == "valid":
        return ("valid", "validation")
    if split == "validation":
        return ("validation", "valid")
    return (split,)


def _find_required_h5(dataset_dir: Path, task_name: str, split: str) -> Path:
    if task_name == "multimodal_pretrain":
        preferred = [
            dataset_dir / f"{dataset_dir.name}.h5",
            dataset_dir / f"{dataset_dir.name}_pretrain.h5",
        ]
        candidates = list(dataset_dir.glob("*_pretrain.h5"))
    elif task_name == "classification":
        preferred = [
            dataset_dir / f"{dataset_dir.name}_{alias}.h5"
            for alias in _split_aliases(split)
        ]
        candidates = []
        for alias in _split_aliases(split):
            candidates.extend(dataset_dir.glob(f"*_{alias}.h5"))
    else:
        raise NotImplementedError(
            "biosynergy data supports only task_name='multimodal_pretrain' "
            f"or task_name='classification' (got {task_name!r})."
        )

    for path in preferred:
        if path.is_file() and _has_multimodal_metadata(path):
            return path

    preferred_set = set(preferred)
    valid = sorted(
        {p for p in candidates if p not in preferred_set and _has_multimodal_metadata(p)}
    )
    if not valid:
        raise FileNotFoundError(
            f"No processed multimodal H5 found for task={task_name!r}, split={split!r} "
            f"in {dataset_dir}."
        )
    if len(valid) > 1:
        choices = ", ".join(path.name for path in valid)
        raise RuntimeError(
            f"Ambiguous processed H5 files for task={task_name!r}, split={split!r} "
            f"in {dataset_dir}: {choices}. Rename one to the canonical dataset filename."
        )
    return valid[0]


def _resolve_split_name(dataset_dir: Path, split: str) -> str:
    for alias in _split_aliases(split):
        if any(_has_multimodal_metadata(p) for p in dataset_dir.glob(f"*_{alias}.h5")):
            return alias
    return split


def _discover_dataset_dirs(args: Any, data_split: str) -> list[Path]:
    from biosynergy.utils.paths import resolve_data_dir
    data_dir = resolve_data_dir(getattr(args, "data_dir", None))
    if not data_dir.exists():
        raise FileNotFoundError(f"data_dir does not exist: {data_dir}")

    task_name = str(getattr(args, "task_name", ""))
    selected = _selected_dataset_names(args)

    if data_dir.is_file():
        dataset_dirs = [data_dir.parent]
    elif selected:
        dataset_dirs = []
        for name in selected:
            ds_dir = _case_insensitive_subdir(data_dir, name)
            if ds_dir is None:
                raise FileNotFoundError(f"Dataset {name!r} not found under {data_dir}")
            dataset_dirs.append(ds_dir)
    else:
        dataset_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())

    for ds_dir in dataset_dirs:
        _find_required_h5(ds_dir, task_name=task_name, split=data_split)
    return dataset_dirs


def _build_dataset(args: Any, dataset_dir: Path, data_split: str) -> MultimodalBiosignalDataset:
    task_name = str(getattr(args, "task_name", ""))
    is_pretrain = task_name == "multimodal_pretrain"
    resolved_split = None if is_pretrain else _resolve_split_name(dataset_dir, data_split)

    return MultimodalBiosignalDataset(
        dataset_folders=[dataset_dir],
        modalities=getattr(args, "modalities", None),
        dataset_split=resolved_split,
        sfreq_per_modality=getattr(args, "sfreq_per_modality", getattr(args, "fs_per_modality", None)),
        window_duration_sec=float(getattr(args, "window_duration_sec")),
        stride_sec=float(getattr(args, "stride_sec")),
        start_percentage=float(getattr(args, "start_percentage", 0.0)),
        end_percentage=float(getattr(args, "end_percentage", 1.0)),
        task_name=task_name,
        specific_task=getattr(args, "specific_task", None),
        finetune_sample_split=bool(getattr(args, "finetune_sample_split", False)),
        window_normalize=bool(getattr(args, "window_normalize", True)),
        filter_invalid_labels=bool(getattr(args, "filter_invalid_labels", True)),
        num_class=getattr(args, "num_class", None),
    )


def get_all_datasets(
    args: Any,
    data_split: str = "train",
    datasets_fraction: float = 1.0,
    build_datasets: bool = True,
) -> Tuple[List[MultimodalBiosignalDataset], List[Any], List[str]]:
    """Discover final multimodal datasets and optionally construct them."""

    dataset_dirs = _discover_dataset_dirs(args, data_split=data_split)
    if datasets_fraction < 1.0:
        keep = int(len(dataset_dirs) * float(datasets_fraction))
        dataset_dirs = shuffle(dataset_dirs)[:keep]

    dataset_ids = [str(p) for p in dataset_dirs]
    if not build_datasets:
        return [], [], dataset_ids

    dataset_list = [_build_dataset(args, p, data_split=data_split) for p in dataset_dirs]
    ch_index_list = [ds.get_ch_names() for ds in dataset_list]
    return dataset_list, ch_index_list, dataset_ids


def _dist_context(data_split: str, args: Any) -> tuple[bool, bool, int, int]:
    dist_ready = dist.is_available() and dist.is_initialized()
    ddp_enabled = bool(getattr(args, "ddp", False)) and dist_ready
    is_train_split = data_split == "train"
    ddp_train = ddp_enabled and is_train_split
    world_size = dist.get_world_size() if ddp_train else 1
    rank = dist.get_rank() if ddp_train else 0
    return ddp_enabled, ddp_train, world_size, rank


def _worker_kwargs(args: Any) -> dict[str, Any]:
    num_workers = int(getattr(args, "num_workers", 0))
    kwargs = {
        "num_workers": num_workers,
        "pin_memory": bool(getattr(args, "pin_memory", True)),
        "persistent_workers": bool(getattr(args, "persistent_workers", True)) if num_workers > 0 else False,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = int(getattr(args, "prefetch_factor", 2))
    return kwargs


def _build_batch_sampler(
    args: Any,
    dataset: MultimodalBiosignalDataset,
    *,
    seed: int,
    epoch_size: Any,
    ddp: bool,
    world_size: int,
    rank: int,
):
    sampler_type = str(getattr(args, "variable_rate_sampler_type", "aligned_intersection")).strip().lower()
    sampler_cls = {
        "aligned_intersection": VariableRateMultimodalBatchSampler,
        "aligned": VariableRateMultimodalBatchSampler,
        "intersection": VariableRateMultimodalBatchSampler,
        "default": VariableRateMultimodalBatchSampler,
        "independent_chunks": VariableRateIndependentChunkBatchSampler,
        "independent": VariableRateIndependentChunkBatchSampler,
        "session_chunks": VariableRateIndependentChunkBatchSampler,
    }.get(sampler_type)
    if sampler_cls is None:
        raise ValueError(f"Unknown variable_rate_sampler_type={sampler_type!r}")

    return sampler_cls(
        dataset,
        sess_per_batch=int(getattr(args, "sess_per_batch", 32)),
        win_per_sess=int(getattr(args, "win_per_sess", 8)),
        epoch_size=epoch_size,
        seed=seed,
        cache_dir=getattr(args, "sampler_cache_dir", None),
        use_cache=bool(getattr(args, "use_sampler_cache", True)),
        ddp=ddp,
        world_size=world_size,
        rank=rank,
    )


def _collate_fn_basic(examples):
    """Original flat sample collation, preserving sampled window order."""
    examples = list(filter(lambda x: x is not None, examples))
    if len(examples) == 0:
        return None
    first_ts = examples[0].timeseries
    if isinstance(first_ts, dict):
        timeseries = {}
        modalities = list(first_ts.keys())
        for mod in modalities:
            stacked = []
            for ex in examples:
                x = ex.timeseries.get(mod, None)
                if x is None:
                    raise KeyError(f"Missing modality '{mod}' in TimeseriesData.timeseries.")
                if isinstance(x, np.ndarray):
                    x = torch.from_numpy(x)
                stacked.append(x)
            timeseries[mod] = torch.stack(stacked, dim=0)
    else:
        timeseries = [torch.from_numpy(example.timeseries) for example in examples]
        timeseries = torch.stack(timeseries)

    if isinstance(timeseries, dict):
        input_masks = {mod: [] for mod in modalities}
        for ex in examples:
            m = getattr(ex, "input_mask", None)
            for mod in modalities:
                T = int(timeseries[mod].shape[-1])
                mask = None
                if isinstance(m, dict):
                    mask = m.get(mod)
                elif m is not None:
                    candidate = torch.from_numpy(m) if isinstance(m, np.ndarray) else torch.as_tensor(m)
                    if int(candidate.shape[-1]) == T:
                        mask = candidate
                if mask is None:
                    mask = torch.ones(T, dtype=torch.float32)
                elif isinstance(mask, np.ndarray):
                    mask = torch.from_numpy(mask)
                elif not torch.is_tensor(mask):
                    mask = torch.as_tensor(mask)
                input_masks[mod].append(mask.float())
        input_masks = {mod: torch.stack(masks, dim=0) for mod, masks in input_masks.items()}
    else:
        input_masks = []
        for ex in examples:
            m = getattr(ex, "input_mask", None)
            if m is None:
                input_masks.append(torch.ones(int(timeseries.shape[-1]), dtype=torch.float32))
            elif isinstance(m, np.ndarray):
                input_masks.append(torch.from_numpy(m))
            else:
                input_masks.append(torch.as_tensor(m))
        input_masks = torch.stack(input_masks)
    names = np.asarray([getattr(example, "name", None) for example in examples])
    return TimeseriesData(timeseries=timeseries, input_mask=input_masks, metadata={"name": names})


def _collate_fn_classification(examples):
    batch = _collate_fn_basic(examples)
    labels = []
    for example in examples:
        if hasattr(example, "labels") and example.labels is not None:
            lbl = example.labels
            if isinstance(lbl, (int, np.integer)):
                labels.append(int(lbl))
            else:
                labels.append(int(lbl[0]) if len(lbl) > 0 else -1)
        else:
            labels.append(-1)
    return {
        "timeseries": batch.timeseries,
        "input_mask": batch.input_mask,
        "labels": torch.tensor(labels, dtype=torch.long),
        "name": (batch.metadata or {}).get("name", None),
        "metadata": getattr(batch, "metadata", None),
    }


class _EmptyDataset(Dataset):
    def __len__(self) -> int:
        return 0

    def __getitem__(self, idx: int) -> None:
        raise IndexError(idx)


def get_timeseries_dataloader(args: Any, **kwargs: Any):
    """Build the DataLoader used by final pretraining/downstream runs."""

    data_split = str(kwargs.get("data_split", "train"))
    seed = int(getattr(args, "random_seed", getattr(args, "seed", 42)))
    ddp_enabled, ddp_train, world_size, rank = _dist_context(data_split, args)

    if data_split != "train" and ddp_enabled and dist.get_rank() != 0:
        return DataLoader(_EmptyDataset(), batch_size=1, shuffle=False, num_workers=0)

    datasets_fraction = float(getattr(args, "datasets_fraction", 1.0))
    dataset_list, ch_index_list, dataset_ids = get_all_datasets(
        args,
        data_split=data_split,
        datasets_fraction=datasets_fraction,
    )
    if not dataset_list:
        raise ValueError("No datasets found. Check data_dir and biosignal_datasets.")

    args._biosignal_ch_index_list = ch_index_list
    args._biosignal_individual_datasets = dataset_list
    args._biosignal_dataset_names = getattr(args, "biosignal_datasets", None) or getattr(args, "dataset_names", None)

    task_name = str(getattr(args, "task_name", ""))
    worker_kwargs = _worker_kwargs(args)

    if task_name == "multimodal_pretrain":
        loaders = []
        for dataset in dataset_list:
            batch_sampler = _build_batch_sampler(
                args,
                dataset,
                seed=seed,
                epoch_size=getattr(args, "epoch_size", None) if data_split == "train" else None,
                ddp=ddp_train,
                world_size=world_size,
                rank=rank,
            )
            dl_kwargs = dict(worker_kwargs)
            dl_kwargs.update(
                batch_sampler=batch_sampler,
                collate_fn=collate_variable_rate_aligned_sessions,
                persistent_workers=False,
            )
            loaders.append(DataLoader(dataset, **dl_kwargs))
        return loaders

    if task_name != "classification":
        raise NotImplementedError(
            "biosynergy data supports only task_name='multimodal_pretrain' "
            f"or task_name='classification' (got {task_name!r})."
        )

    if len(dataset_list) != 1:
        raise ValueError("Downstream classification expects one selected dataset.")
    dataset = dataset_list[0]
    is_train_split = data_split == "train"

    if bool(getattr(args, "finetune_sample_split", False)):
        dl_kwargs = dict(worker_kwargs)
        dl_kwargs.update(
            batch_size=int(getattr(args, "batch_size", 32)),
            collate_fn=_collate_fn_classification,
            drop_last=bool(getattr(args, "drop_last", False)) if is_train_split else False,
        )
        if ddp_train:
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank)
            return DataLoader(dataset, sampler=sampler, shuffle=False, **dl_kwargs)
        return DataLoader(
            dataset,
            shuffle=bool(getattr(args, "shuffle", True)) if is_train_split else False,
            **dl_kwargs,
        )

    batch_sampler = _build_batch_sampler(
        args,
        dataset,
        seed=seed,
        epoch_size=getattr(args, "epoch_size", None) if is_train_split else None,
        ddp=ddp_train,
        world_size=world_size,
        rank=rank,
    )
    dl_kwargs = dict(worker_kwargs)
    dl_kwargs.update(
        batch_sampler=batch_sampler,
        collate_fn=collate_variable_rate_classification,
        persistent_workers=False,
    )
    return DataLoader(dataset, **dl_kwargs)


def as_namespace(config: Dict[str, Any] | Namespace | SimpleNamespace) -> Namespace | SimpleNamespace:
    """Return a mutable namespace copy of a runtime config."""

    if isinstance(config, (Namespace, SimpleNamespace)):
        return deepcopy(config)
    return SimpleNamespace(**deepcopy(config))


def build_pretrain_loader(config: Dict[str, Any] | Namespace | SimpleNamespace, split: str = "train"):
    """Build the session-aligned multimodal pretraining loader."""

    args = as_namespace(config)
    args.task_name = "multimodal_pretrain"
    args.data_split = split
    return get_timeseries_dataloader(args, data_split=split)


def build_classification_loader(
    config: Dict[str, Any] | Namespace | SimpleNamespace,
    split: str = "train",
):
    """Build a downstream classification loader for one split."""

    args = as_namespace(config)
    args.task_name = "classification"
    args.data_split = split
    return get_timeseries_dataloader(args, data_split=split)


def discover_datasets(
    config: Dict[str, Any] | Namespace | SimpleNamespace,
    split: str = "train",
    *,
    build_datasets: bool = True,
) -> Tuple[Any, Any, Any]:
    """Discover datasets using the same backend as training."""

    args = as_namespace(config)
    args.data_split = split
    return get_all_datasets(args, data_split=split, build_datasets=build_datasets)
