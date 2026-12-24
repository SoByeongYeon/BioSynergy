#!/usr/bin/env python3
"""Shared utilities for final BioSynergy component-validation analyses."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


THIS_FILE = Path(__file__).resolve()
ANALYSIS_DIR = THIS_FILE.parents[1]
CLEAR_ROOT = THIS_FILE.parents[4]
REPO_ROOT = CLEAR_ROOT.parent
EMBEDDING_PROBE_DIR = ANALYSIS_DIR / "embedding_probe"

for path in [str(EMBEDDING_PROBE_DIR), str(REPO_ROOT)]:
    if path not in sys.path:
        sys.path.insert(0, path)

from extract_embeddings import (  # noqa: E402
    _analysis_classification_config,
    _flatten_labels,
    _load_biosynergy_pretrained,
    _move_bios_batch,
    _pool_tokens,
    _set_loader_runtime,
)
from biosynergy.data.loader import build_classification_loader  # noqa: E402
from biosynergy.utils.config import load_yaml as load_run_yaml  # noqa: E402
from biosynergy.utils.train_utils import parse_config  # noqa: E402


DEFAULT_RESULTS_ROOT = (
    CLEAR_ROOT / "results" / "analysis"
)
DEFAULT_EVAL_RESULTS_ROOT = (
    CLEAR_ROOT / "results" / "evaluation"
)
DEFAULT_LOG_ROOT = CLEAR_ROOT / "logs" / "analysis"


def resolve_path(raw: Any, base: Path = REPO_ROOT) -> Path:
    p = Path(str(raw)).expanduser()
    if p.is_absolute():
        return p
    return (base / p).resolve()


def parse_list(raw: str | Sequence[str]) -> List[str]:
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    return [x.strip() for x in str(raw).replace(",", " ").split() if x.strip()]


def auto_num_class(dataset: str, task: str, fallback: int = 5) -> int:
    key = f"{dataset}:{task}".lower()
    if key in {
        "dreamt:sleep_stage",
        "physionet2018:sleep_stage",
    }:
        return 5
    if key in {"dreamt:hypopnea", "physionet2018:arousal"}:
        return 2
    if key.startswith("multiphysio_hrc:"):
        return 3
    return int(fallback)


def class_names(num_class: int, raw: str = "") -> List[str]:
    names = parse_list(raw)
    if len(names) >= num_class:
        return names[:num_class]
    if num_class == 5:
        return ["W", "N1", "N2", "N3", "REM"]
    return [str(i) for i in range(num_class)]


def device_from(raw: str) -> torch.device:
    value = str(raw).strip()
    if value.isdigit():
        return torch.device(f"cuda:{value}" if torch.cuda.is_available() else "cpu")
    if value.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(value)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def _factorize(values: Sequence[Any]) -> Tuple[np.ndarray, Dict[str, int]]:
    mapping: Dict[str, int] = {}
    ids: List[int] = []
    for value in values:
        key = str(value)
        if key not in mapping:
            mapping[key] = len(mapping)
        ids.append(mapping[key])
    return np.asarray(ids, dtype=np.int64), mapping


def _session_prefix(raw: Any) -> str:
    text = str(raw)
    # Processed windows are stored as SESSION_0123, where the final numeric
    # suffix is the epoch index.
    m = re.match(r"^(.*)_([0-9]+)$", text)
    if m:
        return m.group(1)
    return text


def _subject_prefix(raw: Any) -> str:
    session = _session_prefix(raw)
    # MultiPhysio-HRC names encode participant, protocol and repeat as
    # ``1061__hanoi__r0``.  The participant is 1061 while the full prefix is a
    # recording/session.  Other released datasets use one recording per named
    # subject (for example S089 or tr09-0469).
    if "__" in session:
        return session.split("__", 1)[0]
    return session


def _time_suffix(raw: Any, fallback: int) -> int:
    text = str(raw)
    m = re.match(r"^.*_([0-9]+)$", text)
    if m:
        return int(m.group(1))
    return int(fallback)


def metadata_from_loader_dataset(loader_dataset: Any) -> Dict[str, np.ndarray]:
    """Recover canonical subject/session/time metadata from the dataset object.

    The final downstream loaders often use ``finetune_sample_split=True`` and
    their batch metadata only contains ``name=None``. For leakage or temporal
    analyses, row-wise fallback ids would create meaningless perfect probes.
    This helper mirrors the representation-diagnostic path and reads the
    underlying dataset index instead.
    """
    try:
        inners = list(loader_dataset._MultimodalBiosignalDataset__datasets)
    except Exception:
        inners = []

    subject_raw: List[str] = []
    subject_group: List[str] = []
    session_group: List[str] = []
    time_index: List[int] = []
    labels: List[int] = []

    if inners:
        # MultimodalBiosignalDataset concatenates its inner datasets in this
        # exact order.  Its private ``__dataset_idxes`` member stores cumulative
        # offsets, not an inner-dataset id per row, so iterating the inners is
        # the only correct multi-dataset reconstruction.
        for inner in inners:
            subjects = list(inner._SingleMultimodalBiosignalDataset__subjects)
            trials = list(inner._SingleMultimodalBiosignalDataset__trials)
            raw_labels = inner._SingleMultimodalBiosignalDataset__labels
            if isinstance(raw_labels, dict):
                inner_labels = [raw_labels.get(str(trial), -1) for trial in trials]
            else:
                inner_labels = list(raw_labels)
            for raw, trial, label in zip(subjects, trials, inner_labels):
                subject_raw.append(str(raw))
                session_group.append(_session_prefix(raw))
                subject_group.append(_subject_prefix(raw))
                time_index.append(_time_suffix(raw, int(trial)))
                labels.append(int(label))
    else:
        # Slow fallback, but still reads item metadata rather than inventing one
        # unique subject per row.
        for i in range(len(loader_dataset)):
            item = loader_dataset[i]
            meta = getattr(item, "metadata", {}) or {}
            raw = meta.get("subject", meta.get("subject_idx", meta.get("name", i)))
            subject_raw.append(str(raw))
            session_group.append(_session_prefix(raw))
            subject_group.append(_subject_prefix(raw))
            time_index.append(int(meta.get("time_idx", _time_suffix(raw, i))))
            label = getattr(item, "label", -1)
            labels.append(int(label) if label is not None else -1)

    if not subject_raw:
        raise RuntimeError("Unable to recover dataset metadata for leakage/temporal analysis.")

    subject_id, subject_map = _factorize(subject_group)
    session_id, session_map = _factorize(session_group)
    return {
        "subject_raw": np.asarray(subject_raw, dtype=object),
        "subject_group": np.asarray(subject_group, dtype=object),
        "session_group": np.asarray(session_group, dtype=object),
        "subject_id": subject_id,
        "session_id": session_id,
        "time_index": np.asarray(time_index, dtype=np.int64),
        "y_meta": np.asarray(labels, dtype=np.int64),
        "subject_map_json": np.asarray(json.dumps(subject_map, sort_keys=True), dtype=object),
        "session_map_json": np.asarray(json.dumps(session_map, sort_keys=True), dtype=object),
    }


def metadata_slice_for_positions(meta: Dict[str, np.ndarray], positions: np.ndarray) -> Dict[str, np.ndarray]:
    pos = np.asarray(positions, dtype=np.int64)
    n = len(meta.get("subject_id", []))
    if pos.size and int(pos.max()) >= n:
        raise IndexError(f"Metadata positions exceed metadata length: max={int(pos.max())}, n={n}")
    return {
        "subject_id": np.asarray(meta["subject_id"])[pos],
        "session_id": np.asarray(meta["session_id"])[pos],
        "time_index": np.asarray(meta["time_index"])[pos],
        "y_meta": np.asarray(meta["y_meta"])[pos],
        "subject_group": np.asarray(meta["subject_group"], dtype=object)[pos],
        "session_group": np.asarray(meta["session_group"], dtype=object)[pos],
        "subject_raw": np.asarray(meta["subject_raw"], dtype=object)[pos],
    }


def require_sequential_loader(loader: Any, *, analysis_name: str = "analysis") -> None:
    """Guard analyses that align batches to dataset metadata by row position."""
    sampler_name = type(getattr(loader, "sampler", None)).__name__
    if sampler_name != "SequentialSampler":
        raise RuntimeError(
            f"{analysis_name} requires a SequentialSampler to align rows with "
            f"dataset metadata, got {sampler_name}."
        )


def metadata_summary(arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """Small provenance summary for analysis metadata JSON files."""
    out: Dict[str, Any] = {}
    if "subject" in arrays:
        subject = np.asarray(arrays["subject"]).astype(str)
        out["n_subject"] = int(len(np.unique(subject)))
        out["subject_examples"] = np.unique(subject)[:8].tolist()
    if "subject_group" in arrays:
        subject_group = np.asarray(arrays["subject_group"]).astype(str)
        out["subject_group_examples"] = np.unique(subject_group)[:8].tolist()
    if "subject_raw" in arrays:
        subject_raw = np.asarray(arrays["subject_raw"]).astype(str)
        out["subject_raw_examples"] = subject_raw[:8].tolist()
    if "session" in arrays:
        session = np.asarray(arrays["session"]).astype(str)
        out["n_session"] = int(len(np.unique(session)))
        out["session_examples"] = np.unique(session)[:8].tolist()
    if "time_index" in arrays:
        time_index = np.asarray(arrays["time_index"])
        if time_index.size:
            out["time_index_min"] = int(np.nanmin(time_index))
            out["time_index_max"] = int(np.nanmax(time_index))
    label_key = "task_y" if "task_y" in arrays else "label" if "label" in arrays else None
    if label_key is not None:
        y = np.asarray(arrays[label_key]).astype(int)
        values, counts = np.unique(y, return_counts=True)
        out["label_counts"] = {str(int(v)): int(c) for v, c in zip(values, counts)}
    if label_key is not None:
        out["n_rows"] = int(np.asarray(arrays[label_key]).shape[0])
    return out


def linear_cka_np(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0] or x.shape[0] < 2:
        return float("nan")
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    xty = x.T @ y
    hsic = float(np.sum(xty * xty))
    x_norm = float(np.linalg.norm(x.T @ x, ord="fro"))
    y_norm = float(np.linalg.norm(y.T @ y, ord="fro"))
    denom = x_norm * y_norm
    if denom <= eps:
        return float("nan")
    return hsic / denom


def cosine_stats_np(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    valid = denom > eps
    if not np.any(valid):
        return {"mean_cosine": float("nan"), "std_cosine": float("nan")}
    cos = np.sum(x[valid] * y[valid], axis=1) / denom[valid]
    return {
        "mean_cosine": float(np.mean(cos)),
        "std_cosine": float(np.std(cos)),
    }


def l2_stats_np(x: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    diff = np.asarray(x, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    dist = np.linalg.norm(diff, axis=1)
    return {
        "mean_l2": float(np.mean(dist)) if dist.size else float("nan"),
        "std_l2": float(np.std(dist)) if dist.size else float("nan"),
    }


def availability_for_intervention(
    model: torch.nn.Module,
    availability: torch.Tensor,
    intervention: str,
) -> torch.Tensor:
    """Return a full [B, M] availability mask for test-time modality subsets."""
    out = availability.clone()
    intervention = str(intervention).strip().lower()
    if intervention in {"full", "none", "all"}:
        return out
    modalities = [str(m).lower() for m in getattr(model, "modalities", [])]
    if intervention.startswith("no_"):
        mod = intervention[len("no_") :].lower()
        if mod not in modalities:
            raise ValueError(f"Unknown modality {mod!r}; available={modalities}")
        out[:, modalities.index(mod)] = 0
        return out
    if intervention.endswith("_only"):
        mod = intervention[: -len("_only")].lower()
        if mod not in modalities:
            raise ValueError(f"Unknown modality {mod!r}; available={modalities}")
        keep = modalities.index(mod)
        out.zero_()
        out[:, keep] = availability[:, keep]
        return out
    if "+" in intervention:
        keep_mods = {x.strip().lower() for x in intervention.split("+") if x.strip()}
        out.zero_()
        for mod in keep_mods:
            if mod not in modalities:
                raise ValueError(f"Unknown modality {mod!r}; available={modalities}")
            idx = modalities.index(mod)
            out[:, idx] = availability[:, idx]
        return out
    raise ValueError(
        f"Unsupported modality intervention {intervention!r}. "
        "Use full, no_<mod>, <mod>_only, or mod1+mod2."
    )


class PretrainedContext:
    def __init__(
        self,
        *,
        config: Path,
        checkpoint: Path,
        device: torch.device,
        model: torch.nn.Module,
        loader: Any,
        args: Any,
        class_cfg: Dict[str, Any],
        run_cfg: Dict[str, Any],
    ) -> None:
        self.config = config
        self.checkpoint = checkpoint
        self.device = device
        self.model = model
        self.loader = loader
        self.args = args
        self.class_cfg = class_cfg
        self.run_cfg = run_cfg


def build_pretrained_context(cli: Any, *, split: Optional[str] = None) -> PretrainedContext:
    """Load frozen BioSynergy pretrain checkpoint with classification loader."""
    config_path = resolve_path(cli.config)
    run_cfg = load_run_yaml(config_path)
    class_cfg = _analysis_classification_config(run_cfg, config_path, cli)

    device = device_from(str(cli.device))
    args = parse_config(class_cfg)
    args.device = device
    if not getattr(cli, "specific_task", None) and getattr(cli, "task", None):
        setattr(cli, "specific_task", str(getattr(cli, "task")))
    _set_loader_runtime(args, cli)

    split_name = str(split or getattr(cli, "split", "test"))
    loader = build_classification_loader(args, split=split_name)

    model_name = str(getattr(args, "model_name", ""))
    if model_name not in {"Biosynergy", "BioSynergy", "BiosynergyV9", "BioSynergyV9"}:
        raise ValueError(f"Component analyses require BioSynergy, got {model_name!r}")

    from biosynergy.model import BioSynergy

    model = BioSynergy(args).to(device)
    ckpt = resolve_path(getattr(cli, "checkpoint_path", None) or class_cfg["pretrained_model_path"])
    missing, unexpected = _load_biosynergy_pretrained(model, ckpt, model_name, device)
    print(f"[INFO] loaded pretrained checkpoint: {ckpt}")
    print(f"[INFO] load_state_dict missing={missing} unexpected={unexpected}")
    model.eval()
    return PretrainedContext(
        config=config_path,
        checkpoint=ckpt,
        device=device,
        model=model,
        loader=loader,
        args=args,
        class_cfg=class_cfg,
        run_cfg=run_cfg,
    )


@torch.no_grad()
def compute_components_from_batch(
    model: torch.nn.Module,
    batch: Dict[str, Any],
    device: torch.device,
    *,
    availability_override: Optional[torch.Tensor] = None,
    token_shuffle_perms: Optional[Sequence[Optional[torch.Tensor]]] = None,
    patch_mask_ratio: float = 0.0,
) -> Tuple[Dict[str, Any], torch.Tensor, torch.Tensor]:
    batch_dev = _move_bios_batch(batch, device)
    streams, actual_indices, availability, input_masks = model._unpack_inputs(batch_dev)
    if availability_override is not None:
        availability = availability_override.to(device=device, dtype=availability.dtype)
    components = model.compute_components(
        streams=streams,
        actual_modality_indices=actual_indices,
        availability=availability,
        input_masks=input_masks,
        patch_mask_ratio=patch_mask_ratio,
        token_shuffle_perms=token_shuffle_perms,
    )
    batch_size = int(components["R"].shape[0])
    labels = _flatten_labels(batch_dev, batch_size).to(device=device)
    return components, labels, availability


def pooled_basic_components(model: torch.nn.Module, components: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {
        "R": _pool_tokens(components["R"]),
        "S": _pool_tokens(components["S"]),
    }
    u_list = list(components.get("U", []))
    for mod, u in zip(getattr(model, "modalities", []), u_list):
        out[f"U_{mod}"] = _pool_tokens(u)
    return out


def valid_label_mask(labels: torch.Tensor, num_class: int) -> torch.Tensor:
    return (labels >= 0) & (labels < int(num_class))


def to_numpy_valid(tensor: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    return tensor.detach()[valid].float().cpu().numpy().astype(np.float32, copy=False)


def concat_chunks(chunks: Dict[str, List[np.ndarray]]) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    for key, values in chunks.items():
        if values:
            out[key] = np.concatenate(values, axis=0)
    return out


def append_array(chunks: Dict[str, List[np.ndarray]], key: str, value: np.ndarray) -> None:
    chunks.setdefault(key, []).append(value)


def max_samples_reached(total: int, max_samples: Optional[int]) -> bool:
    return max_samples is not None and total >= int(max_samples)
