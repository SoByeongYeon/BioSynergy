#!/usr/bin/env python3
"""Summarize temporal dynamics of R/S/U components around labels/events."""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from tqdm import tqdm

try:
    from . import common as _common
except ImportError:  # Direct script execution.
    import common as _common

DEFAULT_RESULTS_ROOT = _common.DEFAULT_RESULTS_ROOT
append_array = _common.append_array
auto_num_class = _common.auto_num_class
build_pretrained_context = _common.build_pretrained_context
class_names = _common.class_names
compute_components_from_batch = _common.compute_components_from_batch
concat_chunks = _common.concat_chunks
ensure_dir = _common.ensure_dir
max_samples_reached = _common.max_samples_reached
metadata_from_loader_dataset = _common.metadata_from_loader_dataset
metadata_slice_for_positions = _common.metadata_slice_for_positions
metadata_summary = _common.metadata_summary
parse_list = _common.parse_list
pooled_basic_components = _common.pooled_basic_components
require_sequential_loader = _common.require_sequential_loader
resolve_path = _common.resolve_path
to_numpy_valid = _common.to_numpy_valid
valid_label_mask = _common.valid_label_mask
write_json = _common.write_json
_pool_tokens = _common._pool_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--analysis-config", default=None, help="Optional YAML config for temporal analysis outputs.")
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", default="hypopnea")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--specific-task", default=None)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--class-names", default="")
    parser.add_argument("--features", default="R,S,U_eeg,U_ecg,U_emg")
    parser.add_argument("--event-label", default="auto")
    parser.add_argument("--event-radius", type=int, default=5)
    parser.add_argument("--baseline-offsets", default="", help="Comma/range baseline offsets for event delta, e.g. -5:-2 or -5,-4,-3,-2.")
    parser.add_argument("--write-raw-event-plot", action="store_true", default=None)
    parser.add_argument("--no-write-raw-event-plot", dest="write_raw_event_plot", action="store_false")
    parser.add_argument("--write-delta-event-plot", action="store_true", default=None)
    parser.add_argument("--no-write-delta-event-plot", dest="write_delta_event_plot", action="store_false")
    parser.add_argument("--write-raw-event-csv", action="store_true", default=None)
    parser.add_argument("--no-write-raw-event-csv", dest="write_raw_event_csv", action="store_false")
    parser.add_argument("--write-delta-event-csv", action="store_true", default=None)
    parser.add_argument("--no-write-delta-event-csv", dest="write_delta_event_csv", action="store_false")
    parser.add_argument("--center-by-session", action="store_true", default=True)
    parser.add_argument("--no-center-by-session", dest="center_by_session", action="store_false")
    parser.add_argument(
        "--coactivation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Also compute event-aligned co-activation among modality C streams.",
    )
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def _load_analysis_config(path: Optional[str]) -> Dict[str, Any]:
    if not path:
        return {}
    cfg_path = resolve_path(path)
    if not cfg_path.exists():
        raise FileNotFoundError(f"analysis config not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"analysis config must be a mapping: {cfg_path}")
    return data


def _cfg_get(cfg: Dict[str, Any], key: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in key.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _coalesce(cli_value: Any, cfg: Dict[str, Any], key: str, default: Any) -> Any:
    return cli_value if cli_value is not None else _cfg_get(cfg, key, default)


def _parse_offsets(raw: Any, default: Tuple[int, int] = (-5, -2)) -> List[int]:
    if raw is None or raw == "":
        lo, hi = default
        return list(range(int(lo), int(hi) + 1))
    if isinstance(raw, (list, tuple)):
        if len(raw) == 2 and all(isinstance(x, (int, float)) for x in raw):
            lo, hi = int(raw[0]), int(raw[1])
            return list(range(min(lo, hi), max(lo, hi) + 1))
        return [int(x) for x in raw]
    raw_s = str(raw).strip()
    if ":" in raw_s:
        lo_s, hi_s = raw_s.split(":", 1)
        lo, hi = int(lo_s), int(hi_s)
        return list(range(min(lo, hi), max(lo, hi) + 1))
    return [int(x.strip()) for x in raw_s.split(",") if x.strip()]


@torch.no_grad()
def _extract(cli: argparse.Namespace, features: List[str]) -> Dict[str, np.ndarray]:
    ctx = build_pretrained_context(cli, split=cli.split)
    model = ctx.model
    device = ctx.device
    require_sequential_loader(ctx.loader, analysis_name=f"synergy_temporal:{cli.split}")
    chunks: Dict[str, List[np.ndarray]] = {
        "label": [],
        "session": [],
        "subject": [],
        "subject_group": [],
        "subject_raw": [],
        "time_index": [],
    }
    for feat in features:
        chunks[feat] = []
    modalities = [str(modality).lower() for modality in getattr(model, "modalities", [])]
    if cli.coactivation:
        for modality in modalities:
            chunks[f"C_{modality}"] = []

    dataset_meta = metadata_from_loader_dataset(ctx.loader.dataset)
    total = 0
    cursor = 0
    for batch in tqdm(ctx.loader, desc=f"temporal:{cli.split}:{cli.dataset}:{cli.task}:{cli.variant}"):
        comps, labels, _availability = compute_components_from_batch(model, batch, device)
        valid = valid_label_mask(labels, int(cli.num_class))
        batch_n = int(labels.shape[0])
        if int(valid.sum().item()) == 0:
            cursor += batch_n
            continue
        valid_np = valid.detach().cpu().numpy().astype(bool)
        positions = np.arange(cursor, cursor + batch_n, dtype=np.int64)[valid_np]
        meta = metadata_slice_for_positions(dataset_meta, positions)
        pooled = pooled_basic_components(model, comps)

        y_now = labels.detach()[valid].cpu().numpy().astype(np.int64)
        y_meta = np.asarray(meta["y_meta"], dtype=np.int64)
        if y_meta.shape[0] == y_now.shape[0] and not np.array_equal(y_meta, y_now):
            mismatch = float(np.mean(y_meta != y_now) * 100.0)
            raise RuntimeError(
                f"{cli.split}: dataset metadata labels mismatch batch labels "
                f"({mismatch:.2f}%). Refusing to run temporal analysis with "
                "misaligned metadata."
            )
        append_array(chunks, "label", y_now)
        append_array(chunks, "session", meta["session_id"].astype(object))
        append_array(chunks, "subject", meta["subject_id"].astype(object))
        append_array(chunks, "subject_group", meta["subject_group"].astype(object))
        append_array(chunks, "subject_raw", meta["subject_raw"].astype(object))
        append_array(chunks, "time_index", np.asarray(meta["time_index"]))
        for feat in features:
            if feat in pooled:
                append_array(chunks, feat, to_numpy_valid(pooled[feat], valid))
        if cli.coactivation:
            for modality, value in zip(modalities, list(comps.get("C", []))):
                append_array(
                    chunks,
                    f"C_{modality}",
                    to_numpy_valid(_pool_tokens(value), valid),
                )

        total += int(valid.sum().item())
        cursor += batch_n
        if max_samples_reached(total, cli.max_samples):
            break

    arrays = concat_chunks(chunks)
    if "label" not in arrays:
        raise RuntimeError("No valid windows extracted for temporal dynamics.")
    return arrays


def _session_center(x: np.ndarray, sessions: np.ndarray) -> np.ndarray:
    out = np.asarray(x, dtype=np.float32).copy()
    for sid in np.unique(sessions.astype(str)):
        mask = sessions.astype(str) == sid
        if np.any(mask):
            out[mask] -= out[mask].mean(axis=0, keepdims=True)
    return out


def _feature_norms(arrays: Dict[str, np.ndarray], features: List[str], *, center: bool) -> Dict[str, np.ndarray]:
    sessions = arrays["session"]
    norms: Dict[str, np.ndarray] = {}
    for feat in features:
        if feat not in arrays:
            continue
        x = arrays[feat]
        if center:
            x = _session_center(x, sessions)
        norms[feat] = np.linalg.norm(x, axis=1)
    return norms


def _write_label_stats(
    path: Path,
    arrays: Dict[str, np.ndarray],
    norms: Dict[str, np.ndarray],
    names: List[str],
) -> None:
    labels = arrays["label"].astype(np.int64)
    rows: List[Dict[str, object]] = []
    for feat, vals in norms.items():
        for label in sorted(np.unique(labels).tolist()):
            mask = labels == label
            rows.append(
                {
                    "feature": feat,
                    "label": int(label),
                    "label_name": names[label] if 0 <= label < len(names) else str(label),
                    "n": int(mask.sum()),
                    "mean_norm": float(vals[mask].mean()) if np.any(mask) else float("nan"),
                    "std_norm": float(vals[mask].std()) if np.any(mask) else float("nan"),
                }
            )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "label", "label_name", "n", "mean_norm", "std_norm"])
        writer.writeheader()
        writer.writerows(rows)


def _contiguous_session_orders(
    sessions: np.ndarray,
    time_index: np.ndarray,
    *,
    min_length: int = 1,
) -> List[np.ndarray]:
    """Return time-sorted, strictly contiguous runs within each session.

    Invalid-label filtering can remove windows (notably in PhysioNet arousal).
    Splitting whenever the stride-grid index does not increase by exactly one
    prevents a removed interval from becoming a false transition or event
    neighbor.
    """
    session_text = np.asarray(sessions).astype(str)
    time = np.asarray(time_index, dtype=np.int64)
    runs: List[np.ndarray] = []
    for sid in np.unique(session_text):
        indices = np.where(session_text == sid)[0]
        if indices.size == 0:
            continue
        order = indices[np.argsort(time[indices], kind="stable")]
        boundaries = np.where(np.diff(time[order]) != 1)[0] + 1
        for run in np.split(order, boundaries):
            if int(run.size) >= int(min_length):
                runs.append(run)
    return runs


def _transition_mask(labels: np.ndarray, sessions: np.ndarray, time_index: np.ndarray) -> np.ndarray:
    out = np.zeros(labels.shape[0], dtype=bool)
    for order in _contiguous_session_orders(sessions, time_index, min_length=2):
        y = labels[order]
        change = np.zeros(order.shape[0], dtype=bool)
        change[1:] |= y[1:] != y[:-1]
        change[:-1] |= y[:-1] != y[1:]
        out[order] = change
    return out


def _write_transition_stats(path: Path, arrays: Dict[str, np.ndarray], norms: Dict[str, np.ndarray]) -> None:
    labels = arrays["label"].astype(np.int64)
    sessions = arrays["session"]
    time_index = arrays["time_index"]
    trans = _transition_mask(labels, sessions, time_index)
    rows: List[Dict[str, object]] = []
    for feat, vals in norms.items():
        for group, mask in [("stable", ~trans), ("transition", trans)]:
            rows.append(
                {
                    "feature": feat,
                    "group": group,
                    "n": int(mask.sum()),
                    "mean_norm": float(vals[mask].mean()) if np.any(mask) else float("nan"),
                    "std_norm": float(vals[mask].std()) if np.any(mask) else float("nan"),
                }
            )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "group", "n", "mean_norm", "std_norm"])
        writer.writeheader()
        writer.writerows(rows)


def _resolve_event_label(raw: str, num_class: int) -> Optional[int]:
    raw_s = str(raw).strip().lower()
    if raw_s in {"", "none", "null"}:
        return None
    if raw_s == "auto":
        return 1 if int(num_class) == 2 else None
    return int(raw_s)


def _resolve_event_labels(raw: str, num_class: int) -> List[int]:
    raw_s = str(raw).strip().lower()
    if raw_s in {"", "none", "null"}:
        return []
    if raw_s == "all" or (raw_s == "auto" and int(num_class) > 2):
        return list(range(int(num_class)))
    one = _resolve_event_label(raw, num_class)
    return [] if one is None else [int(one)]


def _safe_name(text: object) -> str:
    raw = str(text).strip().lower()
    out = []
    for ch in raw:
        if ch.isalnum() or ch in {"_", "-"}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out).strip("_") or "label"


def _summarize_values(values: Dict[Tuple[str, int], List[float]], value_name: str) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    mean_key = f"mean_{value_name}"
    std_key = f"std_{value_name}"
    low_key = f"ci95_low_{value_name}"
    high_key = f"ci95_high_{value_name}"
    for (feat, offset), vals in sorted(values.items(), key=lambda x: (x[0][0], x[0][1])):
        arr = np.asarray(vals, dtype=np.float64)
        if arr.size:
            mean = float(arr.mean())
            std = float(arr.std(ddof=0))
            if arr.size > 1:
                sem = float(arr.std(ddof=1) / np.sqrt(arr.size))
                low = mean - 1.96 * sem
                high = mean + 1.96 * sem
            else:
                low = mean
                high = mean
        else:
            mean = float("nan")
            std = float("nan")
            low = float("nan")
            high = float("nan")
        rows.append(
            {
                "feature": feat,
                "offset": int(offset),
                "n": int(arr.size),
                mean_key: mean,
                std_key: std,
                low_key: low,
                high_key: high,
            }
        )
    return rows


def _event_aligned_rows(
    arrays: Dict[str, np.ndarray],
    norms: Dict[str, np.ndarray],
    *,
    event_label: int,
    radius: int,
    baseline_offsets: List[int],
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    labels = arrays["label"].astype(np.int64)
    sessions = arrays["session"]
    time_index = arrays["time_index"]
    raw_values: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    delta_values: Dict[Tuple[str, int], List[float]] = defaultdict(list)
    for order in _contiguous_session_orders(sessions, time_index, min_length=2):
        y = labels[order]
        onset_positions = np.where((y == event_label) & np.r_[True, y[:-1] != event_label])[0]
        for pos in onset_positions:
            per_feature_traj: Dict[str, Dict[int, float]] = defaultdict(dict)
            for offset in range(-radius, radius + 1):
                local = pos + offset
                if local < 0 or local >= order.shape[0]:
                    continue
                row_idx = order[local]
                for feat, vals in norms.items():
                    value = float(vals[row_idx])
                    raw_values[(feat, offset)].append(value)
                    per_feature_traj[feat][offset] = value
            for feat, traj in per_feature_traj.items():
                base_vals = [traj[o] for o in baseline_offsets if o in traj]
                if not base_vals:
                    continue
                baseline = float(np.mean(base_vals))
                for offset, value in traj.items():
                    delta_values[(feat, offset)].append(float(value - baseline))
    return _summarize_values(raw_values, "norm"), _summarize_values(delta_values, "delta")


def _write_event_plot(path: Path, rows: List[Dict[str, object]], *, value_name: str, ylabel: str) -> None:
    if not rows:
        return
    features = sorted({str(r["feature"]) for r in rows})
    mean_key = f"mean_{value_name}"
    low_key = f"ci95_low_{value_name}"
    high_key = f"ci95_high_{value_name}"
    plt.figure(figsize=(9.0, 5.0), dpi=160)
    for feat in features:
        sub = [r for r in rows if r["feature"] == feat]
        xs = np.asarray([int(r["offset"]) for r in sub])
        ys = np.asarray([float(r[mean_key]) for r in sub])
        lows = np.asarray([float(r.get(low_key, np.nan)) for r in sub])
        highs = np.asarray([float(r.get(high_key, np.nan)) for r in sub])
        plt.plot(xs, ys, marker="o", linewidth=1.7, label=feat)
        if np.all(np.isfinite(lows)) and np.all(np.isfinite(highs)):
            plt.fill_between(xs, lows, highs, alpha=0.15)
    if value_name == "delta":
        plt.axhline(0, color="black", linestyle=":", linewidth=1.0, alpha=0.65)
    plt.axvline(0, color="black", linestyle="--", linewidth=1.0, alpha=0.55)
    plt.xlabel("Window offset from event onset")
    plt.ylabel(ylabel)
    plt.legend(ncol=3, fontsize=8)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _coactivation_rows(
    arrays: Dict[str, np.ndarray],
    norms: Dict[str, np.ndarray],
    *,
    event_label: int,
    radius: int,
    baseline_offsets: List[int],
    modality_features: List[str],
) -> List[Dict[str, object]]:
    """Event-level positive C-stream deltas and pair co-activation rates."""
    labels = arrays["label"].astype(np.int64)
    sessions = arrays["session"].astype(str)
    time_index = arrays["time_index"]
    pairs = [
        (left, right)
        for index, left in enumerate(modality_features)
        for right in modality_features[index + 1 :]
    ]
    values: Dict[int, List[Dict[str, float]]] = defaultdict(list)
    for order in _contiguous_session_orders(sessions, time_index, min_length=2):
        session_labels = labels[order]
        onsets = np.where(
            (session_labels == event_label)
            & np.r_[True, session_labels[:-1] != event_label]
        )[0]
        for onset in onsets:
            trajectory: Dict[str, Dict[int, float]] = defaultdict(dict)
            for offset in range(-radius, radius + 1):
                local = onset + offset
                if not 0 <= local < len(order):
                    continue
                row = order[local]
                for feature in modality_features:
                    trajectory[feature][offset] = float(norms[feature][row])
            baselines = {
                feature: float(np.mean([trajectory[feature][offset] for offset in baseline_offsets]))
                for feature in modality_features
                if all(offset in trajectory[feature] for offset in baseline_offsets)
            }
            for offset in range(-radius, radius + 1):
                deltas = {
                    feature: trajectory[feature][offset] - baselines[feature]
                    for feature in baselines
                    if offset in trajectory[feature]
                }
                if len(deltas) < 2:
                    continue
                active = sum(value > 0.0 for value in deltas.values())
                row_values: Dict[str, float] = {
                    "active_count": float(active),
                    "coactive_ge2": float(active >= 2),
                }
                for left, right in pairs:
                    if left not in deltas or right not in deltas:
                        continue
                    label = f"{left[2:]}_{right[2:]}"
                    row_values[f"pair_positive_{label}"] = float(
                        deltas[left] > 0.0 and deltas[right] > 0.0
                    )
                    row_values[f"pair_strength_{label}"] = float(
                        math.sqrt(max(0.0, deltas[left]) * max(0.0, deltas[right]))
                    )
                values[offset].append(row_values)

    rows: List[Dict[str, object]] = []
    for offset, samples in sorted(values.items()):
        row: Dict[str, object] = {"offset": int(offset), "n": int(len(samples))}
        for key in sorted({key for sample in samples for key in sample}):
            array = np.asarray([sample.get(key, np.nan) for sample in samples], dtype=np.float64)
            row[f"mean_{key}"] = float(np.nanmean(array))
        rows.append(row)
    return rows


def _write_variable_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot_coactivation(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    ordered = sorted(rows, key=lambda row: int(row["offset"]))
    x = np.asarray([int(row["offset"]) for row in ordered])
    y = np.asarray([float(row.get("mean_coactive_ge2", np.nan)) for row in ordered])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(x, y, marker="o", linewidth=2.0, color="#1f6f8b")
    ax.axvline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Window offset from event onset")
    ax.set_ylabel("P(at least 2 positive C deltas)")
    ax.set_title("Event-aligned modality-change co-activation")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    cli = parse_args()
    analysis_cfg = _load_analysis_config(cli.analysis_config)
    cli.num_class = int(cli.num_class or auto_num_class(cli.dataset, cli.task))
    if cli.specific_task is None:
        cli.specific_task = cli.task
    features = parse_list(cli.features)
    names = class_names(cli.num_class, cli.class_names)
    write_raw_event_csv = bool(_coalesce(cli.write_raw_event_csv, analysis_cfg, "outputs.write_raw_event_csv", True))
    write_raw_event_plot = bool(_coalesce(cli.write_raw_event_plot, analysis_cfg, "outputs.write_raw_event_plot", False))
    write_delta_event_csv = bool(_coalesce(cli.write_delta_event_csv, analysis_cfg, "outputs.write_delta_event_csv", True))
    write_delta_event_plot = bool(_coalesce(cli.write_delta_event_plot, analysis_cfg, "outputs.write_delta_event_plot", True))
    write_label_stats = bool(_cfg_get(analysis_cfg, "outputs.write_label_stats", True))
    write_transition_stats = bool(_cfg_get(analysis_cfg, "outputs.write_transition_stats", True))
    baseline_offsets = _parse_offsets(
        cli.baseline_offsets or _cfg_get(analysis_cfg, "event.baseline_offsets", None),
        default=(-int(cli.event_radius), -2),
    )
    out_dir = (
        resolve_path(cli.output_dir)
        if cli.output_dir
        else DEFAULT_RESULTS_ROOT / "synergy_temporal_dynamics" / f"{cli.dataset}_{cli.task}" / cli.variant
    )
    ensure_dir(out_dir)

    arrays = _extract(cli, features)
    modality_features = sorted(key for key in arrays if key.startswith("C_"))
    analysis_features = features + modality_features
    norms = _feature_norms(arrays, analysis_features, center=bool(cli.center_by_session))

    label_csv = out_dir / "synergy_temporal_by_label.csv"
    transition_csv = out_dir / "synergy_temporal_transition.csv"
    if write_label_stats:
        _write_label_stats(label_csv, arrays, norms, names)
    if write_transition_stats:
        _write_transition_stats(transition_csv, arrays, norms)

    event_labels = _resolve_event_labels(cli.event_label, cli.num_class)
    event_outputs: List[Dict[str, object]] = []
    for event_label in event_labels:
        label_name = names[event_label] if 0 <= event_label < len(names) else str(event_label)
        event_out_dir = out_dir / f"label_{event_label}_{_safe_name(label_name)}"
        ensure_dir(event_out_dir)
        raw_rows, delta_rows = _event_aligned_rows(
            arrays,
            norms,
            event_label=event_label,
            radius=int(cli.event_radius),
            baseline_offsets=baseline_offsets,
        )
        event_csv = None
        event_delta_csv = None
        coactivation_csv = None
        if write_raw_event_csv:
            event_csv = event_out_dir / "synergy_event_aligned_raw.csv"
            with event_csv.open("w", newline="", encoding="utf-8") as f:
                fieldnames = ["feature", "offset", "n", "mean_norm", "std_norm", "ci95_low_norm", "ci95_high_norm"]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(raw_rows)
        if write_raw_event_plot:
            _write_event_plot(
                event_out_dir / "synergy_event_aligned_raw.png",
                raw_rows,
                value_name="norm",
                ylabel="Session-centered component norm",
            )
        if write_delta_event_csv:
            event_delta_csv = event_out_dir / "synergy_event_aligned_delta.csv"
            with event_delta_csv.open("w", newline="", encoding="utf-8") as f:
                fieldnames = [
                    "feature",
                    "offset",
                    "n",
                    "mean_delta",
                    "std_delta",
                    "ci95_low_delta",
                    "ci95_high_delta",
                ]
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(delta_rows)
        if write_delta_event_plot:
            _write_event_plot(
                event_out_dir / "synergy_event_aligned_delta.png",
                delta_rows,
                value_name="delta",
                ylabel="Delta component norm from pre-event baseline",
            )
        coactivation_rows: List[Dict[str, object]] = []
        if cli.coactivation and len(modality_features) >= 2:
            coactivation_rows = _coactivation_rows(
                arrays,
                norms,
                event_label=event_label,
                radius=int(cli.event_radius),
                baseline_offsets=baseline_offsets,
                modality_features=modality_features,
            )
            coactivation_csv = event_out_dir / "modality_coactivation_event_aligned.csv"
            _write_variable_csv(coactivation_csv, coactivation_rows)
            _plot_coactivation(
                event_out_dir / "modality_coactivation_event_aligned.png",
                coactivation_rows,
            )
        event_outputs.append(
            {
                "event_label": int(event_label),
                "event_label_name": str(label_name),
                "output_dir": str(event_out_dir),
                "event_csv": str(event_csv) if event_csv else None,
                "event_delta_csv": str(event_delta_csv) if event_delta_csv else None,
                "coactivation_csv": str(coactivation_csv) if coactivation_csv else None,
                "n_raw_rows": len(raw_rows),
                "n_delta_rows": len(delta_rows),
                "n_coactivation_rows": len(coactivation_rows),
            }
        )
        if event_csv:
            print(f"[OK] wrote {event_csv}")
        if event_delta_csv:
            print(f"[OK] wrote {event_delta_csv}")

    write_json(
        out_dir / "synergy_temporal_dynamics_meta.json",
        {
            "dataset": cli.dataset,
            "task": cli.task,
            "variant": cli.variant,
            "split": cli.split,
            "features": features,
            "modality_change_features": modality_features,
            "coactivation": bool(cli.coactivation),
            "center_by_session": bool(cli.center_by_session),
            "event_label_request": str(cli.event_label),
            "event_labels": event_labels,
            "event_radius": int(cli.event_radius),
            "baseline_offsets": baseline_offsets,
            "analysis_config": str(resolve_path(cli.analysis_config)) if cli.analysis_config else None,
            "outputs": {
                "write_label_stats": write_label_stats,
                "write_transition_stats": write_transition_stats,
                "write_raw_event_csv": write_raw_event_csv,
                "write_raw_event_plot": write_raw_event_plot,
                "write_delta_event_csv": write_delta_event_csv,
                "write_delta_event_plot": write_delta_event_plot,
            },
            "label_csv": str(label_csv),
            "transition_csv": str(transition_csv),
            "event_outputs": event_outputs,
            "metadata": metadata_summary(arrays),
            "note": (
                "Norms are computed after optional session-centering. Transition and event "
                "alignment operate only on strictly consecutive stride-grid windows within a "
                "session; gaps split the sequence. Delta rows subtract each event's pre-event "
                "baseline offsets. Confidence intervals treat event onsets as observations and "
                "are descriptive rather than subject-clustered inference."
            ),
        },
    )
    if write_label_stats:
        print(f"[OK] wrote {label_csv}")
    if write_transition_stats:
        print(f"[OK] wrote {transition_csv}")


if __name__ == "__main__":
    main()
