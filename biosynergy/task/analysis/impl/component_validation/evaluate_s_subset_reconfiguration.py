#!/usr/bin/env python3
"""Evaluate whether S reconfigures with modality-subset availability.

This analysis is designed for the "S is a coordination-related joint
representation" claim.  It does not assume that a 2-modality S should match the
full 3-modality S.  Instead, it asks whether S geometry changes systematically
with the available modality relation, and contrasts that behavior against R
(expected to be more subset-stable) and U_m (expected to be modality-local).

The analysis runs frozen inference only.  For the same test samples, it forwards
the model under several availability masks:

    full, ecg+eeg, ecg+emg, eeg+emg, ecg_only, eeg_only, emg_only

Then it computes CKA/cosine/L2 similarity among the pooled R/S/U_m embeddings
from those conditions.  Summary scores:

    delta_multi(S) = mean CKA(S_full, S_pair) - mean CKA(S_full, S_single)
    pair_specificity(S) = 1 - mean pairwise CKA among 2-modality S conditions
    nearest_pair(S) = argmax_pair CKA(S_full, S_pair)

Optional subject-stratified CKA computes the same metric within each subject and
averages across subjects, which is a conservative check against subject-level
structure dominating the global CKA.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

try:
    from . import common as _common
except ImportError:  # Direct script execution.
    import common as _common

DEFAULT_RESULTS_ROOT = _common.DEFAULT_RESULTS_ROOT
append_array = _common.append_array
auto_num_class = _common.auto_num_class
availability_for_intervention = _common.availability_for_intervention
build_pretrained_context = _common.build_pretrained_context
class_names = _common.class_names
compute_components_from_batch = _common.compute_components_from_batch
concat_chunks = _common.concat_chunks
cosine_stats_np = _common.cosine_stats_np
ensure_dir = _common.ensure_dir
l2_stats_np = _common.l2_stats_np
linear_cka_np = _common.linear_cka_np
max_samples_reached = _common.max_samples_reached
metadata_from_loader_dataset = _common.metadata_from_loader_dataset
metadata_slice_for_positions = _common.metadata_slice_for_positions
parse_list = _common.parse_list
pooled_basic_components = _common.pooled_basic_components
require_sequential_loader = _common.require_sequential_loader
resolve_path = _common.resolve_path
to_numpy_valid = _common.to_numpy_valid
valid_label_mask = _common.valid_label_mask
write_json = _common.write_json


DEFAULT_CONDITIONS = [
    "full",
    "ecg+eeg",
    "ecg+emg",
    "eeg+emg",
    "ecg_only",
    "eeg_only",
    "emg_only",
]

CORE_COMPONENTS = ["R", "S"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", default="sleep_stage")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--split", default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--class-names", default="")
    parser.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--subject-stratified", action="store_true")
    parser.add_argument("--min-subject-samples", type=int, default=8)
    parser.add_argument("--random-baseline-permutations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--save-features", action="store_true")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def _condition_modalities(condition: str, modalities: Sequence[str]) -> List[str]:
    cond = str(condition).strip().lower()
    mods = [str(m).lower() for m in modalities]
    if cond in {"full", "all", "none"}:
        return list(mods)
    if cond.startswith("no_"):
        removed = cond[len("no_") :]
        return [m for m in mods if m != removed]
    if cond.endswith("_only"):
        return [cond[: -len("_only")]]
    if "+" in cond:
        return [m.strip() for m in cond.split("+") if m.strip()]
    return [cond]


def _condition_kind(condition: str, modalities: Sequence[str]) -> str:
    n = len(_condition_modalities(condition, modalities))
    total = len(modalities)
    if n >= total:
        return "full"
    if n == 2:
        return "pair"
    if n == 1:
        return "single"
    if n == 0:
        return "empty"
    return f"{n}modal"


def _component_modality(component: str) -> Optional[str]:
    if component.startswith("U_"):
        return component[len("U_") :].lower()
    return None


def _component_present(component: str, condition: str, modalities: Sequence[str]) -> bool:
    mod = _component_modality(component)
    if mod is None:
        return True
    return mod in set(_condition_modalities(condition, modalities))


def _mean_norm(x: np.ndarray) -> float:
    if x.size == 0:
        return float("nan")
    return float(np.linalg.norm(np.asarray(x, dtype=np.float64), axis=1).mean())


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _subject_cka_stats(
    x: np.ndarray,
    y: np.ndarray,
    subject_ids: Optional[np.ndarray],
    *,
    min_subject_samples: int,
) -> Dict[str, float | int]:
    if subject_ids is None:
        return {
            "subject_cka_mean": float("nan"),
            "subject_cka_std": float("nan"),
            "subject_cka_n": 0,
        }
    subj = np.asarray(subject_ids)
    vals: List[float] = []
    for sid in np.unique(subj):
        idx = np.where(subj == sid)[0]
        if idx.shape[0] < int(min_subject_samples):
            continue
        val = linear_cka_np(x[idx], y[idx])
        if np.isfinite(val):
            vals.append(float(val))
    if not vals:
        return {
            "subject_cka_mean": float("nan"),
            "subject_cka_std": float("nan"),
            "subject_cka_n": 0,
        }
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "subject_cka_mean": float(arr.mean()),
        "subject_cka_std": float(arr.std()),
        "subject_cka_n": int(arr.shape[0]),
    }


def _random_baseline_stats(
    x: np.ndarray,
    *,
    rng: np.random.Generator,
    permutations: int,
) -> Dict[str, float | int]:
    vals: List[float] = []
    n = int(x.shape[0])
    if n < 2 or int(permutations) <= 0:
        return {"random_perm_cka_mean": float("nan"), "random_perm_cka_std": float("nan"), "random_perm_n": 0}
    base = np.asarray(x, dtype=np.float32)
    for _ in range(int(permutations)):
        perm = rng.permutation(n)
        if np.all(perm == np.arange(n)) and n > 1:
            perm = np.roll(perm, 1)
        val = linear_cka_np(base, base[perm])
        if np.isfinite(val):
            vals.append(float(val))
    if not vals:
        return {"random_perm_cka_mean": float("nan"), "random_perm_cka_std": float("nan"), "random_perm_n": 0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "random_perm_cka_mean": float(arr.mean()),
        "random_perm_cka_std": float(arr.std()),
        "random_perm_n": int(arr.shape[0]),
    }


def _similarity_rows(
    arrays: Dict[str, np.ndarray],
    *,
    dataset: str,
    task: str,
    variant: str,
    split: str,
    conditions: Sequence[str],
    modalities: Sequence[str],
    subject_ids: Optional[np.ndarray],
    min_subject_samples: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    components = CORE_COMPONENTS + [f"U_{m}" for m in modalities]
    for component in components:
        for cond_a in conditions:
            key_a = f"{cond_a}::{component}"
            if key_a not in arrays:
                continue
            for cond_b in conditions:
                key_b = f"{cond_b}::{component}"
                if key_b not in arrays:
                    continue
                x = np.asarray(arrays[key_a], dtype=np.float32)
                y = np.asarray(arrays[key_b], dtype=np.float32)
                n = min(x.shape[0], y.shape[0])
                if n < 2:
                    continue
                x = x[:n]
                y = y[:n]
                subj = subject_ids[:n] if subject_ids is not None and len(subject_ids) >= n else None
                present_a = _component_present(component, cond_a, modalities)
                present_b = _component_present(component, cond_b, modalities)
                row: Dict[str, Any] = {
                    "dataset": dataset,
                    "task": task,
                    "dataset_task": f"{dataset}_{task}",
                    "variant": variant,
                    "split": split,
                    "component": component,
                    "condition_a": cond_a,
                    "condition_b": cond_b,
                    "condition_kind_a": _condition_kind(cond_a, modalities),
                    "condition_kind_b": _condition_kind(cond_b, modalities),
                    "component_present_a": int(bool(present_a)),
                    "component_present_b": int(bool(present_b)),
                    "n": int(n),
                    "cka": float(1.0 if cond_a == cond_b else linear_cka_np(x, y)),
                    **({"mean_cosine": 1.0, "std_cosine": 0.0} if cond_a == cond_b else cosine_stats_np(x, y)),
                    **({"mean_l2": 0.0, "std_l2": 0.0} if cond_a == cond_b else l2_stats_np(x, y)),
                    "mean_norm_a": _mean_norm(x),
                    "mean_norm_b": _mean_norm(y),
                }
                row.update(
                    _subject_cka_stats(
                        x,
                        y,
                        subj,
                        min_subject_samples=int(min_subject_samples),
                    )
                )
                rows.append(row)
    return rows


def _lookup_cka(df: pd.DataFrame, component: str, a: str, b: str) -> float:
    sub = df[
        df["component"].astype(str).eq(component)
        & df["condition_a"].astype(str).eq(a)
        & df["condition_b"].astype(str).eq(b)
    ]
    if sub.empty:
        return float("nan")
    return float(sub.iloc[0]["cka"])


def _summary_rows(
    sim_df: pd.DataFrame,
    arrays: Dict[str, np.ndarray],
    *,
    dataset: str,
    task: str,
    variant: str,
    split: str,
    conditions: Sequence[str],
    modalities: Sequence[str],
    random_baseline_permutations: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    pair_conditions = [c for c in conditions if _condition_kind(c, modalities) == "pair"]
    single_conditions = [c for c in conditions if _condition_kind(c, modalities) == "single"]
    rng = np.random.default_rng(int(seed))
    components = CORE_COMPONENTS + [f"U_{m}" for m in modalities]
    for component in components:
        full_pair = np.asarray([_lookup_cka(sim_df, component, "full", c) for c in pair_conditions], dtype=float)
        full_single = np.asarray([_lookup_cka(sim_df, component, "full", c) for c in single_conditions], dtype=float)
        full_pair_valid = full_pair[np.isfinite(full_pair)]
        full_single_valid = full_single[np.isfinite(full_single)]
        pair_pair_vals: List[float] = []
        for i, a in enumerate(pair_conditions):
            for b in pair_conditions[i + 1 :]:
                val = _lookup_cka(sim_df, component, a, b)
                if np.isfinite(val):
                    pair_pair_vals.append(float(val))
        nearest_pair = ""
        nearest_pair_cka = float("nan")
        if full_pair_valid.size:
            finite_pairs = [(c, _lookup_cka(sim_df, component, "full", c)) for c in pair_conditions]
            finite_pairs = [(c, v) for c, v in finite_pairs if np.isfinite(v)]
            if finite_pairs:
                nearest_pair, nearest_pair_cka = max(finite_pairs, key=lambda item: item[1])
        row: Dict[str, Any] = {
            "dataset": dataset,
            "task": task,
            "dataset_task": f"{dataset}_{task}",
            "variant": variant,
            "split": split,
            "component": component,
            "mean_full_pair_cka": float(np.mean(full_pair_valid)) if full_pair_valid.size else float("nan"),
            "mean_full_single_cka": float(np.mean(full_single_valid)) if full_single_valid.size else float("nan"),
            "delta_multi": (
                float(np.mean(full_pair_valid) - np.mean(full_single_valid))
                if full_pair_valid.size and full_single_valid.size
                else float("nan")
            ),
            "mean_pair_pair_cka": float(np.mean(pair_pair_vals)) if pair_pair_vals else float("nan"),
            "pair_specificity": float(1.0 - np.mean(pair_pair_vals)) if pair_pair_vals else float("nan"),
            "nearest_pair": nearest_pair,
            "nearest_pair_cka": float(nearest_pair_cka),
            "n_pair_conditions": int(len(full_pair_valid)),
            "n_single_conditions": int(len(full_single_valid)),
        }
        key_full = f"full::{component}"
        if key_full in arrays:
            row.update(
                _random_baseline_stats(
                    arrays[key_full],
                    rng=rng,
                    permutations=int(random_baseline_permutations),
                )
            )
        mod = _component_modality(component)
        if mod is not None:
            present_conditions = [c for c in conditions if c != "full" and _component_present(component, c, modalities)]
            absent_conditions = [c for c in conditions if c != "full" and not _component_present(component, c, modalities)]
            present_vals = np.asarray([_lookup_cka(sim_df, component, "full", c) for c in present_conditions], dtype=float)
            present_vals = present_vals[np.isfinite(present_vals)]
            row["mean_full_present_subset_cka"] = float(np.mean(present_vals)) if present_vals.size else float("nan")
            full_norm = _mean_norm(arrays[key_full]) if key_full in arrays else float("nan")
            absent_norm_ratios: List[float] = []
            for cond in absent_conditions:
                key = f"{cond}::{component}"
                if key in arrays and np.isfinite(full_norm) and full_norm > 1e-12:
                    absent_norm_ratios.append(_mean_norm(arrays[key]) / full_norm)
            row["mean_absent_norm_ratio"] = float(np.mean(absent_norm_ratios)) if absent_norm_ratios else float("nan")
        rows.append(row)
    return rows


def _plot_component_heatmap(
    sim_df: pd.DataFrame,
    *,
    component: str,
    conditions: Sequence[str],
    output_dir: Path,
) -> None:
    sub = sim_df[sim_df["component"].astype(str).eq(component)].copy()
    if sub.empty:
        return
    mat = np.full((len(conditions), len(conditions)), np.nan, dtype=np.float64)
    idx = {c: i for i, c in enumerate(conditions)}
    for row in sub.to_dict("records"):
        a = str(row["condition_a"])
        b = str(row["condition_b"])
        if a in idx and b in idx:
            mat[idx[a], idx[b]] = float(row["cka"])
    fig, ax = plt.subplots(figsize=(7.0, 6.2))
    im = ax.imshow(mat, vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(conditions)))
    ax.set_yticks(range(len(conditions)))
    ax.set_xticklabels(conditions, rotation=35, ha="right")
    ax.set_yticklabels(conditions)
    for i in range(len(conditions)):
        for j in range(len(conditions)):
            val = mat[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=7, color="white" if val > 0.5 else "black")
    ax.set_title(f"{component} subset reconfiguration CKA")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Linear CKA")
    fig.tight_layout()
    fig.savefig(output_dir / f"{component.lower()}_subset_reconfiguration_cka_heatmap.png", dpi=220)
    plt.close(fig)


def _plot_delta_multi(summary_df: pd.DataFrame, output_dir: Path) -> None:
    if summary_df.empty or "delta_multi" not in summary_df:
        return
    order = ["R", "S", "U_ecg", "U_eeg", "U_emg"]
    plot_df = summary_df[summary_df["component"].isin(order)].copy()
    if plot_df.empty:
        return
    plot_df["component"] = pd.Categorical(plot_df["component"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("component")
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    vals = plot_df["delta_multi"].to_numpy(dtype=float)
    labels = plot_df["component"].astype(str).tolist()
    colors = ["#718096" if lab != "S" else "#D97706" for lab in labels]
    ax.bar(labels, vals, color=colors)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel(r"$\Delta_{\mathrm{multi}}$")
    ax.set_title("Full-to-pair vs full-to-single CKA")
    for i, val in enumerate(vals):
        if np.isfinite(val):
            ax.text(i, val + (0.01 if val >= 0 else -0.01), f"{val:+.2f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "delta_multi_by_component.png", dpi=220)
    plt.close(fig)


@torch.no_grad()
def main() -> None:
    cli = parse_args()
    cli.num_class = int(cli.num_class or auto_num_class(cli.dataset, cli.task))
    names = class_names(cli.num_class, cli.class_names)
    conditions = parse_list(cli.conditions)
    if "full" not in [c.lower() for c in conditions]:
        conditions = ["full"] + conditions
    conditions = [c.lower() for c in conditions]

    dataset_task = f"{cli.dataset}_{cli.task}"
    out_dir = (
        resolve_path(cli.output_dir)
        if cli.output_dir
        else DEFAULT_RESULTS_ROOT / "s_subset_reconfiguration" / dataset_task / cli.variant
    )
    ensure_dir(out_dir)

    ctx = build_pretrained_context(cli)
    model = ctx.model
    device = ctx.device
    modalities = [str(m).lower() for m in getattr(model, "modalities", [])]
    if not modalities:
        raise RuntimeError("Model does not expose modalities; cannot build subset conditions.")

    if bool(cli.subject_stratified):
        require_sequential_loader(ctx.loader, analysis_name="s_subset_reconfiguration:subject_stratified")
        dataset_meta = metadata_from_loader_dataset(ctx.loader.dataset)
    else:
        dataset_meta = None

    chunks: Dict[str, List[np.ndarray]] = {"y": []}
    meta_chunks: Dict[str, List[np.ndarray]] = {"subject_id": [], "session_id": [], "time_index": []}
    produced = 0
    cursor = 0
    for batch in tqdm(ctx.loader, desc=f"S subset reconfiguration:{dataset_task}:{cli.variant}"):
        full_components, labels, availability = compute_components_from_batch(model, batch, device)
        valid = valid_label_mask(labels, int(cli.num_class))
        if int(valid.sum().item()) == 0:
            cursor += int(full_components["R"].shape[0])
            continue
        append_array(chunks, "y", labels.detach()[valid].cpu().numpy().astype(np.int64))

        bsz = int(full_components["R"].shape[0])
        batch_positions = np.arange(cursor, cursor + bsz, dtype=np.int64)
        if dataset_meta is not None:
            sliced = metadata_slice_for_positions(dataset_meta, batch_positions)
            valid_np = valid.detach().cpu().numpy().astype(bool)
            for key in ("subject_id", "session_id", "time_index"):
                append_array(meta_chunks, key, np.asarray(sliced[key])[valid_np])

        for condition in conditions:
            if condition == "full":
                comps = full_components
                labels_cond = labels
            else:
                avail_sub = availability_for_intervention(model, availability, condition)
                comps, labels_cond, _ = compute_components_from_batch(
                    model,
                    batch,
                    device,
                    availability_override=avail_sub,
                )
            valid_cond = valid & valid_label_mask(labels_cond, int(cli.num_class))
            pooled = pooled_basic_components(model, comps)
            for comp_name, tensor in pooled.items():
                append_array(chunks, f"{condition}::{comp_name}", to_numpy_valid(tensor, valid_cond))

        produced += int(valid.sum().item())
        cursor += bsz
        if max_samples_reached(produced, cli.max_samples):
            break

    arrays = concat_chunks(chunks)
    meta_arrays = concat_chunks(meta_chunks)
    if "full::S" not in arrays:
        raise RuntimeError("No full S embeddings were produced; check loader/checkpoint.")

    n_ref = int(arrays["full::S"].shape[0])
    subject_ids = None
    if bool(cli.subject_stratified) and "subject_id" in meta_arrays:
        subject_ids = np.asarray(meta_arrays["subject_id"])[:n_ref]

    sim_rows = _similarity_rows(
        arrays,
        dataset=cli.dataset,
        task=cli.task,
        variant=cli.variant,
        split=cli.split,
        conditions=conditions,
        modalities=modalities,
        subject_ids=subject_ids,
        min_subject_samples=int(cli.min_subject_samples),
    )
    sim_df = pd.DataFrame(sim_rows)
    sim_csv = out_dir / "s_subset_reconfiguration_similarity.csv"
    sim_df.to_csv(sim_csv, index=False)

    summary_rows = _summary_rows(
        sim_df,
        arrays,
        dataset=cli.dataset,
        task=cli.task,
        variant=cli.variant,
        split=cli.split,
        conditions=conditions,
        modalities=modalities,
        random_baseline_permutations=int(cli.random_baseline_permutations),
        seed=int(cli.seed),
    )
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = out_dir / "s_subset_reconfiguration_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    for component in CORE_COMPONENTS + [f"U_{m}" for m in modalities]:
        _plot_component_heatmap(sim_df, component=component, conditions=conditions, output_dir=out_dir)
    _plot_delta_multi(summary_df, out_dir)

    if cli.save_features:
        save_arrays = {k.replace("::", "__"): v for k, v in arrays.items()}
        for key, value in meta_arrays.items():
            save_arrays[f"meta__{key}"] = value
        np.savez_compressed(out_dir / "s_subset_reconfiguration_features.npz", **save_arrays)

    write_json(
        out_dir / "s_subset_reconfiguration_meta.json",
        {
            "config": str(ctx.config),
            "checkpoint": str(ctx.checkpoint),
            "dataset": cli.dataset,
            "task": cli.task,
            "dataset_task": dataset_task,
            "variant": cli.variant,
            "split": cli.split,
            "num_class": int(cli.num_class),
            "class_names": names,
            "modalities": modalities,
            "conditions": conditions,
            "subject_stratified": bool(cli.subject_stratified),
            "min_subject_samples": int(cli.min_subject_samples),
            "random_baseline_permutations": int(cli.random_baseline_permutations),
            "n": n_ref,
            "similarity_csv": str(sim_csv),
            "summary_csv": str(summary_csv),
            "interpretation": (
                "S subset reconfiguration tests whether S geometry changes with available "
                "modality relations. Positive delta_multi means full S is closer to two-modality "
                "S than to single-modality S. Pair specificity measures whether two-modality "
                "S conditions occupy distinct geometry."
            ),
        },
    )
    print(f"[OK] wrote {sim_csv}")
    print(f"[OK] wrote {summary_csv}")


if __name__ == "__main__":
    main()
