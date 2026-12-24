#!/usr/bin/env python3
"""Evaluate whether R stays geometrically stable under modality subsets."""

from __future__ import annotations

import argparse
import csv
from typing import Dict, List

import numpy as np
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
parse_list = _common.parse_list
pooled_basic_components = _common.pooled_basic_components
resolve_path = _common.resolve_path
to_numpy_valid = _common.to_numpy_valid
valid_label_mask = _common.valid_label_mask
write_json = _common.write_json


DEFAULT_INTERVENTIONS = [
    "full",
    "no_eeg",
    "no_ecg",
    "no_emg",
    "eeg_only",
    "ecg_only",
    "emg_only",
]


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
    parser.add_argument("--interventions", default=",".join(DEFAULT_INTERVENTIONS))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--save-features", action="store_true")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    cli = parse_args()
    cli.num_class = int(cli.num_class or auto_num_class(cli.dataset, cli.task))
    names = class_names(cli.num_class, cli.class_names)
    interventions = parse_list(cli.interventions)
    if "full" not in interventions:
        interventions = ["full"] + interventions

    dataset_task = f"{cli.dataset}_{cli.task}"
    out_dir = (
        resolve_path(cli.output_dir)
        if cli.output_dir
        else DEFAULT_RESULTS_ROOT / "r_subset_stability" / dataset_task / cli.variant
    )
    ensure_dir(out_dir)

    ctx = build_pretrained_context(cli)
    model = ctx.model
    device = ctx.device
    num_class = int(cli.num_class)

    chunks: Dict[str, List[np.ndarray]] = {"y": []}
    produced = 0
    for batch in tqdm(ctx.loader, desc=f"R subset stability:{dataset_task}:{cli.variant}"):
        # Compute full once, then subset variants on the same batch.
        full_components, labels, availability = compute_components_from_batch(
            model,
            batch,
            device,
        )
        valid = valid_label_mask(labels, num_class)
        if int(valid.sum().item()) == 0:
            continue
        append_array(chunks, "y", labels.detach()[valid].cpu().numpy().astype(np.int64))
        pooled_full = pooled_basic_components(model, full_components)["R"]
        append_array(chunks, "full", to_numpy_valid(pooled_full, valid))

        for intervention in interventions:
            if intervention == "full":
                continue
            avail_sub = availability_for_intervention(model, availability, intervention)
            comps, labels_sub, _ = compute_components_from_batch(
                model,
                batch,
                device,
                availability_override=avail_sub,
            )
            valid_sub = valid_label_mask(labels_sub, num_class)
            # Labels are from the same batch; keep common valid rows defensively.
            common_valid = valid & valid_sub
            pooled = pooled_basic_components(model, comps)["R"]
            append_array(chunks, intervention, to_numpy_valid(pooled, common_valid))
            if intervention == interventions[-1]:
                produced += int(common_valid.sum().item())
        if max_samples_reached(produced, cli.max_samples):
            break

    arrays = concat_chunks(chunks)
    if "full" not in arrays:
        raise RuntimeError("No full R embeddings were produced; check loader/checkpoint.")

    rows = []
    full = arrays["full"]
    for intervention in interventions:
        if intervention not in arrays:
            continue
        arr = arrays[intervention]
        n = min(full.shape[0], arr.shape[0])
        x = full[:n]
        y = arr[:n]
        row = {
            "dataset": cli.dataset,
            "task": cli.task,
            "variant": cli.variant,
            "split": cli.split,
            "intervention": intervention,
            "n": int(n),
            "cka_to_full": float(1.0 if intervention == "full" else linear_cka_np(x, y)),
            **({"mean_cosine": 1.0, "std_cosine": 0.0} if intervention == "full" else cosine_stats_np(x, y)),
            **({"mean_l2": 0.0, "std_l2": 0.0} if intervention == "full" else l2_stats_np(x, y)),
        }
        rows.append(row)

    scalar_path = out_dir / "r_subset_stability_scalar.csv"
    with scalar_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    if cli.save_features:
        np.savez_compressed(out_dir / "r_subset_stability_features.npz", **arrays)

    write_json(
        out_dir / "r_subset_stability_meta.json",
        {
            "config": str(ctx.config),
            "checkpoint": str(ctx.checkpoint),
            "dataset": cli.dataset,
            "task": cli.task,
            "variant": cli.variant,
            "split": cli.split,
            "num_class": num_class,
            "class_names": names,
            "modalities": list(getattr(model, "modalities", [])),
            "interventions": interventions,
            "scalar_csv": str(scalar_path),
        },
    )
    print(f"[OK] wrote {scalar_path}")


if __name__ == "__main__":
    main()
