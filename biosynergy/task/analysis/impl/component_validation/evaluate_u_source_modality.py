#!/usr/bin/env python3
"""Evaluate whether U_m identifies its source modality."""

from __future__ import annotations

import argparse
import csv
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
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
parse_list = _common.parse_list
pooled_basic_components = _common.pooled_basic_components
resolve_path = _common.resolve_path
to_numpy_valid = _common.to_numpy_valid
valid_label_mask = _common.valid_label_mask
write_json = _common.write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", default="sleep_stage")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--class-names", default="")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--classifier", choices=["logreg", "ridge"], default="logreg")
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


@torch.no_grad()
def _extract_u_dataset(cli: argparse.Namespace, split: str, max_samples: int | None) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    ctx = build_pretrained_context(cli, split=split)
    model = ctx.model
    device = ctx.device
    num_class = int(cli.num_class)
    modalities = [str(m) for m in getattr(model, "modalities", [])]
    chunks: Dict[str, List[np.ndarray]] = {"X": [], "source": [], "task_y": []}
    produced_windows = 0
    for batch in tqdm(ctx.loader, desc=f"U source:{split}:{cli.dataset}:{cli.task}:{cli.variant}"):
        comps, labels, _availability = compute_components_from_batch(model, batch, device)
        valid = valid_label_mask(labels, num_class)
        if int(valid.sum().item()) == 0:
            continue
        pooled = pooled_basic_components(model, comps)
        y_task = labels.detach()[valid].cpu().numpy().astype(np.int64)
        for source_idx, mod in enumerate(modalities):
            key = f"U_{mod}"
            if key not in pooled:
                continue
            arr = to_numpy_valid(pooled[key], valid)
            append_array(chunks, "X", arr)
            append_array(
                chunks,
                "source",
                np.full((arr.shape[0],), source_idx, dtype=np.int64),
            )
            append_array(chunks, "task_y", y_task)
        produced_windows += int(valid.sum().item())
        if max_samples_reached(produced_windows, max_samples):
            break
    arrays = concat_chunks(chunks)
    if "X" not in arrays:
        raise RuntimeError(f"No U embeddings extracted for split={split}")
    return arrays["X"], arrays["source"].astype(np.int64), modalities


def _make_classifier(kind: str):
    if kind == "ridge":
        return make_pipeline(
            StandardScaler(),
            RidgeClassifier(class_weight="balanced"),
        )
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            solver="lbfgs",
        ),
    )


def main() -> None:
    cli = parse_args()
    cli.num_class = int(cli.num_class or auto_num_class(cli.dataset, cli.task))
    _ = class_names(cli.num_class, cli.class_names)

    dataset_task = f"{cli.dataset}_{cli.task}"
    out_dir = (
        resolve_path(cli.output_dir)
        if cli.output_dir
        else DEFAULT_RESULTS_ROOT / "u_source_modality" / dataset_task / cli.variant
    )
    ensure_dir(out_dir)

    x_train, y_train, modalities = _extract_u_dataset(cli, cli.train_split, cli.max_train_samples)
    x_test, y_test, modalities_test = _extract_u_dataset(cli, cli.test_split, cli.max_test_samples)
    if modalities != modalities_test:
        raise RuntimeError(f"Train/test modality mismatch: {modalities} vs {modalities_test}")

    clf = _make_classifier(cli.classifier)
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)

    labels = np.arange(len(modalities), dtype=np.int64)
    conf = confusion_matrix(y_test, pred, labels=labels)
    recalls = np.divide(
        np.diag(conf),
        np.maximum(conf.sum(axis=1), 1),
        out=np.zeros(len(modalities), dtype=np.float64),
        where=conf.sum(axis=1) > 0,
    )

    row = {
        "dataset": cli.dataset,
        "task": cli.task,
        "variant": cli.variant,
        "classifier": cli.classifier,
        "train_split": cli.train_split,
        "test_split": cli.test_split,
        "train_n": int(x_train.shape[0]),
        "test_n": int(x_test.shape[0]),
        "n_modalities": int(len(modalities)),
        "chance": float(1.0 / max(len(modalities), 1)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred)),
        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0)),
    }
    for mod, rec in zip(modalities, recalls):
        row[f"recall_{mod}"] = float(rec)

    result_path = out_dir / "u_source_modality_results.csv"
    with result_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    conf_path = out_dir / "u_source_modality_confusion.csv"
    with conf_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true\\pred", *modalities])
        for mod, values in zip(modalities, conf):
            writer.writerow([mod, *[int(v) for v in values]])

    write_json(
        out_dir / "u_source_modality_meta.json",
        {
            "dataset": cli.dataset,
            "task": cli.task,
            "variant": cli.variant,
            "modalities": modalities,
            "classifier": cli.classifier,
            "result_csv": str(result_path),
            "confusion_csv": str(conf_path),
        },
    )
    print(f"[OK] wrote {result_path}")
    print(f"[OK] wrote {conf_path}")


if __name__ == "__main__":
    main()
