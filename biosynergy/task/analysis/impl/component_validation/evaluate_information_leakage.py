#!/usr/bin/env python3
"""Probe subject/session recoverability from frozen BioSynergy components.

This is a confound diagnostic, not evidence of physiological disentanglement:
the classifier is fitted and evaluated within each requested data split.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tqdm import tqdm

try:
    from . import common as _common
except ImportError:  # Direct script execution.
    import common as _common

DEFAULT_RESULTS_ROOT = _common.DEFAULT_RESULTS_ROOT
append_array = _common.append_array
auto_num_class = _common.auto_num_class
build_pretrained_context = _common.build_pretrained_context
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", default="sleep_stage")
    parser.add_argument("--variant", required=True)
    parser.add_argument("--splits", default="train,test")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--specific-task", default=None)
    parser.add_argument("--num-class", type=int, default=None)
    parser.add_argument("--features", default="R,S,U_eeg,U_ecg,U_emg")
    parser.add_argument("--targets", default="subject,session")
    parser.add_argument("--classifier", choices=["ridge", "logreg"], default="ridge")
    parser.add_argument("--test-frac", type=float, default=0.3)
    parser.add_argument("--min-class-samples", type=int, default=8)
    parser.add_argument("--max-chance", type=float, default=60.0)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def _make_classifier(kind: str):
    if kind == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=3000, class_weight="balanced", solver="lbfgs"),
        )
    return make_pipeline(StandardScaler(), RidgeClassifier(class_weight="balanced"))


@torch.no_grad()
def _extract_split(cli: argparse.Namespace, split: str, features: List[str]) -> Dict[str, np.ndarray]:
    ctx = build_pretrained_context(cli, split=split)
    require_sequential_loader(ctx.loader, analysis_name=f"information_leakage:{split}")
    chunks: Dict[str, List[np.ndarray]] = {
        "task_y": [],
        "subject": [],
        "session": [],
        "subject_group": [],
        "subject_raw": [],
        "time_index": [],
        **{name: [] for name in features},
    }
    dataset_meta = metadata_from_loader_dataset(ctx.loader.dataset)
    total = cursor = 0
    for batch in tqdm(ctx.loader, desc=f"leakage:{split}:{cli.dataset}:{cli.task}"):
        components, labels, _ = compute_components_from_batch(ctx.model, batch, ctx.device)
        valid = valid_label_mask(labels, int(cli.num_class))
        batch_n = int(labels.shape[0])
        if int(valid.sum().item()) == 0:
            cursor += batch_n
            continue

        pooled = pooled_basic_components(ctx.model, components)
        valid_np = valid.detach().cpu().numpy().astype(bool)
        positions = np.arange(cursor, cursor + batch_n, dtype=np.int64)[valid_np]
        meta = metadata_slice_for_positions(dataset_meta, positions)
        y_now = labels.detach()[valid].cpu().numpy().astype(np.int64)
        y_meta = np.asarray(meta["y_meta"], dtype=np.int64)
        if y_meta.shape == y_now.shape and not np.array_equal(y_meta, y_now):
            mismatch = float(np.mean(y_meta != y_now) * 100.0)
            raise RuntimeError(
                f"{split}: metadata/loader labels differ for {mismatch:.2f}% of rows; "
                "refusing a misaligned leakage probe."
            )

        append_array(chunks, "task_y", y_now)
        append_array(chunks, "subject", meta["subject_id"].astype(object))
        append_array(chunks, "session", meta["session_id"].astype(object))
        append_array(chunks, "subject_group", meta["subject_group"].astype(object))
        append_array(chunks, "subject_raw", meta["subject_raw"].astype(object))
        append_array(chunks, "time_index", np.asarray(meta["time_index"]))
        for feature in features:
            if feature in pooled:
                append_array(chunks, feature, to_numpy_valid(pooled[feature], valid))

        count = int(valid.sum().item())
        total += count
        cursor += batch_n
        if max_samples_reached(total, cli.max_samples):
            break

    arrays = concat_chunks(chunks)
    if "task_y" not in arrays:
        raise RuntimeError(f"No valid samples were extracted for split={split!r}.")
    if cli.max_samples is not None:
        arrays = {key: value[: int(cli.max_samples)] for key, value in arrays.items()}
    return arrays


def _encoded_target(raw: np.ndarray, minimum: int) -> Tuple[np.ndarray, np.ndarray]:
    text = np.asarray(raw).astype(str)
    counts = Counter(text.tolist())
    keep = np.asarray([counts[value] >= minimum for value in text], dtype=bool)
    kept = text[keep]
    if not kept.size:
        return keep, np.asarray([], dtype=np.int64)
    return keep, LabelEncoder().fit_transform(kept).astype(np.int64)


def _probe(
    x: np.ndarray,
    raw_target: np.ndarray,
    *,
    classifier: str,
    test_frac: float,
    min_class_samples: int,
    max_chance: float,
    seed: int = 2027,
) -> Dict[str, object]:
    keep, y = _encoded_target(raw_target, min_class_samples)
    n_classes = int(len(np.unique(y))) if y.size else 0
    if n_classes < 2:
        return {"status": "skipped_few_classes", "n": int(y.size), "n_classes": n_classes}
    chance = 100.0 / n_classes
    if chance >= max_chance:
        return {
            "status": "skipped_high_chance",
            "n": int(y.size),
            "n_classes": n_classes,
            "chance_percent": chance,
        }
    x_kept = np.asarray(x)[keep]
    class_counts = Counter(y.tolist())
    if min(class_counts.values()) < 2:
        return {
            "status": "skipped_split_infeasible",
            "n": int(y.size),
            "n_classes": n_classes,
            "chance_percent": chance,
        }
    # An integer size prevents sklearn from rejecting a many-class probe when
    # round(test_frac * n) happens to be smaller than the class count.
    n_test = max(n_classes, int(np.ceil(float(test_frac) * int(y.size))))
    n_test = min(n_test, int(y.size) - n_classes)
    if n_test < n_classes:
        return {
            "status": "skipped_split_infeasible",
            "n": int(y.size),
            "n_classes": n_classes,
            "chance_percent": chance,
        }
    x_train, x_test, y_train, y_test = train_test_split(
        x_kept,
        y,
        test_size=int(n_test),
        random_state=int(seed),
        stratify=y,
    )
    model = _make_classifier(classifier)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return {
        "status": "ok",
        "n": int(x_kept.shape[0]),
        "n_train": int(x_train.shape[0]),
        "n_test": int(x_test.shape[0]),
        "n_classes": n_classes,
        "chance_percent": chance,
        "accuracy": float(accuracy_score(y_test, pred) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, pred) * 100.0),
        "f1_macro": float(f1_score(y_test, pred, average="macro", zero_division=0) * 100.0),
    }


def main() -> None:
    cli = parse_args()
    cli.num_class = int(cli.num_class or auto_num_class(cli.dataset, cli.task))
    cli.specific_task = cli.specific_task or cli.task
    features, targets, splits = map(parse_list, (cli.features, cli.targets, cli.splits))
    dataset_task = f"{cli.dataset}_{cli.task}"
    out_dir = (
        resolve_path(cli.output_dir)
        if cli.output_dir
        else DEFAULT_RESULTS_ROOT / "information_leakage" / dataset_task / cli.variant
    )
    ensure_dir(out_dir)

    rows: List[Dict[str, object]] = []
    summaries: Dict[str, Dict[str, object]] = {}
    for split in splits:
        arrays = _extract_split(cli, split, features)
        summaries[split] = metadata_summary(arrays)
        for feature in features:
            for target in targets:
                if feature not in arrays or target not in arrays:
                    continue
                rows.append(
                    {
                        "dataset": cli.dataset,
                        "task": cli.task,
                        "variant": cli.variant,
                        "split": split,
                        "feature": feature,
                        "target": target,
                        "classifier": cli.classifier,
                        **_probe(
                            arrays[feature],
                            arrays[target],
                            classifier=cli.classifier,
                            test_frac=float(cli.test_frac),
                            min_class_samples=int(cli.min_class_samples),
                            max_chance=float(cli.max_chance),
                        ),
                    }
                )

    csv_path = out_dir / "information_leakage_results.csv"
    fields = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(
        out_dir / "information_leakage_meta.json",
        {
            "dataset": cli.dataset,
            "task": cli.task,
            "variant": cli.variant,
            "checkpoint": cli.checkpoint_path,
            "splits": splits,
            "features": features,
            "targets": targets,
            "classifier": cli.classifier,
            "metadata": summaries,
            "result_csv": str(csv_path),
            "interpretation": (
                "Within-split subject/session recoverability diagnostic; this is a confound "
                "sanity check, not unseen-subject generalization. Subject means participant; "
                "session means recording/repeat parsed before the final epoch suffix."
            ),
        },
    )
    print(f"[OK] wrote {csv_path}")


if __name__ == "__main__":
    main()
