#!/usr/bin/env python3
"""Geometry, nonadditivity, and state-coupling probes on cached embeddings.

The three probes share exactly the same frozen train/test embeddings, so they
live in one consumer instead of separate scripts with overlapping loaders.
No downstream task head is trained here.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

try:
    from .common import DEFAULT_RESULTS_ROOT, ensure_dir, linear_cka_np, parse_list, resolve_path
except ImportError:  # Direct script execution.
    from common import DEFAULT_RESULTS_ROOT, ensure_dir, linear_cka_np, parse_list, resolve_path


COMPONENT_KEYS = ["X_R", "X_S", "X_U_ecg", "X_U_eeg", "X_U_emg"]
STATE_PAIRS = [("X_U_eeg", "X_U_ecg"), ("X_U_eeg", "X_U_emg"), ("X_U_ecg", "X_U_emg")]
VALID_METRICS = {"pairwise_cka", "s_nonadditivity", "state_modality_coupling"}


def _load(path: Path) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


def _embedding_path(root: Path, dataset_task: str, variant: str, split: str) -> Path:
    return root / dataset_task / variant / "embeddings" / f"{dataset_task}_{variant}_{split}.npz"


def _write_csv(path: Path, rows: List[Dict[str, object]], fields: Sequence[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def _cosine(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> Tuple[float, float]:
    x64, y64 = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    denom = np.linalg.norm(x64, axis=1) * np.linalg.norm(y64, axis=1)
    valid = denom > eps
    if not np.any(valid):
        return float("nan"), float("nan")
    values = np.sum(x64[valid] * y64[valid], axis=1) / denom[valid]
    return float(values.mean()), float(values.std())


def _pairwise_rows(test: Dict[str, np.ndarray]) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    keys = [key for key in COMPONENT_KEYS if key in test]
    for left in keys:
        for right in keys:
            x = np.asarray(test[left], dtype=np.float32)
            y = np.asarray(test[right], dtype=np.float32)
            cosine, cosine_std = _cosine(x, y)
            distance = np.linalg.norm(x.astype(np.float64) - y.astype(np.float64), axis=1)
            rows.append(
                {
                    "component_a": left.replace("X_", ""),
                    "component_b": right.replace("X_", ""),
                    "n": int(len(x)),
                    "cka": float(linear_cka_np(x, y)),
                    "mean_cosine": cosine,
                    "std_cosine": cosine_std,
                    "mean_l2": float(distance.mean()),
                    "std_l2": float(distance.std()),
                }
            )
    return rows


def _ridge_prediction(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_eval: np.ndarray,
    alpha: float,
) -> np.ndarray:
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(np.asarray(x_train, dtype=np.float32))
    eval_scaled = scaler.transform(np.asarray(x_eval, dtype=np.float32))
    model = Ridge(alpha=float(alpha), fit_intercept=True).fit(train_scaled, y_train)
    return model.predict(eval_scaled)


def _nonadditivity_rows(
    train: Dict[str, np.ndarray], test: Dict[str, np.ndarray], alpha: float
) -> List[Dict[str, object]]:
    specs = {
        "R": ("X_R",),
        "U_all": ("X_U_ecg", "X_U_eeg", "X_U_emg"),
        "R_plus_U_all": ("X_R", "X_U_ecg", "X_U_eeg", "X_U_emg"),
        "fused_T": ("X_fused_T",),
        "fused_C": ("X_fused_C",),
    }
    y_train = np.asarray(train["X_S"], dtype=np.float32)
    y_test = np.asarray(test["X_S"], dtype=np.float32)
    rows: List[Dict[str, object]] = []
    for name, keys in specs.items():
        if not all(key in train and key in test for key in keys):
            continue
        x_train = np.concatenate([np.asarray(train[key], dtype=np.float32) for key in keys], axis=1)
        x_test = np.concatenate([np.asarray(test[key], dtype=np.float32) for key in keys], axis=1)
        for split, y, prediction in (
            ("train", y_train, _ridge_prediction(x_train, y_train, x_train, alpha)),
            ("test", y_test, _ridge_prediction(x_train, y_train, x_test, alpha)),
        ):
            uniform = float(r2_score(y, prediction, multioutput="uniform_average"))
            weighted = float(r2_score(y, prediction, multioutput="variance_weighted"))
            rows.append(
                {
                    "predictor": name,
                    "split": split,
                    "alpha": float(alpha),
                    "n_train": int(len(y_train)),
                    "n_eval": int(len(y)),
                    "x_dim": int(x_train.shape[1]),
                    "s_dim": int(y_train.shape[1]),
                    "r2_uniform": uniform,
                    "r2_variance_weighted": weighted,
                    "nonadd_uniform": float(1.0 - uniform),
                    "nonadd_variance_weighted": float(1.0 - weighted),
                }
            )
    return rows


def _state_coupling_rows(
    test: Dict[str, np.ndarray],
    *,
    min_state_samples: int,
    max_samples_per_state: int,
    seed: int,
) -> List[Dict[str, object]]:
    if "y" not in test:
        raise KeyError("Embedding file has no y labels for state-conditioned coupling.")
    missing = sorted({key for pair in STATE_PAIRS for key in pair if key not in test})
    if missing:
        raise KeyError(f"Missing modality embeddings: {missing}")
    y = np.asarray(test["y"], dtype=np.int64)
    groups: List[Tuple[str, np.ndarray]] = [("all", np.arange(len(y), dtype=np.int64))]
    groups.extend((str(int(label)), np.where(y == label)[0]) for label in np.unique(y))
    rng = np.random.default_rng(int(seed))
    reference: Dict[str, float] = {}
    rows: List[Dict[str, object]] = []
    for state, indices in groups:
        if max_samples_per_state > 0 and len(indices) > max_samples_per_state:
            indices = np.sort(rng.choice(indices, size=max_samples_per_state, replace=False))
        if len(indices) < int(min_state_samples):
            continue
        for left, right in STATE_PAIRS:
            pair = f"{left.replace('X_', '')}-{right.replace('X_', '')}"
            x, z = test[left][indices], test[right][indices]
            cka = float(linear_cka_np(x, z))
            cosine, cosine_std = _cosine(x, z)
            if state == "all":
                reference[pair] = cka
            rows.append(
                {
                    "state": state,
                    "pair": pair,
                    "n": int(len(indices)),
                    "cka": cka,
                    "delta_cka_vs_all": float(cka - reference.get(pair, cka)),
                    "mean_cosine": cosine,
                    "std_cosine": cosine_std,
                }
            )
    return rows


def _plot_pairwise(rows: List[Dict[str, object]], output: Path) -> None:
    labels = list(dict.fromkeys(str(row["component_a"]) for row in rows))
    if not labels:
        return
    indices = {name: index for index, name in enumerate(labels)}
    matrix = np.full((len(labels), len(labels)), np.nan)
    for row in rows:
        matrix[indices[str(row["component_a"])], indices[str(row["component_b"])]] = row["cka"]
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    image = ax.imshow(matrix, vmin=0.0, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_title("Pairwise component CKA")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output / "pairwise_component_cka_heatmap.png", dpi=200)
    plt.close(fig)


def _plot_nonadditivity(rows: List[Dict[str, object]], output: Path) -> None:
    selected = [row for row in rows if row["split"] == "test"]
    if not selected:
        return
    fig, ax = plt.subplots(figsize=(max(6, len(selected) * 1.15), 4))
    ax.bar(
        [str(row["predictor"]) for row in selected],
        [float(row["nonadd_variance_weighted"]) for row in selected],
        color="#5B8DEF",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_ylabel("1 - test R²")
    ax.set_title("S not explained by linear predictors")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output / "s_nonadditivity_bar.png", dpi=200)
    plt.close(fig)


def run_one(
    *,
    dataset_task: str,
    variant: str,
    embedding_root: Path,
    output_root: Path,
    alpha: float,
    metrics: Iterable[str],
    output_dir: Path | None = None,
    min_state_samples: int = 20,
    max_samples_per_state: int = 5000,
    seed: int = 2027,
) -> Path:
    metric_set = set(metrics)
    unknown = sorted(metric_set.difference(VALID_METRICS))
    if unknown:
        raise ValueError(f"Unknown metrics {unknown}; available={sorted(VALID_METRICS)}")
    test_path = _embedding_path(embedding_root, dataset_task, variant, "test")
    train_path = _embedding_path(embedding_root, dataset_task, variant, "train")
    test = _load(test_path)
    train = _load(train_path) if "s_nonadditivity" in metric_set else {}
    out = output_dir or output_root / "s_representation_structure" / dataset_task / variant
    ensure_dir(out)

    pairwise = _pairwise_rows(test) if "pairwise_cka" in metric_set else []
    nonadd = _nonadditivity_rows(train, test, alpha) if "s_nonadditivity" in metric_set else []
    coupling = (
        _state_coupling_rows(
            test,
            min_state_samples=min_state_samples,
            max_samples_per_state=max_samples_per_state,
            seed=seed,
        )
        if "state_modality_coupling" in metric_set
        else []
    )
    for rows in (pairwise, nonadd, coupling):
        for row in rows:
            row.update({"dataset_task": dataset_task, "variant": variant})

    if pairwise:
        _write_csv(out / "pairwise_component_similarity.csv", pairwise, [
            "dataset_task", "variant", "component_a", "component_b", "n", "cka",
            "mean_cosine", "std_cosine", "mean_l2", "std_l2",
        ])
        _plot_pairwise(pairwise, out)
    if nonadd:
        _write_csv(out / "s_nonadditivity_ridge.csv", nonadd, [
            "dataset_task", "variant", "predictor", "split", "alpha", "n_train",
            "n_eval", "x_dim", "s_dim", "r2_uniform", "r2_variance_weighted",
            "nonadd_uniform", "nonadd_variance_weighted",
        ])
        _plot_nonadditivity(nonadd, out)
    if coupling:
        _write_csv(out / "state_modality_coupling.csv", coupling, [
            "dataset_task", "variant", "state", "pair", "n", "cka",
            "delta_cka_vs_all", "mean_cosine", "std_cosine",
        ])

    (out / "representation_structure_meta.json").write_text(
        json.dumps(
            {
                "dataset_task": dataset_task,
                "variant": variant,
                "train_path": str(train_path) if train else None,
                "test_path": str(test_path),
                "metrics": sorted(metric_set),
                "alpha": float(alpha),
                "min_state_samples": int(min_state_samples),
                "max_samples_per_state": int(max_samples_per_state),
                "seed": int(seed),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] wrote {out}")
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-tasks", required=True)
    parser.add_argument("--variant", default="mlppd_patchtst_physio_pw128")
    parser.add_argument("--embedding-root", default="biosynergy/results/analysis/embeddings")
    parser.add_argument("--output-root", default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-dir", default=None, help="Exact output leaf; one dataset-task only.")
    parser.add_argument("--metrics", default=",".join(sorted(VALID_METRICS)))
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--min-state-samples", type=int, default=20)
    parser.add_argument("--max-samples-per-state", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=2027)
    return parser.parse_args()


def main() -> None:
    cli = parse_args()
    tasks = parse_list(cli.dataset_tasks)
    exact = resolve_path(cli.output_dir) if cli.output_dir else None
    if exact is not None and len(tasks) != 1:
        raise ValueError("--output-dir requires exactly one --dataset-tasks value.")
    for dataset_task in tasks:
        run_one(
            dataset_task=dataset_task,
            variant=str(cli.variant),
            embedding_root=resolve_path(cli.embedding_root),
            output_root=resolve_path(cli.output_root),
            output_dir=exact,
            alpha=float(cli.alpha),
            metrics=parse_list(cli.metrics),
            min_state_samples=int(cli.min_state_samples),
            max_samples_per_state=int(cli.max_samples_per_state),
            seed=int(cli.seed),
        )


if __name__ == "__main__":
    main()
