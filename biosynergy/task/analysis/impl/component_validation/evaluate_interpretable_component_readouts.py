#!/usr/bin/env python3
"""Unified frozen readout suite for published-adjacent exploratory analyses.

One consumer replaces the historical LASSO/elastic-net, tree/boosting,
PCA-32, V-information, and pre-decomposition state-pool scripts.  It reads a
single pair of train/test NPZ files produced by ``extract_embeddings.py`` and
never updates the BioSynergy checkpoint.
"""

from __future__ import annotations

import argparse
import csv
import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

try:
    from .common import ensure_dir, parse_list, resolve_path, write_json
except ImportError:  # Direct script execution.
    from common import ensure_dir, parse_list, resolve_path, write_json


FEATURE_SETS: Dict[str, Tuple[str, ...]] = {
    "R": ("X_R",),
    "S": ("X_S",),
    "U_ecg": ("X_U_ecg",),
    "U_eeg": ("X_U_eeg",),
    "U_emg": ("X_U_emg",),
    "U_all": ("X_U_ecg", "X_U_eeg", "X_U_emg"),
    "R_plus_S": ("X_R", "X_S"),
    "R_plus_U_all": ("X_R", "X_U_ecg", "X_U_eeg", "X_U_emg"),
    "S_plus_U_all": ("X_S", "X_U_ecg", "X_U_eeg", "X_U_emg"),
    "RUS_full": ("X_R", "X_S", "X_U_ecg", "X_U_eeg", "X_U_emg"),
    "fused_T": ("X_fused_T",),
    "fused_C": ("X_fused_C",),
    "fused_T_C": ("X_fused_T", "X_fused_C"),
    "statepool_concat": ("X_statepool_concat",),
}


@dataclass(frozen=True)
class MatrixBundle:
    values: np.ndarray
    blocks: Dict[str, Tuple[int, int]]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-path", required=True)
    parser.add_argument("--test-path", required=True)
    parser.add_argument("--dataset-task", required=True)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--models",
        default="lasso,elasticnet,decision_tree",
        help="lasso, elasticnet, decision_tree, xgboost, lightgbm",
    )
    parser.add_argument(
        "--feature-sets",
        default="R,S,U_all,R_plus_S,R_plus_U_all,S_plus_U_all,RUS_full,fused_T,fused_C,fused_T_C,statepool_concat",
    )
    parser.add_argument("--projections", default="none,pca:32", help="none and/or pca:<dimension>.")
    parser.add_argument("--permutations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--lasso-c", type=float, default=0.1)
    parser.add_argument("--elasticnet-c", type=float, default=0.1)
    parser.add_argument("--elasticnet-l1-ratio", type=float, default=0.5)
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--tree-max-depth", type=int, default=4)
    parser.add_argument("--tree-min-samples-leaf", type=int, default=20)
    parser.add_argument("--n-estimators", type=int, default=300)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    return parser.parse_args()


def _load(path: Path) -> Dict[str, np.ndarray]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as loaded:
        return {key: loaded[key] for key in loaded.files}


def _matrix(arrays: Dict[str, np.ndarray], keys: Sequence[str]) -> MatrixBundle:
    missing = [key for key in keys if key not in arrays]
    if missing:
        raise KeyError(",".join(missing))
    blocks: Dict[str, Tuple[int, int]] = {}
    values: List[np.ndarray] = []
    cursor = 0
    for key in keys:
        value = np.asarray(arrays[key], dtype=np.float32)
        if value.ndim != 2:
            value = value.reshape(value.shape[0], -1)
        values.append(value)
        blocks[key.replace("X_", "")] = (cursor, cursor + value.shape[1])
        cursor += value.shape[1]
    return MatrixBundle(np.concatenate(values, axis=1), blocks)


def _limit(x: np.ndarray, y: np.ndarray, maximum: Optional[int], seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if maximum is None or x.shape[0] <= int(maximum):
        return x, y
    rng = np.random.default_rng(seed)
    chosen: List[np.ndarray] = []
    classes, counts = np.unique(y, return_counts=True)
    allocation = np.maximum(1, np.floor(counts / counts.sum() * int(maximum)).astype(int))
    while allocation.sum() > int(maximum):
        allocation[int(np.argmax(allocation))] -= 1
    while allocation.sum() < int(maximum):
        eligible = np.where(allocation < counts)[0]
        if not eligible.size:
            break
        allocation[int(eligible[np.argmax(counts[eligible] - allocation[eligible])])] += 1
    for label, take in zip(classes, allocation):
        idx = np.where(y == label)[0]
        chosen.append(rng.choice(idx, size=min(int(take), len(idx)), replace=False))
    indices = np.sort(np.concatenate(chosen))
    return x[indices], y[indices]


def _projection(raw: str, n_features: int, n_samples: int, seed: int):
    value = raw.strip().lower()
    if value in {"", "none", "raw"}:
        return None
    if value.startswith("pca:"):
        requested = int(value.split(":", 1)[1])
        n_components = max(1, min(requested, n_features, n_samples - 1))
        return PCA(n_components=n_components, random_state=seed)
    raise ValueError(f"Unsupported projection {raw!r}; use none or pca:<dimension>.")


def _optional_module(name: str):
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise RuntimeError(f"optional dependency {name!r} is not installed") from exc


def _estimator(name: str, cli: argparse.Namespace, n_classes: int):
    common = {"random_state": int(cli.seed)}
    if name == "lasso":
        return LogisticRegression(
            penalty="l1",
            solver="saga",
            C=float(cli.lasso_c),
            max_iter=int(cli.max_iter),
            class_weight="balanced",
            n_jobs=int(cli.n_jobs),
            **common,
        )
    if name == "elasticnet":
        return LogisticRegression(
            penalty="elasticnet",
            solver="saga",
            C=float(cli.elasticnet_c),
            l1_ratio=float(cli.elasticnet_l1_ratio),
            max_iter=int(cli.max_iter),
            class_weight="balanced",
            n_jobs=int(cli.n_jobs),
            **common,
        )
    if name == "decision_tree":
        return DecisionTreeClassifier(
            max_depth=int(cli.tree_max_depth),
            min_samples_leaf=int(cli.tree_min_samples_leaf),
            class_weight="balanced",
            **common,
        )
    if name == "xgboost":
        xgb = _optional_module("xgboost")
        return xgb.XGBClassifier(
            n_estimators=int(cli.n_estimators),
            max_depth=int(cli.tree_max_depth),
            learning_rate=float(cli.learning_rate),
            subsample=0.85,
            colsample_bytree=0.85,
            objective="binary:logistic" if n_classes == 2 else "multi:softprob",
            eval_metric="logloss",
            n_jobs=int(cli.n_jobs),
            **common,
        )
    if name == "lightgbm":
        lgb = _optional_module("lightgbm")
        return lgb.LGBMClassifier(
            n_estimators=int(cli.n_estimators),
            max_depth=int(cli.tree_max_depth),
            learning_rate=float(cli.learning_rate),
            class_weight="balanced",
            n_jobs=int(cli.n_jobs),
            verbosity=-1,
            **common,
        )
    raise ValueError(f"Unknown model {name!r}.")


def _fit_model(
    name: str,
    projection: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    cli: argparse.Namespace,
):
    estimator = _estimator(name, cli, len(np.unique(y_train)))
    steps: List[Tuple[str, object]] = []
    if name in {"lasso", "elasticnet"}:
        steps.append(("scale", StandardScaler()))
    transform = _projection(projection, x_train.shape[1], x_train.shape[0], int(cli.seed))
    if transform is not None:
        steps.append(("projection", transform))
    steps.append(("model", estimator))
    pipeline = Pipeline(steps)
    fit_args = {}
    if name == "xgboost":
        fit_args["model__sample_weight"] = compute_sample_weight("balanced", y_train)
    pipeline.fit(x_train, y_train, **fit_args)
    return pipeline


def _probabilities(model, x: np.ndarray, n_classes: int) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(x), dtype=np.float64)
    else:
        score = np.asarray(model.decision_function(x), dtype=np.float64)
        if score.ndim == 1:
            score = np.stack([-score, score], axis=1)
        score -= score.max(axis=1, keepdims=True)
        proba = np.exp(score)
        proba /= np.maximum(proba.sum(axis=1, keepdims=True), 1e-12)
    if proba.shape[1] != n_classes:
        full = np.full((proba.shape[0], n_classes), 1e-12, dtype=np.float64)
        classes = np.asarray(getattr(model, "classes_", np.arange(proba.shape[1])), dtype=int)
        full[:, classes] = proba
        proba = full
    return np.clip(proba, 1e-12, 1.0)


def _metrics(
    model,
    x: np.ndarray,
    y: np.ndarray,
    train_priors: np.ndarray,
) -> Dict[str, float]:
    pred = np.asarray(model.predict(x), dtype=np.int64)
    proba = _probabilities(model, x, len(train_priors))
    model_ce = float(log_loss(y, proba, labels=np.arange(len(train_priors))))
    null = np.repeat(train_priors.reshape(1, -1), len(y), axis=0)
    null_ce = float(log_loss(y, null, labels=np.arange(len(train_priors))))
    return {
        "accuracy": float(accuracy_score(y, pred) * 100.0),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred) * 100.0),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0) * 100.0),
        "cross_entropy_nats": model_ce,
        "null_cross_entropy_nats": null_ce,
        "v_information_bits": float((null_ce - model_ce) / np.log(2.0)),
    }


def _permutation_rows(
    model,
    bundle: MatrixBundle,
    y: np.ndarray,
    baseline: float,
    *,
    permutations: int,
    seed: int,
) -> Iterable[Dict[str, object]]:
    for block_i, (block, (start, end)) in enumerate(bundle.blocks.items()):
        values: List[float] = []
        for permutation_id in range(int(permutations)):
            rng = np.random.default_rng(seed + block_i * 1009 + permutation_id)
            shuffled = bundle.values.copy()
            shuffled[:, start:end] = shuffled[rng.permutation(len(shuffled)), start:end]
            pred = model.predict(shuffled)
            values.append(float(balanced_accuracy_score(y, pred) * 100.0))
        yield {
            "block": block,
            "permutations": int(permutations),
            "permuted_balanced_accuracy_mean": float(np.mean(values)),
            "permuted_balanced_accuracy_std": float(np.std(values)),
            "balanced_accuracy_drop": float(baseline - np.mean(values)),
        }


def _write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    cli = parse_args()
    train_path, test_path = resolve_path(cli.train_path), resolve_path(cli.test_path)
    train, test = _load(train_path), _load(test_path)
    if "y" not in train or "y" not in test:
        raise KeyError("Both embedding files must contain y labels.")
    encoder = LabelEncoder().fit(train["y"])
    unseen_test = sorted(set(np.asarray(test["y"]).tolist()).difference(encoder.classes_.tolist()))
    if unseen_test:
        raise ValueError(f"Test labels absent from the training split: {unseen_test}")
    y_train, y_test = encoder.transform(train["y"]), encoder.transform(test["y"])
    n_classes = len(encoder.classes_)
    requested_sets = parse_list(cli.feature_sets)
    unknown = sorted(set(requested_sets).difference(FEATURE_SETS))
    if unknown:
        raise ValueError(f"Unknown feature sets: {unknown}; available={sorted(FEATURE_SETS)}")

    out_dir = ensure_dir(resolve_path(cli.output_dir))
    result_rows: List[Dict[str, object]] = []
    importance_rows: List[Dict[str, object]] = []
    for feature_set in requested_sets:
        keys = FEATURE_SETS[feature_set]
        try:
            train_bundle, test_bundle = _matrix(train, keys), _matrix(test, keys)
        except KeyError as exc:
            result_rows.append(
                {
                    "dataset_task": cli.dataset_task,
                    "variant": cli.variant,
                    "feature_set": feature_set,
                    "status": "missing_features",
                    "detail": str(exc),
                }
            )
            continue
        x_train, limited_y_train = _limit(
            train_bundle.values, y_train, cli.max_train_samples, int(cli.seed)
        )
        x_test, limited_y_test = _limit(
            test_bundle.values, y_test, cli.max_test_samples, int(cli.seed) + 1
        )
        priors = np.bincount(limited_y_train, minlength=n_classes).astype(np.float64)
        priors = np.maximum(priors / priors.sum(), 1e-12)
        # Rebuild test blocks after limiting rows; column boundaries are unchanged.
        limited_test = MatrixBundle(x_test, test_bundle.blocks)
        for projection in parse_list(cli.projections):
            for model_name in parse_list(cli.models):
                base = {
                    "dataset_task": cli.dataset_task,
                    "variant": cli.variant,
                    "feature_set": feature_set,
                    "projection": projection,
                    "model": model_name,
                    "n_train": int(x_train.shape[0]),
                    "n_test": int(x_test.shape[0]),
                    "input_dim": int(x_train.shape[1]),
                    "seed": int(cli.seed),
                }
                try:
                    model = _fit_model(model_name, projection, x_train, limited_y_train, cli)
                    metrics = _metrics(model, x_test, limited_y_test, priors)
                    result_rows.append({**base, "status": "ok", **metrics})
                    for item in _permutation_rows(
                        model,
                        limited_test,
                        limited_y_test,
                        metrics["balanced_accuracy"],
                        permutations=int(cli.permutations),
                        seed=int(cli.seed),
                    ):
                        importance_rows.append({**base, **item})
                except (RuntimeError, ValueError, ImportError) as exc:
                    result_rows.append({**base, "status": "failed", "detail": str(exc)})

    results_path = out_dir / "interpretable_readout_results.csv"
    importance_path = out_dir / "component_permutation_importance.csv"
    _write_csv(results_path, result_rows)
    _write_csv(importance_path, importance_rows)
    write_json(
        out_dir / "interpretable_readout_meta.json",
        {
            "dataset_task": cli.dataset_task,
            "variant": cli.variant,
            "train_path": str(train_path),
            "test_path": str(test_path),
            "models": parse_list(cli.models),
            "feature_sets": requested_sets,
            "projections": parse_list(cli.projections),
            "seed": int(cli.seed),
            "label_classes": encoder.classes_.tolist(),
            "results": str(results_path),
            "importance": str(importance_path),
            "interpretation": (
                "Frozen diagnostic readouts only. V-information is the test cross-entropy "
                "improvement over a train-prior null, expressed in bits per sample."
            ),
        },
    )
    print(f"[OK] wrote {results_path}")


if __name__ == "__main__":
    main()
