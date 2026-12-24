#!/usr/bin/env python3
"""Immutable Full-vs-NoMDrop reviewer-inference protocol and job matrix.

This module is deliberately separate from :mod:`protocol`.  The original
reviewer run is an immutable objective-ablation experiment; extending its
hard-coded matrix would change the meaning of an already completed run.

The MDrop workflow has one primary downstream question and three route-level
diagnostics:

* ``mdrop_missing_modality_robustness``: task-metric difference-in-differences
  under real availability masks (primary);
* ``r_objective_correspondence``: donor-controlled full-to-pair R
  correspondence (secondary);
* ``s_cross_view_correspondence``: donor-controlled full-to-pair S
  correspondence (secondary); and
* ``u_donor_selectivity``: U modality selectivity (exploratory control).

Creating a candidate or jobs file never starts an evaluator.  Test jobs can
only be materialised from a lock backed by a completely successful validation
matrix.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


if __package__ in {None, ""}:
    REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
    if str(REPOSITORY_ROOT) not in sys.path:
        sys.path.insert(0, str(REPOSITORY_ROOT))

from biosynergy.task.analysis.reviewer_inference.contract import (
    SCHEMA_VERSION,
    ContractError,
    artifact_record,
    atomic_write_json,
    protocol_payload,
    read_json,
    sha256_json,
    validate_hash,
    verify_artifact,
)
from biosynergy.task.analysis.reviewer_inference.protocol import (
    lock_protocol,
    validate_jobs_document,
    validate_lock_evidence,
    mapped_artifact,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
CLEAR_ROOT = REPO_ROOT / "biosynergy"
DEFAULT_OUTPUT_ROOT = CLEAR_ROOT / "reports" / "reviewer_inference"
DEFAULT_CONFIG = CLEAR_ROOT / "configs" / "default.yaml"
DEFAULT_PYTHON = Path(sys.executable)
CHECKPOINT_ROOT = REPO_ROOT / "biosynergy" / "checkpoints" / "legacy" / "checkpoints_multimodal"
TRAINING_CONFIG_ROOT = REPO_ROOT / "biosynergy" / "configs" / "legacy" / "processed_new"
HEAD_ROOT = REPO_ROOT / "Baselines" / "BioSynergy_Baselines" / "runs"

FULL_MODEL_STEM = (
    "biosynergy_v9_Suff_TSC_MDrop_revised_final_"
    "MLPairProdDiffSK_compact_PatchTSTPhysioPW128"
)
NO_MDROP_MODEL_STEM = f"{FULL_MODEL_STEM}_NoMDrop"
DATASETS = ("physionet2018", "dreamt", "multiphysio_hrc")
MODEL_LABELS = ("Full", "NoMDrop")
HEAD_SEEDS = (2026, 2027, 2028)
TASK_METADATA: dict[str, tuple[dict[str, Any], ...]] = {
    "physionet2018": (
        {
            "specific_task": "sleep_stage",
            "result_tag": "physionet2018_sleep_stage",
            "num_class": 5,
            "primary_metric": "balanced_accuracy",
        },
        {
            "specific_task": "arousal",
            "result_tag": "physionet2018_arousal",
            "num_class": 2,
            "primary_metric": "trapezoidal_pr_auc",
        },
    ),
    "dreamt": (
        {
            "specific_task": "sleep_stage",
            "result_tag": "dreamt_sleep_stage",
            "num_class": 5,
            "primary_metric": "balanced_accuracy",
        },
        {
            "specific_task": "hypopnea",
            "result_tag": "dreamt_hypopnea",
            "num_class": 2,
            "primary_metric": "trapezoidal_pr_auc",
        },
    ),
    "multiphysio_hrc": (
        {
            "specific_task": "stai_class",
            "result_tag": "multiphysio_hrc_stai_class",
            "num_class": 3,
            "primary_metric": "balanced_accuracy",
        },
        {
            "specific_task": "nasa_class",
            "result_tag": "multiphysio_hrc_nasa_class",
            "num_class": 3,
            "primary_metric": "balanced_accuracy",
        },
    ),
}
REPRESENTATIVE_TASKS = {
    "physionet2018": "sleep_stage",
    "dreamt": "sleep_stage",
    "multiphysio_hrc": "stai_class",
}
ANALYSIS_MODELS: dict[str, tuple[str, ...]] = {
    "mdrop_missing_modality_robustness": MODEL_LABELS,
    "r_objective_correspondence": MODEL_LABELS,
    "s_cross_view_correspondence": MODEL_LABELS,
    "u_donor_selectivity": MODEL_LABELS,
}
ANALYSIS_PRIORITIES = {
    "mdrop_missing_modality_robustness": 0,
    "r_objective_correspondence": 1,
    "s_cross_view_correspondence": 2,
    "u_donor_selectivity": 3,
}
ROUTE_ANALYSES = {
    "r_objective_correspondence",
    "s_cross_view_correspondence",
    "u_donor_selectivity",
}
ALL_INTERVENTIONS = (
    "full",
    "no_ecg",
    "no_eeg",
    "no_emg",
    "ecg_only",
    "eeg_only",
    "emg_only",
)
LOO_SUBSETS = ("no_ecg", "no_eeg", "no_emg")
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip() or None


def _task_meta(dataset: str, task: str) -> dict[str, Any]:
    try:
        return next(
            value
            for value in TASK_METADATA[dataset]
            if value["specific_task"] == task
        )
    except (KeyError, StopIteration) as exc:
        raise ContractError(f"Unsupported dataset/task: {dataset}/{task}") from exc


def _ablation_suffix(dataset: str) -> str:
    if dataset == "physionet2018":
        return (
            "processed_new_revised_final_compact_patchtst_physio_pw128_"
            "mlppd_k4_physionet2018_ablation"
        )
    return "processed_new_revised_final_compact_patchtst_physio_pw128_mlppd_k4_ablation"


def discover_pretrain_checkpoint(dataset: str, model_label: str) -> Path:
    if dataset not in DATASETS or model_label not in MODEL_LABELS:
        raise ContractError(f"Unsupported pretrain identity: {dataset}/{model_label}")
    mapped = mapped_artifact("pretrain", f"{dataset}/{model_label}")
    if mapped is not None:
        return mapped
    if model_label == "Full":
        base = (
            CHECKPOINT_ROOT
            / "processed_new_revised_final_compact_patchtst_physio_pw128_mlppd_k6"
            / dataset
            / FULL_MODEL_STEM
            / "seed2026"
        )
    else:
        base = (
            CHECKPOINT_ROOT
            / _ablation_suffix(dataset)
            / dataset
            / NO_MDROP_MODEL_STEM
            / "seed2026"
        )
    matches = sorted(base.glob("*/*_final.pth"))
    if not matches and model_label == "Full":
        from biosynergy.task.analysis.reviewer_inference.protocol import discover_checkpoint
        return discover_checkpoint(dataset, model_label)
    if len(matches) != 1:
        raise ContractError(
            f"Expected exactly one final checkpoint under {base}, found {len(matches)}"
        )
    return matches[0].resolve()


def discover_training_config(dataset: str, model_label: str) -> Path:
    if dataset not in DATASETS or model_label not in MODEL_LABELS:
        raise ContractError(f"Unsupported training config identity: {dataset}/{model_label}")
    mapped = mapped_artifact("training_configs", f"{dataset}/{model_label}")
    if mapped is not None:
        return mapped
    suffix = (
        "biosynergy_v9_revised_final_compact_patchtst_physio_pw128_mlppd_k6"
        if model_label == "Full"
        else (
            "biosynergy_v9_revised_final_compact_patchtst_physio_pw128_"
            "mlppd_k4_physionet2018_ablation"
            if dataset == "physionet2018"
            else "biosynergy_v9_revised_final_compact_patchtst_physio_pw128_mlppd_k4_ablation"
        )
    )
    label_suffix = "" if model_label == "Full" else "_NoMDrop"
    base = TRAINING_CONFIG_ROOT / suffix / dataset
    matches = sorted(base.glob(f"*PW128{label_suffix}_seed2026.yaml"))
    if len(matches) != 1:
        raise ContractError(
            f"Expected exactly one training config under {base}, found {len(matches)}"
        )
    return matches[0].resolve()


def discover_head_checkpoint(
    dataset: str,
    task: str,
    model_label: str,
    seed: int,
) -> Path:
    meta = _task_meta(dataset, task)
    if model_label not in MODEL_LABELS or int(seed) not in HEAD_SEEDS:
        raise ContractError(
            f"Unsupported head identity: {dataset}/{task}/{model_label}/seed{seed}"
        )
    mapped = mapped_artifact("heads", f"{dataset}/{task}/{model_label}/{seed}")
    if mapped is not None:
        return mapped
    if model_label == "Full":
        base = (
            HEAD_ROOT
            / "processed_new_revised_final_compact_patchtst_physio_pw128_mlppd_k6"
            / str(meta["result_tag"])
            / f"biosynergy_v9_downstream_linear_probing_{FULL_MODEL_STEM.removeprefix('biosynergy_v9_')}"
        )
    else:
        base = (
            HEAD_ROOT
            / _ablation_suffix(dataset)
            / str(meta["result_tag"])
            / f"biosynergy_v9_downstream_linear_probing_{NO_MDROP_MODEL_STEM.removeprefix('biosynergy_v9_')}"
        )
    matches = sorted(base.glob(f"**/*seed{int(seed)}_best_checkpoint.pth"))
    if not matches and model_label == "Full":
        from biosynergy.utils.config import (
            build_downstream_config, build_pretrain_config, load_yaml,
        )
        config = load_yaml(DEFAULT_CONFIG)
        pretrain = build_pretrain_config(
            config, dataset=dataset, seed=2026, gpu_ids=[0], master_port=48400,
        )
        downstream = build_downstream_config(
            config, pretrain, dataset=dataset, task_name=task,
            mode="linear_probing", seed=int(seed), gpu_ids=[0], master_port=48400,
        )
        name = downstream["experiment_name"]
        candidate = Path(downstream["output_dir"]) / name / f"{name}_best_checkpoint.pth"
        if candidate.is_file():
            matches = [candidate]
    if len(matches) != 1:
        raise ContractError(
            f"Expected exactly one LP head under {base} for seed={seed}, found {len(matches)}"
        )
    return matches[0].resolve()


def _implementation_artifacts() -> dict[str, Any]:
    paths = {
        "run_cli": CLEAR_ROOT / "task" / "analysis" / "run.py",
        "missing_modality_evaluator": (
            CLEAR_ROOT
            / "task"
            / "analysis"
            / "impl"
            / "modality_ablation"
            / "evaluate_mdrop_missing_modality_robustness.py"
        ),
        "r_evaluator": (
            CLEAR_ROOT
            / "task"
            / "analysis"
            / "impl"
            / "component_validation"
            / "evaluate_r_objective_correspondence.py"
        ),
        "s_evaluator": (
            CLEAR_ROOT
            / "task"
            / "analysis"
            / "impl"
            / "component_validation"
            / "evaluate_s_cross_view_correspondence.py"
        ),
        "u_evaluator": (
            CLEAR_ROOT
            / "task"
            / "analysis"
            / "impl"
            / "component_validation"
            / "evaluate_u_donor_selectivity.py"
        ),
    }
    return {name: artifact_record(path) for name, path in paths.items()}


def _artifact_manifest(config: Path) -> dict[str, Any]:
    pretrain: dict[str, dict[str, Any]] = {}
    training_configs: dict[str, dict[str, Any]] = {}
    heads: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    for dataset in DATASETS:
        pretrain[dataset] = {
            label: artifact_record(discover_pretrain_checkpoint(dataset, label))
            for label in MODEL_LABELS
        }
        training_configs[dataset] = {
            label: artifact_record(discover_training_config(dataset, label))
            for label in MODEL_LABELS
        }
        heads[dataset] = {}
        for meta in TASK_METADATA[dataset]:
            task = str(meta["specific_task"])
            heads[dataset][task] = {
                label: {
                    str(seed): artifact_record(
                        discover_head_checkpoint(dataset, task, label, seed)
                    )
                    for seed in HEAD_SEEDS
                }
                for label in MODEL_LABELS
            }
    return {
        "config": artifact_record(config.resolve()),
        "training_configs": training_configs,
        "pretrain_checkpoints": pretrain,
        "downstream_heads": heads,
        "implementations": _implementation_artifacts(),
    }


def build_protocol(run_id: str, config: Path) -> dict[str, Any]:
    if not SAFE_ID.fullmatch(run_id):
        raise ContractError(
            "run_id must start with an alphanumeric character and contain only "
            "letters, digits, dot, underscore, or hyphen"
        )
    datasets = {
        dataset: [str(meta["specific_task"]) for meta in TASK_METADATA[dataset]]
        for dataset in DATASETS
    }
    task_metrics = {
        dataset: {
            str(meta["specific_task"]): str(meta["primary_metric"])
            for meta in TASK_METADATA[dataset]
        }
        for dataset in DATASETS
    }
    return {
        "run_id": run_id,
        "created_at_utc": utc_now(),
        "repository_root": str(REPO_ROOT.resolve()),
        "git_commit": _git_commit(),
        "scope": {
            "datasets": datasets,
            "representative_tasks": dict(REPRESENTATIVE_TASKS),
            "joint_label_tasks": datasets,
            "analyses": {
                name: list(labels) for name, labels in ANALYSIS_MODELS.items()
            },
            "analysis_tiers": {
                "primary": ["mdrop_missing_modality_robustness"],
                "mechanistic_secondary": [
                    "r_objective_correspondence",
                    "s_cross_view_correspondence",
                ],
                "exploratory_control": ["u_donor_selectivity"],
            },
            "pretrain_seed": 2026,
            "head_seeds": list(HEAD_SEEDS),
            "model_labels": list(MODEL_LABELS),
            "excluded": [
                "hmc_sleep",
                "retraining",
                "temporal_CSI_S",
                "objective_ablation",
            ],
        },
        "interventions": {
            "availability_mask_only": True,
            # Evaluator-facing canonical keys.  The longer aliases below make
            # the scientific role explicit in reports without weakening the
            # exact-list protocol check.
            "mdrop_conditions": list(ALL_INTERVENTIONS),
            "mdrop_anchor_policy": "require_all_modalities",
            "missing_modality_conditions": list(ALL_INTERVENTIONS),
            "missing_modality_anchor_policy": "require_all_modalities",
            "missing_modality_primary": list(LOO_SUBSETS),
            "missing_modality_secondary": [
                "ecg_only",
                "eeg_only",
                "emg_only",
            ],
            "r_subsets": list(LOO_SUBSETS),
            "s_view_subsets": list(LOO_SUBSETS),
            "donor_seed": 2027,
            "donor_min_gap_seconds": 60.0,
            "donors_per_anchor": 5,
            "donor_match": "same_subject_session_joint_label",
        },
        "statistics": {
            "task_primary_metrics": task_metrics,
            "event_pr_auc_definition": "precision_recall_curve_then_trapezoidal_auc",
            "variant_clean_loss": "L_v(q)=M_v(full)-M_v(q)",
            "primary_difference_in_differences": (
                "D_robust(q)=L_NoMDrop(q)-L_Full(q); positive favors Full"
            ),
            "route_effects": {
                "r_objective_correspondence": "G_R(Full)-G_R(NoMDrop)",
                "s_cross_view_correspondence": "G_S_view(Full)-G_S_view(NoMDrop)",
                "u_donor_selectivity": (
                    "G_U(Full)-G_U(NoMDrop); exploratory, no prespecified direction"
                ),
            },
            "bootstrap_unit": "subject",
            "bootstrap_repetitions": 10000,
            "confidence_level": 0.95,
            "bootstrap_seed": 2027,
            "head_seed_aggregation": "mean_within_bootstrap_replicate",
            "dataset_aggregation": "equal_weight_across_datasets",
            "missing_labels": "exclude_label_minus_one_before_metrics",
        },
        "splits": {
            "protocol_selection": "valid",
            "locked_evaluation": "test",
            "allow_test_before_lock": False,
        },
        "runtime": {
            "python": str(DEFAULT_PYTHON),
            "batch_size": 128,
            "num_workers": 2,
            "analysis_seed": 2027,
            "resume": True,
            "max_samples": None,
            "gpus": [1, 3],
            "jobs_per_gpu": 2,
            "cpu_affinity": ["8-11", "12-15"],
            "cpu_quota_percent": 300,
            "min_free_mib": 61440,
        },
        "artifacts": _artifact_manifest(config.resolve()),
    }


def write_candidate(*, run_id: str, output_root: Path, config: Path) -> Path:
    run_dir = output_root.expanduser().resolve() / run_id
    path = run_dir / "protocol" / "validation_candidates.json"
    if path.exists():
        raise ContractError(f"Candidate already exists; choose a new run_id: {path}")
    protocol = build_protocol(run_id, config)
    document = {
        "schema_version": SCHEMA_VERSION,
        "state": "candidate",
        "protocol_kind": "modality_dropout_inference_v1",
        "protocol_hash": sha256_json(protocol),
        "created_at_utc": utc_now(),
        "protocol": protocol,
    }
    atomic_write_json(path, document)
    return path


def load_protocol(
    path: Path,
    *,
    require_state: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    document = read_json(path)
    protocol = protocol_payload(document)
    if document.get("protocol_kind") not in {None, "modality_dropout_inference_v1"}:
        raise ContractError("Protocol is not a modality-dropout inference protocol")
    state = str(document.get("state", ""))
    if require_state and state != require_state:
        raise ContractError(f"Protocol state must be {require_state!r}, got {state!r}")
    return document, protocol


def _job_evidence_key(job: Mapping[str, Any]) -> str:
    return "|".join(
        str(job[key])
        for key in ("analysis", "dataset", "task", "model_label")
    )


def _iter_matrix(protocol: Mapping[str, Any]) -> Iterable[tuple[str, str, str, str]]:
    configured = protocol["scope"]["analyses"]
    datasets = protocol["scope"]["datasets"]
    for analysis in ANALYSIS_MODELS:
        labels = tuple(str(value) for value in configured.get(analysis, []))
        if labels != ANALYSIS_MODELS[analysis]:
            raise ContractError(f"Unexpected model matrix for {analysis}: {labels}")
        for dataset in DATASETS:
            tasks = (
                [str(protocol["scope"]["representative_tasks"][dataset])]
                if analysis in ROUTE_ANALYSES
                else [str(task) for task in datasets[dataset]]
            )
            for task in tasks:
                _task_meta(dataset, task)
                for label in labels:
                    yield analysis, dataset, task, label


def _job_identity(
    protocol_hash: str,
    *,
    analysis: str,
    split: str,
    dataset: str,
    task: str,
    model_label: str,
    source_config_sha256: str,
    expected_config_sha256: str,
    checkpoint_sha256: str,
    head_sha256: Mapping[str, str],
    implementation_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_hash": protocol_hash,
        "analysis": analysis,
        "split": split,
        "dataset": dataset,
        "task": task,
        "model_label": model_label,
        "source_config_sha256": source_config_sha256,
        "config_sha256": expected_config_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "head_checkpoint_sha256": dict(sorted(head_sha256.items())),
        "implementation_sha256": implementation_sha256,
    }


def _implementation_key(analysis: str) -> str:
    return {
        "mdrop_missing_modality_robustness": "missing_modality_evaluator",
        "r_objective_correspondence": "r_evaluator",
        "s_cross_view_correspondence": "s_evaluator",
        "u_donor_selectivity": "u_evaluator",
    }[analysis]


def _base_command(
    *,
    python: str,
    config_path: Path,
    checkpoint_path: Path,
    protocol_path: Path,
    run_dir: Path,
    run_id: str,
    analysis: str,
    dataset: str,
    task: str,
    model_label: str,
    split: str,
    batch_size: int,
    num_workers: int,
) -> list[str]:
    return [
        python,
        str(CLEAR_ROOT / "task" / "analysis" / "run.py"),
        "run",
        analysis,
        "--config",
        str(config_path),
        "--dataset",
        dataset,
        "--task",
        task,
        "--gpu-id",
        "0",
        "--device",
        "cuda:0",
        "--pretrain-checkpoint",
        str(checkpoint_path),
        "--split",
        split,
        "--batch-size",
        str(batch_size),
        "--num-workers",
        str(num_workers),
        "--run-id",
        run_id,
        "--protocol-file",
        str(protocol_path.resolve()),
        "--analysis-label",
        model_label,
        "--output-root",
        str(run_dir),
        "--resume",
    ]


def make_jobs(
    protocol_path: Path,
    *,
    split: str,
    python: str,
    output: Path | None = None,
) -> Path:
    document, protocol = load_protocol(protocol_path)
    if split not in {"valid", "test"}:
        raise ContractError("split must be valid or test")
    if split == "test" and document.get("state") != "locked":
        raise ContractError("Refusing to materialize test jobs from an unlocked protocol")
    lock_evidence = validate_lock_evidence(document) if split == "test" else None
    protocol_hash = validate_hash(document["protocol_hash"], field="protocol_hash")
    run_id = str(protocol["run_id"])
    run_dir = protocol_path.resolve().parents[1]
    artifacts = protocol["artifacts"]
    config_record = artifacts["config"]
    config_path = verify_artifact(config_record)
    implementation_records = artifacts["implementations"]
    run_cli_record = implementation_records["run_cli"]
    verify_artifact(run_cli_record)
    jobs: list[dict[str, Any]] = []

    for ordinal, (analysis, dataset, task, model_label) in enumerate(
        _iter_matrix(protocol)
    ):
        checkpoint_record = artifacts["pretrain_checkpoints"][dataset][model_label]
        checkpoint_path = verify_artifact(checkpoint_record)
        training_config_record = artifacts["training_configs"][dataset][model_label]
        verify_artifact(training_config_record)
        implementation_record = implementation_records[_implementation_key(analysis)]
        verify_artifact(implementation_record)
        head_records: dict[str, Any] = {}
        head_paths: dict[str, str] = {}
        if analysis == "mdrop_missing_modality_robustness":
            head_records = artifacts["downstream_heads"][dataset][task][model_label]
            head_paths = {
                str(seed): str(verify_artifact(head_records[str(seed)]))
                for seed in HEAD_SEEDS
            }

        validated_input = None
        if lock_evidence is not None:
            validated_input = lock_evidence["validated_inputs"][_job_evidence_key(
                {
                    "analysis": analysis,
                    "dataset": dataset,
                    "task": task,
                    "model_label": model_label,
                }
            )]
        expected_config_sha = (
            str(validated_input["config_sha256"])
            if validated_input is not None
            else str(config_record["sha256"])
        )
        if (
            validated_input is not None
            and str(validated_input["checkpoint_sha256"])
            != str(checkpoint_record["sha256"])
        ):
            raise ContractError(
                f"Validated checkpoint differs for {analysis}/{dataset}/{task}/{model_label}"
            )
        head_hashes = {
            seed: str(record["sha256"]) for seed, record in head_records.items()
        }
        identity = _job_identity(
            protocol_hash,
            analysis=analysis,
            split=split,
            dataset=dataset,
            task=task,
            model_label=model_label,
            source_config_sha256=str(config_record["sha256"]),
            expected_config_sha256=expected_config_sha,
            checkpoint_sha256=str(checkpoint_record["sha256"]),
            head_sha256=head_hashes,
            implementation_sha256=str(implementation_record["sha256"]),
        )
        run_hash = sha256_json(identity)
        result_tag = str(_task_meta(dataset, task)["result_tag"])
        output_dir = run_dir / "raw" / split / analysis / result_tag / model_label
        command = _base_command(
            python=python,
            config_path=config_path,
            checkpoint_path=checkpoint_path,
            protocol_path=protocol_path,
            run_dir=run_dir,
            run_id=run_id,
            analysis=analysis,
            dataset=dataset,
            task=task,
            model_label=model_label,
            split=split,
            batch_size=int(protocol["runtime"]["batch_size"]),
            num_workers=int(protocol["runtime"]["num_workers"]),
        )
        if analysis == "mdrop_missing_modality_robustness":
            command.extend(
                [
                    "--seeds",
                    ",".join(str(seed) for seed in HEAD_SEEDS),
                    "--checkpoint-map",
                    json.dumps(head_paths, sort_keys=True, separators=(",", ":")),
                    "--interventions",
                    ",".join(protocol["interventions"]["missing_modality_conditions"]),
                ]
            )
        elif analysis in {"r_objective_correspondence", "s_cross_view_correspondence"}:
            key = "r_subsets" if analysis.startswith("r_") else "s_view_subsets"
            command.extend(["--subsets", ",".join(protocol["interventions"][key])])

        inputs: dict[str, Any] = {
            "config": config_record,
            "checkpoint": checkpoint_record,
            "training_config": training_config_record,
            "run_cli": run_cli_record,
            "evaluator": implementation_record,
        }
        inputs.update({f"head_seed{seed}": record for seed, record in head_records.items()})
        environment = {
            "BIOSYNERGY_RUN_HASH": run_hash,
            "BIOSYNERGY_PROTOCOL_HASH": protocol_hash,
            "BIOSYNERGY_EXPECTED_CHECKPOINT_SHA256": str(checkpoint_record["sha256"]),
        }
        if head_hashes:
            environment["BIOSYNERGY_EXPECTED_HEAD_CHECKPOINT_SHA256_MAP"] = json.dumps(
                head_hashes, sort_keys=True, separators=(",", ":")
            )
        if validated_input is not None:
            environment["BIOSYNERGY_EXPECTED_CONFIG_SHA256"] = expected_config_sha
        jobs.append(
            {
                "ordinal": ordinal,
                "priority": ANALYSIS_PRIORITIES[analysis],
                "job_id": f"{split}.{analysis}.{result_tag}.{model_label}",
                "run_hash": run_hash,
                "identity": identity,
                "analysis": analysis,
                "split": split,
                "dataset": dataset,
                "task": task,
                "result_tag": result_tag,
                "model_label": model_label,
                "output_dir": str(output_dir),
                "success_marker": str(output_dir / "_SUCCESS"),
                "command": command,
                "environment": environment,
                "inputs": inputs,
            }
        )

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "protocol_hash": protocol_hash,
        "protocol_file": str(protocol_path.resolve()),
        "split": split,
        "created_at_utc": utc_now(),
        "jobs": jobs,
    }
    destination = output or protocol_path.parent / f"jobs.{split}.json"
    atomic_write_json(destination, manifest)
    validate_jobs_document(destination, protocol_hash=protocol_hash)
    return destination


def verify_protocol(path: Path, *, verify_artifacts: bool) -> None:
    document, protocol = load_protocol(path)
    if document.get("state") not in {"candidate", "locked"}:
        raise ContractError(f"Invalid protocol state: {document.get('state')!r}")
    if document.get("state") == "locked":
        validate_lock_evidence(document)
    if not verify_artifacts:
        return

    artifacts = protocol["artifacts"]
    verify_artifact(artifacts["config"])
    for dataset in DATASETS:
        for label in MODEL_LABELS:
            verify_artifact(artifacts["pretrain_checkpoints"][dataset][label])
            verify_artifact(artifacts["training_configs"][dataset][label])
        for meta in TASK_METADATA[dataset]:
            task = str(meta["specific_task"])
            for label in MODEL_LABELS:
                for seed in HEAD_SEEDS:
                    verify_artifact(
                        artifacts["downstream_heads"][dataset][task][label][str(seed)]
                    )
    for record in artifacts["implementations"].values():
        verify_artifact(record)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    candidate = subparsers.add_parser("candidate", help="Create MDrop validation candidate")
    candidate.add_argument("--run-id", required=True)
    candidate.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    candidate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    jobs = subparsers.add_parser("jobs", help="Materialise valid/test MDrop jobs")
    jobs.add_argument("--protocol-file", type=Path, required=True)
    jobs.add_argument("--split", choices=("valid", "test"), required=True)
    jobs.add_argument("--python", default=str(DEFAULT_PYTHON))
    jobs.add_argument("--output", type=Path)

    lock = subparsers.add_parser("lock", help="Lock after complete MDrop validation")
    lock.add_argument("--candidate", type=Path, required=True)
    lock.add_argument("--validation-jobs", type=Path, required=True)
    lock.add_argument("--supervisor-manifest", type=Path, required=True)
    lock.add_argument("--output", type=Path)

    verify = subparsers.add_parser("verify", help="Verify protocol and pinned artifacts")
    verify.add_argument("--protocol-file", type=Path, required=True)
    verify.add_argument("--verify-artifacts", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "candidate":
            path = write_candidate(
                run_id=args.run_id,
                output_root=args.output_root,
                config=args.config,
            )
        elif args.command == "jobs":
            path = make_jobs(
                args.protocol_file,
                split=args.split,
                python=str(args.python),
                output=args.output,
            )
        elif args.command == "lock":
            path = lock_protocol(
                args.candidate,
                validation_jobs_path=args.validation_jobs,
                supervisor_manifest_path=args.supervisor_manifest,
                output=args.output,
            )
        else:
            verify_protocol(args.protocol_file, verify_artifacts=args.verify_artifacts)
            path = args.protocol_file
    except ContractError as exc:
        print(f"[mdrop-protocol] ERROR: {exc}", file=sys.stderr)
        return 2
    print(path.expanduser().resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
