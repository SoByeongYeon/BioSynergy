#!/usr/bin/env python3
"""Create, lock, and materialize the reviewer-inference protocol.

The validation candidate and locked test protocol intentionally share the same
``protocol_hash``.  Locking adds evidence that every validation job completed;
it never rewrites a scientific condition after results have been observed.
"""

from __future__ import annotations

import argparse
import json
import os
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
    sha256_file,
    sha256_json,
    validate_hash,
    validate_success_marker,
    verify_artifact,
)


REPO_ROOT = Path(__file__).resolve().parents[4]
CLEAR_ROOT = REPO_ROOT / "biosynergy"
DEFAULT_OUTPUT_ROOT = CLEAR_ROOT / "reports" / "reviewer_inference"
DEFAULT_CONFIG = CLEAR_ROOT / "configs" / "default.yaml"
CHECKPOINT_ROOT = REPO_ROOT / "biosynergy" / "checkpoints" / "legacy" / "checkpoints_multimodal"
FULL_MODEL_STEM = (
    "biosynergy_v9_Suff_TSC_MDrop_revised_final_"
    "MLPairProdDiffSK_compact_PatchTSTPhysioPW128"
)
DATASETS = ("physionet2018", "dreamt", "multiphysio_hrc")
TASK_METADATA: dict[str, tuple[dict[str, str], ...]] = {
    "physionet2018": (
        {"specific_task": "sleep_stage", "result_tag": "physionet2018_sleep_stage"},
        {"specific_task": "arousal", "result_tag": "physionet2018_arousal"},
    ),
    "dreamt": (
        {"specific_task": "sleep_stage", "result_tag": "dreamt_sleep_stage"},
        {"specific_task": "hypopnea", "result_tag": "dreamt_hypopnea"},
    ),
    "multiphysio_hrc": (
        {"specific_task": "stai_class", "result_tag": "multiphysio_hrc_stai_class"},
        {"specific_task": "nasa_class", "result_tag": "multiphysio_hrc_nasa_class"},
    ),
}
REPRESENTATIVE_TASKS = {
    "physionet2018": "sleep_stage",
    "dreamt": "sleep_stage",
    "multiphysio_hrc": "stai_class",
}
ANALYSIS_MODELS: dict[str, tuple[str, ...]] = {
    "s_temporal_desynchronization": ("Full", "NoMM"),
    "r_objective_correspondence": ("Full", "NoRloss"),
    "u_donor_selectivity": ("Full", "NoUloss"),
}
ANALYSIS_PRIORITIES = {
    "s_temporal_desynchronization": 0,
    "r_objective_correspondence": 1,
    "u_donor_selectivity": 2,
}
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def mapped_artifact(section: str, key: str) -> Path | None:
    """Resolve an explicitly recorded new-run artifact, never guess a model.

    BIOSYNERGY_ANALYSIS_CHECKPOINT_MAP may select a fresh camera-ready run's
    analysis_checkpoints.json. Missing keys fall back to canonical clear paths.
    Present-but-missing files are errors, preventing accidental use of another
    checkpoint when a required training job has not completed yet.
    """
    from biosynergy.utils.paths import resolve_runtime_path
    source = Path(os.environ.get(
        "BIOSYNERGY_ANALYSIS_CHECKPOINT_MAP",
        str(CLEAR_ROOT / "checkpoints" / "analysis_checkpoints.json"),
    ))
    if not source.is_file():
        return None
    payload = json.loads(source.read_text())
    value = payload.get(section, {}).get(key)
    if value is None:
        return None
    path = resolve_runtime_path(value)
    if not path.is_file():
        raise ContractError(f"Mapped {section}/{key} has not been produced: {path}")
    return path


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
    value = result.stdout.strip()
    return value or None


def _ablation_checkpoint_root(dataset: str) -> Path:
    suffix = (
        "processed_new_revised_final_compact_patchtst_physio_pw128_"
        "mlppd_k4_physionet2018_ablation"
        if dataset == "physionet2018"
        else "processed_new_revised_final_compact_patchtst_physio_pw128_mlppd_k4_ablation"
    )
    return CHECKPOINT_ROOT / suffix / dataset


def discover_checkpoint(dataset: str, model_label: str) -> Path:
    """Resolve exactly one final K4 checkpoint for a dataset/model label."""

    if dataset not in DATASETS:
        raise ContractError(f"Unsupported paper dataset: {dataset!r}")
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
    elif model_label in {"NoMM", "NoRloss", "NoUloss"}:
        base = (
            _ablation_checkpoint_root(dataset)
            / f"{FULL_MODEL_STEM}_{model_label}"
            / "seed2026"
        )
    else:
        raise ContractError(f"Unknown model label: {model_label!r}")
    matches = sorted(base.glob("*/*_final.pth"))
    if not matches and model_label == "Full":
        # The standard clear launcher writes a different, deterministic tree
        # from archived flat camera-ready configs. Both live inside clear.
        from biosynergy.utils.config import (
            build_pretrain_config, last_checkpoint_path, load_yaml,
        )
        generated = build_pretrain_config(
            load_yaml(DEFAULT_CONFIG), dataset=dataset, seed=2026,
            gpu_ids=[0], master_port=48400,
        )
        candidate = last_checkpoint_path(generated)
        if candidate.is_file():
            matches = [candidate]
    if len(matches) != 1:
        raise ContractError(
            f"Expected exactly one final checkpoint under {base}, found {len(matches)}"
        )
    return matches[0].resolve()


def _artifact_manifest(config: Path) -> dict[str, Any]:
    checkpoints: dict[str, dict[str, Any]] = {}
    required_models = sorted({model for values in ANALYSIS_MODELS.values() for model in values})
    for dataset in DATASETS:
        checkpoints[dataset] = {
            model: artifact_record(discover_checkpoint(dataset, model))
            for model in required_models
            if model == "Full"
            or any(model in models for models in ANALYSIS_MODELS.values())
        }
    return {"config": artifact_record(config), "checkpoints": checkpoints}


def build_protocol(run_id: str, config: Path) -> dict[str, Any]:
    if not SAFE_ID.fullmatch(run_id):
        raise ContractError(
            "run_id must start with an alphanumeric character and contain only "
            "letters, digits, dot, underscore, or hyphen"
        )
    datasets = {
        dataset: [str(task["specific_task"]) for task in TASK_METADATA[dataset]]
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
            "analyses": {name: list(models) for name, models in ANALYSIS_MODELS.items()},
            "pretrain_seed": 2026,
            "head_seeds": [2026, 2027, 2028],
            "excluded": [
                "hmc_sleep",
                "route_donor_counterfactual",
                "NoSwap",
                "NoSuff",
                "NoMDrop",
            ],
        },
        "interventions": {
            "lags_seconds": [1.0, 3.0, 5.0],
            "lag_directions": [-1, 1],
            "s_conditions": ["aligned", "common", "relative", "matched_relative"],
            "s_shift_modalities": ["ecg", "eeg", "emg"],
            "donor_seed": 2027,
            "donor_min_gap_seconds": 60.0,
            "donors_per_anchor": 5,
            "r_subsets": [
                "no_ecg",
                "no_eeg",
                "no_emg",
                "ecg_only",
                "eeg_only",
                "emg_only",
            ],
            "r_primary_subsets": "full_vs_leave_one_out",
            "r_secondary_subsets": "single_modality",
            "u_donor_match": "same_subject_session_joint_label",
        },
        "statistics": {
            "bootstrap_unit": "subject",
            "bootstrap_repetitions": 10000,
            "confidence_level": 0.95,
            "bootstrap_seed": 2027,
            "head_seed_aggregation": "mean_within_bootstrap_replicate",
            "dataset_aggregation": "equal_weight_across_datasets",
            "primary_effects": {
                "s_temporal_desynchronization": "CSI_S(Full)-CSI_S(NoMM)",
                "r_objective_correspondence": "G_R(Full)-G_R(NoRloss)",
                "u_donor_selectivity": "G_U(Full)-G_U(NoUloss)",
            },
        },
        "splits": {
            "protocol_selection": "valid",
            "locked_evaluation": "test",
            "allow_test_before_lock": False,
        },
        "runtime": {
            "batch_size": 128,
            "num_workers": 2,
            "analysis_seed": 2027,
            "resume": True,
            "max_samples": None,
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
        "protocol_hash": sha256_json(protocol),
        "created_at_utc": utc_now(),
        "protocol": protocol,
    }
    atomic_write_json(path, document)
    return path


def load_protocol(path: Path, *, require_state: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    document = read_json(path)
    protocol = protocol_payload(document)
    state = str(document.get("state", ""))
    if require_state and state != require_state:
        raise ContractError(f"Protocol state must be {require_state!r}, got {state!r}")
    return document, protocol


def _job_evidence_key(job: Mapping[str, Any]) -> str:
    return "|".join(
        str(job[key])
        for key in ("analysis", "dataset", "task", "model_label")
    )


def validate_lock_evidence(document: Mapping[str, Any]) -> dict[str, Any]:
    """Verify the immutable validation snapshot attached to a locked protocol."""

    if document.get("state") != "locked":
        raise ContractError("Protocol is not locked")
    evidence = document.get("validation_evidence")
    if not isinstance(evidence, dict):
        raise ContractError("Locked protocol lacks validation_evidence")
    records: dict[str, Path] = {}
    for key in ("validation_jobs", "validation_manifest_snapshot"):
        record = evidence.get(key)
        if not isinstance(record, dict):
            raise ContractError(f"Validation evidence lacks {key}")
        path = Path(str(record.get("path", ""))).expanduser().resolve()
        if not path.is_file() or sha256_file(path) != record.get("sha256"):
            raise ContractError(f"Validation evidence changed or is missing: {path}")
        records[key] = path
    jobs_document = validate_jobs_document(
        records["validation_jobs"], protocol_hash=str(document["protocol_hash"])
    )
    if jobs_document.get("split") != "valid":
        raise ContractError("Locked validation evidence is not a valid-split matrix")
    snapshot = read_json(records["validation_manifest_snapshot"])
    if snapshot.get("protocol_hash") != document["protocol_hash"]:
        raise ContractError("Validation manifest snapshot protocol_hash mismatch")
    statuses = snapshot.get("jobs")
    if not isinstance(statuses, dict):
        raise ContractError("Validation manifest snapshot lacks job statuses")
    expected_ids = [str(job["job_id"]) for job in jobs_document["jobs"]]
    if evidence.get("completed_job_ids") != expected_ids:
        raise ContractError("Locked completed_job_ids differ from validation matrix")
    for job_id in expected_ids:
        if not isinstance(statuses.get(job_id), dict) or statuses[job_id].get("state") != "succeeded":
            raise ContractError(f"Validation evidence is not succeeded: {job_id}")
    validated_inputs = evidence.get("validated_inputs")
    if not isinstance(validated_inputs, dict):
        raise ContractError("Validation evidence lacks validated_inputs")
    expected_keys = {_job_evidence_key(job) for job in jobs_document["jobs"]}
    if set(validated_inputs) != expected_keys:
        raise ContractError("validated_inputs keys differ from the validation job matrix")
    for key, record in validated_inputs.items():
        if not isinstance(record, dict):
            raise ContractError(f"Invalid validated_inputs record: {key}")
        validate_hash(record.get("config_sha256"), field=f"{key}.config_sha256")
        validate_hash(record.get("checkpoint_sha256"), field=f"{key}.checkpoint_sha256")
    return evidence


def _job_identity(
    protocol_hash: str,
    *,
    analysis: str,
    split: str,
    dataset: str,
    task: str,
    model_label: str,
    config_sha256: str,
    source_config_sha256: str,
    checkpoint_sha256: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_hash": protocol_hash,
        "analysis": analysis,
        "split": split,
        "dataset": dataset,
        "task": task,
        "model_label": model_label,
        "config_sha256": config_sha256,
        "source_config_sha256": source_config_sha256,
        "checkpoint_sha256": checkpoint_sha256,
    }


def _iter_matrix(protocol: Mapping[str, Any]) -> Iterable[tuple[str, str, str, str]]:
    datasets = protocol["scope"]["datasets"]
    analyses = protocol["scope"]["analyses"]
    for analysis in ANALYSIS_MODELS:
        configured_models = tuple(str(x) for x in analyses[analysis])
        if configured_models != ANALYSIS_MODELS[analysis]:
            raise ContractError(f"Unexpected model matrix for {analysis}")
        for dataset in DATASETS:
            representative = str(protocol["scope"]["representative_tasks"][dataset])
            if representative not in datasets[dataset]:
                raise ContractError(
                    f"Representative task {representative!r} is outside {dataset!r} scope"
                )
            for model_label in configured_models:
                yield analysis, dataset, representative, model_label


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
    config_record = protocol["artifacts"]["config"]
    config_path = verify_artifact(config_record)
    verified_checkpoints: dict[str, Path] = {}
    jobs: list[dict[str, Any]] = []
    for ordinal, (analysis, dataset, task, model_label) in enumerate(_iter_matrix(protocol)):
        checkpoint_record = protocol["artifacts"]["checkpoints"][dataset][model_label]
        checkpoint_digest = str(checkpoint_record["sha256"])
        if checkpoint_digest not in verified_checkpoints:
            verified_checkpoints[checkpoint_digest] = verify_artifact(checkpoint_record)
        checkpoint_path = verified_checkpoints[checkpoint_digest]
        result_tag = next(
            str(meta["result_tag"])
            for meta in TASK_METADATA[dataset]
            if str(meta["specific_task"]) == task
        )
        output_dir = run_dir / "raw" / split / analysis / result_tag / model_label
        validated_input = (
            lock_evidence["validated_inputs"][_job_evidence_key(
                {
                    "analysis": analysis,
                    "dataset": dataset,
                    "task": task,
                    "model_label": model_label,
                }
            )]
            if lock_evidence is not None
            else None
        )
        expected_config_sha = (
            str(validated_input["config_sha256"])
            if validated_input is not None
            else str(config_record["sha256"])
        )
        if (
            validated_input is not None
            and str(validated_input["checkpoint_sha256"]) != str(checkpoint_record["sha256"])
        ):
            raise ContractError(
                f"Validated checkpoint differs for {analysis}/{dataset}/{task}/{model_label}"
            )
        identity = _job_identity(
            protocol_hash,
            analysis=analysis,
            split=split,
            dataset=dataset,
            task=task,
            model_label=model_label,
            config_sha256=expected_config_sha,
            source_config_sha256=str(config_record["sha256"]),
            checkpoint_sha256=str(checkpoint_record["sha256"]),
        )
        run_hash = sha256_json(identity)
        job_id = f"{split}.{analysis}.{result_tag}.{model_label}"
        command = [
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
            str(protocol["runtime"]["batch_size"]),
            "--num-workers",
            str(protocol["runtime"]["num_workers"]),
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
        jobs.append(
            {
                "ordinal": ordinal,
                "priority": ANALYSIS_PRIORITIES[analysis],
                "job_id": job_id,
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
                "environment": {
                    "BIOSYNERGY_RUN_HASH": run_hash,
                    "BIOSYNERGY_PROTOCOL_HASH": protocol_hash,
                    "BIOSYNERGY_EXPECTED_CHECKPOINT_SHA256": str(checkpoint_record["sha256"]),
                    **(
                        {"BIOSYNERGY_EXPECTED_CONFIG_SHA256": expected_config_sha}
                        if validated_input is not None
                        else {}
                    ),
                },
                "inputs": {
                    "config": config_record,
                    "checkpoint": checkpoint_record,
                },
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
    return destination


def validate_jobs_document(
    jobs_path: Path,
    *,
    protocol_hash: str | None = None,
) -> dict[str, Any]:
    jobs_document = read_json(jobs_path)
    if int(jobs_document.get("schema_version", -1)) != SCHEMA_VERSION:
        raise ContractError(f"Unsupported jobs schema in {jobs_path}")
    embedded = validate_hash(jobs_document.get("protocol_hash"), field="protocol_hash")
    if protocol_hash and embedded != protocol_hash:
        raise ContractError(f"Jobs protocol_hash does not match protocol: {jobs_path}")
    jobs = jobs_document.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ContractError(f"Jobs document is empty: {jobs_path}")
    ids: set[str] = set()
    for job in jobs:
        if not isinstance(job, dict):
            raise ContractError(f"Invalid job entry in {jobs_path}")
        job_id = str(job.get("job_id", ""))
        if not SAFE_ID.fullmatch(job_id) or job_id in ids:
            raise ContractError(f"Invalid or duplicate job_id {job_id!r}")
        ids.add(job_id)
        expected = sha256_json(job.get("identity"))
        if job.get("run_hash") != expected:
            raise ContractError(f"run_hash mismatch for job {job_id}")
        output_dir = Path(str(job.get("output_dir", ""))).resolve()
        if Path(str(job.get("success_marker", ""))).resolve() != output_dir / "_SUCCESS":
            raise ContractError(f"success_marker does not match output_dir for {job_id}")
        command = job.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(x, str) for x in command):
            raise ContractError(f"Invalid command for job {job_id}")
    return jobs_document


def lock_protocol(
    candidate_path: Path,
    *,
    validation_jobs_path: Path,
    supervisor_manifest_path: Path,
    output: Path | None = None,
) -> Path:
    candidate, protocol = load_protocol(candidate_path, require_state="candidate")
    protocol_hash = validate_hash(candidate["protocol_hash"], field="protocol_hash")
    jobs_document = validate_jobs_document(validation_jobs_path, protocol_hash=protocol_hash)
    if jobs_document.get("split") != "valid":
        raise ContractError("Only a completed validation job matrix can lock the protocol")
    manifest = read_json(supervisor_manifest_path)
    if manifest.get("protocol_hash") != protocol_hash:
        raise ContractError("Supervisor manifest protocol_hash does not match candidate")
    statuses = manifest.get("jobs")
    if not isinstance(statuses, dict):
        raise ContractError("Supervisor manifest lacks job statuses")
    validated_inputs: dict[str, dict[str, str]] = {}
    for job in jobs_document["jobs"]:
        job_id = str(job["job_id"])
        status = statuses.get(job_id)
        if not isinstance(status, dict) or status.get("state") != "succeeded":
            raise ContractError(f"Validation job is not succeeded: {job_id}")
        marker = validate_success_marker(Path(job["output_dir"]), str(job["run_hash"]))
        metadata = marker.get("metadata")
        if not isinstance(metadata, dict):
            raise ContractError(f"Validation marker lacks metadata: {job_id}")
        config_sha = validate_hash(
            metadata.get("config_sha256"), field=f"{job_id}.config_sha256"
        )
        checkpoint_sha = validate_hash(
            metadata.get("checkpoint_sha256"), field=f"{job_id}.checkpoint_sha256"
        )
        expected_checkpoint = str(job["inputs"]["checkpoint"]["sha256"])
        if checkpoint_sha != expected_checkpoint:
            raise ContractError(f"Validation checkpoint hash mismatch: {job_id}")
        validated_inputs[_job_evidence_key(job)] = {
            "config_sha256": config_sha,
            "checkpoint_sha256": checkpoint_sha,
        }

    snapshot_path = candidate_path.parent / "validation_manifest_snapshot.json"
    atomic_write_json(snapshot_path, manifest)
    evidence = {
        "validation_jobs": {
            "path": str(validation_jobs_path.resolve()),
            "sha256": sha256_file(validation_jobs_path),
        },
        "validation_manifest_snapshot": {
            "path": str(snapshot_path.resolve()),
            "sha256": sha256_file(snapshot_path),
        },
        "completed_job_ids": [str(job["job_id"]) for job in jobs_document["jobs"]],
        "validated_inputs": validated_inputs,
        "locked_at_utc": utc_now(),
    }
    locked = {
        "schema_version": SCHEMA_VERSION,
        "state": "locked",
        "protocol_hash": protocol_hash,
        "created_at_utc": utc_now(),
        "protocol": protocol,
        "validation_evidence": evidence,
    }
    destination = output or candidate_path.parent / "protocol_lock.json"
    if destination.exists():
        existing = read_json(destination)
        if existing.get("protocol_hash") != protocol_hash:
            raise ContractError(f"A different protocol lock already exists: {destination}")
        raise ContractError(f"Protocol is already locked: {destination}")
    atomic_write_json(destination, locked)
    return destination


def verify_protocol(path: Path, *, verify_artifacts: bool) -> None:
    document, protocol = load_protocol(path)
    if document.get("state") not in {"candidate", "locked"}:
        raise ContractError(f"Invalid protocol state: {document.get('state')!r}")
    if verify_artifacts:
        verify_artifact(protocol["artifacts"]["config"])
        for dataset_records in protocol["artifacts"]["checkpoints"].values():
            for record in dataset_records.values():
                verify_artifact(record)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    candidate = subparsers.add_parser("candidate", help="Create validation candidate")
    candidate.add_argument("--run-id", required=True)
    candidate.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    candidate.add_argument("--config", type=Path, default=DEFAULT_CONFIG)

    jobs = subparsers.add_parser("jobs", help="Materialize valid/test FIFO jobs")
    jobs.add_argument("--protocol-file", type=Path, required=True)
    jobs.add_argument("--split", choices=("valid", "test"), required=True)
    jobs.add_argument("--python", default=sys.executable)
    jobs.add_argument("--output", type=Path)

    lock = subparsers.add_parser("lock", help="Lock after complete validation")
    lock.add_argument("--candidate", type=Path, required=True)
    lock.add_argument("--validation-jobs", type=Path, required=True)
    lock.add_argument("--supervisor-manifest", type=Path, required=True)
    lock.add_argument("--output", type=Path)

    verify = subparsers.add_parser("verify", help="Verify embedded hash and artifacts")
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
                python=args.python,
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
        print(f"[reviewer-protocol] ERROR: {exc}", file=sys.stderr)
        return 2
    print(path.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
