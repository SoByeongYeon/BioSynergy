#!/usr/bin/env python3
"""Unified public CLI for the analysis implementations in ``impl/``."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from biosynergy.data.registry import DATASETS, tasks_for_dataset  # noqa: E402
from biosynergy.task.analysis.common import (  # noqa: E402
    ANALYSIS_ROOT,
    COMPONENT_ANALYSIS_ROOT,
    AnalysisContext,
    add_common_args,
    append_optional,
    build_context,
    class_names,
    configured_seeds,
    downstream_config,
    downstream_config_bundle,
    downstream_probe_command,
    output_dir,
    pretrain_feature_command,
    run_command,
)
from biosynergy.utils.paths import CLEAR_ROOT  # noqa: E402


PAPER = "paper"
EXPLORATORY = "exploratory"
DOWNSTREAM = "downstream_head"
PRETRAINED = "pretrained"
EMBEDDINGS = "embeddings"
EMBEDDING_SCRIPT = ANALYSIS_ROOT / "embedding_probe" / "extract_embeddings.py"
DEFAULT_EMBEDDING_ROOT = CLEAR_ROOT / "results" / "analysis" / "embeddings"
DEFAULT_REVIEWER_ROOT = CLEAR_ROOT / "reports" / "reviewer_inference"


@dataclass(frozen=True)
class AnalysisSpec:
    name: str
    impl: Path
    group: str
    input_kind: str
    description: str
    build: Callable[[AnalysisContext, argparse.Namespace], list[str]]
    datasets: tuple[str, ...] = ()
    tasks: tuple[str, ...] = ()

    def applies(self, dataset: str, task: str) -> bool:
        return (not self.datasets or dataset in self.datasets) and (
            not self.tasks or task in self.tasks
        )


class MissingAnalysisInput(RuntimeError):
    """Raised when a selected analysis lacks a required checkpoint/artifact."""


def _extra_pair(command: list[str], option: str, value: object | None) -> None:
    if value is not None and str(value) != "":
        command.extend([option, str(value)])


def _downstream_intervention_command(
    ctx: AnalysisContext,
    args: argparse.Namespace,
    *,
    script: Path,
    name: str,
) -> list[str]:
    extra: list[str] = []
    _extra_pair(extra, "--interventions", args.interventions)
    _extra_pair(extra, "--checkpoint", args.checkpoint)
    _extra_pair(
        extra,
        "--checkpoint-map",
        _downstream_checkpoint_map(ctx, args, mode="linear_probing"),
    )
    return downstream_probe_command(
        script,
        ctx,
        args,
        name,
        args.seeds or configured_seeds(ctx.config),
        extra,
        mode="linear_probing",
    )


def _input_modality_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    return _downstream_intervention_command(
        ctx,
        args,
        script=ANALYSIS_ROOT / "modality_ablation" / "evaluate_modality_ablation.py",
        name="input_modality_ablation",
    )


def _component_zeroout_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    return _downstream_intervention_command(
        ctx,
        args,
        script=ANALYSIS_ROOT / "component_intervention" / "evaluate_component_zeroout.py",
        name="component_zeroout",
    )


def _r_subset_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    extra: list[str] = []
    _extra_pair(extra, "--interventions", args.interventions)
    if args.save_features:
        extra.append("--save-features")
    return pretrain_feature_command(
        COMPONENT_ANALYSIS_ROOT / "evaluate_r_subset_stability.py",
        ctx,
        args,
        "r_subset_stability",
        extra,
    )


def _representation_command(
    ctx: AnalysisContext,
    args: argparse.Namespace,
    *,
    metric: str,
    analysis_name: str,
) -> list[str]:
    return [
        sys.executable,
        str(COMPONENT_ANALYSIS_ROOT / "evaluate_s_representation_structure.py"),
        "--dataset-tasks",
        str(ctx.task_meta["result_tag"]),
        "--variant",
        ctx.variant,
        "--embedding-root",
        str(args.embedding_root),
        "--output-dir",
        str(output_dir(analysis_name, ctx)),
        "--metrics",
        metric,
        "--alpha",
        str(args.alpha),
        "--seed",
        str(args.seed),
    ]


def _s_structure_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    return _representation_command(
        ctx,
        args,
        metric="pairwise_cka",
        analysis_name="s_representation_structure",
    )


def _s_nonadditivity_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    return _representation_command(
        ctx,
        args,
        metric="s_nonadditivity",
        analysis_name="s_nonadditivity",
    )


def _state_coupling_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    command = _representation_command(
        ctx,
        args,
        metric="state_modality_coupling",
        analysis_name="state_modality_coupling",
    )
    command.extend(["--min-state-samples", str(args.min_state_samples)])
    command.extend(["--max-samples-per-state", str(args.max_samples_per_state)])
    return command


def _s_subset_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    extra = ["--seed", str(args.seed)]
    _extra_pair(extra, "--conditions", args.conditions)
    if args.subject_stratified:
        extra.append("--subject-stratified")
    if args.save_features:
        extra.append("--save-features")
    return pretrain_feature_command(
        COMPONENT_ANALYSIS_ROOT / "evaluate_s_subset_reconfiguration.py",
        ctx,
        args,
        "s_subset_reconfiguration",
        extra,
    )


def _temporal_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    extra = [
        "--specific-task",
        ctx.task,
        "--event-label",
        args.event_label,
        "--event-radius",
        str(args.event_radius),
        "--features",
        args.features,
    ]
    _extra_pair(extra, "--baseline-offsets", args.baseline_offsets)
    return pretrain_feature_command(
        COMPONENT_ANALYSIS_ROOT / "evaluate_synergy_temporal_dynamics.py",
        ctx,
        args,
        "synergy_temporal_dynamics",
        extra,
    )


def _coactivation_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    event_label = args.event_label
    if event_label == "auto":
        event_label = "1" if int(ctx.task_meta["num_class"]) == 2 else "all"
    extra = [
        "--specific-task",
        ctx.task,
        "--event-label",
        str(event_label),
        "--event-radius",
        str(args.event_radius),
        "--features",
        args.features,
        "--coactivation",
    ]
    _extra_pair(extra, "--baseline-offsets", args.baseline_offsets)
    return pretrain_feature_command(
        COMPONENT_ANALYSIS_ROOT / "evaluate_synergy_temporal_dynamics.py",
        ctx,
        args,
        "synergy_modality_coactivation",
        extra,
    )


def _trained_head_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    mode = "fine_tune" if args.readout_mode == "fine_tune" else "linear_probing"
    command = [
        sys.executable,
        str(COMPONENT_ANALYSIS_ROOT / "evaluate_trained_head_component_reliance.py"),
        "--config",
        str(downstream_config(ctx, args, mode=mode)),
        "--dataset",
        ctx.dataset,
        "--task",
        ctx.task,
        "--variant",
        ctx.variant,
        "--readout-mode",
        args.readout_mode,
        "--seeds",
        args.seeds or configured_seeds(ctx.config),
        "--split",
        str(args.split),
        "--device",
        ctx.device,
        "--specific-task",
        ctx.task,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--output-dir",
        str(output_dir("trained_head_component_reliance", ctx)),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    append_optional(command, "--max-samples", args.max_samples)
    _extra_pair(command, "--checkpoint", args.checkpoint)
    _extra_pair(command, "--checkpoint-map", _downstream_checkpoint_map(ctx, args, mode=mode))
    _extra_pair(command, "--counterfactuals", args.counterfactuals)
    _extra_pair(command, "--shuffle-modes", args.shuffle_modes)
    append_optional(command, "--permutations", args.permutations)
    return command


def _s_pairing_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    mode = "fine_tune" if args.readout_mode == "fine_tune" else "linear_probing"
    command = [
        sys.executable,
        str(COMPONENT_ANALYSIS_ROOT / "evaluate_trained_head_component_reliance.py"),
        "--config",
        str(downstream_config(ctx, args, mode=mode)),
        "--dataset",
        ctx.dataset,
        "--task",
        ctx.task,
        "--variant",
        ctx.variant,
        "--readout-mode",
        args.readout_mode,
        "--seeds",
        args.seeds or configured_seeds(ctx.config),
        "--split",
        str(args.split),
        "--device",
        ctx.device,
        "--specific-task",
        ctx.task,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--counterfactuals",
        args.counterfactuals
        or "pairing_shuffle_R,pairing_shuffle_S,pairing_shuffle_U_all",
        "--pairing-anchor",
        args.pairing_anchor,
        "--output-dir",
        str(output_dir("s_pairing_sensitivity", ctx)),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    append_optional(command, "--max-samples", args.max_samples)
    append_optional(command, "--permutations", args.permutations)
    _extra_pair(command, "--checkpoint", args.checkpoint)
    _extra_pair(command, "--checkpoint-map", _downstream_checkpoint_map(ctx, args, mode=mode))
    _extra_pair(command, "--shuffle-modes", args.shuffle_modes)
    return command


def _information_leakage_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(COMPONENT_ANALYSIS_ROOT / "evaluate_information_leakage.py"),
        "--config",
        str(downstream_config(ctx, args, mode="linear_probing")),
        "--checkpoint-path",
        str(ctx.checkpoint),
        "--dataset",
        ctx.dataset,
        "--task",
        ctx.task,
        "--variant",
        ctx.variant,
        "--splits",
        args.splits,
        "--device",
        ctx.device,
        "--specific-task",
        ctx.task,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--features",
        args.features,
        "--targets",
        args.targets,
        "--classifier",
        args.classifier or "ridge",
        "--test-frac",
        str(args.test_frac),
        "--min-class-samples",
        str(args.min_class_samples),
        "--max-chance",
        str(args.max_chance),
        "--output-dir",
        str(output_dir("information_leakage", ctx)),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    append_optional(command, "--max-samples", args.max_samples)
    return command


def _readout_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    train_path, test_path = _embedding_inputs(ctx, args.embedding_root)
    command = [
        sys.executable,
        str(COMPONENT_ANALYSIS_ROOT / "evaluate_interpretable_component_readouts.py"),
        "--train-path",
        str(train_path),
        "--test-path",
        str(test_path),
        "--dataset-task",
        str(ctx.task_meta["result_tag"]),
        "--variant",
        ctx.variant,
        "--models",
        args.models,
        "--feature-sets",
        args.feature_sets,
        "--projections",
        args.projections,
        "--seed",
        str(args.seed),
        "--permutations",
        str(args.permutations if args.permutations is not None else 5),
        "--output-dir",
        str(output_dir("interpretable_component_readouts", ctx)),
    ]
    append_optional(command, "--max-train-samples", args.max_train_samples)
    append_optional(command, "--max-test-samples", args.max_test_samples)
    return command


def _u_source_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(COMPONENT_ANALYSIS_ROOT / "evaluate_u_source_modality.py"),
        "--config",
        str(downstream_config(ctx, args, mode="linear_probing")),
        "--checkpoint-path",
        str(ctx.checkpoint),
        "--dataset",
        ctx.dataset,
        "--task",
        ctx.task,
        "--variant",
        ctx.variant,
        "--train-split",
        args.train_split,
        "--test-split",
        args.test_split,
        "--device",
        ctx.device,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--class-names",
        class_names(ctx.task_meta),
        "--classifier",
        args.classifier or "logreg",
        "--output-dir",
        str(output_dir("u_source_modality", ctx)),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    append_optional(command, "--max-train-samples", args.max_train_samples)
    append_optional(command, "--max-test-samples", args.max_test_samples)
    return command


def _dynamic_interaction_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(COMPONENT_ANALYSIS_ROOT / "analyze_synergy_dynamic_interaction.py"),
        "--config",
        str(downstream_config(ctx, args, mode="linear_probing")),
        "--checkpoint-path",
        str(ctx.checkpoint),
        "--dataset",
        ctx.dataset,
        "--task",
        ctx.task,
        "--variant",
        ctx.variant,
        "--split",
        str(args.split),
        "--device",
        ctx.device,
        "--specific-task",
        ctx.task,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--class-names",
        class_names(ctx.task_meta),
        "--output-dir",
        str(output_dir("synergy_dynamic_interaction", ctx)),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    append_optional(command, "--max-samples", args.max_samples)
    return command


def _reviewer_output_dir(
    ctx: AnalysisContext,
    args: argparse.Namespace,
    analysis_name: str,
) -> Path:
    if not args.run_id:
        raise ValueError(f"{analysis_name} requires --run-id")
    if not args.analysis_label:
        raise ValueError(f"{analysis_name} requires --analysis-label (for example Full or NoMM)")
    if args.output_root:
        run_root = Path(args.output_root).expanduser()
        if not run_root.is_absolute():
            run_root = REPO_ROOT / run_root
    else:
        root = Path(args.analysis_output_root or DEFAULT_REVIEWER_ROOT).expanduser()
        if not root.is_absolute():
            root = REPO_ROOT / root
        run_root = root / str(args.run_id)
    return (
        run_root.resolve()
        / "raw"
        / str(args.split)
        / analysis_name
        / str(ctx.task_meta["result_tag"])
        / str(args.analysis_label)
    )


def _reviewer_pretrained_command(
    ctx: AnalysisContext,
    args: argparse.Namespace,
    *,
    script: Path,
    analysis_name: str,
    extra: Sequence[str] = (),
) -> list[str]:
    command = [
        sys.executable,
        str(script),
        "--config",
        str(downstream_config(ctx, args, mode="linear_probing")),
        "--checkpoint-path",
        str(ctx.checkpoint),
        "--dataset",
        ctx.dataset,
        "--task",
        ctx.task,
        "--specific-task",
        ctx.task,
        "--variant",
        ctx.variant,
        "--analysis-label",
        str(args.analysis_label),
        "--run-id",
        str(args.run_id),
        "--split",
        str(args.split),
        "--device",
        ctx.device,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--output-dir",
        str(_reviewer_output_dir(ctx, args, analysis_name)),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    append_optional(command, "--max-samples", args.max_samples)
    _extra_pair(command, "--run-hash", args.run_hash)
    _extra_pair(command, "--protocol-file", args.protocol_file)
    if args.resume:
        command.append("--resume")
    command.extend(str(value) for value in extra)
    return command


def _s_desynchronization_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    return _reviewer_pretrained_command(
        ctx,
        args,
        script=COMPONENT_ANALYSIS_ROOT / "evaluate_s_temporal_desynchronization.py",
        analysis_name="s_temporal_desynchronization",
        extra=(
            "--lags-seconds",
            str(args.lags_seconds),
            "--shift-modalities",
            str(args.shift_modalities),
        ),
    )


def _r_objective_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    return _reviewer_pretrained_command(
        ctx,
        args,
        script=COMPONENT_ANALYSIS_ROOT / "evaluate_r_objective_correspondence.py",
        analysis_name="r_objective_correspondence",
        extra=(
            "--subsets",
            str(args.subsets),
            "--min-donor-gap-seconds",
            str(args.min_donor_gap_seconds),
            "--donor-permutations",
            str(args.donor_permutations),
            "--analysis-seed",
            str(args.seed),
        ),
    )


def _u_donor_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    return _reviewer_pretrained_command(
        ctx,
        args,
        script=COMPONENT_ANALYSIS_ROOT / "evaluate_u_donor_selectivity.py",
        analysis_name="u_donor_selectivity",
        extra=(
            "--min-donor-gap-seconds",
            str(args.min_donor_gap_seconds),
            "--donor-permutations",
            str(args.donor_permutations),
            "--analysis-seed",
            str(args.seed),
        ),
    )


def _s_cross_view_command(ctx: AnalysisContext, args: argparse.Namespace) -> list[str]:
    return _reviewer_pretrained_command(
        ctx,
        args,
        script=COMPONENT_ANALYSIS_ROOT / "evaluate_s_cross_view_correspondence.py",
        analysis_name="s_cross_view_correspondence",
        extra=(
            "--subsets",
            str(args.subsets),
            "--min-donor-gap-seconds",
            str(args.min_donor_gap_seconds),
            "--donor-permutations",
            str(args.donor_permutations),
            "--analysis-seed",
            str(args.seed),
        ),
    )


def _mdrop_robustness_command(
    ctx: AnalysisContext,
    args: argparse.Namespace,
) -> list[str]:
    if not args.run_id:
        raise ValueError("mdrop_missing_modality_robustness requires --run-id")
    if not args.analysis_label:
        raise ValueError(
            "mdrop_missing_modality_robustness requires --analysis-label (Full or NoMDrop)"
        )
    checkpoint_map = args.checkpoint_map or _downstream_checkpoint_map(
        ctx,
        args,
        mode="linear_probing",
    )
    command = [
        sys.executable,
        str(
            ANALYSIS_ROOT
            / "modality_ablation"
            / "evaluate_mdrop_missing_modality_robustness.py"
        ),
        "--config",
        str(downstream_config(ctx, args, mode="linear_probing")),
        "--dataset",
        ctx.dataset,
        "--task",
        ctx.task,
        "--variant",
        ctx.variant,
        "--analysis-label",
        str(args.analysis_label),
        "--run-id",
        str(args.run_id),
        "--seeds",
        args.seeds or configured_seeds(ctx.config),
        "--checkpoint-map",
        str(checkpoint_map),
        "--split",
        str(args.split),
        "--device",
        ctx.device,
        "--specific-task",
        ctx.task,
        "--num-class",
        str(ctx.task_meta["num_class"]),
        "--class-names",
        class_names(ctx.task_meta),
        "--interventions",
        args.interventions or ",".join(
            (
                "full",
                "no_ecg",
                "no_eeg",
                "no_emg",
                "ecg_only",
                "eeg_only",
                "emg_only",
            )
        ),
        "--anchor-policy",
        str(args.anchor_policy),
        "--output-dir",
        str(
            _reviewer_output_dir(
                ctx,
                args,
                "mdrop_missing_modality_robustness",
            )
        ),
    ]
    append_optional(command, "--batch-size", args.batch_size)
    append_optional(command, "--num-workers", args.num_workers)
    append_optional(command, "--max-samples", args.max_samples)
    _extra_pair(command, "--run-hash", args.run_hash)
    _extra_pair(command, "--protocol-file", args.protocol_file)
    if args.resume:
        command.append("--resume")
    return command


_SPECS = [
    AnalysisSpec(
        "s_temporal_desynchronization",
        COMPONENT_ANALYSIS_ROOT / "evaluate_s_temporal_desynchronization.py",
        PAPER,
        PRETRAINED,
        "S sensitivity to common versus relative temporal shifts (Full vs NoMM).",
        _s_desynchronization_command,
        datasets=("physionet2018", "dreamt", "multiphysio_hrc"),
        tasks=("sleep_stage", "stai_class"),
    ),
    AnalysisSpec(
        "r_objective_correspondence",
        COMPONENT_ANALYSIS_ROOT / "evaluate_r_objective_correspondence.py",
        PAPER,
        PRETRAINED,
        "R same-window subset consistency relative to matched distant donors.",
        _r_objective_command,
        datasets=("physionet2018", "dreamt", "multiphysio_hrc"),
        tasks=("sleep_stage", "stai_class"),
    ),
    AnalysisSpec(
        "u_donor_selectivity",
        COMPONENT_ANALYSIS_ROOT / "evaluate_u_donor_selectivity.py",
        PAPER,
        PRETRAINED,
        "U input-modality donor selectivity (Full vs NoUloss).",
        _u_donor_command,
        datasets=("physionet2018", "dreamt", "multiphysio_hrc"),
        tasks=("sleep_stage", "stai_class"),
    ),
    AnalysisSpec(
        "s_cross_view_correspondence",
        COMPONENT_ANALYSIS_ROOT / "evaluate_s_cross_view_correspondence.py",
        PAPER,
        PRETRAINED,
        "S same-window full-to-pair correspondence relative to matched distant donors.",
        _s_cross_view_command,
        datasets=("physionet2018", "dreamt", "multiphysio_hrc"),
        tasks=("sleep_stage", "stai_class"),
    ),
    AnalysisSpec(
        "mdrop_missing_modality_robustness",
        ANALYSIS_ROOT
        / "modality_ablation"
        / "evaluate_mdrop_missing_modality_robustness.py",
        PAPER,
        DOWNSTREAM,
        "Frozen-head full/LOO/single-input robustness for Full versus NoMDrop.",
        _mdrop_robustness_command,
        datasets=("physionet2018", "dreamt", "multiphysio_hrc"),
    ),
    AnalysisSpec(
        "input_modality_ablation",
        ANALYSIS_ROOT / "modality_ablation" / "evaluate_modality_ablation.py",
        PAPER,
        DOWNSTREAM,
        "Raw-input availability intervention; reports prediction change.",
        _input_modality_command,
    ),
    AnalysisSpec(
        "component_zeroout",
        ANALYSIS_ROOT / "component_intervention" / "evaluate_component_zeroout.py",
        PAPER,
        DOWNSTREAM,
        "Post-decomposition R/S/U zero-out; reports prediction change.",
        _component_zeroout_command,
    ),
    AnalysisSpec(
        "trained_head_component_reliance",
        COMPONENT_ANALYSIS_ROOT / "evaluate_trained_head_component_reliance.py",
        PAPER,
        DOWNSTREAM,
        "Frozen trained-head Grad x Activation and shuffle counterfactuals.",
        _trained_head_command,
    ),
    AnalysisSpec(
        "r_subset_stability",
        COMPONENT_ANALYSIS_ROOT / "evaluate_r_subset_stability.py",
        PAPER,
        PRETRAINED,
        "R geometry stability under input-modality subsets.",
        _r_subset_command,
    ),
    AnalysisSpec(
        "s_representation_structure",
        COMPONENT_ANALYSIS_ROOT / "evaluate_s_representation_structure.py",
        PAPER,
        EMBEDDINGS,
        "Cached-embedding pairwise component CKA geometry.",
        _s_structure_command,
    ),
    AnalysisSpec(
        "synergy_temporal_dynamics",
        COMPONENT_ANALYSIS_ROOT / "evaluate_synergy_temporal_dynamics.py",
        PAPER,
        PRETRAINED,
        "Ordered-window component norms around labels, transitions, and events.",
        _temporal_command,
        datasets=("physionet2018", "dreamt"),
    ),
    AnalysisSpec(
        "s_subset_reconfiguration",
        COMPONENT_ANALYSIS_ROOT / "evaluate_s_subset_reconfiguration.py",
        EXPLORATORY,
        PRETRAINED,
        "R/S/U geometry reconfiguration under modality subsets.",
        _s_subset_command,
    ),
    AnalysisSpec(
        "u_source_modality",
        COMPONENT_ANALYSIS_ROOT / "evaluate_u_source_modality.py",
        EXPLORATORY,
        PRETRAINED,
        "Probe whether U_m retains its source-modality identity.",
        _u_source_command,
    ),
    AnalysisSpec(
        "synergy_dynamic_interaction",
        COMPONENT_ANALYSIS_ROOT / "analyze_synergy_dynamic_interaction.py",
        EXPLORATORY,
        PRETRAINED,
        "Sleep-stage-conditioned pair-edge and synergy-key interaction network.",
        _dynamic_interaction_command,
        tasks=("sleep_stage",),
    ),
    AnalysisSpec(
        "s_nonadditivity",
        COMPONENT_ANALYSIS_ROOT / "evaluate_s_representation_structure.py",
        EXPLORATORY,
        EMBEDDINGS,
        "Ridge residual: how much S is not linearly explained by R/U.",
        _s_nonadditivity_command,
    ),
    AnalysisSpec(
        "state_modality_coupling",
        COMPONENT_ANALYSIS_ROOT / "evaluate_s_representation_structure.py",
        EXPLORATORY,
        EMBEDDINGS,
        "Label-conditioned CKA among modality-local U components.",
        _state_coupling_command,
    ),
    AnalysisSpec(
        "information_leakage",
        COMPONENT_ANALYSIS_ROOT / "evaluate_information_leakage.py",
        EXPLORATORY,
        PRETRAINED,
        "Within-split subject/session recoverability confound check.",
        _information_leakage_command,
    ),
    AnalysisSpec(
        "s_pairing_sensitivity",
        COMPONENT_ANALYSIS_ROOT / "evaluate_trained_head_component_reliance.py",
        EXPLORATORY,
        DOWNSTREAM,
        "Recompute components after cross-modal token mispairing, then test the fixed head.",
        _s_pairing_command,
    ),
    AnalysisSpec(
        "synergy_modality_coactivation",
        COMPONENT_ANALYSIS_ROOT / "evaluate_synergy_temporal_dynamics.py",
        EXPLORATORY,
        PRETRAINED,
        "Event-aligned co-activation among modality change streams.",
        _coactivation_command,
        datasets=("physionet2018", "dreamt"),
    ),
    AnalysisSpec(
        "interpretable_component_readouts",
        COMPONENT_ANALYSIS_ROOT / "evaluate_interpretable_component_readouts.py",
        EXPLORATORY,
        EMBEDDINGS,
        "Unified sparse/tree/PCA/V-information/state-pool frozen readouts.",
        _readout_command,
    ),
]

ANALYSES = {spec.name: spec for spec in _SPECS}


def _comma_list(raw: str | None) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def _seeds(args: argparse.Namespace, ctx: AnalysisContext) -> list[int]:
    raw = args.seeds or configured_seeds(ctx.config)
    return [int(value) for value in _comma_list(raw)]


def _embedding_inputs(
    ctx: AnalysisContext,
    root_raw: str | None,
    splits: Sequence[str] = ("train", "test"),
) -> list[Path]:
    if not root_raw:
        return []
    root = Path(root_raw).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    tag = str(ctx.task_meta["result_tag"])
    folder = root.resolve() / tag / ctx.variant / "embeddings"
    return [folder / f"{tag}_{ctx.variant}_{split}.npz" for split in splits]


def _required_embedding_inputs(
    spec: AnalysisSpec,
    ctx: AnalysisContext,
    root_raw: str | None,
) -> list[Path]:
    splits = (
        ("train", "test")
        if spec.name in {"s_nonadditivity", "interpretable_component_readouts"}
        else ("test",)
    )
    return _embedding_inputs(ctx, root_raw, splits)


def _embedding_cache_issue(
    path: Path,
    ctx: AnalysisContext,
    args: argparse.Namespace,
    split: str,
) -> str | None:
    """Return a reason when a canonical embedding cache is absent or stale."""

    if not path.is_file():
        return f"embedding missing: {path}"
    try:
        with np.load(path, allow_pickle=False) as cached:
            if "meta_json" not in cached.files or "y" not in cached.files:
                return f"embedding cache lacks meta_json/y: {path}"
            raw_meta = np.asarray(cached["meta_json"])
            if raw_meta.size != 1:
                return f"embedding cache has invalid meta_json shape: {path}"
            meta = json.loads(str(raw_meta.reshape(()).item()))
            labels = np.asarray(cached["y"])
            if labels.ndim != 1:
                return f"embedding cache labels must be one-dimensional: {path}"
            n_samples = int(labels.shape[0])
            mismatched = [
                key
                for key in cached.files
                if key.startswith("X_") and int(np.asarray(cached[key]).shape[0]) != n_samples
            ]
            if mismatched:
                return (
                    f"embedding cache feature row count differs from y for "
                    f"{','.join(sorted(mismatched))}: {path}"
                )
    except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
        return f"embedding cache unreadable: {path} ({exc})"
    if not isinstance(meta, dict):
        return f"embedding cache metadata is not a mapping: {path}"

    expected = {
        "cache_schema": 1,
        "name": f"{ctx.task_meta['result_tag']}_{ctx.variant}",
        "task": ctx.task,
        "split": split,
        "num_class": int(ctx.task_meta["num_class"]),
        "pretrain_seed": int(ctx.pretrain_seed),
        "max_samples": int(args.max_samples) if args.max_samples is not None else None,
        "n_samples": n_samples,
    }
    for key, value in expected.items():
        if key not in meta:
            return f"embedding cache metadata lacks {key}: {path}"
        if meta[key] != value:
            return (
                f"embedding cache metadata mismatch for {key}: {path} "
                f"(cached={meta[key]!r}, expected={value!r})"
            )

    for key in ("checkpoint", "checkpoint_size_bytes", "checkpoint_mtime_ns"):
        if key not in meta:
            return f"embedding cache metadata lacks {key}: {path}"

    expected_checkpoint = ctx.checkpoint.resolve()
    if meta["checkpoint"] != str(expected_checkpoint):
        return (
            f"embedding cache checkpoint mismatch for checkpoint: {path} "
            f"(cached={meta['checkpoint']!r}, expected={str(expected_checkpoint)!r})"
        )
    if expected_checkpoint.is_file():
        checkpoint_stat = expected_checkpoint.stat()
        provenance = {
            "checkpoint_size_bytes": int(checkpoint_stat.st_size),
            "checkpoint_mtime_ns": int(checkpoint_stat.st_mtime_ns),
        }
        for key, value in provenance.items():
            if meta[key] != value:
                return (
                    f"embedding cache checkpoint mismatch for {key}: {path} "
                    f"(cached={meta[key]!r}, expected={value!r})"
                )
    return None


def _embedding_prepare_commands(
    ctx: AnalysisContext,
    args: argparse.Namespace,
) -> list[list[str]]:
    paths = _embedding_inputs(ctx, args.embedding_root)
    if len(paths) != 2:
        raise ValueError("A canonical --embedding-root is required to prepare embeddings.")
    tag = str(ctx.task_meta["result_tag"])
    commands: list[list[str]] = []
    for split, path in zip(("train", "test"), paths):
        command = [
            sys.executable,
            str(EMBEDDING_SCRIPT),
            "--config",
            str(downstream_config(ctx, args, mode="linear_probing")),
            "--checkpoint-path",
            str(ctx.checkpoint),
            "--name",
            f"{tag}_{ctx.variant}",
            "--task",
            ctx.task,
            "--specific-task",
            ctx.task,
            "--num-class",
            str(ctx.task_meta["num_class"]),
            "--split",
            split,
            "--device",
            ctx.device,
            "--output",
            str(path),
        ]
        append_optional(command, "--batch-size", args.batch_size)
        append_optional(command, "--num-workers", args.num_workers)
        append_optional(command, "--max-samples", args.max_samples)
        commands.append(command)
    return commands


def _downstream_candidates(
    ctx: AnalysisContext,
    args: argparse.Namespace,
    *,
    mode: str,
    seed: int,
) -> list[Path]:
    _, cfg = downstream_config_bundle(ctx, args, mode=mode, seed=seed)
    root = Path(str(cfg["output_dir"])).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    run_name = str(cfg["experiment_name"])
    exact = [
        root / run_name / f"{run_name}_best_checkpoint.pth",
        root / f"{run_name}_best_checkpoint.pth",
        root / f"{run_name}_best.pth",
    ]
    if root.exists():
        exact.extend(sorted(root.glob(f"**/*seed{seed}*best_checkpoint.pth")))
        exact.extend(sorted(root.glob(f"**/*seed{seed}*_best.pth")))
    return exact


def _downstream_checkpoint_map(
    ctx: AnalysisContext,
    args: argparse.Namespace,
    *,
    mode: str,
) -> str | None:
    """Resolve every requested seed before launching a multi-seed engine."""

    if args.checkpoint:
        return None
    mapping: dict[str, str] = {}
    for seed in _seeds(args, ctx):
        candidates = _downstream_candidates(ctx, args, mode=mode, seed=seed)
        selected = next((path for path in candidates if path.is_file()), candidates[0])
        mapping[str(seed)] = str(selected.resolve())
    return json.dumps(mapping, sort_keys=True)


def _missing_inputs(
    spec: AnalysisSpec,
    ctx: AnalysisContext,
    args: argparse.Namespace,
) -> list[str]:
    if spec.name == "mdrop_missing_modality_robustness" and args.checkpoint_map:
        try:
            payload = json.loads(str(args.checkpoint_map))
        except json.JSONDecodeError as exc:
            return [f"--checkpoint-map is not valid JSON: {exc}"]
        if not isinstance(payload, dict):
            return ["--checkpoint-map must be a JSON object keyed by head seed"]
        seeds = _seeds(args, ctx)
        try:
            mapped_seeds = {int(value) for value in payload}
        except (TypeError, ValueError):
            return ["--checkpoint-map keys must be integer head seeds"]
        if mapped_seeds != set(seeds):
            return [
                f"--checkpoint-map seeds {sorted(mapped_seeds)} differ from requested {sorted(seeds)}"
            ]
        missing_paths = []
        for seed in seeds:
            path = Path(str(payload[str(seed)])).expanduser()
            if not path.is_absolute():
                path = REPO_ROOT / path
            if not path.is_file():
                missing_paths.append(f"downstream head seed={seed}: {path.resolve()}")
        return missing_paths

    if spec.input_kind == PRETRAINED:
        return [] if ctx.checkpoint.is_file() else [f"pretrain checkpoint: {ctx.checkpoint}"]

    if spec.input_kind == EMBEDDINGS:
        paths = _required_embedding_inputs(spec, ctx, args.embedding_root)
        if not paths:
            return ["--embedding-root is required"]
        splits = (
            ("train", "test")
            if spec.name in {"s_nonadditivity", "interpretable_component_readouts"}
            else ("test",)
        )
        return [
            issue
            for path, split in zip(paths, splits)
            if (issue := _embedding_cache_issue(path, ctx, args, split)) is not None
        ]

    seeds = _seeds(args, ctx)
    if args.checkpoint:
        if len(seeds) != 1:
            return ["--checkpoint requires exactly one --seeds value"]
        path = Path(args.checkpoint).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        return [] if path.is_file() else [f"downstream checkpoint: {path.resolve()}"]

    mode = (
        "fine_tune"
        if spec.name in {"trained_head_component_reliance", "s_pairing_sensitivity"}
        and args.readout_mode == "fine_tune"
        else "linear_probing"
    )
    missing: list[str] = []
    for seed in seeds:
        candidates = _downstream_candidates(ctx, args, mode=mode, seed=seed)
        if not any(path.is_file() for path in candidates):
            missing.append(
                f"downstream {mode} seed={seed}: expected under {candidates[0].parents[1]}"
            )
    return missing


def _execute_one(
    spec: AnalysisSpec,
    args: argparse.Namespace,
    *,
    missing_policy: str,
) -> str:
    if not spec.impl.is_file():
        raise FileNotFoundError(f"Registered implementation does not exist: {spec.impl}")
    if not spec.applies(str(args.dataset), str(args.task)):
        raise ValueError(
            f"{spec.name} is not applicable to {args.dataset}/{args.task}. "
            f"datasets={spec.datasets or 'all'}, tasks={spec.tasks or 'all'}"
        )

    ctx = build_context(args)
    command = spec.build(ctx, args)
    missing = _missing_inputs(spec, ctx, args)
    planned = getattr(args, "_planned_embeddings", set())
    embedding_paths = (
        _required_embedding_inputs(spec, ctx, args.embedding_root)
        if spec.input_kind == EMBEDDINGS
        else []
    )
    if args.dry_run and embedding_paths and all(str(path) in planned for path in embedding_paths):
        missing = []
    if missing and spec.input_kind == EMBEDDINGS and args.prepare_embeddings:
        if not ctx.checkpoint.is_file():
            missing = [f"pretrain checkpoint for embedding extraction: {ctx.checkpoint}"]
        else:
            prepared_paths = _embedding_inputs(ctx, args.embedding_root)
            for prepare_command, path in zip(
                _embedding_prepare_commands(ctx, args), prepared_paths
            ):
                if args.dry_run and str(path) in planned:
                    continue
                run_command(prepare_command, dry_run=bool(args.dry_run))
                if args.dry_run:
                    planned.add(str(path))
            missing = [] if args.dry_run else _missing_inputs(spec, ctx, args)
    if missing:
        message = f"{spec.name} {ctx.dataset}/{ctx.task}: " + "; ".join(missing)
        if args.dry_run:
            print(f"[DRY-RUN][MISSING] {message}")
            run_command(command, dry_run=True)
            return "dry-run-missing"
        if missing_policy == "skip":
            print(f"[SKIP][MISSING] {message}")
            return "skipped"
        raise MissingAnalysisInput(message)

    run_command(command, dry_run=bool(args.dry_run))
    return "dry-run" if args.dry_run else "completed"


def _add_analysis_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seeds", default=None, help="Comma-separated downstream seeds.")
    parser.add_argument("--checkpoint", default=None, help="Explicit single-seed downstream checkpoint.")
    parser.add_argument(
        "--checkpoint-map",
        default=None,
        help="JSON object mapping requested downstream head seeds to exact checkpoints.",
    )
    parser.add_argument("--interventions", default=None)
    parser.add_argument(
        "--anchor-policy",
        default="require_all_modalities",
        choices=["require_all_modalities"],
        help="Cohort policy for paired missing-modality robustness analysis.",
    )
    parser.add_argument("--save-features", action="store_true")
    parser.add_argument("--embedding-root", default=str(DEFAULT_EMBEDDING_ROOT))
    parser.add_argument(
        "--prepare-embeddings",
        action="store_true",
        help="Materialize missing canonical train/test embeddings from the frozen checkpoint.",
    )
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--conditions", default=None)
    parser.add_argument("--seed", type=int, default=2027, help="Analysis RNG seed.")
    parser.add_argument("--subject-stratified", action="store_true")
    parser.add_argument("--min-state-samples", type=int, default=20)
    parser.add_argument("--max-samples-per-state", type=int, default=5000)
    parser.add_argument("--event-label", default="auto")
    parser.add_argument("--event-radius", type=int, default=5)
    parser.add_argument("--baseline-offsets", default="")
    parser.add_argument("--features", default="R,S,U_eeg,U_ecg,U_emg")
    parser.add_argument(
        "--readout-mode",
        default="linear_probing",
        choices=["linear_probing", "linear_probe", "fine_tune"],
    )
    parser.add_argument("--counterfactuals", default=None)
    parser.add_argument("--pairing-anchor", default="first")
    parser.add_argument("--shuffle-modes", default=None)
    parser.add_argument("--permutations", type=int, default=None)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--test-split", default="test")
    parser.add_argument("--classifier", choices=["logreg", "ridge"], default=None)
    parser.add_argument("--splits", default="train,test")
    parser.add_argument("--targets", default="subject,session")
    parser.add_argument("--test-frac", type=float, default=0.3)
    parser.add_argument("--min-class-samples", type=int, default=8)
    parser.add_argument("--max-chance", type=float, default=60.0)
    parser.add_argument("--models", default="lasso,elasticnet,decision_tree")
    parser.add_argument(
        "--feature-sets",
        default=(
            "R,S,U_all,R_plus_S,R_plus_U_all,S_plus_U_all,RUS_full,"
            "fused_T,fused_C,fused_T_C,statepool_concat"
        ),
    )
    parser.add_argument("--projections", default="none,pca:32")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--lags-seconds", default="1,3,5")
    parser.add_argument("--shift-modalities", default="ecg,eeg,emg")
    parser.add_argument(
        "--subsets",
        default="no_ecg,no_eeg,no_emg,ecg_only,eeg_only,emg_only",
    )
    parser.add_argument("--min-donor-gap-seconds", type=float, default=60.0)
    parser.add_argument("--donor-permutations", type=int, default=5)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="List registered, runnable analyses.")
    list_parser.add_argument("--group", choices=[PAPER, EXPLORATORY, "all"], default="all")

    run_parser = sub.add_parser("run", help="Run one registered analysis.")
    run_parser.add_argument("analysis")
    add_common_args(run_parser)
    _add_analysis_options(run_parser)

    all_parser = sub.add_parser("run-all", help="Run a filtered analysis matrix sequentially.")
    add_common_args(all_parser, require_target=False)
    _add_analysis_options(all_parser)
    all_parser.add_argument("--datasets", default=None, help="Comma-separated dataset filter.")
    all_parser.add_argument("--tasks", default=None, help="Comma-separated specific-task/result-tag filter.")
    all_parser.add_argument("--analyses", default=None, help="Comma-separated analysis filter.")
    all_parser.add_argument("--group", choices=[PAPER, EXPLORATORY, "all"], default="all")
    all_parser.add_argument("--on-missing", choices=["skip", "fail"], default="skip")
    all_parser.add_argument("--continue-on-error", action="store_true")
    return parser


def _selected_specs(group: str, names: Sequence[str] = ()) -> list[AnalysisSpec]:
    requested = set(names)
    unknown = sorted(requested.difference(ANALYSES))
    if unknown:
        raise KeyError(f"Unknown analyses: {', '.join(unknown)}")
    selected = [
        spec
        for spec in _SPECS
        if (group == "all" or spec.group == group) and (not requested or spec.name in requested)
    ]
    if requested and not selected:
        raise ValueError(f"No requested analyses belong to group={group!r}.")
    return selected


def _list(group: str) -> int:
    specs = _selected_specs(group)
    print(f"{'analysis':36s} {'group':12s} {'input':16s} description")
    for spec in specs:
        print(f"{spec.name:36s} {spec.group:12s} {spec.input_kind:16s} {spec.description}")
    return 0


def _targets(args: argparse.Namespace) -> Iterable[tuple[str, str]]:
    from biosynergy.utils.config import load_yaml

    config = load_yaml(args.config)
    requested_datasets = _comma_list(args.datasets or args.dataset)
    datasets = requested_datasets or [str(x) for x in config.get("datasets", DATASETS)]
    unknown_datasets = [name for name in datasets if name not in DATASETS]
    if unknown_datasets:
        raise KeyError(f"Unknown datasets: {', '.join(unknown_datasets)}")
    task_filter = set(_comma_list(args.tasks or args.task))
    for dataset in datasets:
        for meta in tasks_for_dataset(dataset):
            task = str(meta["specific_task"])
            if task_filter and task not in task_filter and str(meta["result_tag"]) not in task_filter:
                continue
            yield dataset, task


def _run_all(args: argparse.Namespace) -> int:
    specs = _selected_specs(args.group, _comma_list(args.analyses))
    counts = {"completed": 0, "dry-run": 0, "dry-run-missing": 0, "skipped": 0, "failed": 0, "not-applicable": 0}
    targets = list(_targets(args))
    args._planned_embeddings = set()
    if not targets:
        raise ValueError("The dataset/task filters matched no registered downstream task.")
    for dataset, task in targets:
        for spec in specs:
            if not spec.applies(dataset, task):
                counts["not-applicable"] += 1
                continue
            job = argparse.Namespace(**vars(args))
            job.dataset = dataset
            job.task = task
            try:
                status = _execute_one(spec, job, missing_policy=args.on_missing)
                counts[status] += 1
            except (
                MissingAnalysisInput,
                FileNotFoundError,
                KeyError,
                ValueError,
                ModuleNotFoundError,
                subprocess.CalledProcessError,
            ) as exc:
                counts["failed"] += 1
                print(f"[FAILED] {spec.name} {dataset}/{task}: {exc}", file=sys.stderr)
                if not args.continue_on_error:
                    print("[SUMMARY] " + " ".join(f"{key}={value}" for key, value in counts.items()))
                    return 1
    print("[SUMMARY] " + " ".join(f"{key}={value}" for key, value in counts.items()))
    return 1 if counts["failed"] else 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return _list(args.group)
        if args.command == "run-all":
            return _run_all(args)
        spec = ANALYSES.get(args.analysis)
        if spec is None:
            raise KeyError(
                f"Unknown analysis {args.analysis!r}; run '{Path(sys.argv[0]).name} list'."
            )
        _execute_one(spec, args, missing_policy="fail")
        return 0
    except (
        MissingAnalysisInput,
        FileNotFoundError,
        KeyError,
        ValueError,
        ModuleNotFoundError,
        subprocess.CalledProcessError,
    ) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 2


def compat_main(name: str, argv: Sequence[str] | None = None) -> None:
    """Keep old one-file entrypoints working while routing through the registry."""

    forwarded = list(sys.argv[1:] if argv is None else argv)
    raise SystemExit(main(["run", name, *forwarded]))


if __name__ == "__main__":
    raise SystemExit(main())
