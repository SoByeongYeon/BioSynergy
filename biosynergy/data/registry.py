"""Datasets and downstream tasks used in BioSynergy."""

from __future__ import annotations

from typing import Any, Dict, List


DATASETS: Dict[str, Dict[str, Any]] = {
    "physionet2018": {
        "window_duration_sec": 30.0,
        "stride_sec": 30.0,
        "target_sfreq": 256,
        "seq_len": 7680,
        "modalities": ["ecg", "eeg", "emg"],
        "sfreq_per_modality": {"ecg": 256, "eeg": 256, "emg": 256},
        "patch_len": {"ecg": 256, "eeg": 256, "emg": 256},
    },
    "dreamt": {
        "window_duration_sec": 30.0,
        "stride_sec": 30.0,
        "target_sfreq": 256,
        "seq_len": 7680,
        "modalities": ["ecg", "eeg", "emg"],
        "sfreq_per_modality": {"ecg": 256, "eeg": 256, "emg": 256},
        "patch_len": {"ecg": 256, "eeg": 256, "emg": 256},
    },
    "multiphysio_hrc": {
        "window_duration_sec": 10.0,
        "stride_sec": 10.0,
        "target_sfreq": 256,
        "seq_len": 2560,
        "modalities": ["ecg", "eeg", "emg"],
        "sfreq_per_modality": {"ecg": 256, "eeg": 256, "emg": 256},
        "patch_len": {"ecg": 256, "eeg": 256, "emg": 256},
    },
}

TASKS: Dict[str, List[Dict[str, Any]]] = {
    "physionet2018": [
        {
            "name": "PhysioNet2018 Sleep Stage",
            "specific_task": "sleep_stage",
            "result_tag": "physionet2018_sleep_stage",
            "num_class": 5,
            "selection_metric": "balanced_accuracy",
        },
        {
            "name": "PhysioNet2018 Arousal",
            "specific_task": "arousal",
            "result_tag": "physionet2018_arousal",
            "num_class": 2,
            "selection_metric": "balanced_accuracy",
        },
    ],
    "dreamt": [
        {
            "name": "DREAMT Sleep Stage",
            "specific_task": "sleep_stage",
            "result_tag": "dreamt_sleep_stage",
            "num_class": 5,
            "selection_metric": "balanced_accuracy",
        },
        {
            "name": "DREAMT Hypopnea",
            "specific_task": "hypopnea",
            "result_tag": "dreamt_hypopnea",
            "num_class": 2,
            "selection_metric": "balanced_accuracy",
        },
    ],
    "multiphysio_hrc": [
        {
            "name": "MultiPhysio-HRC STAI",
            "specific_task": "stai_class",
            "result_tag": "multiphysio_hrc_stai_class",
            "num_class": 3,
            "selection_metric": "balanced_accuracy",
        },
        {
            "name": "MultiPhysio-HRC NASA",
            "specific_task": "nasa_class",
            "result_tag": "multiphysio_hrc_nasa_class",
            "num_class": 3,
            "selection_metric": "balanced_accuracy",
        },
    ],
}


def dataset_names() -> list[str]:
    return list(DATASETS)


def tasks_for_dataset(dataset: str) -> list[dict[str, Any]]:
    return list(TASKS[dataset])


def task_by_name(dataset: str, task_name: str) -> dict[str, Any]:
    for task in TASKS[dataset]:
        if task["specific_task"] == task_name or task["result_tag"] == task_name:
            return dict(task)
    raise KeyError(f"Unknown task {task_name!r} for dataset {dataset!r}")
