"""Processed multimodal H5 datasets for BioSynergy.

The final paper setting uses duration-aligned ECG/EEG/EMG windows.  Windows are
defined on a per-session time axis in seconds, while each modality is extracted
with its own sampling rate.

Expected H5 layout
------------------
Required attrs:

  - channels_per_modality: JSON dict[str, list[str]]
  - modalities: JSON list[str]
  - time_first: bool (optional; default False). If True, stored as [T, C], else [C, T].
  - sfreq_per_modality or fs_per_modality: JSON dict[str, float]

Optional attrs (finetune/classification):
  - labels: JSON list or JSON dict[specific_task -> list]
  - labels_map: JSON map or JSON dict[specific_task -> map]

Required groups:
  - one group per modality, each containing datasets keyed by subject/file index: "0", "1", ...
  - index/subjects dataset (bytes) for subject ids (optional but supported)
"""

from __future__ import annotations

import os
import bisect
from pathlib import Path
from typing import Optional, List, Dict
import json

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from .base import TimeseriesData


class SingleMultimodalBiosignalDataset:
    """
    One dataset folder holding one multimodal H5 file (pretrain) OR split H5 files (finetune).
    Indexing is duration-aligned using fs_per_modality.
    """

    def __init__(
        self,
        dataset_folder: Path,
        # time-based windowing (seconds)
        start_percentage: float = 0,
        end_percentage: float = 1,
        sfreq_per_modality: Optional[Dict[str, float]] = None,
        window_duration_sec: float = 10,  # e.g. 10 seconds
        stride_sec: float = 1,  # e.g. 1 second,
        task_name: str = "multimodal_pretrain",
        dataset_split: Optional[str] = None,
        finetune_sample_split: bool = False,
        specific_task: Optional[str] = None,
        modalities: Optional[List[str]] = None,
        window_normalize: bool = True,
        filter_invalid_labels: bool = True,
        num_class: Optional[int] = None,
        **kwargs
    ):
        self.__dataset_folder = dataset_folder
        self.__dataset_name = str(self.__dataset_folder).split('/')[-1]
        self.task_name = task_name
        self.pretrain_mode = task_name == "multimodal_pretrain"
        self.finetune_sample_split = finetune_sample_split
        self.specific_task = specific_task
        self.dataset_split = dataset_split
        self.modalities = modalities or ["ecg", "eeg", "emg", "eog", "others"]
        self.sfreq_per_modality = sfreq_per_modality
        self.fs_per_modality = kwargs.get("fs_per_modality", None)
        self.__start_percentage = start_percentage
        self.__end_percentage = end_percentage
        self.__window_duration_sec = window_duration_sec
        self.__stride_sec = stride_sec
        self.window_normalize = bool(window_normalize)
        self.filter_invalid_labels = bool(filter_invalid_labels)
        self.num_class = int(num_class) if num_class is not None else None
        self.invalid_label_count = 0
        self._printed_window_debug = False

        # 파일 경로 설정
        if self.pretrain_mode:
            # Try {name}.h5 first, then {name}_pretrain.h5
            h5_save_path = f"{str(self.__dataset_folder)}/{self.__dataset_name}.h5"
            if not os.path.exists(h5_save_path):
                h5_save_path_alt = f"{str(self.__dataset_folder)}/{self.__dataset_name}_pretrain.h5"
                if os.path.exists(h5_save_path_alt):
                    h5_save_path = h5_save_path_alt
                else:
                    fallback_pretrain = sorted(self.__dataset_folder.glob("*_pretrain.h5"))
                    if len(fallback_pretrain) == 1:
                        h5_save_path = str(fallback_pretrain[0])
                    elif len(fallback_pretrain) > 1:
                        choices = ", ".join(path.name for path in fallback_pretrain)
                        raise RuntimeError(
                            f"Ambiguous pretrain H5 files for dataset "
                            f"{self.__dataset_name!r}: {choices}."
                        )
                    else:
                        raise FileNotFoundError(f"No multimodal h5 file found for dataset: {self.__dataset_name} (tried {self.__dataset_name}.h5 and {self.__dataset_name}_pretrain.h5)")
        elif not self.pretrain_mode and dataset_split is not None:
            h5_save_path = f"{str(self.__dataset_folder)}/{self.__dataset_name}_{dataset_split}.h5"
            if not os.path.exists(h5_save_path):
                fallback_patterns = [f"*_{dataset_split}.h5"]
                if str(dataset_split) == "valid":
                    fallback_patterns.append("*_validation.h5")
                fallback_split = []
                for pattern in fallback_patterns:
                    fallback_split.extend(sorted(self.__dataset_folder.glob(pattern)))
                fallback_split = sorted(set(fallback_split))
                if len(fallback_split) == 1:
                    h5_save_path = str(fallback_split[0])
                elif len(fallback_split) > 1:
                    choices = ", ".join(path.name for path in fallback_split)
                    raise RuntimeError(
                        f"Ambiguous split H5 files for dataset {self.__dataset_name!r}, "
                        f"split={dataset_split!r}: {choices}."
                    )
                else:
                    raise FileNotFoundError(f"Split file not found: {h5_save_path}")
        else:
            raise ValueError("dataset_split is required for finetune mode")

        # 데이터 로딩
        self.h5_path = Path(h5_save_path).expanduser().resolve()
        self._load_multimodal_data(str(self.h5_path))

        # 인덱스 초기화
        self.__init_dataset()
        self._filter_invalid_classification_windows()

        self.length_timeseries = self.__length
        total_channels = sum(len(self.__channels_per_modality.get(m, [])) for m in self.modalities)
        self.n_channels = total_channels

        # Only print in main process for DDP
        if not hasattr(self, 'args') or not getattr(self.args, 'ddp', False) or getattr(self.args, 'local_rank', 0) == 0:
            filtered_channels = {
                m: self.__channels_per_modality.get(m, []) for m in self.modalities
            }
            print(f"{self.__dataset_name} Multimodal Dataset Initialized: {self.__length} loaded.")
            print(f"Modalities: {self.modalities}")
            print(f"Channels per modality: {filtered_channels}")

    def _load_multimodal_data(self, h5_path: str):
        """Multimodal H5 데이터 로딩 (기존 구조 유지)."""
        f = h5py.File(h5_path, "r", swmr=False, locking=False)

        # 메타데이터 로드
        self.__channels_per_modality = json.loads(f.attrs["channels_per_modality"])
        self.__modalities = json.loads(f.attrs["modalities"])
        self.__time_first = f.attrs["time_first"] if "time_first" in f.attrs else False

        if "sfreq_per_modality" in f.attrs:
            self.__sfreq_per_modality = {
                k: float(v) for k, v in json.loads(f.attrs["sfreq_per_modality"]).items()
            }
        elif "fs_per_modality" in f.attrs:
            self.__sfreq_per_modality = {
                k: float(v) for k, v in json.loads(f.attrs["fs_per_modality"]).items()
            }
        elif self.sfreq_per_modality is not None:
            self.__sfreq_per_modality = {
                k: float(v) for k, v in self.sfreq_per_modality.items()
            }
        elif self.fs_per_modality is not None:
            self.__sfreq_per_modality = {
                k: float(v) for k, v in self.fs_per_modality.items()
            }
        else:
            raise ValueError(
                "Sampling-rate metadata is required for variable-rate datasets "
                "(sfreq_per_modality or fs_per_modality)."
            )

        # 라벨 정보 로드
        # self.specific_task가 있는 경우: 해당 태스크의 라벨 정보 로드 후, self.__labels에 [task_name] 키의 라벨 정보 저장
        # self.specific_task가 없는 경우: 모든 태스크의 라벨 정보 로드 후, self.__labels에 모든 태스크의 라벨 정보 저장
        # self.specific_task가 없고 self.pretrain_mode가 True인 경우: self.__labels에 [] 저장
        if self.specific_task is not None and not self.pretrain_mode:
            self.__labels = json.loads(f.attrs['labels'])[self.specific_task]
            self.__labels_map = json.loads(f.attrs['labels_map'])[self.specific_task]
        elif self.specific_task is None and not self.pretrain_mode:
            self.__labels = json.loads(f.attrs['labels'])
            self.__labels_map = json.loads(f.attrs['labels_map'])
        else: # self.specific_task is None and self.pretrain_mode:
            self.__labels = []
            self.__labels_map = {}

        # Subject 정보 로드
        subjects_data = f["index"]["subjects"][:]
        self.__subjects = [s.decode("utf-8") for s in subjects_data]

        # 각 모달리티별 데이터 로드
        # 1. 모달리티는 modalities 리스트에 있는 모달리티만 로드
        # 2. 데이터에 모달리티가 없는 경우, missing_modalities 리스트에 추가
        # 3. 데이터에 모달리티가 있는 경우, 모달리티 데이터를 __modality_data 딕셔너리에 추가
        self.missing_modalities = []
        self.__modality_data = {}
        for modality in self.modalities:
            if modality in f:
                self.__modality_data[modality] = f[modality]
            else:
                self.missing_modalities.append(modality)
                print(f"Warning: Modality {modality} not found in H5 file")

        self.use_h5_save_path = True
        # H5 arrays remain lazy-loaded through the open file handle.

    def __init_dataset(self):
        """인덱스 계산 - duration 기준 (모달리티별 fs 고려)."""
        first_modality = list(self.__modality_data.keys())[0]
        # HDF5 group cardinality can be surprisingly expensive on very large split
        # files. We already loaded the canonical subject index from
        # ``index/subjects``, so use that as the trial count whenever possible.
        n_trials = len(self.__subjects) if hasattr(self, "_SingleMultimodalBiosignalDataset__subjects") else None
        if n_trials is None or n_trials <= 0:
            n_trials = len(self.__modality_data[first_modality])
        self.__trials = list(range(int(n_trials)))
        self.__global_idxes = []
        self.__local_idxes = []
        self._global = []  # [(trial_idx, time_idx, start_sec)]

        # per-modality seq_len (samples)
        self.seq_len_per_modality = {
            m: int(round(self.__sfreq_per_modality[m] * self.__window_duration_sec)) for m in self.modalities
        }

        # Many classification split files are already materialized as one fixed-size
        # window per trial. Recomputing window counts then requires O(num_trials)
        # random HDF5 group lookups and can dominate startup on large splits
        # (for example HMC train has >100k entries). When we can prove the split is
        # already windowed, map one dataset index to one trial directly.
        self._prewindowed_split_fastpath = False
        if (not self.pretrain_mode) and self.finetune_sample_split:
            try:
                is_prewindowed = True
                for m in self.modalities:
                    if m not in self.__modality_data:
                        continue
                    probe = self.__modality_data[m]["0"]
                    length = probe.shape[0] if self.__time_first else probe.shape[1]
                    expected = int(self.seq_len_per_modality[m])
                    if int(length) != expected:
                        is_prewindowed = False
                        break
                if is_prewindowed:
                    total_sample_num = 1
                    start_step = int(total_sample_num * self.__start_percentage)
                    end_step = int(total_sample_num * self.__end_percentage - 1)
                    if end_step >= start_step:
                        self.__global_idxes = list(range(len(self.__trials)))
                        self.__local_idxes = [0] * len(self.__trials)
                        self._global = [(trial_idx, 0, 0.0) for trial_idx in self.__trials]
                        self.__length = len(self.__trials)
                    else:
                        self.__length = 0
                    self._prewindowed_split_fastpath = True
                    return
            except Exception:
                # Fall back to the general path if probing fails for any reason.
                self._prewindowed_split_fastpath = False

        global_idx = 0
        for trial_idx in self.__trials:
            durations = {}
            for m in self.modalities:
                if m not in self.__modality_data:
                    continue
                data = self.__modality_data[m][str(trial_idx)]
                t = data.shape[0] if self.__time_first else data.shape[1]
                durations[m] = float(t) / float(self.__sfreq_per_modality[m])
            if not durations:
                continue
            dur_sec = min(durations.values())

            if dur_sec < self.__window_duration_sec:
                continue

            # finetune_sample_split=True: require single-window samples only
            # (i.e., sample length must match window length).
            total_sample_num = int(np.floor((dur_sec - self.__window_duration_sec) / self.__stride_sec)) + 1
            if total_sample_num <= 0:
                continue

            if self.pretrain_mode or self.finetune_sample_split:
                last_window_step = total_sample_num - 1
            else:
                # Downstream grouped mode includes at most one padded tail window.
                last_full_start = np.floor((dur_sec - self.__window_duration_sec) / self.__stride_sec) * self.__stride_sec
                if dur_sec > self.__window_duration_sec and (last_full_start + self.__window_duration_sec) < dur_sec:
                    total_sample_num += 1
                last_window_step = total_sample_num - 1

            start_step = int(total_sample_num * self.__start_percentage)
            end_step = int(total_sample_num * self.__end_percentage - 1)
            end_step = min(end_step, last_window_step)
            if end_step < start_step:
                continue

            self.__global_idxes.append(global_idx)
            self.__local_idxes.append(start_step)

            # 각 스텝에 대해 trial_idx, step, start_sec 저장
            steps = list(range(start_step, end_step + 1))
            self._global.extend((trial_idx, step, step * self.__stride_sec) for step in steps)
            global_idx += len(steps)

        self.__length = global_idx

    def __len__(self):
        return self.__length

    def _label_for_trial(self, trial_idx: int):
        """Read canonical H5 labels; missing entries remain data corruption."""
        if isinstance(self.__labels, dict):
            key = str(trial_idx)
            if key not in self.__labels:
                raise KeyError(
                    f"Missing label key {key!r} for dataset={self.__dataset_name!r}, "
                    f"split={self.dataset_split!r}, task={self.specific_task!r}."
                )
            return self.__labels[key]
        if trial_idx < 0 or trial_idx >= len(self.__labels):
            raise IndexError(
                f"Missing label index {trial_idx} for dataset={self.__dataset_name!r}, "
                f"split={self.dataset_split!r}, task={self.specific_task!r}; "
                f"only {len(self.__labels)} labels are available."
            )
        return self.__labels[trial_idx]

    def _filter_invalid_classification_windows(self) -> None:
        """Omit unknown targets for one task without renumbering signal trials.

        Corrected BioNAS split files retain unscored targets as -1. Filtering
        the index, rather than modifying labels, keeps subject/window identity
        and every modality aligned. Shared multitask feature extraction must
        explicitly disable this filter and mask targets separately per probe.
        Raw ``get_labels()`` and ``get_subjects()`` retain canonical H5 indexing.
        """
        if self.pretrain_mode or self.specific_task is None or not self.filter_invalid_labels:
            return
        valid_by_trial = {}
        retained = []
        for row in self._global:
            trial_idx = int(row[0])
            if trial_idx not in valid_by_trial:
                label = self._label_for_trial(trial_idx)
                try:
                    numeric = float(label)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Expected scalar target for dataset={self.__dataset_name!r}, "
                        f"task={self.specific_task!r}, trial={trial_idx}; got {label!r}."
                    ) from exc
                valid = bool(np.isfinite(numeric) and numeric >= 0)
                if self.num_class is not None:
                    valid = valid and numeric < self.num_class and numeric.is_integer()
                valid_by_trial[trial_idx] = valid
            if valid_by_trial[trial_idx]:
                retained.append(row)
        self.invalid_label_count = len(self._global) - len(retained)
        self._global = retained
        self.__length = len(retained)
        # Preserve the sampler's per-trial start offsets after omitted trials.
        self.__global_idxes = []
        self.__local_idxes = []
        previous_trial = None
        for idx, (trial_idx, time_idx, _start) in enumerate(retained):
            if trial_idx != previous_trial:
                self.__global_idxes.append(idx)
                self.__local_idxes.append(time_idx)
                previous_trial = trial_idx

    def _normalize_window(self, seq: np.ndarray) -> np.ndarray:
        window_norm_eps = float(1e-6)
        mean = seq.mean(axis=1, keepdims=True)
        std = seq.std(axis=1, keepdims=True)
        std = np.maximum(std, window_norm_eps)
        return (seq - mean) / std

    def __getitem__(self, idx: int):
        trial_idx, time_idx, start_sec = self._global[idx]

        modality_data = {}
        input_mask = {}
        modality_missing_mask = {}

        for modality in self.modalities:
            if modality not in self.__modality_data:
                modality_missing_mask[modality] = True
                continue

            data = self.__modality_data[modality][str(trial_idx)]
            if self.__time_first:
                data = data.T

            fs = float(self.__sfreq_per_modality[modality])
            out_len = int(self.seq_len_per_modality[modality])
            start_sample = int(np.floor(start_sec * fs + 1e-9))
            end_sample = start_sample + out_len

            seq = data[:, start_sample:min(end_sample, data.shape[1])]
            actual = seq.shape[1]
            if self.pretrain_mode:
                if actual < out_len:
                    return None
                seq = seq.astype(np.float32, copy=False)
                if self.window_normalize:
                    seq = self._normalize_window(seq)
                mask = np.ones(out_len, dtype=np.float32)
            else:
                if actual < out_len:
                    if self.finetune_sample_split:
                        return None
                    seq = seq.astype(np.float32, copy=False)
                    if self.window_normalize:
                        seq = self._normalize_window(seq)
                    pad = np.zeros((seq.shape[0], out_len - actual), dtype=np.float32)
                    seq = np.concatenate([seq, pad], axis=1)
                    mask = np.concatenate(
                        [np.ones(actual, dtype=np.float32), np.zeros(out_len - actual, dtype=np.float32)],
                        axis=0,
                    )
                else:
                    seq = seq.astype(np.float32, copy=False)
                    if self.window_normalize:
                        seq = self._normalize_window(seq)
                    mask = np.ones(out_len, dtype=np.float32)

            modality_data[modality] = torch.tensor(seq).float()
            input_mask[modality] = mask
            modality_missing_mask[modality] = False

        if self.pretrain_mode:
            return {
                "data": modality_data,
                "input_mask": input_mask,
                "subject_idx": trial_idx,
                "time_idx": time_idx,
                "modality_missing_mask": modality_missing_mask,
            }

        # Missing labels indicate a corrupt or mismatched processed split. Never
        # turn them into class 0: that silently contaminates evaluation metrics.
        label = self._label_for_trial(int(trial_idx))
        return {
            "data": modality_data,
            "label": label,
            "subject_idx": trial_idx,
            "time_idx": time_idx,
            "input_mask": input_mask,
            "modality_missing_mask": modality_missing_mask,
        }

    def get_ch_names(self):
        return self.__channels_per_modality

    def get_labels(self):
        """Return labels in canonical H5 trial indexing, including unknowns."""
        return self.__labels

    def get_subjects(self):
        """Return canonical trial subjects; map retained rows through ``_global``."""
        return self.__subjects

class MultimodalBiosignalDataset(Dataset):
    """여러 SingleVariableRateMultimodalDataset을 통합 (역할은 기존과 동일)."""

    def __init__(
        self,
        dataset_folders: List[Path],
        sfreq_per_modality: Optional[Dict[str, float]] = None,
        window_duration_sec: float = 10.0,
        stride_sec: float = 1.0,
        start_percentage: float = 0,
        end_percentage: float = 1,
        task_name: str = "multimodal_pretrain",
        dataset_split: Optional[str] = None,
        specific_task: Optional[str] = None,
        finetune_sample_split: bool = False,
        modalities: Optional[List[str]] = None,
        window_normalize: bool = True,
        filter_invalid_labels: bool = True,
        num_class: Optional[int] = None,
        **kwargs,
    ):
        super(MultimodalBiosignalDataset, self).__init__()

        if dataset_folders is None:
            raise ValueError("dataset_folders must be provided")
        resolved_sfreq_per_modality = sfreq_per_modality
        if resolved_sfreq_per_modality is None:
            resolved_sfreq_per_modality = kwargs.get("fs_per_modality", None)

        self.__datasets = [
            SingleMultimodalBiosignalDataset(
                dataset_folder=Path(folder_path),
                start_percentage=start_percentage,
                end_percentage=end_percentage,
                sfreq_per_modality=resolved_sfreq_per_modality,
                window_duration_sec=window_duration_sec,
                stride_sec=stride_sec,
                task_name=task_name,
                dataset_split=dataset_split,
                specific_task=specific_task,
                finetune_sample_split=finetune_sample_split,
                modalities=modalities,
                window_normalize=window_normalize,
                filter_invalid_labels=filter_invalid_labels,
                num_class=num_class,
            )
            for folder_path in dataset_folders
        ]
        self._datasets = self.__datasets

        self.__dataset_idxes = []
        dataset_idx = 0
        for ds in self.__datasets:
            self.__dataset_idxes.append(dataset_idx)
            dataset_idx += len(ds)
        self.__length = dataset_idx

        self.length_timeseries = self.__length
        total_channels = sum(len(self.__datasets[0].get_ch_names().get(m, [])) for m in self.__datasets[0].modalities)
        self.n_channels = total_channels

    def __len__(self):
        return self.__length

    def __getitem__(self, idx: int):
        dataset_idx = bisect.bisect(self.__dataset_idxes, idx) - 1
        item_idx = idx - self.__dataset_idxes[dataset_idx]

        sample = self.__datasets[dataset_idx][item_idx]
        dataset_name = self.__datasets[dataset_idx]._SingleMultimodalBiosignalDataset__dataset_name

        metadata = {
            "dataset_idx": dataset_idx,
            "dataset_name": dataset_name,
            "subject_idx": sample.get("subject_idx"),
            "time_idx": sample.get("time_idx"),
            "modality_missing_mask": sample.get("modality_missing_mask", {}),
            "modalities_present": list(sample["data"].keys()) if isinstance(sample.get("data"), dict) else [],
            "missing_modalities": self.__datasets[dataset_idx].missing_modalities,
        }

        return TimeseriesData(
            timeseries=sample["data"],
            input_mask=sample.get("input_mask", None),
            labels=sample.get("label", None),
            metadata=metadata,
        )

    def get_ch_names(self):
        return self.__datasets[0].get_ch_names() if len(self.__datasets) > 0 else {}

    def get_labels(self):
        return self.__datasets[0].get_labels() if len(self.__datasets) > 0 else []

    def get_subjects(self):
        return self.__datasets[0].get_subjects() if len(self.__datasets) > 0 else []

    def get_missing_modalities(self, dataset_idx: int = 0):
        """특정 데이터셋의 missing modalities 반환"""
        if len(self.__datasets) > dataset_idx:
            return self.__datasets[dataset_idx].missing_modalities
        return []

    def get_all_missing_modalities(self):
        """모든 데이터셋의 missing modalities 반환"""
        return {i: ds.missing_modalities for i, ds in enumerate(self.__datasets)}
