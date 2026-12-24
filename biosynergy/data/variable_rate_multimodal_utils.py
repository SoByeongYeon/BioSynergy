"""Samplers and collates for processed multimodal BioSynergy datasets.

Alignment is done on integer ``time_idx`` values on the stride grid.  A
pretraining batch contains multiple sessions and the same number of aligned
windows per session.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Sampler


class VariableRateMultimodalBatchSampler(Sampler[List[int]]):
    """
    Session-aligned sampler for variable-rate multimodal datasets.

    Dataset contract:
      - dataset[idx] returns an object with `.metadata` (TimeseriesData) containing:
          - subject_idx (int) OR session_idx (int)
          - time_idx (int)  # stride-grid index

    Output:
      - yields lists of indices length = sess_per_batch * win_per_sess
      - indices are arranged as concatenation of each session's aligned windows for a shared chunk
    """

    def __init__(
        self,
        dataset,
        sess_per_batch: int = 32,
        win_per_sess: int = 8,
        epoch_size: Optional[int] = None,
        seed: int = 42,
        cache_dir: Optional[str] = None,
        use_cache: bool = True,
        ddp: bool = False,
        world_size: int = 1,
        rank: int = 0,
    ):
        # PyTorch 2.2 deprecated Sampler(data_source), and newer versions use
        # object.__init__ directly. A no-argument call works on both APIs.
        super().__init__()
        self.dataset = dataset
        self.sess_per_batch = int(sess_per_batch)
        self.win_per_sess = int(win_per_sess)
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.cache_dir = Path(cache_dir) if cache_dir else Path.cwd() / ".sampler_cache"
        self.use_cache = bool(use_cache)

        self.ddp = bool(ddp)
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.epoch = 0

        self.subj_ids, self.session_ids, self.starts = self._scan_with_cache(dataset)

        # Build per-session sequences
        self.by_session: Dict[int, List[int]] = {}
        self.session_ids_unique: List[int] = []
        self.time_sequences: Dict[int, np.ndarray] = {}
        self.index_sequences: Dict[int, np.ndarray] = {}

        for i, sess in enumerate(self.session_ids):
            self.by_session.setdefault(int(sess), []).append(i)

        for sess, indices in self.by_session.items():
            indices.sort(key=lambda idx: (self.session_ids[idx], self.starts[idx]))
            times = np.array([int(self.starts[idx]) for idx in indices], dtype=np.int64)
            idx_array = np.array(indices, dtype=np.int64)
            self.session_ids_unique.append(int(sess))
            self.time_sequences[int(sess)] = times
            self.index_sequences[int(sess)] = idx_array

        self._validate_alignment_constraints()

        shuffled_sessions = self.session_ids_unique.copy()
        self.rng.shuffle(shuffled_sessions)
        usable = (len(shuffled_sessions) // self.sess_per_batch) * self.sess_per_batch
        self.session_groups: List[List[int]] = []
        for i in range(0, usable, self.sess_per_batch):
            block = shuffled_sessions[i : i + self.sess_per_batch]
            if len(block) == self.sess_per_batch:
                self.session_groups.append(block)

        self.assigned_chunks = self._precompute_and_shard_chunks()

        # epoch_size handling
        if epoch_size is None or epoch_size == "None" or str(epoch_size).lower() == "none":
            self.epoch_size = None
        else:
            self.epoch_size = int(epoch_size)
        self.total_batches = None

    def _get_cache_path(self, ds) -> Path:
        dataset_info = [type(ds).__name__, len(ds)]
        subdatasets = getattr(ds, "_MultimodalBiosignalDataset__datasets", None)
        if subdatasets is None:
            subdatasets = getattr(ds, "_datasets", None)

        if subdatasets is not None:
            for sub_ds in subdatasets:
                dataset_folder = getattr(
                    sub_ds,
                    "_SingleMultimodalBiosignalDataset__dataset_folder",
                    None,
                )
                sfreq_per_modality = getattr(
                    sub_ds,
                    "_SingleMultimodalBiosignalDataset__sfreq_per_modality",
                    None,
                )
                h5_path = getattr(sub_ds, "h5_path", None)
                h5_fingerprint = None
                if h5_path is not None:
                    resolved_h5 = Path(h5_path).resolve()
                    stat = resolved_h5.stat()
                    h5_fingerprint = (
                        str(resolved_h5),
                        int(stat.st_size),
                        int(stat.st_mtime_ns),
                    )
                dataset_info.append(
                    (
                        str(Path(dataset_folder).resolve()) if dataset_folder is not None else None,
                        getattr(sub_ds, "dataset_split", None),
                        getattr(sub_ds, "task_name", None),
                        tuple(getattr(sub_ds, "modalities", []) or []),
                        getattr(
                            sub_ds,
                            "_SingleMultimodalBiosignalDataset__window_duration_sec",
                            None,
                        ),
                        getattr(
                            sub_ds,
                            "_SingleMultimodalBiosignalDataset__stride_sec",
                            None,
                        ),
                        getattr(
                            sub_ds,
                            "_SingleMultimodalBiosignalDataset__start_percentage",
                            None,
                        ),
                        getattr(
                            sub_ds,
                            "_SingleMultimodalBiosignalDataset__end_percentage",
                            None,
                        ),
                        tuple(sorted((sfreq_per_modality or {}).items())),
                        getattr(sub_ds, "finetune_sample_split", None),
                        getattr(sub_ds, "specific_task", None),
                        getattr(sub_ds, "filter_invalid_labels", None),
                        getattr(sub_ds, "num_class", None),
                        hashlib.sha256(np.asarray(getattr(sub_ds, "_global", []), dtype=np.float64).tobytes()).hexdigest(),
                        h5_fingerprint,
                    )
                )

        cache_hash = hashlib.md5(repr(dataset_info).encode()).hexdigest()[:16]
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        return self.cache_dir / f"variable_rate_sampler_{cache_hash}.npz"

    def _scan_with_cache(self, ds):
        cache_path = self._get_cache_path(ds)
        if self.use_cache and cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as cached:
                    arrays = tuple(
                        np.asarray(cached[key], dtype=np.int64)
                        for key in ("subject_ids", "session_ids", "starts")
                    )
                if all(array.ndim == 1 for array in arrays) and len({len(x) for x in arrays}) == 1:
                    return arrays
            except (OSError, ValueError, KeyError):
                pass

        subj_ids, sess_ids, starts = self._scan_fast(ds)
        if self.use_cache:
            try:
                import torch.distributed as dist

                should_write = (not dist.is_initialized()) or dist.get_rank() == 0
                if should_write:
                    temporary = cache_path.with_suffix(".tmp.npz")
                    np.savez_compressed(
                        temporary,
                        subject_ids=subj_ids,
                        session_ids=sess_ids,
                        starts=starts,
                    )
                    temporary.replace(cache_path)
            except (OSError, ValueError):
                pass
        return subj_ids, sess_ids, starts

    def _scan_fast(self, ds):
        """
        Fast scan without loading signal tensors if possible.
        Directly accesses MultimodalBiosignalDataset internals for fast computation.
        """
        from tqdm import tqdm

        subj_ids_list = []
        sess_ids_list = []
        starts_list = []

        # Access dataset internals directly to avoid loading every signal tensor.
        datasets = ds._MultimodalBiosignalDataset__datasets

        for dataset_idx, sub_ds in enumerate(tqdm(datasets, desc="Scanning datasets")):
            sub_len = len(sub_ds)

            # Using SingleMultimodalBiosignalDataset
            if hasattr(sub_ds, '_SingleMultimodalBiosignalDataset__global_idxes'):
                # Fast scan: directly read _global list (trial_idx, step, start_sec)
                # More efficient than per-index computation
                for trial_idx, time_idx, _start_sec in sub_ds._global:
                    subj_ids_list.append(int(trial_idx))
                    sess_ids_list.append(int(trial_idx))
                    starts_list.append(int(time_idx))
            else:
                # If not using SingleMultimodalBiosignalDataset, use slow method
                print(f"Warning: Using slow method for dataset {dataset_idx}")
                for idx in tqdm(range(sub_len), desc="Scanning dataset " + str(dataset_idx)):
                    sample = sub_ds[idx]
                    subj_ids_list.append(sample.get('subject_idx', 0))
                    sess_ids_list.append(sample.get('subject_idx', 0))
                    starts_list.append(sample.get('time_idx', 0))

        return (
            np.array(subj_ids_list, dtype=np.int64),
            np.array(sess_ids_list, dtype=np.int64),
            np.array(starts_list, dtype=np.int64),
        )

    def _validate_alignment_constraints(self) -> None:
        if len(self.session_ids_unique) == 0:
            raise ValueError("Sampler requires at least one session")
        for sess, times in self.time_sequences.items():
            if len(set(times)) != len(times):
                raise ValueError(f"Session {sess} contains duplicate time_idx values; alignment requires uniqueness")
            if len(times) < self.win_per_sess:
                raise ValueError(f"Session {sess} has fewer windows ({len(times)}) than required ({self.win_per_sess})")

    def _precompute_and_shard_chunks(self):
        all_chunks: List[Tuple[List[int], np.ndarray]] = []
        tmp_groups = self.session_groups.copy()
        self.rng.shuffle(tmp_groups)

        for group in tmp_groups:
            common_steps = None
            for sess in group:
                times = set(self.time_sequences[sess])
                common_steps = times if common_steps is None else common_steps.intersection(times)
            if not common_steps:
                continue
            common_steps_list = sorted(common_steps)
            for i in range(0, len(common_steps_list), self.win_per_sess):
                chunk = common_steps_list[i : i + self.win_per_sess]
                if len(chunk) == self.win_per_sess:
                    all_chunks.append((group, np.array(chunk, dtype=np.int64)))

        if not all_chunks:
            return []

        if self.ddp and self.world_size > 1:
            usable = (len(all_chunks) // self.world_size) * self.world_size
            return all_chunks[:usable][self.rank :: self.world_size]
        return all_chunks

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)
        self.assigned_chunks = self._precompute_and_shard_chunks()

    def __len__(self) -> int:
        return len(self.assigned_chunks) if self.assigned_chunks is not None else 0

    def __iter__(self):
        if not self.assigned_chunks:
            return

        total_emitted = 0
        for group, step_chunk in self.assigned_chunks:
            batch = []
            valid = True
            for sess in group:
                times = self.time_sequences[sess]
                indices = self.index_sequences[sess]
                positions = np.searchsorted(times, step_chunk)
                if np.any(positions >= len(times)) or np.any(times[positions] != step_chunk):
                    valid = False
                    break
                batch.extend(indices[positions].tolist())
            if not valid:
                continue
            yield batch
            total_emitted += 1
            if self.epoch_size is not None and total_emitted >= self.epoch_size:
                self.total_batches = total_emitted
                return
        self.total_batches = total_emitted


class VariableRateIndependentChunkBatchSampler(VariableRateMultimodalBatchSampler):
    """
    Session-balanced sampler that draws contiguous chunks independently per session.

    Unlike `VariableRateMultimodalBatchSampler`, this sampler does NOT require an
    exact intersection of `time_idx` across all sessions in a batch. That makes it
    better suited for datasets with highly variable session lengths,
    because long-session tails are not discarded just because they do not align with
    shorter sessions.

    Batch semantics remain compatible with the existing collate functions:
      - each batch still contains `sess_per_batch * win_per_sess` samples
      - each selected session contributes exactly `win_per_sess` temporally ordered windows
      - metadata still carries per-session `time_idx` lists
    """

    def _validate_alignment_constraints(self) -> None:
        if len(self.session_ids_unique) == 0:
            raise ValueError("Sampler requires at least one session")

        short_sessions: List[Tuple[int, int]] = []
        valid_sessions: List[int] = []
        for sess in list(self.session_ids_unique):
            times = self.time_sequences[sess]
            if len(set(times)) != len(times):
                raise ValueError(
                    f"Session {sess} contains duplicate time_idx values; alignment requires uniqueness"
                )
            if len(times) < self.win_per_sess:
                short_sessions.append((int(sess), int(len(times))))
                continue
            valid_sessions.append(int(sess))

        if short_sessions:
            for sess, _n in short_sessions:
                self.by_session.pop(sess, None)
                self.time_sequences.pop(sess, None)
                self.index_sequences.pop(sess, None)
            self.session_ids_unique = valid_sessions
            self.short_sessions = [sess for sess, _n in short_sessions]
            if self.rank == 0:
                preview = ", ".join(f"{sess}({n})" for sess, n in short_sessions[:8])
                extra = "" if len(short_sessions) <= 8 else ", ..."
                print(
                    "[VariableRateIndependentChunkBatchSampler] "
                    f"Skipping {len(short_sessions)} sessions shorter than "
                    f"win_per_sess={self.win_per_sess}. Examples: {preview}{extra}"
                )
        else:
            self.short_sessions = []

        if len(self.session_ids_unique) == 0:
            raise ValueError(
                "No valid sessions remain after dropping sessions shorter than win_per_sess"
            )
        if len(self.session_ids_unique) < self.sess_per_batch:
            raise ValueError(
                f"Need at least sess_per_batch={self.sess_per_batch} valid sessions, "
                f"but only {len(self.session_ids_unique)} remain"
            )

    def _build_session_chunks(self, sess: int) -> List[np.ndarray]:
        """
        Partition a session into contiguous chunks of size `win_per_sess`.

        To reduce systematic tail waste, each epoch uses a random offset in
        `[0, remainder]`, where `remainder = len(session) % win_per_sess`.
        This preserves chunk contiguity while allowing different windows to be seen
        across epochs when the session length is not divisible by `win_per_sess`.
        """
        indices = self.index_sequences[int(sess)]
        n = int(len(indices))
        if n < self.win_per_sess:
            return []

        remainder = n % self.win_per_sess
        offset = self.rng.randint(0, remainder) if remainder > 0 else 0
        usable = n - offset
        num_chunks = usable // self.win_per_sess
        if num_chunks <= 0:
            return []

        chunks: List[np.ndarray] = []
        for i in range(num_chunks):
            start = offset + i * self.win_per_sess
            end = start + self.win_per_sess
            chunks.append(indices[start:end])
        self.rng.shuffle(chunks)
        return chunks

    def _precompute_and_shard_chunks(self):
        session_to_chunks: Dict[int, List[np.ndarray]] = {}
        shuffled_sessions = self.session_ids_unique.copy()
        self.rng.shuffle(shuffled_sessions)

        for sess in shuffled_sessions:
            chunks = self._build_session_chunks(int(sess))
            if chunks:
                session_to_chunks[int(sess)] = chunks

        available_sessions = [sess for sess, chunks in session_to_chunks.items() if chunks]
        all_batches: List[List[int]] = []

        while len(available_sessions) >= self.sess_per_batch:
            self.rng.shuffle(available_sessions)
            selected_sessions = available_sessions[: self.sess_per_batch]

            batch: List[int] = []
            for sess in selected_sessions:
                batch.extend(session_to_chunks[sess].pop().tolist())
            all_batches.append(batch)

            available_sessions = [
                sess for sess in available_sessions if session_to_chunks[sess]
            ]

        if not all_batches:
            return []

        if self.ddp and self.world_size > 1:
            usable = (len(all_batches) // self.world_size) * self.world_size
            return all_batches[:usable][self.rank :: self.world_size]
        return all_batches

    def __iter__(self):
        if not self.assigned_chunks:
            return

        total_emitted = 0
        for batch in self.assigned_chunks:
            yield batch
            total_emitted += 1
            if self.epoch_size is not None and total_emitted >= self.epoch_size:
                self.total_batches = total_emitted
                return
        self.total_batches = total_emitted


def collate_variable_rate_aligned_sessions(batch: List[Any]) -> Dict[str, Any]:
    """
    Collate for session-aligned batches produced by VariableRateMultimodalBatchSampler.

    Returns:
      - timeseries: dict[modality -> Tensor[sessions, windows, C, T_max_mod]]
      - input_mask: dict[modality -> Tensor[sessions, windows, T_max_mod]]
      - metadata: session_ids/subject_ids/time_idx + reshape info
    """
    if not batch:
        raise ValueError("Empty batch")

    first = batch[0]
    if not hasattr(first, "timeseries"):
        raise TypeError("Batch elements must provide a 'timeseries' attribute (TimeseriesData)")
    if not isinstance(first.timeseries, dict):
        raise TypeError("Expected multimodal timeseries dict")

    modalities = list(first.timeseries.keys())
    records_by_session: Dict[int, List[Dict[str, Any]]] = {}
    for item in batch:
        metadata = getattr(item, "metadata", None)
        if metadata is None:
            raise KeyError("Each batch item must include metadata")
        session_id = int(metadata.get("session_idx", metadata.get("subject_idx", -1)))
        if session_id < 0:
            raise KeyError("metadata must contain session_idx or subject_idx")
        subject_id = int(metadata.get("subject_idx", session_id))
        time_idx = int(metadata.get("time_idx", -1))
        if time_idx < 0:
            raise KeyError("metadata must contain 'time_idx'")
        records_by_session.setdefault(session_id, []).append(
            {"session_id": session_id, "subject_id": subject_id, "time_idx": time_idx, "item": item}
        )

    session_order = sorted(records_by_session.keys())
    sess_per_batch = len(session_order)
    batch_size = len(batch)
    if batch_size % sess_per_batch != 0:
        raise ValueError(f"Batch size does not evenly split across sessions: batch={batch_size}, sessions={sess_per_batch}")
    win_per_sess = batch_size // sess_per_batch
    if win_per_sess == 0:
        raise ValueError("win_per_sess inferred as 0")

    # Sort within sessions by time_idx
    for session_id in session_order:
        records_by_session[session_id].sort(key=lambda r: r["time_idx"])

    modality_accumulator: Dict[str, List[Optional[torch.Tensor]]] = {mod: [] for mod in modalities}
    modality_missing_accumulator: Dict[str, List[bool]] = {mod: [] for mod in modalities}
    input_mask_accumulator: Dict[str, List[Optional[torch.Tensor]]] = {mod: [] for mod in modalities}
    session_ids: List[int] = []
    subject_ids: List[int] = []
    time_matrix: List[List[int]] = []
    first_item = batch[0]
    modality_shapes: Dict[str, Tuple[int, int]] = {}
    for mod in modalities:
        x = first_item.timeseries[mod]
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)
        modality_shapes[mod] = (int(x.shape[-2]), int(x.shape[-1]))

    for session_id in session_order:
        session_records = records_by_session[session_id]
        if len(session_records) != win_per_sess:
            raise ValueError(f"Session {session_id} expected {win_per_sess} windows, found {len(session_records)}")

        session_ids.append(int(session_id))
        subject_ids.append(int(session_records[0]["subject_id"]))
        time_indices = [int(r["time_idx"]) for r in session_records]
        time_matrix.append(time_indices)

        # Process each modality
        for mod in modalities:
            first_item = session_records[0]["item"]

            # Safety 1: Check metadata exists
            if not hasattr(first_item, "metadata"):
                raise KeyError(f"Item missing metadata in session {session_id}")

            is_missing = first_item.metadata.get("modality_missing_mask", {}).get(mod, False)
            modality_missing_accumulator[mod].append(is_missing)

            if is_missing:
                C, T = modality_shapes[mod]
                modality_accumulator[mod].append(torch.zeros((win_per_sess, C, T), dtype=torch.float32))
                input_mask_accumulator[mod].append(torch.zeros((win_per_sess, T), dtype=torch.long))
            else:
                # Safety 2: Check timeseries exists for this modality
                if mod not in first_item.timeseries:
                    raise ValueError(f"Modality '{mod}' not in timeseries for session {session_id}")

                # Stack timeseries
                xs = torch.stack([r["item"].timeseries[mod].float() for r in session_records], dim=0)
                modality_accumulator[mod].append(xs)

                # Stack masks with fallback
                masks = []
                for r in session_records:
                    if hasattr(r["item"], "input_mask") and isinstance(r["item"].input_mask, dict) and mod in r["item"].input_mask:
                        masks.append(torch.from_numpy(r["item"].input_mask[mod]).long())
                    else:
                        masks.append(torch.ones(xs.shape[-1], dtype=torch.long))

                input_mask_accumulator[mod].append(torch.stack(masks, dim=0))

    # Stack sessions across all modalities
    timeseries = {mod: torch.stack(tensors, dim=0) for mod, tensors in modality_accumulator.items()}  # [S,W,C,T]
    input_mask = {mod: torch.stack(masks, dim=0) for mod, masks in input_mask_accumulator.items()}  # [S,W,T]

    metadata = {
        "session_ids": torch.tensor(session_ids, dtype=torch.long),
        "subject_ids": torch.tensor(subject_ids, dtype=torch.long),
        "time_indices": torch.tensor(time_matrix, dtype=torch.long),
        "sess_per_batch": sess_per_batch,
        "win_per_sess": win_per_sess,
        "batch_size": sess_per_batch * win_per_sess,
        "modalities": modalities,
        "modality_missing_mask": {
            mod: torch.tensor(missing_list, dtype=torch.bool)
            for mod, missing_list in modality_missing_accumulator.items()
        },
    }
    return {"timeseries": timeseries, "input_mask": input_mask, "metadata": metadata}


def collate_variable_rate_classification(batch: List[Any]) -> Dict[str, Any]:
    """
    Collate function for variable-rate multimodal classification.

    Returns:
        Dict with:
          - 'timeseries': Dict[mod -> Tensor[subjects, windows, C, T_mod]]
          - 'labels': Tensor[subjects]
          - 'input_mask': Dict[mod -> Tensor[subjects, windows, T_mod]]
          - 'metadata': Dict with subject/session/time information
    """
    if not batch:
        raise ValueError("Empty batch")

    first = batch[0]
    modalities = list(first.timeseries.keys())

    # Group by session
    records_by_session: Dict[int, List[Dict]] = {}
    for item in batch:
        meta = item.metadata
        session_id = int(meta.get("session_idx", meta.get("subject_idx", -1)))
        records_by_session.setdefault(session_id, []).append({
            "session_id": session_id,
            "subject_id": int(meta.get("subject_idx", session_id)),
            "time_idx": int(meta["time_idx"]),
            "item": item,
        })

    session_order = sorted(records_by_session.keys())
    sess_per_batch = len(session_order)
    win_per_sess = len(batch) // sess_per_batch

    # Accumulators
    modality_accumulator: Dict[str, List] = {mod: [] for mod in modalities}
    input_mask_accumulator: Dict[str, List] = {mod: [] for mod in modalities}
    modality_missing_accumulator: Dict[str, List[bool]] = {mod: [] for mod in modalities}
    labels, session_ids, subject_ids, time_matrix = [], [], [], []
    modality_shapes: Dict[str, Tuple[int, int]] = {}
    for mod in modalities:
        for item in batch:
            if mod in item.timeseries:
                x = item.timeseries[mod]
                if not isinstance(x, torch.Tensor):
                    x = torch.as_tensor(x)
                modality_shapes[mod] = (int(x.shape[-2]), int(x.shape[-1]))
                break
        if mod not in modality_shapes:
            raise ValueError(f"Could not infer shape for modality '{mod}'")

    for sid in session_order:
        recs = records_by_session[sid]
        recs.sort(key=lambda x: x["time_idx"])
        if len(recs) != win_per_sess:
            raise ValueError(f"Session {sid} expected {win_per_sess} windows, found {len(recs)}")

        session_ids.append(sid)
        subject_ids.append(recs[0]["subject_id"])
        time_matrix.append([r["time_idx"] for r in recs])

        # Extract label
        # variable_rate_multimodal_datasets.py always provides labels as single value or None
        first_item = recs[0]["item"]
        if first_item.labels is not None:
            labels.append(int(first_item.labels))
        else:
            labels.append(-1)

        # Stack each modality
        for mod in modalities:
            first_item = recs[0]["item"]

            # Safety 1: Check metadata exists
            if not hasattr(first_item, "metadata"):
                raise KeyError(f"Item missing metadata in session {sid}")

            is_missing = first_item.metadata.get("modality_missing_mask", {}).get(mod, False)
            modality_missing_accumulator[mod].append(is_missing)

            if not is_missing:
                # Safety 2: Check timeseries exists
                if mod not in first_item.timeseries:
                    raise ValueError(f"Modality '{mod}' not in timeseries for session {sid}")

                # Stack timeseries
                stacked = torch.stack(
                    [
                        r["item"].timeseries[mod]
                        if torch.is_tensor(r["item"].timeseries[mod])
                        else torch.as_tensor(r["item"].timeseries[mod])
                        for r in recs
                    ],
                    dim=0,
                ).float()
                modality_accumulator[mod].append(stacked)

                # Stack masks with fallback
                masks = []
                for r in recs:
                    if hasattr(r["item"], "input_mask") and isinstance(r["item"].input_mask, dict) and mod in r["item"].input_mask:
                        mask = r["item"].input_mask[mod]
                        if isinstance(mask, np.ndarray):
                            mask = torch.from_numpy(mask)
                        elif not torch.is_tensor(mask):
                            mask = torch.as_tensor(mask)
                        masks.append(mask.float())
                    else:
                        masks.append(torch.ones(stacked.shape[-1], dtype=torch.float32))

                input_mask_accumulator[mod].append(torch.stack(masks, dim=0))
            else:
                C, T = modality_shapes[mod]
                modality_accumulator[mod].append(
                    torch.zeros((win_per_sess, C, T), dtype=torch.float32)
                )
                input_mask_accumulator[mod].append(
                    torch.zeros((win_per_sess, T), dtype=torch.float32)
                )

    # Keep the session dimension aligned with labels/metadata even when a
    # modality is missing for only some sessions.
    timeseries = {
        mod: torch.stack(modality_accumulator[mod], dim=0)
        for mod in modalities
    }
    input_mask = {
        mod: torch.stack(input_mask_accumulator[mod], dim=0)
        for mod in modalities
    }

    return {
        "timeseries": timeseries,
        "labels": torch.tensor(labels, dtype=torch.long),
        "input_mask": input_mask,
        "metadata": {
            "session_ids": torch.tensor(session_ids, dtype=torch.long),
            "subject_ids": torch.tensor(subject_ids, dtype=torch.long),
            "time_indices": torch.tensor(time_matrix, dtype=torch.long),
            "sess_per_batch": sess_per_batch,
            "win_per_sess": win_per_sess,
            "modalities": modalities,
            "modality_missing_mask": {
                mod: torch.tensor(missing_list, dtype=torch.bool)
                for mod, missing_list in modality_missing_accumulator.items()
            },
        },
    }
