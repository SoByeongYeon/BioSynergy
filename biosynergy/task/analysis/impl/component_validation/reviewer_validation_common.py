"""Auditable primitives for the reviewer-response inference analyses.

This module deliberately contains no model or dataset construction.  It keeps
the parts that must agree across the R/U/S evaluators small, deterministic and
data-free testable:

* canonical subject/session/window identities;
* real-neighbour temporal splicing followed by loader-equivalent normalisation;
* deterministic, joint-label-matched donor selection;
* route pooling and row-wise distances;
* subject-clustered paired bootstrap confidence intervals; and
* immutable protocol locks plus atomic, checksummed CSV shard completion.

Times and ``min_gap`` are expressed in the caller's time-index units.  For the
released 30-second downstream windows, a 60-second donor exclusion therefore
corresponds to ``min_gap=2``.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import tempfile
from dataclasses import asdict, dataclass, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np
import torch


PROTOCOL_SCHEMA_VERSION = 1
ARTIFACT_SCHEMA_VERSION = 1
DEFAULT_ANALYSIS_SEED = 2027
LOADER_WINDOW_NORM_EPS = 1e-6
MISSING_DONOR_INDEX = -1

# Every raw analysis shard should begin with these provenance/identity fields.
# Analysis-specific measurements follow them.
BASE_RAW_COLUMNS = (
    "run_hash",
    "protocol_hash",
    "analysis",
    "split",
    "dataset",
    "task",
    "model_label",
    "subject_id",
    "session_id",
    "time_index",
)

_WINDOW_SUFFIX = re.compile(r"^(?P<session>.+)_(?P<time>[0-9]+)$")
_SHA256_VALUE = re.compile(r"^sha256:[0-9a-f]{64}$")


class ProtocolValidationError(ValueError):
    """Raised when a protocol lock is absent, malformed, or has been changed."""


class ArtifactValidationError(ValueError):
    """Raised when a supposedly complete result artifact is not trustworthy."""


@dataclass(frozen=True)
class WindowIdentity:
    """Canonical identity parsed from one processed downstream window id."""

    raw: str
    subject: str
    session: str
    time_index: Optional[int]


@dataclass(frozen=True)
class BootstrapResult:
    """Scalar point estimate and subject-clustered bootstrap distribution."""

    estimate: float
    ci_low: float
    ci_high: float
    distribution: np.ndarray
    n_subjects: int
    n_bootstrap: int
    seed: int
    confidence: float

    def summary_dict(self) -> dict[str, Any]:
        """Return JSON-safe summary values without the potentially large draws."""

        return {
            "estimate": float(self.estimate),
            "ci_low": float(self.ci_low),
            "ci_high": float(self.ci_high),
            "n_subjects": int(self.n_subjects),
            "n_bootstrap": int(self.n_bootstrap),
            "seed": int(self.seed),
            "confidence": float(self.confidence),
            "n_finite_bootstrap": int(np.isfinite(self.distribution).sum()),
        }


def utc_now_iso() -> str:
    """Return a timezone-explicit, second-resolution UTC timestamp."""

    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def parse_window_identity(raw: Any, fallback_time: Optional[int] = None) -> WindowIdentity:
    """Parse ``SESSION_EPOCH`` ids used by all released downstream H5 files.

    MultiPhysio-HRC sessions have the form ``1061__hanoi__r0``; only the part
    before the first ``__`` is the participant.  DREAMT and PhysioNet ids use
    one recording/session per named subject, so the complete session prefix is
    also their subject id.  If a numeric suffix is absent, ``fallback_time`` is
    used (or the returned time is ``None`` when no fallback was supplied).
    """

    text = str(raw)
    if not text:
        raise ValueError("window id must not be empty")
    match = _WINDOW_SUFFIX.match(text)
    if match:
        session = match.group("session")
        time_index: Optional[int] = int(match.group("time"))
    else:
        session = text
        time_index = None if fallback_time is None else int(fallback_time)
    subject = session.split("__", 1)[0] if "__" in session else session
    return WindowIdentity(text, subject, session, time_index)


def parse_window_identities(
    raw_ids: Sequence[Any],
    fallback_times: Optional[Sequence[int]] = None,
) -> dict[str, np.ndarray]:
    """Vectorised identity parser returning raw/subject/session/time arrays."""

    if fallback_times is not None and len(fallback_times) != len(raw_ids):
        raise ValueError("fallback_times must have the same length as raw_ids")
    identities = [
        parse_window_identity(
            raw,
            None if fallback_times is None else int(fallback_times[index]),
        )
        for index, raw in enumerate(raw_ids)
    ]
    return {
        "subject_raw": np.asarray([item.raw for item in identities], dtype=object),
        "subject_group": np.asarray([item.subject for item in identities], dtype=object),
        "session_group": np.asarray([item.session for item in identities], dtype=object),
        "time_index": np.asarray(
            [-1 if item.time_index is None else item.time_index for item in identities],
            dtype=np.int64,
        ),
    }


def build_adjacent_index_map(
    sessions: Sequence[Any],
    time_indices: Sequence[int],
    *,
    step: int = 1,
) -> np.ndarray:
    """Return ``[previous, next]`` row indices without crossing sessions.

    Missing neighbours are ``-1``.  Duplicate ``(session, time)`` identities
    are rejected because silently choosing one would make temporal splicing
    dependent on row order.
    """

    if int(step) <= 0:
        raise ValueError("step must be positive")
    session_array = np.asarray(sessions).astype(str)
    time_array = np.asarray(time_indices, dtype=np.int64)
    if session_array.ndim != 1 or time_array.ndim != 1:
        raise ValueError("sessions and time_indices must be one-dimensional")
    if len(session_array) != len(time_array):
        raise ValueError("sessions and time_indices must have equal length")

    lookup: dict[tuple[str, int], int] = {}
    for index, (session, time_index) in enumerate(zip(session_array, time_array)):
        key = (str(session), int(time_index))
        if key in lookup:
            raise ValueError(f"duplicate session/time identity: {key!r}")
        lookup[key] = index

    result = np.full((len(session_array), 2), MISSING_DONOR_INDEX, dtype=np.int64)
    delta = int(step)
    for index, (session, time_index) in enumerate(zip(session_array, time_array)):
        result[index, 0] = lookup.get((str(session), int(time_index) - delta), -1)
        result[index, 1] = lookup.get((str(session), int(time_index) + delta), -1)
    return result


def _resolved_shift_samples(
    *,
    shift_samples: Optional[int],
    shift_seconds: Optional[float],
    sample_rate: Optional[float],
) -> int:
    if shift_samples is not None and shift_seconds is not None:
        raise ValueError("specify shift_samples or shift_seconds, not both")
    if shift_samples is not None:
        return int(shift_samples)
    if shift_seconds is None or sample_rate is None:
        raise ValueError("shift_seconds requires sample_rate")
    if not math.isfinite(float(shift_seconds)) or not math.isfinite(float(sample_rate)):
        raise ValueError("shift_seconds and sample_rate must be finite")
    if float(sample_rate) <= 0:
        raise ValueError("sample_rate must be positive")
    exact = float(shift_seconds) * float(sample_rate)
    rounded = int(round(exact))
    if not np.isclose(exact, rounded, atol=1e-7, rtol=0.0):
        raise ValueError(
            f"shift_seconds * sample_rate must be an integer sample count, got {exact}"
        )
    return rounded


def splice_adjacent_window(
    previous: Optional[np.ndarray],
    current: np.ndarray,
    following: Optional[np.ndarray],
    *,
    shift_samples: Optional[int] = None,
    shift_seconds: Optional[float] = None,
    sample_rate: Optional[float] = None,
) -> np.ndarray:
    """Take a shifted full-length crop from real adjacent windows.

    A positive shift returns a later crop (current tail + following head); a
    negative shift returns an earlier crop (previous tail + current head).
    Circular rolling and padding are never used.  Arrays may have any leading
    dimensions, but time must be the last axis and neighbour shapes must match.
    """

    cur = np.asarray(current)
    if cur.ndim < 1 or cur.shape[-1] <= 0:
        raise ValueError("current must have a non-empty final time dimension")
    shift = _resolved_shift_samples(
        shift_samples=shift_samples,
        shift_seconds=shift_seconds,
        sample_rate=sample_rate,
    )
    length = int(cur.shape[-1])
    if abs(shift) > length:
        raise ValueError(
            f"abs(shift_samples)={abs(shift)} exceeds one window length={length}"
        )
    if shift == 0:
        return cur.copy()

    neighbour_raw = following if shift > 0 else previous
    side = "following" if shift > 0 else "previous"
    if neighbour_raw is None:
        raise ValueError(f"{side} window is required for shift_samples={shift}")
    neighbour = np.asarray(neighbour_raw)
    if neighbour.shape != cur.shape:
        raise ValueError(
            f"{side} window shape {neighbour.shape} does not match current {cur.shape}"
        )

    count = abs(shift)
    if shift > 0:
        shifted = np.concatenate([cur[..., count:], neighbour[..., :count]], axis=-1)
    else:
        shifted = np.concatenate([neighbour[..., -count:], cur[..., :-count]], axis=-1)
    if shifted.shape != cur.shape:
        raise AssertionError("temporal splice did not preserve the full window shape")
    return shifted


def normalize_channels(
    window: np.ndarray,
    *,
    eps: float = LOADER_WINDOW_NORM_EPS,
) -> np.ndarray:
    """Match ``SingleMultimodalBiosignalDataset._normalize_window`` exactly.

    Input is cast to ``float32`` and each channel/leading element is normalised
    over its final (time) axis with NumPy's population standard deviation.
    """

    if not math.isfinite(float(eps)) or float(eps) <= 0:
        raise ValueError("eps must be finite and positive")
    seq = np.asarray(window).astype(np.float32, copy=False)
    if seq.ndim < 1 or seq.shape[-1] <= 0:
        raise ValueError("window must have a non-empty final time dimension")
    mean = seq.mean(axis=-1, keepdims=True)
    std = seq.std(axis=-1, keepdims=True)
    std = np.maximum(std, np.float32(eps))
    return ((seq - mean) / std).astype(np.float32, copy=False)


def splice_and_normalize(
    previous: Optional[np.ndarray],
    current: np.ndarray,
    following: Optional[np.ndarray],
    *,
    shift_samples: Optional[int] = None,
    shift_seconds: Optional[float] = None,
    sample_rate: Optional[float] = None,
    eps: float = LOADER_WINDOW_NORM_EPS,
) -> np.ndarray:
    """Convenience wrapper enforcing raw splice before channel normalisation."""

    return normalize_channels(
        splice_adjacent_window(
            previous,
            current,
            following,
            shift_samples=shift_samples,
            shift_seconds=shift_seconds,
            sample_rate=sample_rate,
        ),
        eps=eps,
    )


def _as_joint_labels(labels: Sequence[Any], n_rows: int) -> np.ndarray:
    array = np.asarray(labels)
    if array.ndim == 1:
        if len(array) != n_rows:
            raise ValueError("joint_labels must have one row per sample")
        array = array.reshape(n_rows, 1)
    if array.ndim != 2 or array.shape[0] != n_rows:
        raise ValueError("joint_labels must have shape [n_samples] or [n_samples, n_tasks]")
    return array


def _python_scalar(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def _label_row_missing(row: np.ndarray, missing_label: Any) -> bool:
    for raw in row.tolist():
        value = _python_scalar(raw)
        if value == missing_label:
            return True
        try:
            if bool(np.isnan(value)):
                return True
        except (TypeError, ValueError):
            pass
    return False


def _stable_anchor_seed(seed: int, key: tuple[Any, ...]) -> int:
    digest = hashlib.sha256(
        canonical_json_bytes({"seed": int(seed), "anchor": key})
    ).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=False)


def build_joint_label_donor_map(
    subjects: Sequence[Any],
    sessions: Sequence[Any],
    time_indices: Sequence[int | float],
    joint_labels: Sequence[Any],
    *,
    n_donors: int = 5,
    min_gap: float = 0.0,
    seed: int = DEFAULT_ANALYSIS_SEED,
    missing_label: Any = -1,
) -> np.ndarray:
    """Select deterministic same-subject/session/joint-label donor rows.

    Donors are sampled without replacement, never include the anchor itself,
    and satisfy ``abs(donor_time - anchor_time) >= min_gap``.  Rows containing
    a missing joint label receive no donors.  When fewer than ``n_donors`` are
    eligible, unused columns remain ``-1`` so coverage loss is explicit rather
    than hidden through donor duplication.
    """

    if int(n_donors) <= 0:
        raise ValueError("n_donors must be positive")
    if not math.isfinite(float(min_gap)) or float(min_gap) < 0:
        raise ValueError("min_gap must be finite and non-negative")

    subject_array = np.asarray(subjects).astype(str)
    session_array = np.asarray(sessions).astype(str)
    time_array = np.asarray(time_indices, dtype=np.float64)
    n_rows = len(subject_array)
    if subject_array.ndim != 1 or session_array.ndim != 1 or time_array.ndim != 1:
        raise ValueError("subjects, sessions and time_indices must be one-dimensional")
    if len(session_array) != n_rows or len(time_array) != n_rows:
        raise ValueError("subjects, sessions and time_indices must have equal length")
    if not np.isfinite(time_array).all():
        raise ValueError("time_indices must all be finite")
    label_array = _as_joint_labels(joint_labels, n_rows)

    label_keys: list[Optional[tuple[Any, ...]]] = []
    groups: dict[tuple[str, str, tuple[Any, ...]], list[int]] = {}
    for index in range(n_rows):
        row = label_array[index]
        if _label_row_missing(row, missing_label):
            label_keys.append(None)
            continue
        labels = tuple(_python_scalar(value) for value in row.tolist())
        label_keys.append(labels)
        group_key = (subject_array[index], session_array[index], labels)
        groups.setdefault(group_key, []).append(index)

    donors = np.full((n_rows, int(n_donors)), MISSING_DONOR_INDEX, dtype=np.int64)
    for anchor in range(n_rows):
        labels = label_keys[anchor]
        if labels is None:
            continue
        group_key = (subject_array[anchor], session_array[anchor], labels)
        candidates = [
            candidate
            for candidate in groups.get(group_key, [])
            if candidate != anchor
            and abs(float(time_array[candidate]) - float(time_array[anchor]))
            >= float(min_gap)
        ]
        candidates.sort(key=lambda index: (float(time_array[index]), int(index)))
        if not candidates:
            continue
        anchor_key = (
            subject_array[anchor],
            session_array[anchor],
            float(time_array[anchor]),
            labels,
        )
        rng = np.random.default_rng(_stable_anchor_seed(int(seed), anchor_key))
        order = rng.permutation(len(candidates))[: int(n_donors)]
        selected = np.asarray(candidates, dtype=np.int64)[order]
        donors[anchor, : len(selected)] = selected
    return donors


def donor_coverage(donor_map: np.ndarray) -> dict[str, float | int]:
    """Summarise explicit donor availability for reporting/QA."""

    array = np.asarray(donor_map, dtype=np.int64)
    if array.ndim != 2:
        raise ValueError("donor_map must be two-dimensional")
    available = array >= 0
    rows_any = available.any(axis=1) if len(array) else np.zeros(0, dtype=bool)
    rows_full = available.all(axis=1) if len(array) else np.zeros(0, dtype=bool)
    n_rows = int(array.shape[0])
    return {
        "n_rows": n_rows,
        "n_rows_with_any_donor": int(rows_any.sum()),
        "n_rows_with_all_donors": int(rows_full.sum()),
        "row_coverage_any": float(rows_any.mean()) if n_rows else float("nan"),
        "row_coverage_all": float(rows_full.mean()) if n_rows else float("nan"),
    }


def pool_route_tokens(route: np.ndarray | torch.Tensor, *, token_axis: int = 1):
    """Mean-pool a ``[batch, token, feature]`` route; keep ``[batch, feature]``."""

    if route.ndim == 2:
        return route
    if route.ndim != 3:
        raise ValueError(f"route must be rank 2 or 3, got shape={tuple(route.shape)}")
    if token_axis in {0, -3}:
        raise ValueError("token_axis must not be the batch axis")
    if isinstance(route, torch.Tensor):
        return route.mean(dim=token_axis)
    return np.asarray(route).mean(axis=token_axis)


def _same_route_shape(reference: Any, perturbed: Any) -> None:
    if tuple(reference.shape) != tuple(perturbed.shape):
        raise ValueError(
            f"route shapes must match, got {tuple(reference.shape)} and {tuple(perturbed.shape)}"
        )
    if reference.ndim < 2:
        raise ValueError("routes must include a batch axis and at least one feature axis")


def cosine_distance_rows(
    reference: np.ndarray | torch.Tensor,
    perturbed: np.ndarray | torch.Tensor,
    *,
    eps: float = 1e-12,
):
    """Return ``1-cosine`` for each batch row, flattening trailing dimensions."""

    _same_route_shape(reference, perturbed)
    if isinstance(reference, torch.Tensor) != isinstance(perturbed, torch.Tensor):
        raise TypeError("reference and perturbed must both be NumPy arrays or both be tensors")
    if isinstance(reference, torch.Tensor):
        left = reference.reshape(reference.shape[0], -1)
        right = perturbed.reshape(perturbed.shape[0], -1)
        similarity = torch.nn.functional.cosine_similarity(left, right, dim=1, eps=float(eps))
        return 1.0 - similarity
    left_np = np.asarray(reference, dtype=np.float64).reshape(reference.shape[0], -1)
    right_np = np.asarray(perturbed, dtype=np.float64).reshape(perturbed.shape[0], -1)
    numerator = np.sum(left_np * right_np, axis=1)
    denominator = np.maximum(
        np.linalg.norm(left_np, axis=1) * np.linalg.norm(right_np, axis=1),
        float(eps),
    )
    return 1.0 - numerator / denominator


def l2_distance_rows(
    reference: np.ndarray | torch.Tensor,
    perturbed: np.ndarray | torch.Tensor,
):
    """Return Euclidean distance for each batch row."""

    _same_route_shape(reference, perturbed)
    if isinstance(reference, torch.Tensor) != isinstance(perturbed, torch.Tensor):
        raise TypeError("reference and perturbed must both be NumPy arrays or both be tensors")
    if isinstance(reference, torch.Tensor):
        delta = (reference - perturbed).reshape(reference.shape[0], -1)
        return torch.linalg.vector_norm(delta, dim=1)
    delta_np = (np.asarray(reference) - np.asarray(perturbed)).reshape(reference.shape[0], -1)
    return np.linalg.norm(delta_np, axis=1)


def route_distance_rows(
    reference: np.ndarray | torch.Tensor,
    perturbed: np.ndarray | torch.Tensor,
    *,
    metric: str = "cosine",
):
    """Dispatch row-wise route drift using a named, reportable metric."""

    key = str(metric).strip().lower()
    if key == "cosine":
        return cosine_distance_rows(reference, perturbed)
    if key in {"l2", "euclidean"}:
        return l2_distance_rows(reference, perturbed)
    raise ValueError(f"unsupported route distance metric: {metric!r}")


def _subject_groups(subject_ids: Sequence[Any]) -> list[np.ndarray]:
    subjects = np.asarray(subject_ids).astype(str)
    if subjects.ndim != 1 or len(subjects) == 0:
        raise ValueError("subject_ids must be a non-empty one-dimensional sequence")
    ordered: dict[str, list[int]] = {}
    for index, subject in enumerate(subjects):
        ordered.setdefault(str(subject), []).append(index)
    return [np.asarray(indices, dtype=np.int64) for indices in ordered.values()]


def iter_subject_bootstrap_indices(
    subject_ids: Sequence[Any],
    *,
    n_bootstrap: int = 10_000,
    seed: int = DEFAULT_ANALYSIS_SEED,
) -> Iterator[np.ndarray]:
    """Yield paired row indices from a subject/participant cluster bootstrap."""

    if int(n_bootstrap) <= 0:
        raise ValueError("n_bootstrap must be positive")
    groups = _subject_groups(subject_ids)
    rng = np.random.default_rng(int(seed))
    n_subjects = len(groups)
    for _ in range(int(n_bootstrap)):
        sampled = rng.integers(0, n_subjects, size=n_subjects)
        yield np.concatenate([groups[int(index)] for index in sampled])


def _percentile_bounds(
    distribution: np.ndarray,
    confidence: float,
) -> tuple[float, float]:
    if not 0.0 < float(confidence) < 1.0:
        raise ValueError("confidence must lie strictly between 0 and 1")
    finite = np.asarray(distribution, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        raise ValueError("bootstrap statistic produced no finite draws")
    alpha = (1.0 - float(confidence)) / 2.0
    low, high = np.quantile(finite, [alpha, 1.0 - alpha])
    return float(low), float(high)


def cluster_paired_bootstrap(
    subject_ids: Sequence[Any],
    statistic: Callable[[np.ndarray], float],
    *,
    n_bootstrap: int = 10_000,
    seed: int = DEFAULT_ANALYSIS_SEED,
    confidence: float = 0.95,
) -> BootstrapResult:
    """Bootstrap any paired scalar statistic by resampling whole subjects.

    ``statistic`` receives row indices.  All compared conditions/head seeds
    must be indexed inside that same callback, which prevents accidental
    independent resampling of paired conditions.
    """

    groups = _subject_groups(subject_ids)
    all_rows = np.arange(sum(len(group) for group in groups), dtype=np.int64)
    estimate = float(statistic(all_rows))
    draws = np.fromiter(
        (
            float(statistic(indices))
            for indices in iter_subject_bootstrap_indices(
                subject_ids,
                n_bootstrap=int(n_bootstrap),
                seed=int(seed),
            )
        ),
        dtype=np.float64,
        count=int(n_bootstrap),
    )
    low, high = _percentile_bounds(draws, confidence)
    return BootstrapResult(
        estimate=estimate,
        ci_low=low,
        ci_high=high,
        distribution=draws,
        n_subjects=len(groups),
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
        confidence=float(confidence),
    )


def paired_subject_mean_bootstrap(
    subject_ids: Sequence[Any],
    paired_effects: Sequence[float],
    *,
    n_bootstrap: int = 10_000,
    seed: int = DEFAULT_ANALYSIS_SEED,
    confidence: float = 0.95,
) -> BootstrapResult:
    """Efficient equal-subject-weighted bootstrap for paired row-level effects."""

    groups = _subject_groups(subject_ids)
    effects = np.asarray(paired_effects, dtype=np.float64)
    if effects.ndim != 1 or len(effects) != sum(len(group) for group in groups):
        raise ValueError("paired_effects must be one-dimensional and align with subject_ids")
    subject_means = np.asarray(
        [np.nanmean(effects[group]) for group in groups],
        dtype=np.float64,
    )
    subject_means = subject_means[np.isfinite(subject_means)]
    if subject_means.size == 0:
        raise ValueError("paired_effects contain no subject with a finite effect")
    rng = np.random.default_rng(int(seed))
    sampled = rng.integers(
        0,
        len(subject_means),
        size=(int(n_bootstrap), len(subject_means)),
    )
    draws = subject_means[sampled].mean(axis=1)
    low, high = _percentile_bounds(draws, confidence)
    return BootstrapResult(
        estimate=float(subject_means.mean()),
        ci_low=low,
        ci_high=high,
        distribution=draws,
        n_subjects=int(len(subject_means)),
        n_bootstrap=int(n_bootstrap),
        seed=int(seed),
        confidence=float(confidence),
    )


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, torch.Tensor):
        return _jsonable(value.detach().cpu().tolist())
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite floats are not allowed in hashed JSON")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"value of type {type(value).__name__} is not JSON canonicalisable")


def canonical_json_bytes(payload: Any) -> bytes:
    """Canonical UTF-8 JSON used by every protocol and run hash."""

    return json.dumps(
        _jsonable(payload),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def protocol_hash(protocol: Mapping[str, Any]) -> str:
    """Return the immutable ``sha256:<hex>`` identity of a protocol payload."""

    digest = hashlib.sha256(canonical_json_bytes(protocol)).hexdigest()
    return f"sha256:{digest}"


def make_run_hash(run_spec: Mapping[str, Any]) -> str:
    """Return a per-job identity using the same canonical SHA-256 convention."""

    return protocol_hash(run_spec)


def _require_hash(value: str, *, field: str = "run_hash") -> str:
    text = str(value)
    if not _SHA256_VALUE.fullmatch(text):
        raise ValueError(f"{field} must have form 'sha256:<64 lowercase hex characters>'")
    return text


def resolve_run_hash(
    cli_run_hash: Optional[str],
    *,
    fallback_spec: Mapping[str, Any],
    environment: Optional[Mapping[str, str]] = None,
    env_var: str = "BIOSYNERGY_RUN_HASH",
) -> str:
    """Resolve the authoritative per-job hash with one shared precedence rule.

    Evaluators use an explicit CLI value first, then the supervisor-exported
    ``BIOSYNERGY_RUN_HASH``, and finally a deterministic hash of their complete
    scientific job specification.  The protocol hash is intentionally *not*
    used as this value: it remains a separate provenance field shared by all
    jobs governed by the same locked protocol.
    """

    if cli_run_hash is not None and str(cli_run_hash).strip():
        return _require_hash(str(cli_run_hash).strip())
    source = os.environ if environment is None else environment
    environment_hash = str(source.get(str(env_var), "")).strip()
    if environment_hash:
        return _require_hash(environment_hash)
    return make_run_hash(fallback_spec)


def atomic_write_json(path: Path | str, payload: Mapping[str, Any]) -> Path:
    """Durably replace a JSON file from a temporary file in the same directory."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(
        _jsonable(payload),
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    temp_path: Optional[Path] = None
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        temp_path = Path(temp_name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, destination)
        return destination
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def write_protocol_lock(
    path: Path | str,
    protocol: Mapping[str, Any],
    *,
    overwrite: bool = False,
    run_hash: Optional[str] = None,
) -> str:
    """Atomically create an immutable validation-to-test protocol lock.

    Existing identical locks are idempotent.  A different existing lock is
    rejected unless ``overwrite=True``; production test runs should never set
    that escape hatch.
    """

    destination = Path(path)
    digest = protocol_hash(protocol)
    if destination.exists() and not overwrite:
        document = load_protocol_lock_document(destination)
        existing = document["protocol"]
        existing_hash = protocol_hash(existing)
        if existing_hash != digest:
            raise ProtocolValidationError(
                f"refusing to replace protocol lock {destination}: "
                f"existing={existing_hash}, proposed={digest}"
            )
        if run_hash is not None and document.get("run_hash") != _require_hash(run_hash):
            raise ProtocolValidationError(
                f"existing protocol lock run hash differs from proposed run hash: "
                f"existing={document.get('run_hash')!r}, proposed={run_hash!r}"
            )
        return digest
    payload = {
        "schema_version": PROTOCOL_SCHEMA_VERSION,
        "state": "locked",
        "protocol_hash": digest,
        "created_at_utc": utc_now_iso(),
        "protocol": _jsonable(protocol),
    }
    if run_hash is not None:
        payload["run_hash"] = _require_hash(run_hash)
    atomic_write_json(destination, payload)
    return digest


def load_protocol_lock_document(
    path: Path | str,
    *,
    expected_hash: Optional[str] = None,
    expected_run_hash: Optional[str] = None,
    require_locked: bool = True,
) -> dict[str, Any]:
    """Load and fully validate a protocol lock document."""

    source = Path(path)
    if not source.is_file():
        raise ProtocolValidationError(f"protocol lock does not exist: {source}")
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ProtocolValidationError(f"invalid protocol lock {source}: {exc}") from exc
    if payload.get("schema_version") != PROTOCOL_SCHEMA_VERSION:
        raise ProtocolValidationError(
            f"unsupported protocol schema in {source}: {payload.get('schema_version')!r}"
        )
    if require_locked and payload.get("state") != "locked":
        raise ProtocolValidationError(
            f"protocol document is not locked: state={payload.get('state')!r}"
        )
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict):
        raise ProtocolValidationError(f"protocol lock {source} has no object payload")
    embedded = str(payload.get("protocol_hash", ""))
    actual = protocol_hash(protocol)
    if embedded != actual:
        raise ProtocolValidationError(
            f"protocol lock hash mismatch in {source}: embedded={embedded!r}, actual={actual}"
        )
    if expected_hash is not None and actual != _require_hash(expected_hash, field="expected_hash"):
        raise ProtocolValidationError(
            f"protocol hash does not match expected value: actual={actual}, expected={expected_hash}"
        )
    if expected_run_hash is not None:
        wanted_run_hash = _require_hash(expected_run_hash, field="expected_run_hash")
        if payload.get("run_hash") != wanted_run_hash:
            raise ProtocolValidationError(
                f"protocol run hash does not match expected value: "
                f"actual={payload.get('run_hash')!r}, expected={wanted_run_hash}"
            )
    return payload


def load_protocol_lock(
    path: Path | str,
    *,
    expected_hash: Optional[str] = None,
    expected_run_hash: Optional[str] = None,
    require_locked: bool = True,
) -> dict[str, Any]:
    """Load a validated lock and return only its scientific protocol payload."""

    document = load_protocol_lock_document(
        path,
        expected_hash=expected_hash,
        expected_run_hash=expected_run_hash,
        require_locked=require_locked,
    )
    return dict(document["protocol"])


def validate_protocol_lock(
    path: Path | str,
    *,
    expected_protocol: Optional[Mapping[str, Any]] = None,
    expected_hash: Optional[str] = None,
    expected_run_hash: Optional[str] = None,
    require_locked: bool = True,
) -> str:
    """Validate a lock against a protocol and/or hash and return its actual hash."""

    protocol = load_protocol_lock(
        path,
        expected_hash=expected_hash,
        expected_run_hash=expected_run_hash,
        require_locked=require_locked,
    )
    actual = protocol_hash(protocol)
    if expected_protocol is not None:
        wanted = protocol_hash(expected_protocol)
        if actual != wanted:
            raise ProtocolValidationError(
                f"locked protocol differs from expected protocol: actual={actual}, expected={wanted}"
            )
    return actual


def file_sha256(path: Path | str) -> str:
    """Stream a file and return its prefixed SHA-256 digest."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def write_gzip_csv_atomic(
    path: Path | str,
    rows: Iterable[Mapping[str, Any]],
    *,
    fieldnames: Sequence[str],
    require_rows: bool = True,
) -> dict[str, Any]:
    """Atomically write a deterministic UTF-8 ``.csv.gz`` result shard.

    The returned descriptor can be logged immediately; the completion marker
    independently recomputes size/checksum/schema before declaring success.
    """

    destination = Path(path)
    if not str(destination).endswith(".csv.gz"):
        raise ValueError("atomic raw shards must use the .csv.gz suffix")
    columns = [str(name) for name in fieldnames]
    if not columns or len(columns) != len(set(columns)):
        raise ValueError("fieldnames must be non-empty and unique")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Optional[Path] = None
    row_count = 0
    try:
        fd, temp_name = tempfile.mkstemp(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=str(destination.parent),
        )
        os.close(fd)
        temp_path = Path(temp_name)
        with temp_path.open("wb") as raw_handle:
            with gzip.GzipFile(
                filename="",
                mode="wb",
                fileobj=raw_handle,
                mtime=0,
            ) as gzip_handle:
                with io.TextIOWrapper(
                    gzip_handle,
                    encoding="utf-8",
                    newline="",
                ) as text_handle:
                    writer = csv.DictWriter(
                        text_handle,
                        fieldnames=columns,
                        extrasaction="raise",
                        lineterminator="\n",
                    )
                    writer.writeheader()
                    for row in rows:
                        writer.writerow(dict(row))
                        row_count += 1
            raw_handle.flush()
            os.fsync(raw_handle.fileno())
        if require_rows and row_count == 0:
            raise ArtifactValidationError(f"refusing to publish empty shard: {destination}")
        os.replace(temp_path, destination)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    return {
        "path": str(destination),
        "row_count": int(row_count),
        "columns": columns,
        "size_bytes": int(destination.stat().st_size),
        "sha256": file_sha256(destination),
    }


def inspect_gzip_csv(path: Path | str, *, require_rows: bool = True) -> dict[str, Any]:
    """Validate a gzip CSV header and at least one data row without loading it."""

    source = Path(path)
    if not source.is_file():
        raise ArtifactValidationError(f"raw shard does not exist: {source}")
    try:
        with gzip.open(source, "rt", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            header = next(reader, None)
            first_row = next(reader, None)
    except (OSError, UnicodeError, csv.Error) as exc:
        raise ArtifactValidationError(f"invalid gzip CSV shard {source}: {exc}") from exc
    if not header or len(header) != len(set(header)):
        raise ArtifactValidationError(f"raw shard has an empty or duplicate header: {source}")
    if require_rows and first_row is None:
        raise ArtifactValidationError(f"raw shard has no data rows: {source}")
    if first_row is not None and len(first_row) != len(header):
        raise ArtifactValidationError(f"raw shard first row does not match header: {source}")
    return {
        "columns": header,
        "has_data": first_row is not None,
        "size_bytes": int(source.stat().st_size),
        "sha256": file_sha256(source),
    }


def write_run_metadata(
    output_dir: Path | str,
    *,
    run_hash: str,
    metadata: Mapping[str, Any],
    protocol_hash_value: Optional[str] = None,
) -> Path:
    """Atomically write ``run_metadata.json`` for one evaluator leaf output."""

    run_digest = _require_hash(run_hash)
    payload: dict[str, Any] = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_hash": run_digest,
        "created_at_utc": utc_now_iso(),
        "metadata": _jsonable(metadata),
    }
    if protocol_hash_value is not None:
        payload["protocol_hash"] = _require_hash(
            protocol_hash_value,
            field="protocol_hash",
        )
    destination = Path(output_dir) / "run_metadata.json"
    return atomic_write_json(destination, payload)


def _relative_shard_path(root: Path, shard: Path) -> str:
    try:
        return str(shard.resolve().relative_to(root.resolve()))
    except ValueError as exc:
        raise ArtifactValidationError(
            f"shard must be inside its completion directory: root={root}, shard={shard}"
        ) from exc


def mark_success(
    output_dir: Path | str,
    *,
    run_hash: str,
    shard_paths: Sequence[Path | str],
    metadata: Optional[Mapping[str, Any]] = None,
    require_rows: bool = True,
) -> Path:
    """Validate all raw shards, then atomically publish the JSON ``_SUCCESS`` marker."""

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if not shard_paths:
        raise ArtifactValidationError("at least one shard is required before marking success")
    descriptors = []
    for raw_path in shard_paths:
        shard = Path(raw_path)
        if not shard.is_absolute():
            shard = root / shard
        relative = _relative_shard_path(root, shard)
        inspected = inspect_gzip_csv(shard, require_rows=require_rows)
        descriptors.append({"path": relative, **inspected})
    payload = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "run_hash": _require_hash(run_hash),
        "created_at_utc": utc_now_iso(),
        "shards": descriptors,
        "metadata": _jsonable(metadata or {}),
    }
    return atomic_write_json(root / "_SUCCESS", payload)


def validate_success_marker(
    output_dir: Path | str,
    *,
    expected_run_hash: Optional[str] = None,
    required_shards: Optional[Sequence[Path | str]] = None,
    required_columns: Optional[Sequence[str]] = None,
    verify_checksums: bool = True,
    require_rows: bool = True,
) -> dict[str, Any]:
    """Verify that ``_SUCCESS`` still describes the exact on-disk raw shards."""

    root = Path(output_dir)
    marker_path = root / "_SUCCESS"
    if not marker_path.is_file():
        raise ArtifactValidationError(f"completion marker does not exist: {marker_path}")
    try:
        payload = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactValidationError(f"invalid completion marker {marker_path}: {exc}") from exc
    if payload.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ArtifactValidationError(
            f"unsupported artifact schema in {marker_path}: {payload.get('schema_version')!r}"
        )
    marker_hash = str(payload.get("run_hash", ""))
    try:
        _require_hash(marker_hash)
    except ValueError as exc:
        raise ArtifactValidationError(str(exc)) from exc
    if expected_run_hash is not None and marker_hash != _require_hash(expected_run_hash):
        raise ArtifactValidationError(
            f"run hash mismatch: marker={marker_hash}, expected={expected_run_hash}"
        )
    raw_descriptors = payload.get("shards")
    if not isinstance(raw_descriptors, list) or not raw_descriptors:
        raise ArtifactValidationError(f"completion marker has no shard descriptors: {marker_path}")

    wanted_columns = set(str(value) for value in (required_columns or []))
    seen: set[str] = set()
    for descriptor in raw_descriptors:
        if not isinstance(descriptor, dict) or not descriptor.get("path"):
            raise ArtifactValidationError(f"malformed shard descriptor in {marker_path}")
        relative = str(descriptor["path"])
        if relative in seen:
            raise ArtifactValidationError(f"duplicate shard descriptor: {relative}")
        seen.add(relative)
        shard = root / relative
        if _relative_shard_path(root, shard) != relative:
            raise ArtifactValidationError(f"non-canonical shard path in marker: {relative}")
        inspected = inspect_gzip_csv(shard, require_rows=require_rows)
        if wanted_columns and not wanted_columns.issubset(inspected["columns"]):
            missing = sorted(wanted_columns - set(inspected["columns"]))
            raise ArtifactValidationError(f"shard {relative} lacks required columns: {missing}")
        if int(descriptor.get("size_bytes", -1)) != inspected["size_bytes"]:
            raise ArtifactValidationError(f"shard size changed after success: {relative}")
        if list(descriptor.get("columns", [])) != list(inspected["columns"]):
            raise ArtifactValidationError(f"shard schema changed after success: {relative}")
        if verify_checksums and str(descriptor.get("sha256", "")) != inspected["sha256"]:
            raise ArtifactValidationError(f"shard checksum changed after success: {relative}")

    if required_shards is not None:
        required = set()
        for raw_path in required_shards:
            candidate = Path(raw_path)
            if candidate.is_absolute():
                required.add(_relative_shard_path(root, candidate))
            else:
                required.add(str(candidate))
        missing = sorted(required - seen)
        if missing:
            raise ArtifactValidationError(f"completion marker lacks required shards: {missing}")
    return payload


__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "BASE_RAW_COLUMNS",
    "BootstrapResult",
    "DEFAULT_ANALYSIS_SEED",
    "LOADER_WINDOW_NORM_EPS",
    "MISSING_DONOR_INDEX",
    "PROTOCOL_SCHEMA_VERSION",
    "ArtifactValidationError",
    "ProtocolValidationError",
    "WindowIdentity",
    "atomic_write_json",
    "build_adjacent_index_map",
    "build_joint_label_donor_map",
    "canonical_json_bytes",
    "cluster_paired_bootstrap",
    "cosine_distance_rows",
    "donor_coverage",
    "file_sha256",
    "inspect_gzip_csv",
    "iter_subject_bootstrap_indices",
    "l2_distance_rows",
    "load_protocol_lock",
    "load_protocol_lock_document",
    "make_run_hash",
    "mark_success",
    "normalize_channels",
    "paired_subject_mean_bootstrap",
    "parse_window_identities",
    "parse_window_identity",
    "pool_route_tokens",
    "protocol_hash",
    "route_distance_rows",
    "resolve_run_hash",
    "splice_adjacent_window",
    "splice_and_normalize",
    "utc_now_iso",
    "validate_protocol_lock",
    "validate_success_marker",
    "write_gzip_csv_atomic",
    "write_protocol_lock",
    "write_run_metadata",
]
