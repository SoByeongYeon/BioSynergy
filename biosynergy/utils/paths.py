"""Portable project paths and a fail-closed BioNAS-only data boundary.

Set BIOSYNERGY_BIONAS_ROOT to the mounted BioNAS directory on another machine.
No dataset payload is bundled and no local yeolab dataset fallback is allowed.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
CLEAR_ROOT = REPO_ROOT / "biosynergy"
BIONAS_ROOT = Path(os.path.expandvars(os.getenv("BIOSYNERGY_BIONAS_ROOT", str(REPO_ROOT / "BioNAS")))).expanduser().resolve()


def resolve_runtime_path(value: str | Path) -> Path:
    """Rebase archived runtime paths without touching historical evidence files."""
    raw = str(value)
    raw = raw.replace("${BIOSYNERGY_CMPB_ROOT}", str(REPO_ROOT))
    raw = raw.replace("${BIOSYNERGY_BIONAS_ROOT}", str(BIONAS_ROOT))
    raw = raw.replace("${BIOSYNERGY_DATA_DIR}", str(DATA_ROOT))
    raw = os.path.expandvars(raw)
    if raw == "BioNAS" or raw.startswith("BioNAS/"):
        return (BIONAS_ROOT / raw.removeprefix("BioNAS").lstrip("/")).resolve()
    if raw == "dataset/processed_new" or raw.startswith("dataset/processed_new/"):
        return (DATA_ROOT / raw.removeprefix("dataset/processed_new").lstrip("/")).resolve()
    if raw.startswith("BioSynergy/configs/"):
        raw = "biosynergy/configs/legacy/" + raw[len("BioSynergy/configs/"):]
    elif raw.startswith("BioSynergy/checkpoints/"):
        raw = "biosynergy/checkpoints/legacy/" + raw[len("BioSynergy/checkpoints/"):]
    elif raw == "BioSynergy" or raw.startswith("BioSynergy/"):
        raw = "biosynergy" + raw[len("BioSynergy"):]
    path = Path(raw).expanduser()
    return (path if path.is_absolute() else REPO_ROOT / path).resolve()


def resolve_data_dir(value: Any = None) -> Path:
    """Resolve data roots; reject every input outside the mounted BioNAS tree."""
    if isinstance(value, dict):
        value = value.get("data_dir")
    if value is None or str(value) in {"", "${BIOSYNERGY_DATA_DIR}", "dataset/processed_new"}:
        path = DATA_ROOT
    else:
        path = resolve_runtime_path(value)
    if not path.is_relative_to(BIONAS_ROOT):
        raise ValueError(f"Data must be under BioNAS ({BIONAS_ROOT}); refusing {path}")
    return path


_data_raw = os.getenv("BIOSYNERGY_DATA_DIR", str(BIONAS_ROOT / "dataset" / "processed_new"))
DATA_ROOT = Path(os.path.expandvars(_data_raw)).expanduser()
if not DATA_ROOT.is_absolute():
    DATA_ROOT = REPO_ROOT / DATA_ROOT
DATA_ROOT = DATA_ROOT.resolve()
if not DATA_ROOT.is_relative_to(BIONAS_ROOT):
    raise ValueError("BIOSYNERGY_DATA_DIR must point inside BIOSYNERGY_BIONAS_ROOT")

LOG_ROOT = CLEAR_ROOT / "logs"
RESULT_ROOT = CLEAR_ROOT / "results"


def normalize_runtime_config(value: Any, key: str = "") -> Any:
    """Expand destination-relative path fields, leaving numeric settings intact."""
    if isinstance(value, dict):
        return {k: normalize_runtime_config(v, str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [normalize_runtime_config(v, key) for v in value]
    if not isinstance(value, str) or not value or value.startswith(("https://", "http://")):
        return value
    if key == "data_dir":
        return str(resolve_data_dir(value))
    if value.startswith(("BioSynergy/", "biosynergy/", "Baselines/", "outputs/", "BioNAS/", "dataset/")) or "${BIOSYNERGY_" in value:
        return str(resolve_runtime_path(value))
    return value
