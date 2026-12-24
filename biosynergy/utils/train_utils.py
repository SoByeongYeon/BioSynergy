import os
import random
from argparse import Namespace
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import torch


# These parameters existed in the historical V9 implementation but were dead
# on the final change-as-key route. biosynergy intentionally omits them;
# no other checkpoint mismatch is silently accepted.
LEGACY_UNUSED_CHECKPOINT_KEYS = frozenset(
    {
        "synergy_readout.ln_c.weight",
        "synergy_readout.ln_c.bias",
        "synergy_readout.W_K.weight",
    }
)


def _is_head_state_key(key: str) -> bool:
    return key.startswith("head.") or ".head." in key or key.startswith("cls_head.")


def extract_model_state_dict(checkpoint: Any) -> dict[str, Any]:
    """Return a normalized state dict from a raw or wrapped checkpoint."""
    state = checkpoint
    if isinstance(checkpoint, Mapping):
        if "model_state_dict" in checkpoint:
            state = checkpoint["model_state_dict"]
        elif "state_dict" in checkpoint:
            state = checkpoint["state_dict"]
    if not isinstance(state, Mapping):
        raise TypeError("Checkpoint must be a state dict or contain model_state_dict/state_dict")

    result = {str(key): value for key, value in state.items()}
    if result and all(key.startswith("module.") for key in result):
        result = {key[len("module.") :]: value for key, value in result.items()}
    return result


def load_checkpoint(path: str | os.PathLike[str], *, map_location: Any) -> Any:
    """Load tensor-only checkpoints without enabling arbitrary pickle code."""

    return torch.load(path, map_location=map_location, weights_only=True)


def load_compatible_state_dict(
    model: torch.nn.Module,
    checkpoint: Any,
    *,
    pretrain_transfer: bool = False,
    context: str = "checkpoint",
) -> tuple[str, ...]:
    """Load a final-route checkpoint without concealing architecture drift.

    ``pretrain_transfer`` permits only the expected downstream-head difference.
    Same-task checkpoints otherwise load strictly after removing the three known
    dead V9 keys listed above. Shape errors and every other missing/unexpected
    key remain fatal.
    """
    target = model.module if hasattr(model, "module") else model
    state = extract_model_state_dict(checkpoint)
    ignored_legacy = tuple(sorted(LEGACY_UNUSED_CHECKPOINT_KEYS.intersection(state)))
    state = {
        key: value
        for key, value in state.items()
        if key not in LEGACY_UNUSED_CHECKPOINT_KEYS
        and (not pretrain_transfer or not _is_head_state_key(key))
    }

    try:
        incompatible = target.load_state_dict(state, strict=not pretrain_transfer)
    except (RuntimeError, ValueError) as exc:
        raise RuntimeError(
            f"{context} is incompatible with the final BioSynergy route: {exc}"
        ) from exc

    if pretrain_transfer:
        missing = [key for key in incompatible.missing_keys if not _is_head_state_key(key)]
        unexpected = list(incompatible.unexpected_keys)
        if missing or unexpected:
            raise RuntimeError(
                f"{context} backbone mismatch: missing={missing[:12]} "
                f"unexpected={unexpected[:12]}"
            )
    if ignored_legacy:
        print(f"[checkpoint] ignored known dead V9 keys: {list(ignored_legacy)}")
    return ignored_legacy


def optimizer_parameter_names(
    model: torch.nn.Module, optimizer: torch.optim.Optimizer
) -> list[list[str]]:
    """Record parameter identities in the exact order used by each optimizer group."""
    target = model.module if hasattr(model, "module") else model
    names = {id(param): name for name, param in target.named_parameters()}
    try:
        return [[names[id(param)] for param in group["params"]]
                for group in optimizer.param_groups]
    except KeyError as exc:
        raise RuntimeError("Optimizer contains a parameter outside the checkpoint model") from exc


def load_compatible_optimizer_state_dict(
    optimizer: torch.optim.Optimizer,
    model: torch.nn.Module,
    checkpoint: Mapping[str, Any],
    *,
    context: str = "optimizer checkpoint",
) -> None:
    """Restore moments by parameter name, including the three removed V9 tensors.

    Original checkpoints did not store optimizer parameter names. Their final-route
    optimizer used model registration order, preserved by ``model_state_dict``.
    Infer that order only when its membership and group sizes match the original
    single group or named encoder/fusion groups exactly. New checkpoints record
    explicit names. Unknown group layouts, missing parameters, and state shape
    mismatches fail before changing the optimizer; no weights-only restart occurs.
    """
    def incompatible(reason: str) -> RuntimeError:
        return RuntimeError(f"{context} is incompatible or ambiguous: {reason}")

    saved = checkpoint.get("optimizer_state_dict")
    if not isinstance(saved, Mapping):
        raise incompatible("missing optimizer_state_dict")
    saved_groups = saved.get("param_groups")
    saved_state = saved.get("state")
    if not isinstance(saved_groups, list) or not isinstance(saved_state, Mapping):
        raise incompatible("invalid optimizer state structure")
    current = optimizer.state_dict()
    target_groups = current["param_groups"]
    if len(saved_groups) != len(target_groups):
        raise incompatible("optimizer group counts differ")

    target = model.module if hasattr(model, "module") else model
    target_parameters = dict(target.named_parameters())
    source_model = extract_model_state_dict(checkpoint)
    unexpected = set(source_model) - set(target.state_dict()) - LEGACY_UNUSED_CHECKPOINT_KEYS
    if unexpected:
        raise incompatible(f"unknown model keys: {sorted(unexpected)[:12]}")
    for name, param in target_parameters.items():
        value = source_model.get(name)
        if not torch.is_tensor(value) or value.shape != param.shape:
            raise incompatible(f"model parameter shape mismatch for {name}")

    target_names = optimizer_parameter_names(target, optimizer)
    explicit_names = checkpoint.get("optimizer_param_names")
    if explicit_names is not None:
        if not isinstance(explicit_names, (list, tuple)) or len(explicit_names) != len(saved_groups):
            raise incompatible("invalid optimizer_param_names groups")
    else:
        group_labels = [group.get("group_name") for group in saved_groups]
        if any(label not in {None, "modality_encoder", "fusion"} for label in group_labels) or (
            len(saved_groups) > 1 and (None in group_labels or len(set(group_labels)) != len(group_labels))
        ):
            raise incompatible("unnamed historical optimizer groups cannot be inferred")

    legacy_names = LEGACY_UNUSED_CHECKPOINT_KEYS.intersection(source_model)
    used_source_ids = set()
    migrated_state = {}
    migrated_groups = []
    for index, (source_group, target_group, names) in enumerate(
        zip(saved_groups, target_groups, target_names)
    ):
        if source_group.get("group_name") != target_group.get("group_name"):
            raise incompatible(f"optimizer group {index} has different membership labels")
        source_ids = source_group.get("params")
        if not isinstance(source_ids, (list, tuple)):
            raise incompatible(f"optimizer group {index} has no parameter IDs")
        expected_names = set(names)
        if explicit_names is not None:
            source_names = explicit_names[index]
            if not isinstance(source_names, (list, tuple)) or any(
                not isinstance(name, str) for name in source_names
            ):
                raise incompatible(f"invalid parameter names in optimizer group {index}")
            source_names = list(source_names)
        else:
            # Frozen heads/encoders are absent from the original optimizer too.
            included = expected_names
            if len(source_ids) != len(names):
                can_drop_legacy = len(saved_groups) == 1 or source_group.get("group_name") == "fusion"
                if not can_drop_legacy or len(source_ids) != len(names) + len(legacy_names):
                    raise incompatible(f"cannot infer parameter names for optimizer group {index}")
                included = expected_names | legacy_names
            source_names = [name for name in source_model if name in included]
            live_order = [name for name in source_names if name not in LEGACY_UNUSED_CHECKPOINT_KEYS]
            # The sole final-route registration change is f_head/block_head.
            # Reject any other inferred permutation, even when shapes coincide.
            projection_indices = [i for i, name in enumerate(names)
                                  if name.startswith(("head.f_head.", "head.block_head."))]
            original_order = names
            if projection_indices and projection_indices == list(range(
                projection_indices[0], projection_indices[-1] + 1
            )):
                projection_order = [name for prefix in ("head.f_head.", "head.block_head.")
                                    for name in names if name.startswith(prefix)]
                original_order = (names[:projection_indices[0]] + projection_order
                                  + names[projection_indices[-1] + 1:])
            if live_order != names and live_order != original_order:
                raise incompatible(f"unknown historical parameter order in optimizer group {index}")

        if len(source_names) != len(source_ids) or len(set(source_names)) != len(source_names):
            raise incompatible(f"invalid parameter membership in optimizer group {index}")
        if set(source_names) - LEGACY_UNUSED_CHECKPOINT_KEYS != expected_names:
            raise incompatible(f"parameter membership differs in optimizer group {index}")
        if len(set(source_ids)) != len(source_ids) or used_source_ids.intersection(source_ids):
            raise incompatible("duplicate optimizer parameter IDs")
        used_source_ids.update(source_ids)
        source_id_by_name = dict(zip(source_names, source_ids))
        for name, source_id in source_id_by_name.items():
            value = source_model.get(name)
            if not torch.is_tensor(value):
                raise incompatible(f"no source tensor for optimizer parameter {name}")
            state = saved_state.get(source_id, {})
            if not isinstance(state, Mapping):
                raise incompatible(f"invalid optimizer state for {name}")
            for state_name, tensor in state.items():
                if torch.is_tensor(tensor):
                    scalar_step = state_name == "step" and tensor.numel() == 1
                    if not scalar_step and tensor.shape != value.shape:
                        raise incompatible(f"optimizer state shape mismatch for {name}/{state_name}")
        for name, target_id in zip(names, target_group["params"]):
            source_id = source_id_by_name[name]
            if source_id in saved_state:
                migrated_state[target_id] = saved_state[source_id]
        group = dict(source_group)
        group["params"] = list(target_group["params"])
        if "param_names" in group:
            group["param_names"] = names
        migrated_groups.append(group)
    if set(saved_state) - used_source_ids:
        raise incompatible("optimizer state contains unknown parameter IDs")
    optimizer.load_state_dict({"state": migrated_state, "param_groups": migrated_groups})


class NamespaceWithDefaults(Namespace):
    def getattr(self, key, default=None):
        return getattr(self, key, default)


def parse_config(config: dict) -> NamespaceWithDefaults:
    normalized = dict(config)

    # Normalize seed naming: random_seed <-> seed
    raw_seed = normalized.get("random_seed", normalized.get("seed", 42))
    try:
        seed_value = int(raw_seed)
    except (TypeError, ValueError):
        seed_value = 42
    normalized["random_seed"] = seed_value
    normalized["seed"] = seed_value

    # Normalize sampling-rate dict naming: sfreq_per_modality <-> fs_per_modality
    sfreq = normalized.get("sfreq_per_modality", None)
    fs = normalized.get("fs_per_modality", None)
    if sfreq is None and fs is not None:
        normalized["sfreq_per_modality"] = fs
        sfreq = fs
    if fs is None and sfreq is not None:
        normalized["fs_per_modality"] = sfreq

    args = NamespaceWithDefaults(**normalized)
    return args


def make_dir_if_not_exists(path, verbose=True):
    if not is_directory(path):
        path = path.split(".")[0]
    if not os.path.exists(path=path):
        os.makedirs(path, exist_ok=True)
        if verbose:
            print(f"Making directory: {path}...")
    else:
        os.makedirs(path, exist_ok=True)
    return True


def is_directory(path):
    extensions = [".pth", ".txt", ".json", ".yaml"]

    for ext in extensions:
        if ext in path:
            return False
    return True


def control_randomness(seed: int = 13):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class MetricsStore(NamedTuple):
    train_loss: float = None
    val_loss: float = None
    test_loss: float = None


def dtype_map(dtype: str):
    map = {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "bfloat16": torch.bfloat16,
        "uint8": torch.uint8,
        "int8": torch.int8,
        "int16": torch.int16,
        "int32": torch.int32,
        "int64": torch.int64,
        "bool": torch.bool,
    }
    return map[dtype]
