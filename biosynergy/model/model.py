"""Final BioSynergy model used by the clean repository.

This file intentionally keeps one paper route only:

    PatchTST-Physio encoder
      -> state channel relation + weighted pooling
      -> local change dynamics
      -> residual state fusion
      -> ML-PPDSK synergy keys
      -> R/U/S component readouts

Model size hyperparameters such as hidden width, token count, encoder depth,
and projection size remain configurable through YAML.  Historical architecture
branches are deliberately excluded from this clean code path.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from biosynergy.model.encoder import PatchTSTPhysioEncoder
from biosynergy.model.loss import PretrainProjectionHead
from biosynergy.model.components import (
    AttentionReadout,
    ChannelPooling,
    ChannelRelationBlock,
    ClassificationHead,
    CommonReadout,
    MaskAwareFixedMultiScaleDynamics,
    ModalityPairProductDiffSynergyKeyGenerator,
    MultiScaleTemporalAdapter,
    StateSufficiencyDecoder,
    StreamFusion,
    SynergyC2SReadout,
    UniqueResidualExtractor,
)


class _BackboneRef:
    """Plain-object proxy used by the downstream freeze and analysis code."""

    def __init__(self, owner: "BioSynergy"):
        self._owner = owner
        self._submodules = [
            owner.channel_attention,
            owner.change_channel_attention,
            owner.state_channel_pool,
            owner.change_channel_pool,
            owner.ms_adapter,
            owner.dynamics,
            owner.time_tokenizer,
            owner.dynamics_tokenizer,
            owner.unique_extractor,
            owner.time_stream_fusion,
            owner.change_stream_fusion,
            owner.common_readout,
            owner.synergy_key_generator,
            owner.synergy_readout,
        ]
        if owner.suff_heads is not None:
            self._submodules.append(owner.suff_heads)

    def parameters(self):
        for module in self._submodules:
            yield from module.parameters()

    def eval(self):
        for module in self._submodules:
            module.eval()
        return self

    def train(self, mode: bool = True):
        for module in self._submodules:
            module.train(mode)
        return self

    def __call__(self, encoder_outputs, actual_modality_indices, attn_mask=None):
        return self._owner.extract_components(
            encoder_outputs,
            actual_modality_indices,
            attn_mask=attn_mask,
        )


class BioSynergy(nn.Module):
    """Final BioSynergy architecture."""

    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.modalities = list(getattr(configs, "modalities", ["eeg", "ecg", "emg"]))
        self.n_modalities = len(self.modalities)
        self.d_model = int(getattr(configs, "d_model", 256))
        self.num_tokens = int(getattr(configs, "num_tokens", 4))
        self.num_heads = int(getattr(configs, "num_heads", 4))
        self.dropout = float(getattr(configs, "dropout", 0.1))
        self.task_name = str(getattr(configs, "task_name", "pretrain"))
        self.synergy_mode = self._normalize_route_value(
            getattr(configs, "synergy_mode", "c2s_readout")
        )
        self.use_change_path = bool(getattr(configs, "use_change_path", True))
        self.freeze_modality_encoder = bool(
            getattr(configs, "freeze_modality_encoder", False)
        )

        self._validate_final_route(configs)

        device_value = getattr(configs, "device", "cpu")
        if isinstance(device_value, torch.device):
            self.device = device_value
        elif isinstance(device_value, int):
            self.device = torch.device(
                f"cuda:{device_value}" if torch.cuda.is_available() else "cpu"
            )
        else:
            device_str = str(device_value).split(",")[0].strip()
            if device_str.isdigit():
                device_str = f"cuda:{device_str}" if torch.cuda.is_available() else "cpu"
            self.device = torch.device(device_str)

        pooling_type = str(getattr(configs, "pooling_type", "weighted_mean"))
        scales = tuple(getattr(configs, "dynamics_scales", (1, 2, 4, 6)))
        ms_kernels = tuple(getattr(configs, "scale_kernel_sizes", ()))
        max_patches = int(getattr(configs, "max_patches", 64))

        pt_n_layers = int(getattr(configs, "patchtst_n_layers", 3))
        pt_n_heads = int(getattr(configs, "patchtst_n_heads", 8))
        pt_ffn_mult = int(getattr(configs, "patchtst_ffn_mult", 2))
        pt_physio_kernels = self._parse_int_tuple(
            getattr(configs, "patchtst_physio_kernels", (3, 7, 15))
        )
        pt_physio_inner_dim = int(getattr(configs, "patchtst_physio_inner_dim", 8))
        pt_physio_pool_width = int(
            getattr(configs, "patchtst_physio_pool_width", self.d_model)
        )

        self.encoder = nn.ModuleDict()
        self.channel_attention = nn.ModuleDict()
        self.change_channel_attention = nn.ModuleDict()
        self.state_channel_pool = nn.ModuleDict()
        self.change_channel_pool = nn.ModuleDict()
        self.ms_adapter = nn.ModuleDict()
        self.dynamics = nn.ModuleDict()
        self.time_tokenizer = nn.ModuleDict()
        self.dynamics_tokenizer = nn.ModuleDict()

        self.use_component_sufficiency = bool(
            getattr(configs, "use_component_sufficiency", False)
        ) or float(getattr(configs, "lambda_suff", 0.0)) > 0.0
        self.suff_heads = nn.ModuleDict() if self.use_component_sufficiency else None

        for i, mod in enumerate(self.modalities):
            patch_len = self._get_mod_value("patch_len", i, default=256)
            self.encoder[str(i)] = PatchTSTPhysioEncoder(
                modality=mod,
                patch_len=patch_len,
                d_model=self.d_model,
                n_layers=pt_n_layers,
                n_heads=pt_n_heads,
                ffn_mult=pt_ffn_mult,
                max_patches=max_patches,
                dropout=self.dropout,
                kernels=pt_physio_kernels,
                inner_dim=pt_physio_inner_dim,
                pool_width=pt_physio_pool_width,
            )
            self.channel_attention[str(i)] = ChannelRelationBlock(
                self.d_model,
                self.num_heads,
                self.dropout,
            )
            self.change_channel_attention[str(i)] = ChannelRelationBlock(
                self.d_model,
                self.num_heads,
                self.dropout,
            )
            self.state_channel_pool[str(i)] = ChannelPooling(self.d_model, pooling_type)
            self.change_channel_pool[str(i)] = ChannelPooling(self.d_model, pooling_type)
            self.ms_adapter[str(i)] = MultiScaleTemporalAdapter(self.d_model, ms_kernels)
            self.dynamics[str(i)] = MaskAwareFixedMultiScaleDynamics(
                self.d_model,
                scales=scales,
                zero_all_invalid_after_proj=bool(
                    getattr(configs, "dynamics_zero_all_invalid_after_proj", True)
                ),
            )
            self.time_tokenizer[str(i)] = AttentionReadout(
                self.d_model,
                self.num_tokens,
                self.num_heads,
                self.dropout,
            )
            self.dynamics_tokenizer[str(i)] = AttentionReadout(
                self.d_model,
                self.num_tokens,
                self.num_heads,
                self.dropout,
            )
            if self.suff_heads is not None:
                self.suff_heads[str(i)] = StateSufficiencyDecoder(
                    d_model=self.d_model,
                    max_patches=max_patches,
                    n_layers=int(getattr(configs, "suff_n_layers", 1)),
                    n_heads=int(getattr(configs, "suff_n_heads", 4)),
                    dropout=self.dropout,
                )

        self.time_stream_fusion = StreamFusion(
            self.d_model,
            self.n_modalities,
            self.num_heads,
            self.dropout,
        )
        self.change_stream_fusion = nn.Identity()
        self.synergy_key_generator = ModalityPairProductDiffSynergyKeyGenerator(
            self.d_model,
            eps=float(getattr(configs, "synergy_key_eps", 1e-6)),
        )
        self.common_readout = CommonReadout(
            self.d_model,
            self.num_tokens,
            self.num_heads,
            self.dropout,
        )
        self.unique_extractor = UniqueResidualExtractor(
            self.d_model,
            n_modalities=self.n_modalities,
            num_heads=self.num_heads,
            num_layers=int(getattr(configs, "num_unique_layers", 1)),
            dropout=self.dropout,
        )
        self.synergy_readout = SynergyC2SReadout(
            self.d_model,
            self.num_tokens,
            self.num_heads,
            self.dropout,
        )

        if not self.use_change_path:
            # Match the original structural no-S control: inactive routes stay
            # registered for weight compatibility, but leave the optimizer.
            inactive_modules = [
                self.change_channel_pool,
                self.dynamics,
                self.dynamics_tokenizer,
                self.change_stream_fusion,
                self.synergy_readout,
                self.synergy_key_generator,
            ]
            for module in inactive_modules:
                for param in module.parameters():
                    param.requires_grad_(False)

        if self.task_name == "classification":
            num_classes = int(
                getattr(configs, "num_classes", getattr(configs, "num_class", 5))
            )
            self.head = ClassificationHead(
                self.d_model,
                self.n_modalities,
                num_classes,
                self.dropout,
                variant=getattr(configs, "classification_head_variant", "current"),
                hidden_dim=int(getattr(configs, "head_hidden_dim", 256)),
            )
        else:
            proj_dim = int(
                getattr(configs, "pretrain_proj_dim", getattr(configs, "proj_dim", 256))
            )
            hidden_dim = int(getattr(configs, "pretrain_head_hidden", self.d_model))
            token_reduce = str(getattr(configs, "pretrain_token_reduce", "mean"))
            self.head = PretrainProjectionHead(
                self.d_model,
                self.n_modalities,
                proj_dim=proj_dim,
                hidden_dim=hidden_dim,
                num_tokens=self.num_tokens,
                token_reduce=token_reduce,
                dropout=float(getattr(configs, "pretrain_dropout", self.dropout)),
            )

        if self.freeze_modality_encoder:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad_(False)

        self.use_mm_swap = bool(getattr(configs, "use_mm_swap", True))
        self.mm_swap_different_session = bool(
            getattr(configs, "mm_swap_different_session", True)
        )
        self.biosynergy_module = _BackboneRef(self)

    @staticmethod
    def _parse_int_tuple(value) -> Tuple[int, ...]:
        if isinstance(value, str):
            return tuple(
                int(item.strip())
                for item in value.replace(",", " ").split()
                if item.strip()
            )
        return tuple(int(x) for x in value)

    @staticmethod
    def _normalize_route_value(value) -> str:
        return str(value).strip().lower().replace("-", "_")

    def _validate_final_route(self, configs) -> None:
        expected = {
            "encoder_type": "patchtst_physio_v1",
            "change_fusion_mode": "modality_pairproddiff_sk",
            "unique_source": "pre_fusion",
            "synergy_value_source": "fusion_update",
            "r_readout_mode": "fused",
            "u_loss_mode": "self_positive_cross_modal",
            "r_loss_mode": "byol",
        }
        aliases = {
            "patchtst_physio": "patchtst_physio_v1",
            "ml_pairproddiff_sk": "modality_pairproddiff_sk",
            "ml_pairproddiff": "modality_pairproddiff_sk",
            "modality_pair_product_diff": "modality_pairproddiff_sk",
        }
        for key, want in expected.items():
            got = self._normalize_route_value(getattr(configs, key, want))
            got = aliases.get(got, got)
            if got != want:
                raise ValueError(
                    "biosynergy keeps only the final paper route; "
                    f"{key} must be {want!r}, got {getattr(configs, key, None)!r}."
                )

        synergy_mode = self._normalize_route_value(
            getattr(configs, "synergy_mode", "c2s_readout")
        )
        use_change_path = bool(getattr(configs, "use_change_path", True))
        if synergy_mode not in {"c2s_readout", "zero"}:
            raise ValueError(
                "biosynergy supports the final C2S route and the paper's "
                f"structural no-S control only; got synergy_mode={synergy_mode!r}."
            )
        if (synergy_mode == "zero") != (not use_change_path):
            raise ValueError(
                "The structural no-S control requires synergy_mode='zero' together "
                "with use_change_path=false; the final model uses c2s_readout/true."
            )
        if synergy_mode == "zero" and bool(getattr(configs, "use_mm_swap", True)):
            raise ValueError("The structural no-S control also requires use_mm_swap=false.")

        if bool(getattr(configs, "use_cross_modal_channel_attention", False)):
            raise ValueError("Cross-modal channel attention is not part of the clean final route.")
        if bool(getattr(configs, "use_reliability_gate", False)):
            raise ValueError("Reliability gates are not part of the clean final route.")
        if not bool(getattr(configs, "use_change_channel_relation", True)):
            raise ValueError("The clean final route expects use_change_channel_relation=true.")

    @property
    def modality_encoders(self) -> nn.ModuleDict:
        return self.encoder

    @property
    def backbones(self) -> nn.ModuleDict:
        return self.encoder

    def _get_mod_value(self, name: str, mod_idx: int, default):
        value = getattr(self.configs, name, default)
        if isinstance(value, dict):
            mod = self.modalities[mod_idx]
            return value.get(mod, value.get(str(mod_idx), default))
        if isinstance(value, (list, tuple)):
            return value[mod_idx] if mod_idx < len(value) else default
        return value

    @staticmethod
    def _as_loader_dict(batch):
        if isinstance(batch, dict):
            return batch
        if hasattr(batch, "timeseries"):
            out = {"timeseries": getattr(batch, "timeseries")}
            for name in ("input_mask", "metadata", "availability", "labels", "name"):
                if hasattr(batch, name):
                    out[name] = getattr(batch, name)
            return out
        return batch

    @staticmethod
    def _flatten_loader_tensor(x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        if not torch.is_tensor(x):
            x = torch.as_tensor(x)
        if x.dim() == 4:
            S, W, C, T = x.shape
            return x.reshape(S * W, C, T), (int(S), int(W))
        if x.dim() == 3:
            return x, (int(x.shape[0]), 1)
        raise ValueError(
            "Expected modality tensor [B,C,T] or [S,W,C,T], "
            f"got shape={tuple(x.shape)}"
        )

    @staticmethod
    def _present_from_missing_mask(
        missing,
        B: int,
        loader_shape: Optional[Tuple[int, int]],
        ref: torch.Tensor,
    ) -> torch.Tensor:
        missing = torch.as_tensor(missing, device=ref.device).bool()
        if missing.dim() == 0:
            present = (~missing).reshape(1).expand(B)
        elif (
            missing.dim() == 1
            and loader_shape is not None
            and missing.numel() == loader_shape[0]
        ):
            present = (~missing).repeat_interleave(loader_shape[1])
        elif missing.dim() == 1 and missing.numel() > 0 and B % missing.numel() == 0:
            present = (~missing).repeat_interleave(B // missing.numel())
        else:
            present = (~missing).reshape(-1)

        if present.numel() != B:
            if present.numel() == 1:
                present = present.expand(B)
            elif present.numel() > B:
                present = present[:B]
            else:
                padded = present.new_zeros(B)
                padded[: present.numel()] = present
                present = padded
        return present.to(dtype=ref.dtype)

    @staticmethod
    def _loader_shape_from_metadata(metadata, B: int) -> Optional[Tuple[int, int]]:
        if not isinstance(metadata, dict):
            return None

        def _as_int(value) -> Optional[int]:
            if value is None:
                return None
            if torch.is_tensor(value):
                if value.numel() < 1:
                    return None
                value = value.detach().flatten()[0].item()
            try:
                return int(value)
            except (TypeError, ValueError):
                return None

        sessions = _as_int(metadata.get("sess_per_batch"))
        windows = _as_int(metadata.get("win_per_sess"))
        if sessions is not None and windows is not None and sessions * windows == B:
            return sessions, windows
        return None

    def _coerce_availability(
        self,
        availability,
        metadata,
        actual_modality_indices: Sequence[int],
        B: int,
        loader_shape: Optional[Tuple[int, int]],
        ref: torch.Tensor,
    ) -> torch.Tensor:
        metadata_loader_shape = self._loader_shape_from_metadata(metadata, B)
        if metadata_loader_shape is not None and (
            loader_shape is None or loader_shape[1] == 1
        ):
            loader_shape = metadata_loader_shape

        if availability is None:
            A = ref.new_zeros(B, self.n_modalities)
            A[:, list(actual_modality_indices)] = 1.0
        else:
            A = torch.as_tensor(availability, device=ref.device, dtype=ref.dtype)
            if A.dim() == 1:
                A = A.unsqueeze(0).expand(B, -1)
            elif A.dim() == 2 and A.shape[0] != B:
                if loader_shape is not None and A.shape[0] == loader_shape[0]:
                    A = A.repeat_interleave(loader_shape[1], dim=0)
                elif A.shape[0] > 0 and B % A.shape[0] == 0:
                    A = A.repeat_interleave(B // A.shape[0], dim=0)
                elif A.shape[0] == 1:
                    A = A.expand(B, -1)
            if A.shape[0] != B:
                A = A[:B]
            if A.shape[-1] != self.n_modalities:
                full = ref.new_zeros(B, self.n_modalities)
                cols = min(A.shape[-1], self.n_modalities)
                full[:, :cols] = A[:, :cols]
                A = full

        missing = metadata.get("modality_missing_mask") if isinstance(metadata, dict) else None
        if isinstance(missing, dict):
            for mod_idx in actual_modality_indices:
                mod = self.modalities[int(mod_idx)]
                if mod in missing:
                    present = self._present_from_missing_mask(
                        missing[mod],
                        B,
                        loader_shape,
                        ref,
                    )
                    A[:, int(mod_idx)] = A[:, int(mod_idx)] * present
        return A

    def _lookup_modality_value(self, container, mod_idx: int):
        if container is None:
            return None
        if isinstance(container, dict):
            if mod_idx in container:
                return container[mod_idx]
            if str(mod_idx) in container:
                return container[str(mod_idx)]
            return container.get(self.modalities[mod_idx])
        return None

    def _flatten_per_modality_mask(
        self,
        m,
        loader_shape: Optional[Tuple[int, int]],
        target_B: int,
    ) -> Optional[torch.Tensor]:
        if m is None:
            return None
        if not torch.is_tensor(m):
            m = torch.as_tensor(m)
        if m.dim() == 1:
            m = m.unsqueeze(0)
        if m.dim() == 3:
            S, W, T = m.shape
            m = m.reshape(S * W, T)
        if m.shape[0] != target_B:
            if m.shape[0] > target_B:
                m = m[:target_B]
            else:
                pad = torch.zeros(
                    target_B - m.shape[0],
                    m.shape[1],
                    dtype=m.dtype,
                    device=m.device,
                )
                m = torch.cat([m, pad], dim=0)
        return m.float()

    def _unpack_inputs(self, batch):
        batch = self._as_loader_dict(batch)
        availability = None
        metadata = {}
        x = batch
        input_mask_raw = None
        if isinstance(batch, dict) and "timeseries" in batch:
            x = batch["timeseries"]
            availability = batch.get("availability")
            metadata = batch.get("metadata") or {}
            input_mask_raw = batch.get("input_mask")
        elif isinstance(batch, dict) and "data" in batch:
            x = batch["data"]
            availability = batch.get("availability")
            metadata = batch.get("metadata") or {}
            input_mask_raw = batch.get("input_mask")
        elif isinstance(batch, dict):
            availability = batch.get("availability")
            metadata = batch.get("metadata") or {}
            input_mask_raw = batch.get("input_mask")

        streams: List[torch.Tensor] = []
        indices: List[int] = []
        input_masks: List[Optional[torch.Tensor]] = []
        loader_shape: Optional[Tuple[int, int]] = None

        if isinstance(x, dict):
            for i in range(self.n_modalities):
                item = self._lookup_modality_value(x, i)
                if item is not None:
                    item, shape = self._flatten_loader_tensor(item)
                    loader_shape = loader_shape or shape
                    streams.append(item)
                    indices.append(i)
                    input_masks.append(self._lookup_modality_value(input_mask_raw, i))
        elif isinstance(x, (list, tuple)):
            for i, item in enumerate(x):
                if item is not None:
                    item, shape = self._flatten_loader_tensor(item)
                    loader_shape = loader_shape or shape
                    streams.append(item)
                    indices.append(i)
                    if isinstance(input_mask_raw, (list, tuple)):
                        input_masks.append(
                            input_mask_raw[i] if i < len(input_mask_raw) else None
                        )
                    else:
                        input_masks.append(self._lookup_modality_value(input_mask_raw, i))
        elif torch.is_tensor(x):
            item, shape = self._flatten_loader_tensor(x)
            loader_shape = shape
            streams.append(item)
            indices.append(0)
            input_masks.append(
                input_mask_raw if torch.is_tensor(input_mask_raw)
                else self._lookup_modality_value(input_mask_raw, 0)
            )
        else:
            raise ValueError("Expected batch dict/list with per-modality tensors.")

        if not streams:
            raise ValueError("No modality tensors were provided.")

        B = streams[0].shape[0]
        availability = self._coerce_availability(
            availability,
            metadata,
            indices,
            B,
            loader_shape,
            streams[0],
        )
        flat_masks = [
            self._flatten_per_modality_mask(raw_mask_i, loader_shape, B)
            for raw_mask_i in input_masks
        ]
        return streams, indices, availability, flat_masks

    def _split_fused(self, fused: torch.Tensor, num_present: int) -> List[torch.Tensor]:
        K = self.num_tokens
        return [fused[:, i * K : (i + 1) * K, :] for i in range(num_present)]

    def _default_availability(
        self,
        streams: Sequence[torch.Tensor],
        actual_modality_indices: Sequence[int],
    ) -> torch.Tensor:
        B = int(streams[0].shape[0])
        ref = streams[0]
        availability = ref.new_zeros(B, self.n_modalities)
        availability[:, list(actual_modality_indices)] = 1.0
        return availability

    def compute_synergy_tokens(
        self,
        fused_T: torch.Tensor,
        fused_C: torch.Tensor,
        R: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        mode: Optional[str] = None,
        change_is_key: bool = True,
        multi_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        resolved_mode = self._normalize_route_value(mode or self.synergy_mode)
        if resolved_mode == "zero":
            return torch.zeros_like(R)
        if resolved_mode not in ("c2s_readout", "c2s", "default", "full"):
            raise ValueError("biosynergy supports only the final C2S S readout.")
        S = self.synergy_readout(
            fused_T,
            fused_C,
            R=R,
            key_padding_mask=key_padding_mask,
            change_is_key=change_is_key,
        )
        if multi_valid is not None:
            S = S * multi_valid.to(S.dtype).view(-1, 1, 1)
        return S

    def compute_components(
        self,
        streams: Sequence[torch.Tensor],
        actual_modality_indices: Sequence[int],
        availability: torch.Tensor,
        input_masks: Optional[Sequence[Optional[torch.Tensor]]] = None,
        patch_mask_ratio: float = 0.0,
        token_shuffle_perms: Optional[Sequence[Optional[torch.Tensor]]] = None,
    ) -> dict:
        T_list: List[torch.Tensor] = []
        C_list: List[torch.Tensor] = []
        T_valid_list: List[torch.Tensor] = []
        encoder_outputs: Dict[int, Dict[str, torch.Tensor]] = {}
        h_state_by_mod: Dict[int, torch.Tensor] = {}
        state_valid_by_mod: Dict[int, torch.Tensor] = {}

        if input_masks is None:
            input_masks = [None] * len(streams)
        if len(input_masks) != len(streams):
            raise ValueError("input_masks length does not match streams length.")

        for x_m, mod_idx, mask_m in zip(streams, actual_modality_indices, input_masks):
            enc_out = self.encoder[str(mod_idx)](
                x_m,
                input_mask=mask_m,
                patch_mask_ratio=patch_mask_ratio,
            )
            encoder_outputs[int(mod_idx)] = enc_out

            ctx = enc_out["ctx"]
            local = enc_out["local"]
            seq_valid = enc_out["seq_valid"]
            dyn_valid = enc_out["dyn_valid"]
            seq_n = seq_valid.any(dim=1)
            dyn_n = dyn_valid.all(dim=1)

            state_src = self.channel_attention[str(mod_idx)](ctx)
            h_state = self.state_channel_pool[str(mod_idx)](
                state_src,
                valid_mask=seq_valid,
            )
            h_state = self.ms_adapter[str(mod_idx)](h_state)
            h_state_by_mod[int(mod_idx)] = h_state
            state_valid_by_mod[int(mod_idx)] = seq_n
            t_kpm = (~seq_n) if (seq_n.numel() and (~seq_n).any()) else None
            T_m, _ = self.time_tokenizer[str(mod_idx)](h_state, key_padding_mask=t_kpm)
            T_valid = seq_n.any(dim=1, keepdim=True).expand(-1, self.num_tokens)
            T_list.append(T_m)
            T_valid_list.append(T_valid)

            if self.use_change_path:
                change_src = self.change_channel_attention[str(mod_idx)](local)
                h_local = self.change_channel_pool[str(mod_idx)](
                    change_src,
                    valid_mask=dyn_valid,
                )
                D_m = self.dynamics[str(mod_idx)](h_local, dyn_valid=dyn_n)
                c_kpm = (~dyn_n) if (dyn_n.numel() and (~dyn_n).any()) else None
                C_m, _ = self.dynamics_tokenizer[str(mod_idx)](D_m, key_padding_mask=c_kpm)
            else:
                C_m = torch.zeros_like(T_m)
            C_list.append(C_m)

        if token_shuffle_perms is not None:
            if len(token_shuffle_perms) != len(T_list):
                raise ValueError("token_shuffle_perms length does not match modalities.")
            batch_size = int(T_list[0].shape[0]) if T_list else 0
            shuffled_T: List[torch.Tensor] = []
            shuffled_C: List[torch.Tensor] = []
            for local_idx, perm in enumerate(token_shuffle_perms):
                if perm is None:
                    shuffled_T.append(T_list[local_idx])
                    shuffled_C.append(C_list[local_idx])
                    continue
                perm_t = torch.as_tensor(
                    perm,
                    device=T_list[local_idx].device,
                    dtype=torch.long,
                ).reshape(-1)
                if int(perm_t.numel()) != batch_size:
                    raise ValueError("Each token shuffle permutation must match batch size.")
                shuffled_T.append(T_list[local_idx].index_select(0, perm_t))
                shuffled_C.append(C_list[local_idx].index_select(0, perm_t))
            T_list = shuffled_T
            C_list = shuffled_C

        present_avail = availability[:, list(actual_modality_indices)]
        fused_T, fused_T_update = self.time_stream_fusion(
            T_list,
            availability=present_avail,
            modality_indices=actual_modality_indices,
            return_update=True,
        )
        if self.use_change_path:
            C_stack = torch.stack(C_list, dim=1)
            K_syn = self.synergy_key_generator(C_stack, present_avail)
            fused_C = K_syn.reshape(
                K_syn.shape[0], K_syn.shape[1] * K_syn.shape[2], K_syn.shape[3]
            )
        else:
            fused_C = torch.zeros_like(fused_T)
        multi_valid = present_avail.sum(dim=1) >= 2

        fused_kpm = (
            (present_avail <= 0)
            .bool()
            .unsqueeze(-1)
            .expand(availability.shape[0], len(T_list), self.num_tokens)
            .reshape(availability.shape[0], len(T_list) * self.num_tokens)
        )

        R = self.common_readout(fused_T, key_padding_mask=fused_kpm)
        S = self.compute_synergy_tokens(
            fused_T_update,
            fused_C,
            R=R,
            key_padding_mask=fused_kpm,
            change_is_key=True,
            multi_valid=multi_valid,
        )
        T_parts = self._split_fused(fused_T, len(T_list))

        zero = torch.zeros_like(R)
        U_all = [zero.clone() for _ in range(self.n_modalities)]
        T_all = [zero.clone() for _ in range(self.n_modalities)]
        active_unique_parts: List[torch.Tensor] = []
        for local_i, mod_idx in enumerate(actual_modality_indices):
            avail_m = availability[:, int(mod_idx)].to(T_parts[local_i].dtype).view(-1, 1, 1)
            T_all[int(mod_idx)] = T_parts[local_i] * avail_m
            active_unique_parts.append(T_list[local_i] * avail_m)
        U_parts = self.unique_extractor(active_unique_parts, R, actual_modality_indices)
        for U_m, mod_idx in zip(U_parts, actual_modality_indices):
            avail_m = availability[:, int(mod_idx)].to(U_m.dtype).view(-1, 1, 1)
            U_all[int(mod_idx)] = U_m * avail_m

        C_all = [zero.clone() for _ in range(self.n_modalities)]
        for C_m, mod_idx in zip(C_list, actual_modality_indices):
            avail_m = availability[:, int(mod_idx)].to(C_m.dtype).view(-1, 1, 1)
            C_all[int(mod_idx)] = C_m * avail_m

        return {
            "R": R,
            "S": S,
            "U": U_all,
            "C": C_all,
            "T_shared": T_all,
            "fused_T": fused_T,
            "fused_T_update": fused_T_update,
            "S_value_T": fused_T_update,
            "fused_C": fused_C,
            "fused_key_padding_mask": fused_kpm,
            "availability": availability,
            "encoder_outputs": encoder_outputs,
            "h_state": h_state_by_mod,
            "state_valid": state_valid_by_mod,
        }

    def _extract_encoder_outputs(self, batch) -> Tuple[List[torch.Tensor], List[int]]:
        streams, indices, availability, input_masks = self._unpack_inputs(batch)
        self._analysis_cached_inputs = {
            "availability": availability,
            "input_masks": input_masks,
        }
        return list(streams), list(indices)

    def extract_components(
        self,
        encoder_outputs,
        actual_modality_indices,
        attn_mask=None,
    ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor], torch.Tensor, dict]:
        del attn_mask
        streams = list(encoder_outputs)
        cache = getattr(self, "_analysis_cached_inputs", {})
        availability = cache.get("availability")
        input_masks = cache.get("input_masks")
        if availability is None:
            availability = self._default_availability(streams, actual_modality_indices)
        if input_masks is None or len(input_masks) != len(streams):
            input_masks = [None] * len(streams)
        comps = self.compute_components(
            streams=streams,
            actual_modality_indices=list(actual_modality_indices),
            availability=availability,
            input_masks=input_masks,
            patch_mask_ratio=0.0,
        )
        private_tokens = [comps["U"][int(i)] for i in actual_modality_indices]
        return comps["R"], comps["S"], private_tokens, comps["fused_T"], {}

    def classify_from_components(
        self,
        R: torch.Tensor,
        S: torch.Tensor,
        U_list: List[torch.Tensor],
        actual_modality_indices: List[int],
    ) -> torch.Tensor:
        if not isinstance(self.head, ClassificationHead):
            raise RuntimeError("classify_from_components is only valid for classification.")
        zero = torch.zeros_like(R)
        U_all = [zero.clone() for _ in range(self.n_modalities)]
        for local_i, mod_idx in enumerate(actual_modality_indices):
            if local_i < len(U_list):
                U_all[int(mod_idx)] = U_list[local_i]
        return self.head({"R": R, "S": S, "U": U_all})

    def run_component_sufficiency(
        self,
        student_components: dict,
        teacher_components: dict,
        actual_modality_indices: Sequence[int],
        availability: torch.Tensor,
    ) -> Optional[Dict[str, list]]:
        if not self.use_component_sufficiency or self.suff_heads is None:
            return None
        R = student_components["R"]
        U_list = student_components["U"]
        teacher_states = teacher_components.get("h_state", {})
        teacher_valid = teacher_components.get("state_valid", {})

        preds: List[Optional[torch.Tensor]] = []
        targets: List[Optional[torch.Tensor]] = []
        masks: List[Optional[torch.Tensor]] = []
        for mod_idx in actual_modality_indices:
            mod_idx = int(mod_idx)
            tgt = teacher_states.get(mod_idx)
            valid = teacher_valid.get(mod_idx)
            if tgt is None or valid is None:
                preds.append(None)
                targets.append(None)
                masks.append(None)
                continue
            U_m = U_list[mod_idx]
            preds.append(
                self.suff_heads[str(mod_idx)](
                    R,
                    U_m,
                    n_patches=int(tgt.shape[1]),
                )
            )
            targets.append(tgt)
            masks.append(valid)

        return {
            "predicted": preds,
            "target": targets,
            "mask": masks,
            "availability": availability[:, list(actual_modality_indices)],
        }

    @staticmethod
    def _coerce_batch_vector(batch, keys, target_B: int, device=None) -> Optional[torch.Tensor]:
        def _try_value(value) -> Optional[torch.Tensor]:
            if value is None:
                return None
            try:
                ids = torch.as_tensor(value, device=device).reshape(-1)
            except (TypeError, ValueError):
                def _flatten(obj):
                    if isinstance(obj, (list, tuple)):
                        for item in obj:
                            yield from _flatten(item)
                    else:
                        yield obj

                flat = list(_flatten(value))
                if not flat:
                    return None
                mapping = {}
                encoded = []
                for item in flat:
                    key = str(item)
                    if key not in mapping:
                        mapping[key] = len(mapping)
                    encoded.append(mapping[key])
                ids = torch.tensor(encoded, device=device, dtype=torch.long).reshape(-1)
            if ids.numel() == target_B:
                return ids
            if ids.numel() > 0 and target_B % ids.numel() == 0:
                return ids.repeat_interleave(target_B // ids.numel())
            if ids.numel() > target_B:
                return ids[:target_B]
            return None

        if isinstance(batch, dict):
            for key in keys:
                out = _try_value(batch.get(key))
                if out is not None:
                    return out
            md = batch.get("metadata")
            if isinstance(md, dict):
                for key in keys:
                    out = _try_value(md.get(key))
                    if out is not None:
                        return out
        else:
            for key in keys:
                if hasattr(batch, key):
                    out = _try_value(getattr(batch, key))
                    if out is not None:
                        return out
            md = getattr(batch, "metadata", None)
            if isinstance(md, dict):
                for key in keys:
                    out = _try_value(md.get(key))
                    if out is not None:
                        return out
        return None

    @classmethod
    def _extract_session_ids(cls, batch, target_B: int, device=None) -> Optional[torch.Tensor]:
        return cls._coerce_batch_vector(
            batch,
            (
                "session_ids",
                "subject_ids",
                "subject_idx",
                "session_idx",
                "session_id",
                "subject_id",
                "record_id",
                "record_ids",
            ),
            target_B,
            device=device,
        )

    @staticmethod
    def _build_swap_indices(
        B: int,
        device,
        session_ids: Optional[torch.Tensor] = None,
        prefer_different_session: bool = True,
    ) -> torch.Tensor:
        if B < 2:
            return torch.arange(B, device=device)
        rnd = torch.randint(0, B - 1, (B,), device=device)
        self_idx = torch.arange(B, device=device)
        swap_idx = torch.where(rnd >= self_idx, rnd + 1, rnd)
        if (
            prefer_different_session
            and session_ids is not None
            and session_ids.numel() == B
        ):
            sess = session_ids.to(device=device).reshape(B)
            diff_session = sess.view(B, 1) != sess.view(1, B)
            weights = diff_session.float()
            has_candidate = weights.sum(dim=1) > 0
            if bool(has_candidate.any().item()):
                sampled = torch.multinomial(weights[has_candidate], 1).squeeze(1)
                swap_idx[has_candidate] = sampled
        return swap_idx

    def _make_z_F_swap(
        self,
        projections: dict,
        availability: torch.Tensor,
        session_ids: Optional[torch.Tensor] = None,
    ):
        del availability
        if not isinstance(self.head, PretrainProjectionHead):
            return None
        pooled = projections.get("_pooled", None)
        if pooled is None:
            return None
        r = pooled["R"]
        s = pooled["S"]
        u_list: List[torch.Tensor] = list(pooled["U_list"])
        B = r.shape[0]
        if B < 2:
            return None
        device = r.device
        swap_idx = self._build_swap_indices(
            B,
            device,
            session_ids=session_ids,
            prefer_different_session=self.mm_swap_different_session,
        )
        fused_swap = torch.cat([r, s[swap_idx]] + u_list, dim=-1)
        owner = torch.arange(B, device=device, dtype=torch.long)
        return self.head.project_fused(fused_swap), owner

    def forward(
        self,
        batch,
        patch_mask_ratio: float = 0.0,
        u_target_tokens: Optional[Dict] = None,
        return_suff_pred: bool = False,
        **_: object,
    ) -> dict:
        del u_target_tokens
        streams, actual_indices, availability, input_masks = self._unpack_inputs(batch)
        components = self.compute_components(
            streams=streams,
            actual_modality_indices=actual_indices,
            availability=availability,
            input_masks=input_masks,
            patch_mask_ratio=patch_mask_ratio,
        )
        if self.task_name == "classification":
            return {"logits": self.head(components), "components": components}

        projections = self.head(components)
        if self.use_mm_swap and components["availability"].shape[0] >= 2:
            session_ids = self._extract_session_ids(
                batch,
                int(components["availability"].shape[0]),
                device=components["availability"].device,
            )
            z_F_swap = self._make_z_F_swap(
                projections,
                components["availability"],
                session_ids=session_ids,
            )
            if z_F_swap is not None:
                projections["z_F_swap"] = z_F_swap[0]
                projections["z_F_swap_owner"] = z_F_swap[1]

        out = {
            "projections": projections,
            "components": components,
            "availability": components["availability"],
            "actual_modality_indices": actual_indices,
        }
        if return_suff_pred and self.use_component_sufficiency and self.suff_heads is not None:
            R = components["R"]
            U_list = components["U"]
            h_state = components.get("h_state", {})
            suff_pred = []
            for mod_idx in actual_indices:
                mod_idx = int(mod_idx)
                state = h_state.get(mod_idx)
                if state is None:
                    suff_pred.append(None)
                    continue
                suff_pred.append(
                    self.suff_heads[str(mod_idx)](
                        R,
                        U_list[mod_idx],
                        n_patches=int(state.shape[1]),
                    )
                )
            out["suff_predicted"] = suff_pred

        out.update(projections)
        out["z_common"] = projections["z_R"]
        out["z_synergy"] = projections["z_S"]
        out["z_private"] = projections.get("z_U", {})
        return out


Biosynergy = BioSynergy
BioSynergyV9 = BioSynergy
BiosynergyV9 = BioSynergy


def build_model(configs) -> BioSynergy:
    return BioSynergy(configs)
