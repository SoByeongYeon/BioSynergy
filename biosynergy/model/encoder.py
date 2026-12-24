"""PatchTST-Physio encoder used by the cleaned BioSynergy model.

The clear repository keeps only the final paper encoder:

    raw signal [B, C, T]
      -> non-overlapping patches [B, C, N, L]
      -> multi-kernel Avg/Max patch tokenizer [B, C, N, d]
      -> BERT-style patch masking for the local/change tap
      -> per-channel PatchTST transformer over the patch axis
      -> contextual/state tap [B, C, N, d]

Channel interaction is intentionally handled outside this encoder by the
BioSynergy component route.  This keeps the encoder PatchTST-style and leaves
cross-channel/cross-modality reasoning to the R/U/S decomposition modules.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _parse_kernel_sizes(kernels: Iterable[int]) -> Tuple[int, ...]:
    out = tuple(int(k) for k in kernels)
    if not out:
        raise ValueError("PatchTSTPhysioEncoder requires at least one kernel size")
    for k in out:
        if k <= 0 or k % 2 == 0:
            raise ValueError(
                "PatchTSTPhysioEncoder kernels must be positive odd integers; "
                f"got {out}"
            )
    return out


class PatchTSTEncoder(nn.Module):
    """Channel-independent PatchTST body with a replaceable patch tokenizer."""

    def __init__(
        self,
        modality: str,
        patch_len: int,
        d_model: int,
        n_layers: int = 3,
        n_heads: int = 8,
        ffn_mult: int = 2,
        max_patches: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.modality = str(modality)
        self.patch_len = int(patch_len)
        self.d_model = int(d_model)
        self.max_patches = int(max_patches)

        self.patch_embed = nn.Linear(self.patch_len, self.d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_patches, self.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, 1, self.d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=int(n_heads),
            dim_feedforward=int(ffn_mult) * self.d_model,
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=int(n_layers),
            enable_nested_tensor=False,
        )
        self.out_norm = nn.LayerNorm(self.d_model)
        self.input_dropout = nn.Dropout(float(dropout))

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"PatchTSTEncoder expects [B, C, T], got {tuple(x.shape)}"
            )
        B, C, T = x.shape
        N = T // self.patch_len
        if N < 1:
            raise ValueError(
                f"Signal length T={T} is shorter than patch_len={self.patch_len}"
            )
        return x[..., : N * self.patch_len].reshape(B, C, N, self.patch_len)

    def _build_seq_valid(
        self,
        input_mask: Optional[torch.Tensor],
        B: int,
        C: int,
        N: int,
        device: torch.device,
    ) -> torch.Tensor:
        if input_mask is None:
            return torch.ones(B, C, N, dtype=torch.bool, device=device)
        m = input_mask
        if m.dim() == 1:
            m = m.unsqueeze(0)
        T_full = N * self.patch_len
        m = m[..., :T_full].reshape(B, N, self.patch_len)
        patch_valid = (m > 0.5).all(dim=-1)
        return patch_valid.unsqueeze(1).expand(B, C, N).to(device)

    def _sample_mask(
        self,
        seq_valid: torch.Tensor,
        patch_mask_ratio: float,
    ) -> torch.Tensor:
        if (not self.training) or patch_mask_ratio <= 0.0:
            return torch.zeros_like(seq_valid, dtype=torch.bool)
        B, C, N = seq_valid.shape
        any_valid = seq_valid.any(dim=1)
        rand = torch.rand(B, N, device=seq_valid.device)
        rand = torch.where(any_valid, rand, torch.full_like(rand, 2.0))
        bn_mask = rand < float(patch_mask_ratio)
        return bn_mask.unsqueeze(1).expand(B, C, N) & seq_valid

    def _embed_patches(self, patches: torch.Tensor) -> torch.Tensor:
        return self.patch_embed(patches)

    @torch.no_grad()
    def stem_only(
        self,
        x: torch.Tensor,
        input_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del input_mask
        patches = self._patchify(x)
        _, _, N, _ = patches.shape
        if N > self.max_patches:
            raise ValueError(
                f"N={N} exceeds max_patches={self.max_patches}; "
                "increase max_patches in the config."
            )
        return self._embed_patches(patches)

    def forward(
        self,
        x: torch.Tensor,
        input_mask: Optional[torch.Tensor] = None,
        patch_mask_ratio: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        patches = self._patchify(x)
        B, C, N, _ = patches.shape
        if N > self.max_patches:
            raise ValueError(
                f"N={N} exceeds max_patches={self.max_patches}; "
                "increase max_patches in the config."
            )

        z0 = self._embed_patches(patches)
        seq_valid = self._build_seq_valid(input_mask, B, C, N, z0.device)
        mask_bool = self._sample_mask(seq_valid, patch_mask_ratio)
        dyn_valid = seq_valid & (~mask_bool)

        if mask_bool.any():
            mask_token = self.mask_token.to(dtype=z0.dtype).expand(B, C, N, self.d_model)
            z_local = torch.where(mask_bool.unsqueeze(-1), mask_token, z0)
        else:
            z_local = z0

        pos = self.pos_embed[:, :N, :].unsqueeze(1).expand(B, C, -1, -1)
        z_input = self.input_dropout(z_local + pos)

        z_flat = z_input.reshape(B * C, N, self.d_model)
        kpm = (~seq_valid).reshape(B * C, N)
        if kpm.any():
            if kpm.all(dim=1).any():
                kpm = kpm.clone()
                kpm[kpm.all(dim=1), 0] = False
            z_ctx_flat = self.transformer(z_flat, src_key_padding_mask=kpm)
        else:
            z_ctx_flat = self.transformer(z_flat)
        z_ctx = self.out_norm(z_ctx_flat.reshape(B, C, N, self.d_model))

        return {
            "local": z_local,
            "ctx": z_ctx,
            "seq_valid": seq_valid,
            "dyn_valid": dyn_valid,
        }


class PatchTSTPhysioEncoder(PatchTSTEncoder):
    """PatchTST body with the final multi-kernel Avg/Max physiology tokenizer."""

    def __init__(
        self,
        modality: str,
        patch_len: int,
        d_model: int,
        n_layers: int = 3,
        n_heads: int = 8,
        ffn_mult: int = 2,
        max_patches: int = 64,
        dropout: float = 0.1,
        kernels: Iterable[int] = (3, 7, 15),
        inner_dim: int = 8,
        pool_width: Optional[int] = None,
    ):
        super().__init__(
            modality=modality,
            patch_len=patch_len,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            ffn_mult=ffn_mult,
            max_patches=max_patches,
            dropout=dropout,
        )
        self.physio_kernels = _parse_kernel_sizes(kernels)
        self.physio_inner_dim = int(inner_dim)
        if self.physio_inner_dim <= 0:
            raise ValueError(
                f"PatchTSTPhysioEncoder inner_dim must be positive, got {inner_dim}"
            )
        self.physio_pool_width = (
            self.d_model if pool_width is None else int(pool_width)
        )
        if self.physio_pool_width <= 0:
            raise ValueError(
                "PatchTSTPhysioEncoder pool_width must be positive, "
                f"got {pool_width}"
            )
        self.physio_branches = nn.ModuleList(
            [
                nn.Conv1d(1, self.physio_inner_dim, kernel_size=k, padding=k // 2)
                for k in self.physio_kernels
            ]
        )
        self.physio_fuse = nn.Conv1d(
            len(self.physio_kernels) * self.physio_inner_dim,
            self.physio_pool_width,
            kernel_size=1,
        )
        self.physio_pool_proj = nn.Linear(
            2 * self.physio_pool_width,
            self.d_model,
        )
        self.physio_norm = nn.LayerNorm(self.d_model)

    def _embed_patches(self, patches: torch.Tensor) -> torch.Tensor:
        B, C, N, L = patches.shape
        flat = patches.reshape(B * C * N, 1, L)
        multi_scale = torch.cat(
            [branch(flat) for branch in self.physio_branches],
            dim=1,
        )
        h = F.gelu(self.physio_fuse(multi_scale))
        z_avg = F.adaptive_avg_pool1d(h, 1).squeeze(-1)
        z_max = F.adaptive_max_pool1d(h, 1).squeeze(-1)
        z = self.physio_pool_proj(torch.cat([z_avg, z_max], dim=-1))
        return self.physio_norm(z).reshape(B, C, N, self.d_model)
