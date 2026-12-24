"""Core layers for the cleaned BioSynergy model."""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn

from biosynergy.model.layers.attention_layers import FullAttention


class ResidualSelfAttentionBlock(nn.Module):
    """Pre-norm self-attention block that can expose its residual-free update."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.attn_ln = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_update: bool = False,
    ):
        x0 = x
        h = self.attn_ln(x)
        y, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + y
        out = x + self.ffn(self.ffn_ln(x))
        if return_update:
            return out, out - x0
        return out


class ChannelRelationBlock(nn.Module):
    """Self-attention across channels at each patch position."""

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.block = ResidualSelfAttentionBlock(d_model, num_heads, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, N, d = x.shape
        h = x.permute(0, 2, 1, 3).reshape(B * N, C, d)
        h = self.block(h)
        return h.reshape(B, N, C, d).permute(0, 2, 1, 3)


class ChannelPooling(nn.Module):
    """Weighted channel pooling with an optional per-channel validity mask."""

    def __init__(self, d_model: int, pooling_type: str = "weighted_mean"):
        super().__init__()
        self.pooling_type = str(pooling_type)
        self.norm = nn.LayerNorm(d_model)
        self.score = nn.Linear(d_model, 1, bias=False)
        self.mix = nn.Conv2d(2, 1, kernel_size=1)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.pooling_type == "conv_mix":
            mu = x.mean(dim=1, keepdim=True)
            std = torch.log1p(x.std(dim=1, keepdim=True, unbiased=False))
            return self.mix(torch.cat([mu, std], dim=1)).squeeze(1)

        score = self.score(self.norm(x)).squeeze(-1)
        if valid_mask is not None:
            neg_inf = torch.finfo(score.dtype).min
            score = torch.where(valid_mask, score, torch.full_like(score, neg_inf))
            no_valid = ~valid_mask.any(dim=1, keepdim=True)
            score = torch.where(
                no_valid.expand_as(score),
                torch.zeros_like(score),
                score,
            )
        alpha = torch.softmax(score, dim=1)
        return (alpha.unsqueeze(-1) * x).sum(dim=1)


class MultiScaleTemporalAdapter(nn.Module):
    """Light state-path temporal adapter with zero-initialized residual scales."""

    def __init__(
        self,
        d_model: int,
        scale_kernel_sizes: Sequence[int] = (3, 5, 7),
    ):
        super().__init__()
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(d_model, d_model, kernel_size=int(k), padding=int(k) // 2)
                for k in scale_kernel_sizes
            ]
        )
        self.gamma = nn.Parameter(torch.zeros(len(self.convs), 1, d_model, 1))
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.transpose(1, 2)
        y = torch.zeros_like(h)
        for i, conv in enumerate(self.convs):
            y = y + self.gamma[i] * conv(h)
        return self.norm((h + y).transpose(1, 2))


class AttentionReadout(nn.Module):
    """Learned query-token readout over a patch sequence."""

    def __init__(
        self,
        d_model: int,
        num_tokens: int,
        num_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.query = nn.Parameter(torch.randn(num_tokens, d_model) * 0.02)
        self.norm = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        h = self.norm(x)
        z, a = self.attn(
            q,
            h,
            h,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        return z, a


class MaskAwareFixedMultiScaleDynamics(nn.Module):
    """Fixed inter-patch differences with mask-aware valid-pair handling."""

    def __init__(
        self,
        d_model: int,
        scales: Iterable[int] = (1, 2, 4, 6),
        zero_all_invalid_after_proj: bool = True,
    ):
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        self.proj = nn.Linear(len(self.scales) * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.zero_all_invalid_after_proj = bool(zero_all_invalid_after_proj)

    def forward(
        self,
        x: torch.Tensor,
        dyn_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, _ = x.shape
        if dyn_valid is None:
            dyn_valid = torch.ones(B, N, dtype=torch.bool, device=x.device)

        deltas: List[torch.Tensor] = []
        per_scale_valid: List[torch.Tensor] = []
        for s in self.scales:
            if s >= N:
                d = torch.zeros_like(x)
                v = torch.zeros(B, N, dtype=torch.bool, device=x.device)
            else:
                diff = x[:, s:, :] - x[:, :-s, :]
                valid = dyn_valid[:, s:] & dyn_valid[:, :-s]
                front_d = torch.zeros(B, s, x.shape[-1], device=x.device, dtype=x.dtype)
                front_v = torch.zeros(B, s, dtype=torch.bool, device=x.device)
                d = torch.cat([front_d, diff * valid.unsqueeze(-1).to(diff.dtype)], dim=1)
                v = torch.cat([front_v, valid], dim=1)
            deltas.append(d)
            per_scale_valid.append(v)

        D = self.norm(self.proj(torch.cat(deltas, dim=-1)))
        if self.zero_all_invalid_after_proj:
            any_valid = torch.stack(per_scale_valid, dim=0).any(dim=0)
            D = D * any_valid.unsqueeze(-1).to(D.dtype)
        return D


class StreamFusion(nn.Module):
    """Residual self-attention over concatenated modality-token streams."""

    def __init__(
        self,
        d_model: int,
        n_modalities: int,
        num_heads: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.mod_embed = nn.Parameter(torch.randn(n_modalities, 1, d_model) * 0.02)
        self.block = ResidualSelfAttentionBlock(d_model, num_heads, dropout)

    def forward(
        self,
        streams: Sequence[torch.Tensor],
        availability: Optional[torch.Tensor] = None,
        modality_indices: Optional[Sequence[int]] = None,
        return_update: bool = False,
    ):
        if modality_indices is None:
            modality_indices = list(range(len(streams)))
        pieces = [
            z + self.mod_embed[int(mod_idx)].unsqueeze(0)
            for z, mod_idx in zip(streams, modality_indices)
        ]
        x = torch.cat(pieces, dim=1)

        mask = None
        if availability is not None:
            B = x.shape[0]
            L = streams[0].shape[1]
            mask = (availability <= 0).bool().unsqueeze(-1).expand(B, len(streams), L)
            mask = mask.reshape(B, len(streams) * L)

        if return_update:
            out, update = self.block(x, key_padding_mask=mask, return_update=True)
        else:
            out = self.block(x, key_padding_mask=mask)
            update = None

        if mask is not None:
            out = out.masked_fill(mask.unsqueeze(-1), 0.0)
            if update is not None:
                update = update.masked_fill(mask.unsqueeze(-1), 0.0)
        if return_update:
            return out, update
        return out


class ModalityPairProductDiffSynergyKeyGenerator(nn.Module):
    """Final ML-PPDSK key generator for S.

    Change tokens are first pooled to modality summaries.  Every valid
    modality pair contributes directed product-plus-signed-difference edges,
    and the aggregated modality relation is injected back into token slots.
    The output shape is [B, M, K, d], aligned with the state-value slots used
    by the C2S readout.
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = float(eps)
        self.ln_in = nn.LayerNorm(d_model)
        self.W_p = nn.Linear(d_model, d_model, bias=False)
        self.W_E = nn.Linear(2 * d_model, d_model, bias=False)
        self.W_K = nn.Linear(d_model, d_model, bias=False)
        self.norm_edge = nn.LayerNorm(d_model, elementwise_affine=False)
        self.norm_key = nn.LayerNorm(d_model, elementwise_affine=False)

    def forward(
        self,
        change_tokens: torch.Tensor,
        availability: torch.Tensor,
    ) -> torch.Tensor:
        if change_tokens.dim() != 4:
            raise ValueError(
                "ModalityPairProductDiffSynergyKeyGenerator expects "
                f"change_tokens [B, M, K, d], got shape={tuple(change_tokens.shape)}"
            )
        B, M, K, d = change_tokens.shape
        avail = availability.to(change_tokens.dtype)
        avail_e = avail.view(B, M, 1, 1)

        u = self.W_p(self.ln_in(change_tokens)) * avail_e
        u_bar = u.mean(dim=2)

        agg = change_tokens.new_zeros(B, M, d)
        degree = change_tokens.new_zeros(B, M)
        for i in range(M):
            for j in range(i + 1, M):
                alpha = avail[:, i] * avail[:, j]
                alpha_e = alpha.view(B, 1)
                prod = u_bar[:, i] * u_bar[:, j]

                edge_i = torch.cat([prod, u_bar[:, i] - u_bar[:, j]], dim=-1)
                edge_j = torch.cat([prod, u_bar[:, j] - u_bar[:, i]], dim=-1)
                edge_i = self.norm_edge(self.W_E(edge_i)) * alpha_e
                edge_j = self.norm_edge(self.W_E(edge_j)) * alpha_e

                agg[:, i] = agg[:, i] + edge_i
                agg[:, j] = agg[:, j] + edge_j
                degree[:, i] = degree[:, i] + alpha
                degree[:, j] = degree[:, j] + alpha

        denom = torch.sqrt(torch.clamp(degree, min=1.0)) + self.eps
        relation = agg / denom.unsqueeze(-1)
        z = u * relation.unsqueeze(2)
        return self.norm_key(self.W_K(z)) * avail_e


class CommonReadout(nn.Module):
    """Read common R tokens from the residualized fused state stream."""

    def __init__(self, d_model: int, num_tokens: int, num_heads: int, dropout: float):
        super().__init__()
        self.query = nn.Parameter(torch.empty(num_tokens, d_model))
        nn.init.xavier_uniform_(self.query)
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.attn = FullAttention(d_model, num_heads, dropout)
        self.ffn_ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self,
        fused_state: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = fused_state.shape[0]
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        kv = self.ln_kv(fused_state)
        out, _ = self.attn(self.ln_q(q), kv, kv, attn_mask=key_padding_mask)
        r = q + out
        return r + self.ffn(self.ffn_ln(r))


class UniqueResidualExtractor(nn.Module):
    """Compute U_m as a modality-local residual after subtracting projected R."""

    def __init__(
        self,
        d_model: int,
        n_modalities: int,
        num_heads: int,
        num_layers: int = 1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.n_modalities = int(n_modalities)
        self.back = nn.ModuleList(
            [nn.Linear(d_model, d_model, bias=False) for _ in range(self.n_modalities)]
        )
        for lin in self.back:
            nn.init.xavier_uniform_(lin.weight, gain=0.1)
        self.refine = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        ResidualSelfAttentionBlock(d_model, num_heads, dropout)
                        for _ in range(num_layers)
                    ]
                )
                for _ in range(self.n_modalities)
            ]
        )
        self.ln_out = nn.LayerNorm(d_model)

    def forward(
        self,
        time_tokens_per_mod: Sequence[torch.Tensor],
        common_tokens: torch.Tensor,
        modality_indices: Sequence[int],
    ) -> List[torch.Tensor]:
        R_sg = common_tokens.detach()
        outs: List[torch.Tensor] = []
        for T_m, mod_idx in zip(time_tokens_per_mod, modality_indices):
            mod_idx = int(mod_idx)
            h = T_m - self.back[mod_idx](R_sg)
            for layer in self.refine[mod_idx]:
                h = layer(h)
            outs.append(self.ln_out(h))
        return outs


class SynergyC2SReadout(nn.Module):
    """Change-key/state-value readout for the S component."""

    def __init__(
        self,
        d_model: int,
        num_tokens: int,
        num_heads: int,
        dropout: float,
    ):
        super().__init__()
        self.query = nn.Parameter(torch.empty(num_tokens, d_model))
        nn.init.xavier_uniform_(self.query)
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_t = nn.LayerNorm(d_model)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.attn = FullAttention(d_model, num_heads, dropout)
        self.ffn_ln = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )

    def forward(
        self,
        fused_state: torch.Tensor,
        synergy_key: torch.Tensor,
        R: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
        change_is_key: bool = True,
    ) -> torch.Tensor:
        del R, change_is_key
        B = fused_state.shape[0]
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        v = self.W_V(self.ln_t(fused_state))
        out, _ = self.attn(self.ln_q(q), synergy_key, v, attn_mask=key_padding_mask)
        s = q + out
        return s + self.ffn(self.ffn_ln(s))


class StateSufficiencyDecoder(nn.Module):
    """Train-only decoder predicting state sequence from [R, U_m]."""

    def __init__(
        self,
        d_model: int,
        max_patches: int = 512,
        n_layers: int = 1,
        n_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.max_patches = int(max_patches)
        self.summary_proj = nn.Sequential(
            nn.Linear(2 * self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.pos_embed = nn.Parameter(torch.zeros(1, self.max_patches, self.d_model))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.q_norm = nn.LayerNorm(self.d_model)
        self.ctx_norm = nn.LayerNorm(self.d_model)
        self.cross_attn = nn.MultiheadAttention(
            self.d_model,
            int(n_heads),
            dropout=float(dropout),
            batch_first=True,
        )
        self.ffn_ln = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, 2 * self.d_model),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(2 * self.d_model, self.d_model),
        )
        if n_layers > 0:
            layer = nn.TransformerEncoderLayer(
                d_model=self.d_model,
                nhead=int(n_heads),
                dim_feedforward=2 * self.d_model,
                dropout=float(dropout),
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.refine = nn.TransformerEncoder(
                layer,
                num_layers=int(n_layers),
                enable_nested_tensor=False,
            )
        else:
            self.refine = nn.Identity()
        self.out_norm = nn.LayerNorm(self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)

    def forward(
        self,
        R: torch.Tensor,
        U_m: torch.Tensor,
        n_patches: int,
    ) -> torch.Tensor:
        if n_patches > self.max_patches:
            raise ValueError(
                f"n_patches={n_patches} exceeds max_patches={self.max_patches}"
            )
        summary = self.summary_proj(
            torch.cat([R.mean(dim=1), U_m.mean(dim=1)], dim=-1)
        )
        q = summary.unsqueeze(1) + self.pos_embed[:, :n_patches, :]
        ctx = torch.cat([R, U_m], dim=1)
        out, _ = self.cross_attn(
            self.q_norm(q),
            self.ctx_norm(ctx),
            self.ctx_norm(ctx),
            need_weights=False,
        )
        h = q + out
        h = h + self.ffn(self.ffn_ln(h))
        h = self.refine(h)
        return self.out_proj(self.out_norm(h))


class ClassificationHead(nn.Module):
    """Final LP/FT heads over pooled [R, S, U_1, ..., U_M] vectors."""

    def __init__(
        self,
        d_model: int,
        n_modalities: int,
        num_classes: int,
        dropout: float,
        variant: str = "current",
        hidden_dim: int = 256,
    ):
        super().__init__()
        value = str(variant or "current").strip().lower().replace("-", "_")
        aliases = {
            "linear": "current",
            "linear_probe": "current",
            "concat_linear": "current",
            "mlp": "concat_mlp",
            "fused_mlp": "concat_mlp",
        }
        value = aliases.get(value, value)
        if value not in {"current", "concat_mlp"}:
            raise ValueError(
                "Final BioSynergy downstream heads are 'current' (LP) and "
                f"'concat_mlp' (FT); got variant={variant!r}."
            )
        self.variant = value
        self.d_model = int(d_model)
        self.n_modalities = int(n_modalities)
        self.num_classes = int(num_classes)
        self.n_components = 2 + self.n_modalities
        self.hidden_dim = int(hidden_dim) if int(hidden_dim or 0) > 0 else self.d_model
        self.dropout = float(dropout)
        in_dim = self.n_components * self.d_model
        self.norm = nn.LayerNorm(in_dim)
        if self.variant == "current":
            self.fc = nn.Linear(in_dim, self.num_classes)
        else:
            self.concat_mlp_head = nn.Sequential(
                nn.Linear(in_dim, self.hidden_dim, bias=True),
                nn.GELU(),
                nn.Dropout(self.dropout),
                nn.Linear(self.hidden_dim, self.num_classes, bias=True),
            )

    def _component_vectors(self, components: dict) -> list[torch.Tensor]:
        r_vec = components["R"].mean(dim=1)
        s_vec = components["S"].mean(dim=1)
        u_list = list(components.get("U", []))
        vecs: list[torch.Tensor] = [r_vec, s_vec]
        for m in range(self.n_modalities):
            if m < len(u_list):
                vecs.append(u_list[m].mean(dim=1))
            else:
                vecs.append(torch.zeros_like(r_vec))
        return vecs

    def forward(self, components: dict) -> torch.Tensor:
        vecs = self._component_vectors(components)
        if self.variant == "concat_mlp":
            availability = components.get("availability")
            ref = vecs[0]
            if availability is None:
                availability = ref.new_ones(ref.shape[0], self.n_modalities)
                availability[:, len(components.get("U", [])):] = 0
            else:
                availability = availability[:, : self.n_modalities].to(ref)
            component_mask = torch.ones(
                ref.shape[0], self.n_components, dtype=torch.bool, device=ref.device,
            )
            component_mask[:, 1] = availability.sum(dim=1) >= 2
            component_mask[:, 2:] = availability > 0
            stacked = torch.stack(vecs, dim=1).masked_fill(
                ~component_mask.unsqueeze(-1), 0.0
            )
            fused = stacked.flatten(1)
            return self.concat_mlp_head(self.norm(fused))
        return self.fc(self.norm(torch.cat(vecs, dim=-1)))
