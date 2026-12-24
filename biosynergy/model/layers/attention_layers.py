"""Attention layers used by the cleaned BioSynergy route."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def _normalize_attn_mask(attn_mask: Optional[torch.Tensor], scores: torch.Tensor) -> Optional[torch.Tensor]:
    if attn_mask is None:
        return None
    attn_mask = attn_mask.to(dtype=torch.bool, device=scores.device)
    if attn_mask.dim() == scores.dim():
        return attn_mask
    if attn_mask.dim() == 2:
        if scores.dim() == 4:
            return attn_mask.unsqueeze(1).unsqueeze(1)
        if scores.dim() == 3:
            return attn_mask.unsqueeze(1)
    if attn_mask.dim() == 3 and attn_mask.shape[1] == 1:
        if scores.dim() == 4:
            return attn_mask.unsqueeze(2)
        if scores.dim() == 3:
            return attn_mask
    return attn_mask


class FullAttention(nn.Module):
    """Pre-normalized multi-head attention returning output and weights."""

    def __init__(
        self,
        d_model: int,
        num_heads: int = 1,
        attn_dropout: float = 0.0,
        qkv_bias: bool = False,
    ):
        super().__init__()
        if int(d_model) % int(num_heads) != 0:
            raise ValueError("d_model must be divisible by num_heads.")
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = self.head_dim ** -0.5
        self.attn_dropout = nn.Dropout(attn_dropout)
        self.W_Q = nn.Linear(self.d_model, self.d_model, bias=qkv_bias)
        self.W_K = nn.Linear(self.d_model, self.d_model, bias=qkv_bias)
        self.W_V = nn.Linear(self.d_model, self.d_model, bias=qkv_bias)
        self.W_out = nn.Linear(self.d_model, self.d_model, bias=qkv_bias)
        self.ln_q = nn.LayerNorm(self.d_model)
        self.ln_k = nn.LayerNorm(self.d_model)
        self.ln_v = nn.LayerNorm(self.d_model)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, q_tokens, _ = query.shape
        _, k_tokens, _ = key.shape
        _, v_tokens, _ = value.shape
        if k_tokens != v_tokens:
            raise ValueError("key and value must have the same token count.")

        q = self.W_Q(self.ln_q(query))
        k = self.W_K(self.ln_k(key))
        v = self.W_V(self.ln_v(value))

        q = q.view(B, q_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, k_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, v_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        mask = _normalize_attn_mask(attn_mask, scores)
        if mask is not None:
            scores = scores.masked_fill(mask, torch.finfo(scores.dtype).min)
        attn = self.attn_dropout(torch.softmax(scores, dim=-1))
        out = torch.matmul(attn, v)
        out = out.transpose(1, 2).contiguous().view(B, q_tokens, self.d_model)
        return self.W_out(out), attn
