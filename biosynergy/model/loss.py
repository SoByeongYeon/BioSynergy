"""Pretraining losses for the cleaned BioSynergy model.

The clear repository keeps one paper route:

    L = lambda_MM L_MM + lambda_R L_R + lambda_U L_U + lambda_suff L_suff

L_MM is teacher/student InfoNCE on the fused component tuple with optional
S-swapped teacher negatives. L_R aligns modality state projections to the
shared component with a BYOL-style cosine loss. L_U keeps each U_m
modality-private by contrasting it only against different-modality blocks.
L_suff reconstructs each modality state from the remaining components.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPProjection(nn.Module):
    """Small projection head used during SSL pretraining."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: Optional[int] = None,
        dropout: float = 0.1,
    ):
        super().__init__()
        hidden_dim = int(hidden_dim or max(in_dim, out_dim))
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(x), dim=-1)


class PretrainProjectionHead(nn.Module):
    """Project R/S/U/state blocks into the SSL contrastive space."""

    def __init__(
        self,
        d_model: int,
        n_modalities: int,
        proj_dim: int = 128,
        hidden_dim: Optional[int] = None,
        num_tokens: Optional[int] = None,
        token_reduce: str = "mean",
        dropout: float = 0.1,
    ):
        super().__init__()
        token_reduce = str(token_reduce).strip().lower()
        if token_reduce not in {"mean", "flatten"}:
            raise ValueError(f"unknown token_reduce mode: {token_reduce!r}")
        self.n_modalities = int(n_modalities)
        self.token_reduce = token_reduce
        self.num_tokens = int(num_tokens) if num_tokens is not None else None

        base_in = int(d_model)
        if self.token_reduce == "flatten":
            if self.num_tokens is None:
                raise ValueError("num_tokens is required when token_reduce='flatten'")
            base_in *= self.num_tokens

        self.r_head = MLPProjection(base_in, proj_dim, hidden_dim, dropout)
        self.s_head = MLPProjection(base_in, proj_dim, hidden_dim, dropout)
        self.u_head = MLPProjection(base_in, proj_dim, hidden_dim, dropout)
        self.a_head = MLPProjection(base_in, proj_dim, hidden_dim, dropout)
        self.block_head = MLPProjection(2 * base_in, proj_dim, hidden_dim, dropout)
        self.f_head = MLPProjection((2 + self.n_modalities) * base_in, proj_dim, hidden_dim, dropout)

    def _reduce(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            return x
        if self.token_reduce == "mean":
            return x.mean(dim=1)
        return x.flatten(start_dim=1)

    def project_fused(self, fused_vec: torch.Tensor) -> torch.Tensor:
        """Project a manually assembled [R, S, U_1, ..., U_M] vector."""
        return self.f_head(fused_vec)

    def forward(self, components: dict) -> dict:
        r = self._reduce(components["R"])
        s = self._reduce(components["S"])
        u_vecs = [self._reduce(u) for u in components["U"]]
        t_vecs = [self._reduce(t) for t in components["T_shared"]]

        z_u = [self.u_head(u) for u in u_vecs]
        z_a = [self.a_head(t) for t in t_vecs]
        z_block = [self.block_head(torch.cat([r.detach(), u], dim=-1)) for u in u_vecs]
        z_f = self.f_head(torch.cat([r, s] + u_vecs, dim=-1))

        return {
            "z_R": self.r_head(r),
            "z_S": self.s_head(s),
            "z_U": {m: z_u[m] for m in range(self.n_modalities)},
            "z_A": {m: z_a[m] for m in range(self.n_modalities)},
            "z_block": {m: z_block[m] for m in range(self.n_modalities)},
            "z_U_list": z_u,
            "z_A_list": z_a,
            "z_block_list": z_block,
            "z_F": z_f,
            "_pooled": {"R": r, "S": s, "U_list": u_vecs},
        }


def _infonce_from_logits(
    logits: torch.Tensor,
    pos_mask: torch.Tensor,
    denom_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    neg_inf = torch.finfo(logits.dtype).min
    masked = logits if denom_mask is None else logits.masked_fill(~denom_mask, neg_inf)
    log_denom = torch.logsumexp(masked, dim=1, keepdim=True)
    pos_logits = logits.masked_fill(~pos_mask, neg_inf)
    pos_term = torch.logsumexp(pos_logits, dim=1, keepdim=True)
    loss_per_row = -(pos_term - log_denom).squeeze(1)
    valid = pos_mask.any(dim=1) & loss_per_row.isfinite()
    if valid.sum() == 0:
        return torch.zeros((), device=logits.device, dtype=logits.dtype)
    return loss_per_row[valid].mean()


class BioSynergyV9Loss(nn.Module):
    """Final BioSynergy SSL objective."""

    def __init__(
        self,
        n_modalities: int,
        temperature_mm: float = 0.1,
        temperature_r: float = 0.1,
        temperature_u: float = 0.1,
        lambda_mm: float = 1.0,
        lambda_r: float = 0.5,
        lambda_u: float = 0.1,
        lambda_suff: float = 0.0,
        ignore_same_session_negatives: bool = True,
        use_mm_swap: bool = True,
        u_loss_mode: str = "self_positive_cross_modal",
        temporal_pos_radius: int = 0,
        temporal_contrast_mode: str = "neutral",
        swap_negatives_per_anchor: int = 0,
        keep_same_window_cross_modality_negatives: bool = True,
        mm_contrast_direction: str = "student_query_teacher_keys",
        force_diagonal_swap_negative: bool = True,
        mm_anchor_s_swap_only: bool = False,
        r_loss_mode: str = "byol",
        **unused,
    ):
        super().__init__()
        if unused:
            keys = ", ".join(sorted(unused.keys()))
            raise TypeError(f"unsupported biosynergy loss options: {keys}")

        u_loss_mode = str(u_loss_mode or "").strip().lower().replace("-", "_")
        u_aliases = {
            "cross_modal": "self_positive_cross_modal",
            "crossmodal": "self_positive_cross_modal",
            "self_positive_cross_modal_infonce": "self_positive_cross_modal",
            "u_self_positive": "self_positive_cross_modal",
        }
        u_loss_mode = u_aliases.get(u_loss_mode, u_loss_mode)
        if u_loss_mode != "self_positive_cross_modal":
            raise ValueError("biosynergy keeps only u_loss_mode='self_positive_cross_modal'.")

        r_loss_mode = str(r_loss_mode or "").strip().lower().replace("-", "_")
        if r_loss_mode != "byol":
            raise ValueError("biosynergy keeps only r_loss_mode='byol'.")

        direction = str(mm_contrast_direction).strip().lower().replace("-", "_")
        aliases = {"student_to_teacher": "student_query_teacher_keys", "s2t": "student_query_teacher_keys"}
        direction = aliases.get(direction, direction)
        if direction != "student_query_teacher_keys":
            raise ValueError("biosynergy keeps only student-query teacher-key L_MM.")

        temporal_mode = str(temporal_contrast_mode or "neutral").strip().lower().replace("-", "_")
        temporal_mode = {
            "exclude": "neutral",
            "neutral_band": "neutral",
            "tsc_neutral": "neutral",
            "pos": "positive",
            "multi_positive": "positive",
        }.get(temporal_mode, temporal_mode)
        if temporal_mode not in {"neutral", "positive"}:
            raise ValueError("temporal_contrast_mode must be 'neutral' or 'positive'.")
        if mm_anchor_s_swap_only:
            raise ValueError("biosynergy keeps the paper default batch-pool S-swap path.")

        self.n_modalities = int(n_modalities)
        self.tau_mm = float(temperature_mm)
        self.tau_r = float(temperature_r)
        self.tau_u = float(temperature_u)
        self.lambda_mm = float(lambda_mm)
        self.lambda_r = float(lambda_r)
        self.lambda_u = float(lambda_u)
        self.lambda_suff = float(lambda_suff)
        self.ignore_same_session_negatives = bool(ignore_same_session_negatives)
        self.use_mm_swap = bool(use_mm_swap)
        self.temporal_pos_radius = int(temporal_pos_radius)
        self.temporal_contrast_mode = temporal_mode
        self.swap_negatives_per_anchor = int(swap_negatives_per_anchor)
        self.keep_same_window_cross_modality_negatives = bool(keep_same_window_cross_modality_negatives)
        self.force_diagonal_swap_negative = bool(force_diagonal_swap_negative)
        self._last_lmm_diag: Dict[str, torch.Tensor] = {}

    @staticmethod
    def _zero_like(ref: torch.Tensor) -> torch.Tensor:
        return torch.zeros((), device=ref.device, dtype=torch.float32)

    def _same_session_matrix(
        self,
        session_ids: Optional[torch.Tensor],
        B: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if (not self.ignore_same_session_negatives) or session_ids is None:
            return None
        sess = session_ids.view(-1, 1)
        eye = torch.eye(B, dtype=torch.bool, device=device)
        return (sess == sess.view(1, -1)) & (~eye)

    @staticmethod
    def _batch_feature_std(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if x is None or not torch.is_tensor(x) or x.dim() != 2:
            return None
        if x.shape[0] <= 1:
            return torch.zeros((), device=x.device, dtype=torch.float32)
        return x.detach().float().std(dim=0, unbiased=False).mean()

    @staticmethod
    def _offdiag_cosine_mean(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if x is None or not torch.is_tensor(x) or x.dim() != 2:
            return None
        x = F.normalize(x.detach().float(), p=2, dim=-1)
        B = x.shape[0]
        if B <= 1:
            return torch.zeros((), device=x.device, dtype=torch.float32)
        sim = x @ x.t()
        return (sim.sum() - sim.diag().sum()) / float(B * (B - 1))

    def _representation_diagnostics(
        self,
        feats_teacher: Dict[str, object],
        feats_student: Dict[str, object],
    ) -> Dict[str, torch.Tensor]:
        diag: Dict[str, torch.Tensor] = {}
        for prefix, feats in (("t", feats_teacher), ("s", feats_student)):
            for key, name in (("z_F", "zF"), ("z_S", "S")):
                value = feats.get(key, None)
                std = self._batch_feature_std(value)
                offdiag = self._offdiag_cosine_mean(value)
                if std is not None:
                    diag[f"dbg_{name}_{prefix}_std"] = std
                if offdiag is not None:
                    diag[f"dbg_{name}_{prefix}_offdiag"] = offdiag
        return diag

    def _ordinary_masks(
        self,
        B: int,
        device: torch.device,
        session_ids: Optional[torch.Tensor],
        time_indices: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        pos_mask = torch.eye(B, dtype=torch.bool, device=device)
        denom_mask = torch.ones(B, B, dtype=torch.bool, device=device)
        neutral_close = None

        if self.temporal_pos_radius > 0:
            if session_ids is None or time_indices is None:
                raise ValueError("temporal_pos_radius > 0 requires session_ids and time_indices.")
            same_session = session_ids.view(B, 1) == session_ids.view(1, B)
            close = (time_indices.view(B, 1) - time_indices.view(1, B)).abs() <= self.temporal_pos_radius
            close = same_session & close
            if self.temporal_contrast_mode == "positive":
                pos_mask = pos_mask | close
            else:
                neutral_close = close & (~torch.eye(B, dtype=torch.bool, device=device))
                denom_mask = denom_mask & (~neutral_close)

        same_sess = self._same_session_matrix(session_ids, B, device)
        if same_sess is not None and neutral_close is None:
            denom_mask = denom_mask & (~same_sess)
        denom_mask = denom_mask | pos_mask
        return pos_mask, denom_mask, neutral_close

    def _l_mm(
        self,
        z_F_t: torch.Tensor,
        z_F_s: torch.Tensor,
        z_F_swap_t: Optional[torch.Tensor],
        z_F_swap_owner_t: Optional[torch.Tensor],
        session_ids: Optional[torch.Tensor],
        time_indices: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B = int(z_F_t.shape[0])
        device = z_F_t.device
        query = F.normalize(z_F_s, p=2, dim=-1)
        positive_keys = F.normalize(z_F_t.detach(), p=2, dim=-1)
        key_list = [positive_keys]

        has_swap = self.use_mm_swap and z_F_swap_t is not None
        swap_owner = None
        if has_swap:
            z_swap = F.normalize(z_F_swap_t.detach(), p=2, dim=-1)
            if z_swap.dim() != 2:
                raise ValueError("biosynergy expects z_F_swap with shape [B, D].")
            key_list.append(z_swap)
            if z_F_swap_owner_t is not None:
                swap_owner = z_F_swap_owner_t.to(device=device, dtype=torch.long).reshape(-1)
                if swap_owner.numel() != z_swap.shape[0]:
                    swap_owner = None
            if swap_owner is None and z_swap.shape[0] == B:
                swap_owner = torch.arange(B, device=device, dtype=torch.long)

        keys = torch.cat(key_list, dim=0)
        logits = (query @ keys.t()) / self.tau_mm
        pos_mask, denom_mask, neutral_close = self._ordinary_masks(B, device, session_ids, time_indices)

        if has_swap:
            n_swap = keys.shape[0] - B
            swap_mask = torch.ones(B, n_swap, dtype=torch.bool, device=device)
            # As with ordinary keys, a temporal neutral band takes priority
            # over broad same-session exclusion, retaining distant windows.
            same_sess = (
                None if neutral_close is not None
                else self._same_session_matrix(session_ids, B, device)
            )
            if same_sess is not None and swap_owner is not None:
                swap_mask = swap_mask & (~same_sess[:, swap_owner])
            if neutral_close is not None and swap_owner is not None:
                swap_mask = swap_mask & (~neutral_close[:, swap_owner])

            forced_mask = None
            if n_swap > 0 and swap_owner is not None:
                forced_mask = (
                    torch.arange(B, device=device, dtype=torch.long).view(B, 1)
                    == swap_owner.view(1, -1)
                )
            if self.force_diagonal_swap_negative:
                if forced_mask is not None:
                    swap_mask = swap_mask | forced_mask
                elif n_swap == B:
                    swap_mask = swap_mask | torch.eye(B, dtype=torch.bool, device=device)

            if self.swap_negatives_per_anchor > 0:
                forced_per_row = (
                    int(forced_mask.float().sum(dim=1).max().item())
                    if forced_mask is not None
                    else 0
                )
                k = min(max(int(self.swap_negatives_per_anchor), forced_per_row), n_swap)
                rand = torch.rand((B, n_swap), device=device, dtype=torch.float32)
                rand = rand.masked_fill(~swap_mask, float("-inf"))
                if self.force_diagonal_swap_negative and forced_mask is not None:
                    rand = rand.masked_fill(forced_mask & swap_mask, float("inf"))
                chosen = torch.zeros_like(swap_mask)
                chosen.scatter_(1, torch.topk(rand, k=k, dim=1).indices, True)
                swap_mask = chosen & swap_mask

            denom_mask = torch.cat([denom_mask, swap_mask], dim=1)
            pos_mask = torch.cat([pos_mask, torch.zeros_like(swap_mask)], dim=1)

        with torch.no_grad():
            diag = torch.arange(B, device=device)
            pos_logits = logits[diag, diag]
            neg_mask = denom_mask & (~pos_mask)
            zero = self._zero_like(logits)
            teacher_logits = logits[:, :B]
            teacher_pred = teacher_logits.argmax(dim=1)
            teacher_target = torch.arange(B, device=device)
            neutral_teacher_mask = neutral_close if neutral_close is not None else torch.zeros(B, B, dtype=torch.bool, device=device)
            neutral_ok = torch.eye(B, dtype=torch.bool, device=device) | neutral_teacher_mask
            acc_teacher_strict = 100.0 * (teacher_pred == teacher_target).float().mean()
            acc_teacher_neutral = 100.0 * neutral_ok[teacher_target, teacher_pred].float().mean()

            diag_dict: Dict[str, torch.Tensor] = {
                "dbg_mm_den_keys": denom_mask.float().sum(dim=1).mean(),
                "dbg_mm_pos_logit": pos_logits.float().mean(),
                "dbg_mm_neg_logit": logits[neg_mask].float().mean() if neg_mask.any() else zero,
                "dbg_zF_pos_cos": (query[diag] * positive_keys[diag]).sum(dim=-1).float().mean(),
                "dbg_mm_has_swap": torch.tensor(float(has_swap), device=device, dtype=torch.float32),
                "acc_mm_teacher_strict": acc_teacher_strict,
                "acc_mm_neutral_aware": acc_teacher_neutral,
                "dbg_mm_neutral_keys": neutral_teacher_mask.float().sum(dim=1).mean(),
                "dbg_mm_temporal_neutral": torch.tensor(float(neutral_close is not None), device=device, dtype=torch.float32),
            }

            if has_swap and keys.shape[0] == 2 * B:
                # Preserve the original batch-pool positional diagnostics,
                # including the actual keep decision after subsampling.
                swap_mask = denom_mask[:, B:]
                swap_diag = logits[diag, B + diag]
                diag_dict.update(
                    {
                        "dbg_mm_swap_keys": swap_mask.float().sum(dim=1).mean(),
                        "dbg_mm_swap_diag_keep": swap_mask[diag, diag].float().mean(),
                        "dbg_mm_swap_diag_logit": swap_diag.float().mean(),
                        "dbg_mm_pos_minus_swap": (pos_logits - swap_diag).float().mean(),
                        "dbg_zF_swap_diag_cos": (query[diag] * z_swap[diag]).sum(dim=-1).float().mean(),
                    }
                )
            elif has_swap and forced_mask is not None:
                swap_mask = denom_mask[:, B:]
                forced_logits = logits[:, B:].masked_fill(~forced_mask, torch.finfo(logits.dtype).min)
                forced_valid = forced_mask.any(dim=1)
                forced_max = forced_logits.max(dim=1).values
                diag_dict.update(
                    {
                        "dbg_mm_swap_keys": swap_mask.float().sum(dim=1).mean(),
                        "dbg_mm_swap_diag_keep": forced_mask.float().sum(dim=1).mean(),
                        "dbg_mm_swap_diag_logit": forced_max[forced_valid].float().mean() if forced_valid.any() else zero,
                        "dbg_mm_pos_minus_swap": (pos_logits[forced_valid] - forced_max[forced_valid]).float().mean() if forced_valid.any() else zero,
                        "dbg_zF_swap_diag_cos": zero,
                    }
                )
            else:
                diag_dict.update(
                    {
                        "dbg_mm_swap_keys": zero,
                        "dbg_mm_swap_diag_keep": zero,
                        "dbg_mm_swap_diag_logit": zero,
                        "dbg_mm_pos_minus_swap": zero,
                        "dbg_zF_swap_diag_cos": zero,
                    }
                )
            self._last_lmm_diag = diag_dict

        loss = _infonce_from_logits(logits, pos_mask=pos_mask, denom_mask=denom_mask)
        with torch.no_grad():
            masked = logits.masked_fill(~denom_mask, torch.finfo(logits.dtype).min)
            pred = masked.argmax(dim=1)
            target = torch.arange(B, device=device)
            acc_full = 100.0 * (pred == target).float().mean()
            self._last_lmm_diag["acc_mm_full_strict"] = acc_full
            acc = self._last_lmm_diag["acc_mm_neutral_aware"] if neutral_close is not None else acc_full
        return loss, acc

    def _l_r(
        self,
        z_A_s_by_mod: Dict[int, torch.Tensor],
        z_R_t: Optional[torch.Tensor],
        availability_s: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if z_R_t is None or len(z_A_s_by_mod) == 0:
            ref = next(iter(z_A_s_by_mod.values())) if z_A_s_by_mod else None
            return torch.zeros((), device=ref.device) if ref is not None else torch.zeros(())
        z_R = F.normalize(z_R_t.detach(), p=2, dim=-1)
        total = torch.zeros((), device=z_R.device, dtype=z_R.dtype)
        count = 0
        for m, z_A in z_A_s_by_mod.items():
            if availability_s is not None:
                mask = availability_s[:, int(m)].bool()
                if mask.sum() < 1:
                    continue
                q = F.normalize(z_A[mask], p=2, dim=-1)
                target = z_R[mask]
            else:
                q = F.normalize(z_A, p=2, dim=-1)
                target = z_R
            total = total + (2.0 - 2.0 * (q * target).sum(dim=-1).mean())
            count += 1
        return total / max(count, 1)

    def _l_u(
        self,
        z_block_s: Dict[int, torch.Tensor],
        z_block_t: Dict[int, torch.Tensor],
        availability_s: Optional[torch.Tensor],
        availability_t: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = next(iter(z_block_s.values())).device if z_block_s else torch.device("cpu")
        if len(z_block_s) == 0 or len(z_block_t) == 0:
            return torch.zeros((), device=device), torch.zeros((), device=device)

        any_vec = next(iter(z_block_s.values()))
        B = int(any_vec.shape[0])
        if availability_s is None:
            availability_s = torch.ones(B, self.n_modalities, dtype=torch.bool, device=device)
        if availability_t is None:
            availability_t = availability_s

        q_chunks: List[torch.Tensor] = []
        k_chunks: List[torch.Tensor] = []
        modality_idx: List[torch.Tensor] = []
        for m in sorted(z_block_s.keys()):
            if m not in z_block_t:
                continue
            mask = availability_s[:, int(m)].bool() & availability_t[:, int(m)].bool()
            if mask.sum() == 0:
                continue
            q_chunks.append(F.normalize(z_block_s[m][mask], p=2, dim=-1))
            k_chunks.append(F.normalize(z_block_t[m][mask].detach(), p=2, dim=-1))
            valid_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            modality_idx.append(torch.full_like(valid_idx, int(m)))

        if not q_chunks:
            return torch.zeros((), device=device), torch.zeros((), device=device)

        query = torch.cat(q_chunks, dim=0)
        keys = torch.cat(k_chunks, dim=0)
        mod = torch.cat(modality_idx, dim=0)
        logits = (query @ keys.t()) / self.tau_u
        N = query.shape[0]
        pos_mask = torch.eye(N, dtype=torch.bool, device=device)
        same_mod = mod.view(-1, 1) == mod.view(1, -1)
        denom_mask = (~same_mod) | pos_mask
        loss = _infonce_from_logits(logits, pos_mask=pos_mask, denom_mask=denom_mask)

        with torch.no_grad():
            masked = logits.masked_fill(~denom_mask, torch.finfo(logits.dtype).min)
            pred = masked.argmax(dim=1)
            acc = 100.0 * (pred == torch.arange(N, device=device)).float().mean()
        return loss, acc

    @staticmethod
    def _l_mod_suff(suff: Optional[Dict[str, list]]) -> Optional[torch.Tensor]:
        if suff is None:
            return None
        preds = suff.get("predicted", [])
        targets = suff.get("target", [])
        masks = suff.get("mask", [])
        availability = suff.get("availability", None)
        losses: List[torch.Tensor] = []
        weights: List[torch.Tensor] = []
        for m, (pred, target, mask) in enumerate(zip(preds, targets, masks)):
            if pred is None or target is None or mask is None:
                continue
            sq = (pred - target.detach()).pow(2).mean(dim=-1)
            mask_f = mask.to(device=sq.device, dtype=sq.dtype)
            denom = mask_f.sum(dim=1).clamp_min(1.0)
            losses.append((sq * mask_f).sum(dim=1) / denom)
            if availability is None:
                weights.append(torch.ones_like(losses[-1]))
            else:
                weights.append(availability[:, m].to(device=sq.device, dtype=sq.dtype))
        if not losses:
            return None
        loss = torch.stack(losses, dim=1)
        weight = torch.stack(weights, dim=1).to(loss.dtype)
        return (loss * weight).sum() / weight.sum().clamp_min(1.0)

    def forward(
        self,
        feats_teacher: Dict[str, object],
        feats_student: Dict[str, object],
        metadata: Optional[Dict] = None,
        availability_teacher: Optional[torch.Tensor] = None,
        availability_student: Optional[torch.Tensor] = None,
        suff: Optional[Dict[str, list]] = None,
    ) -> Dict[str, torch.Tensor]:
        metadata = metadata or {}
        session_ids = metadata.get("session_ids", None)
        time_indices = metadata.get("time_indices", None)
        win_per_sess = int(metadata.get("win_per_sess", 1))

        device = feats_teacher["z_F"].device
        if session_ids is not None and session_ids.dim() == 1 and win_per_sess > 1:
            session_ids = session_ids.repeat_interleave(win_per_sess)
        if session_ids is not None:
            session_ids = session_ids.to(device)
        if time_indices is not None:
            if time_indices.dim() > 1:
                time_indices = time_indices.flatten()
            time_indices = time_indices.to(device)

        l_mm, acc_mm = self._l_mm(
            z_F_t=feats_teacher["z_F"],
            z_F_s=feats_student["z_F"],
            z_F_swap_t=feats_teacher.get("z_F_swap", None),
            z_F_swap_owner_t=feats_teacher.get("z_F_swap_owner", None),
            session_ids=session_ids,
            time_indices=time_indices,
        )
        l_r = self._l_r(
            z_A_s_by_mod=feats_student.get("z_A", {}),
            z_R_t=feats_teacher.get("z_R", None),
            availability_s=availability_student,
        )
        l_u, acc_u = self._l_u(
            z_block_s=feats_student.get("z_block", {}),
            z_block_t=feats_teacher.get("z_block", {}),
            availability_s=availability_student,
            availability_t=availability_teacher,
        )
        l_suff_raw = self._l_mod_suff(suff)
        l_suff = l_suff_raw if l_suff_raw is not None else torch.zeros((), device=device, dtype=l_mm.dtype)

        total = (
            self.lambda_mm * l_mm
            + self.lambda_r * l_r
            + self.lambda_u * l_u
            + self.lambda_suff * l_suff
        )
        out = {
            "loss": total,
            "loss_mm": l_mm.detach(),
            "loss_R": l_r.detach(),
            "loss_U": l_u.detach(),
            "loss_suff": l_suff.detach(),
            "acc_mm": acc_mm.detach(),
            "acc_u": acc_u.detach(),
        }
        out.update({k: v.detach() for k, v in self._last_lmm_diag.items()})
        out.update({k: v.detach() for k, v in self._representation_diagnostics(feats_teacher, feats_student).items()})
        return out


BiosynergyV9Loss = BioSynergyV9Loss
BioSynergyLoss = BioSynergyV9Loss
