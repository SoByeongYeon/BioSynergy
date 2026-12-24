"""Pretraining loop for the cleaned BioSynergy model."""

from __future__ import annotations

import os
import random
from copy import deepcopy
from typing import Dict, List, Optional

import torch
import torch.nn as nn
from tqdm import tqdm

from .base import Tasks
from biosynergy.model import BiosynergyV9Loss
from biosynergy.utils.train_utils import (
    MetricsStore,
    load_compatible_optimizer_state_dict,
    load_compatible_state_dict,
    make_dir_if_not_exists,
)


class MultimodalPretrain(Tasks):
    """EMA teacher-student pretraining for the final BioSynergy route."""

    def __init__(self, args, **kwargs):
        super().__init__(args=args, **kwargs)
        self.args = args
        self.device = self.args.device
        self.teacher_model = None
        self.teacher_ema_decay = float(getattr(self.args, "teacher_ema_decay", 0.996))
        self.mask_patch_ratio_teacher = float(
            getattr(args, "mask_patch_ratio_teacher", 0.0)
        )
        self.mask_patch_ratio_student = float(
            getattr(args, "mask_patch_ratio_student", 0.25)
        )
        self.use_modality_drop = bool(getattr(args, "use_modality_drop", False))
        self.modality_drop_prob = float(getattr(args, "modality_drop_prob", 0.0))
        self.modality_drop_min_modalities = int(
            getattr(args, "modality_drop_min_modalities", 3)
        )
        # The published table reports max_norm=5, but the result-generating V9
        # training step did not clip. Keep that runtime compatible by default.
        self.use_gradient_clipping = bool(
            getattr(args, "use_gradient_clipping", False)
        )
        self.use_component_sufficiency = bool(
            getattr(args, "use_component_sufficiency", False)
        ) or float(getattr(args, "lambda_suff", 0.0)) > 0.0

        self.loss_module = BiosynergyV9Loss(
            n_modalities=int(args.n_modalities),
            temperature_mm=float(getattr(args, "temperature_mm", 0.1)),
            temperature_r=float(getattr(args, "temperature_r", 0.1)),
            temperature_u=float(getattr(args, "temperature_u", 0.1)),
            lambda_mm=float(getattr(args, "lambda_mm", 1.0)),
            lambda_r=float(getattr(args, "lambda_r", 0.5)),
            lambda_u=float(getattr(args, "lambda_u", 0.1)),
            lambda_suff=float(getattr(args, "lambda_suff", 0.0)),
            ignore_same_session_negatives=bool(
                getattr(args, "ignore_same_session_negatives", False)
            ),
            use_mm_swap=bool(getattr(args, "use_mm_swap", True)),
            u_loss_mode=str(getattr(args, "u_loss_mode", "self_positive_cross_modal")),
            temporal_pos_radius=int(getattr(args, "temporal_pos_radius", 0)),
            temporal_contrast_mode=str(getattr(args, "temporal_contrast_mode", "neutral")),
            swap_negatives_per_anchor=int(getattr(args, "swap_negatives_per_anchor", 0)),
            keep_same_window_cross_modality_negatives=bool(
                getattr(args, "keep_same_window_cross_modality_negatives", True)
            ),
            mm_contrast_direction=str(
                getattr(args, "mm_contrast_direction", "student_query_teacher_keys")
            ),
            force_diagonal_swap_negative=bool(
                getattr(args, "force_diagonal_swap_negative", True)
            ),
            mm_anchor_s_swap_only=False,
            r_loss_mode=str(getattr(args, "r_loss_mode", "byol")),
        )

    def _reshape_batch_for_model(self, batch: Dict) -> Dict:
        reshaped = dict(batch)
        timeseries = {}
        input_mask = {}
        for mod, data in batch["timeseries"].items():
            sessions, windows, C, T = data.shape
            timeseries[mod] = data.reshape(sessions * windows, C, T)
            if mod in batch.get("input_mask", {}):
                mask = batch["input_mask"][mod]
                input_mask[mod] = mask.reshape(sessions * windows, T).long()
            else:
                input_mask[mod] = torch.ones(sessions * windows, T, dtype=torch.long)
        reshaped["timeseries"] = timeseries
        reshaped["input_mask"] = input_mask
        reshaped["metadata"] = batch["metadata"]
        return reshaped

    def _extract_metadata_from_batch(self, batch: Dict) -> Dict:
        metadata = batch["metadata"]
        return {
            "batch_size": metadata["batch_size"],
            "sess_per_batch": metadata["sess_per_batch"],
            "win_per_sess": metadata["win_per_sess"],
            "session_ids": metadata["session_ids"],
            "time_indices": metadata["time_indices"],
            "modalities": list(self.args.modalities),
        }

    @staticmethod
    def _batch_with_availability(batch: Dict, availability: torch.Tensor) -> Dict:
        out = dict(batch)
        out["availability"] = availability
        return out

    def _sample_dropped_modality_idx(
        self,
        actual_modality_indices: List[int],
        availability: Optional[torch.Tensor] = None,
    ) -> Optional[int]:
        if (
            (not self.model.training)
            or (not self.use_modality_drop)
            or (len(actual_modality_indices) < self.modality_drop_min_modalities)
            or (random.random() >= self.modality_drop_prob)
        ):
            return None
        if availability is None:
            return int(random.choice(actual_modality_indices))

        present = availability[:, [int(m) for m in actual_modality_indices]].bool()
        candidates: List[int] = []
        for local_i, mod_idx in enumerate(actual_modality_indices):
            if not bool(present[:, local_i].any().item()):
                continue
            remaining = present.clone()
            remaining[:, local_i] = False
            if bool(remaining.any(dim=1).all().item()):
                candidates.append(int(mod_idx))
        if not candidates:
            return None
        return int(random.choice(candidates))

    def _use_ema_teacher(self) -> bool:
        # This package contains only the final route, whose teacher defaults on.
        flag = getattr(self.args, "use_ema_teacher", None)
        return True if flag is None else bool(flag)

    def _init_teacher_model(self, checkpoint: Optional[Dict] = None) -> None:
        if not self._use_ema_teacher():
            self.teacher_model = None
            return
        source = self.model.module if hasattr(self.model, "module") else self.model
        self.teacher_model = deepcopy(source).to(self.device)
        self.teacher_model.eval()
        for p in self.teacher_model.parameters():
            p.requires_grad_(False)
        if checkpoint is not None and "ema_teacher_state_dict" in checkpoint:
            load_compatible_state_dict(
                self.teacher_model,
                checkpoint["ema_teacher_state_dict"],
                context="EMA teacher resume state",
            )

    @torch.no_grad()
    def _update_ema_teacher(self) -> None:
        if self.teacher_model is None:
            return
        source = self.model.module if hasattr(self.model, "module") else self.model
        decay = float(self.teacher_ema_decay)
        source_params = dict(source.named_parameters())
        for name, teacher_param in self.teacher_model.named_parameters():
            teacher_param.mul_(decay).add_(source_params[name].detach(), alpha=1.0 - decay)
        source_buffers = dict(source.named_buffers())
        for name, teacher_buffer in self.teacher_model.named_buffers():
            student_buffer = source_buffers[name].detach()
            if torch.is_floating_point(teacher_buffer):
                teacher_buffer.mul_(decay).add_(student_buffer, alpha=1.0 - decay)
            else:
                teacher_buffer.copy_(student_buffer)

    @staticmethod
    def _detach_loss_dict(loss_out: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        device = loss_out["loss"].device
        zero = torch.zeros((), device=device, dtype=loss_out["loss"].dtype)
        out = {
            "L_MM": loss_out.get("loss_mm", zero),
            "L_R": loss_out.get("loss_R", zero),
            "L_U": loss_out.get("loss_U", zero),
            "L_suff": loss_out.get("loss_suff", zero),
            "acc_mm": loss_out.get("acc_mm", zero),
            "acc_u": loss_out.get("acc_u", zero),
        }
        for key, value in loss_out.items():
            if (
                (key.startswith("dbg_") or key.startswith("acc_") or key.startswith("loss_R_"))
                and key not in out
                and torch.is_tensor(value)
            ):
                out[key] = value
        return {k: v.detach() if torch.is_tensor(v) else v for k, v in out.items()}

    def _forward_pretrain_loss(
        self,
        batch: Dict,
        metadata: Dict,
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        model_module = self.model.module if hasattr(self.model, "module") else self.model
        student_callable = self.model if hasattr(self.model, "module") else model_module
        teacher_module = self.teacher_model if self.teacher_model is not None else model_module

        _, indices, base_availability, _ = model_module._unpack_inputs(batch)
        dropped_modality_idx = self._sample_dropped_modality_idx(
            list(indices),
            availability=base_availability,
        )
        if dropped_modality_idx is None:
            student_availability = base_availability
        else:
            student_availability = base_availability.clone()
            student_availability[:, int(dropped_modality_idx)] = 0.0

        teacher_batch = self._batch_with_availability(batch, base_availability)
        student_batch = self._batch_with_availability(batch, student_availability)

        with torch.no_grad():
            teacher_out = teacher_module(
                teacher_batch,
                patch_mask_ratio=self.mask_patch_ratio_teacher,
            )
        student_out = student_callable(
            student_batch,
            patch_mask_ratio=self.mask_patch_ratio_student,
            return_suff_pred=self.use_component_sufficiency,
        )

        suff = None
        if self.use_component_sufficiency and student_out.get("suff_predicted") is not None:
            teacher_components = teacher_out["components"]
            targets = []
            masks = []
            teacher_states = teacher_components.get("h_state", {})
            teacher_valid = teacher_components.get("state_valid", {})
            for mod_idx in list(indices):
                mod_idx = int(mod_idx)
                targets.append(teacher_states.get(mod_idx))
                masks.append(teacher_valid.get(mod_idx))
            suff = {
                "predicted": student_out["suff_predicted"],
                "target": targets,
                "mask": masks,
                "availability": student_out["components"]["availability"][:, list(indices)],
            }

        loss_out = self.loss_module(
            feats_teacher=teacher_out["projections"],
            feats_student=student_out["projections"],
            metadata=metadata,
            availability_teacher=teacher_out["components"]["availability"],
            availability_student=student_out["components"]["availability"],
            suff=suff,
        )
        device = loss_out["loss"].device
        loss_out["dbg_mod_drop_active"] = torch.tensor(
            1.0 if dropped_modality_idx is not None else 0.0,
            device=device,
            dtype=loss_out["loss"].dtype,
        )
        loss_out["dbg_mod_drop_idx"] = torch.tensor(
            -1 if dropped_modality_idx is None else int(dropped_modality_idx),
            device=device,
            dtype=torch.long,
        )
        return loss_out["loss"], self._detach_loss_dict(loss_out)

    def _move_batch_to_device(self, batch: Dict) -> Dict:
        for mod in batch["timeseries"].keys():
            batch["timeseries"][mod] = batch["timeseries"][mod].float().to(self.device)
        for mod in batch["input_mask"].keys():
            batch["input_mask"][mod] = batch["input_mask"][mod].long().to(self.device)
        metadata = batch.get("metadata", {})
        for key in ("session_ids", "time_indices"):
            if key in metadata and torch.is_tensor(metadata[key]):
                metadata[key] = metadata[key].to(self.device)
        return batch

    def _set_dataloader_epoch(self, dataloader, cur_epoch: int) -> None:
        if not self.args.ddp:
            return
        batch_sampler = getattr(dataloader, "batch_sampler", None)
        if hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(cur_epoch)
            return
        sampler = getattr(dataloader, "sampler", None)
        if hasattr(sampler, "set_epoch"):
            sampler.set_epoch(cur_epoch)

    def _process_single_batch(
        self,
        batch: Dict,
        opt_steps: int,
        cur_epoch: int,
        path: str,
        custom_filename: str,
    ):
        self.optimizer.zero_grad(set_to_none=True)
        batch = self._move_batch_to_device(self._reshape_batch_for_model(batch))
        metadata = self._extract_metadata_from_batch(batch)
        metadata["epoch"] = int(cur_epoch)
        metadata["max_epochs"] = int(getattr(self.args, "max_epoch", 1))

        device_type = "cuda" if self.device.type == "cuda" else "cpu"
        amp_enabled = bool(getattr(self.args, "use_amp", True)) and device_type == "cuda"
        amp_dtype = (
            torch.float16
            if getattr(self.args, "torch_dtype", "bfloat16") == "fp16"
            else torch.bfloat16
        )
        with torch.autocast(device_type=device_type, dtype=amp_dtype, enabled=amp_enabled):
            loss, loss_dict = self._forward_pretrain_loss(batch, metadata)

        if self.scaler is not None and amp_enabled:
            self.scaler.scale(loss).backward()
            if self.use_gradient_clipping:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_norm)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.use_gradient_clipping:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_norm)
            self.optimizer.step()
        self._update_ema_teacher()

        if not self.args.ddp or self.args.local_rank == 0:
            lr_by_group = {
                group.get("group_name", f"group{idx}"): group["lr"]
                for idx, group in enumerate(self.optimizer.param_groups)
            }
            main_lr = lr_by_group.get("fusion", self.optimizer.param_groups[0]["lr"])
            log_dict = {"step_train_loss": loss.item(), "learning_rate": main_lr}
            log_dict.update({f"learning_rate_{k}": v for k, v in lr_by_group.items()})
            log_dict.update(loss_dict)
            self.logger.log(log_dict)

        if opt_steps % self.args.log_interval == 0:
            if not self.args.ddp or self.args.local_rank == 0:
                train_log_dict = {
                    "train_loss": loss.item(),
                    "train_L_MM": loss_dict["L_MM"],
                    "train_L_R": loss_dict["L_R"],
                    "train_L_U": loss_dict["L_U"],
                    "train_L_suff": loss_dict["L_suff"],
                    "train_acc_mm": loss_dict["acc_mm"],
                }
                for key, value in loss_dict.items():
                    if key.startswith(("dbg_", "loss_R_")) or (
                        key.startswith("acc_") and key not in {"acc_mm", "acc_u"}
                    ):
                        train_log_dict[f"train_{key}"] = value
                self.logger.log(train_log_dict)
                loss_str = (
                    f"Step {opt_steps} | Loss: {loss.item():.4f} | "
                    f"L_MM: {loss_dict['L_MM']:.4f} | "
                    f"L_R: {loss_dict['L_R']:.4f} | "
                    f"L_U: {loss_dict['L_U']:.4f} | "
                    f"Suff: {loss_dict['L_suff']:.4f} | "
                    f"Acc: {loss_dict['acc_mm']:.2f}%"
                )
                if "dbg_mm_den_keys" in loss_dict:
                    loss_str += (
                        f" | den={loss_dict['dbg_mm_den_keys']:.1f}"
                        f" swap={loss_dict['dbg_mm_swap_keys']:.1f}"
                    )
                if loss_dict["dbg_mod_drop_active"].detach().item() > 0.5:
                    drop_idx = int(loss_dict["dbg_mod_drop_idx"].detach().item())
                    dropped = (
                        self.args.modalities[drop_idx]
                        if 0 <= drop_idx < len(self.args.modalities)
                        else f"mod_{drop_idx}"
                    )
                    loss_str += f" | Drop: {dropped}"
                print(loss_str, flush=True)
                if not getattr(self.args, "skip_validation", True) and self.val_dataloader is not None:
                    self.evaluate_and_log(cur_epoch=cur_epoch)

        if opt_steps % self.args.checkpoint_interval == 0:
            if not self.args.ddp or self.args.local_rank == 0:
                self.save_model(
                    self.model,
                    path,
                    opt_steps,
                    self.optimizer,
                    self.scaler,
                    custom_filename=custom_filename,
                    cur_epoch=cur_epoch,
                )

        if self.lr_scheduler is not None:
            self.lr_scheduler.step(cur_epoch=cur_epoch, cur_step=opt_steps)
        return loss.detach(), loss_dict

    def validation(self, data_loader, cur_epoch: Optional[int] = None, desc: str = "Validation"):
        losses = {"total": [], "L_MM": [], "L_R": [], "L_U": [], "L_suff": []}
        eval_epoch = int(cur_epoch) if cur_epoch is not None else 0
        self.model.eval()
        with torch.no_grad():
            for batch in tqdm(data_loader, total=len(data_loader), desc=desc):
                batch = self._move_batch_to_device(self._reshape_batch_for_model(batch))
                metadata = self._extract_metadata_from_batch(batch)
                metadata["epoch"] = eval_epoch
                metadata["max_epochs"] = int(getattr(self.args, "max_epoch", 1))
                device_type = "cuda" if self.device.type == "cuda" else "cpu"
                with torch.autocast(
                    device_type=device_type,
                    dtype=torch.float16 if getattr(self.args, "torch_dtype", "fp16") == "fp16" else torch.bfloat16,
                    enabled=bool(getattr(self.args, "use_amp", True)) and device_type == "cuda",
                ):
                    loss, loss_dict = self._forward_pretrain_loss(batch, metadata)
                losses["total"].append(float(loss.item()))
                losses["L_MM"].append(float(loss_dict["L_MM"].item()))
                losses["L_R"].append(float(loss_dict["L_R"].item()))
                losses["L_U"].append(float(loss_dict["L_U"].item()))
                losses["L_suff"].append(float(loss_dict["L_suff"].item()))
        self.model.train()
        self._apply_frozen_encoders_eval()
        return {
            key: (sum(values) / len(values) if values else 0.0)
            for key, values in losses.items()
        }

    def _apply_frozen_encoders_eval(self) -> None:
        model = self.model.module if hasattr(self.model, "module") else self.model
        if getattr(model, "freeze_modality_encoder", False) and hasattr(model, "modality_encoders"):
            for encoder in model.modality_encoders.values():
                encoder.eval()

    def _wrap_ddp_if_needed(self) -> None:
        if self.args.ddp:
            current_device_index = torch.cuda.current_device()
            self.model.to(self.device)
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[current_device_index],
                output_device=current_device_index,
                static_graph=bool(getattr(self.args, "ddp_static_graph", False)),
                find_unused_parameters=not bool(getattr(self.args, "ddp_static_graph", False)),
                broadcast_buffers=False,
                gradient_as_bucket_view=True,
            )
        else:
            self.model.to(self.device)

    def train(self):
        self.run_name = self.args.run_name if (not self.args.ddp or self.args.local_rank == 0) else "ddp_worker"
        path = os.path.join(self.args.checkpoint_path, self.run_name)
        if not self.args.ddp or self.args.local_rank == 0:
            make_dir_if_not_exists(path, verbose=True)

        self.optimizer = self._select_optimizer()
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=bool(getattr(self.args, "use_amp", True)) and self.device.type == "cuda"
        )
        self._init_lr_scheduler(type=str(getattr(self.args, "lr_scheduler_type", "linearwarmupcosinelr")))
        self._wrap_ddp_if_needed()

        custom_filename = self.args.custom_checkpoint_filename or (
            "BioSynergy_" + "_".join(sorted(self.args.modalities)).upper()
        )
        resume_checkpoint = None
        opt_steps = 0
        cur_epoch = 0
        if getattr(self.args, "resume_training", False):
            resume_path = getattr(self.args, "resume_checkpoint_path", None) or None
            resume_dir = getattr(self.args, "resume_checkpoint_dir", None) or os.path.join(
                self.args.checkpoint_path, self.args.run_name
            )
            resume_checkpoint = self._load_resume_checkpoint(
                resume_path=resume_path,
                resume_dir=resume_dir,
                custom_filename=custom_filename,
            )
            if resume_checkpoint is None and resume_path is None and not self.args.custom_checkpoint_filename:
                # Earlier clear runs used run_name only when no custom name was
                # supplied. Prefer the original canonical pattern for new runs.
                resume_checkpoint = self._load_resume_checkpoint(
                    resume_path=None, resume_dir=resume_dir,
                    custom_filename=self.args.run_name,
                )
            if resume_checkpoint:
                model_to_load = self.model.module if hasattr(self.model, "module") else self.model
                load_compatible_state_dict(
                    model_to_load,
                    resume_checkpoint,
                    context="pretraining resume checkpoint",
                )
                if "optimizer_state_dict" in resume_checkpoint:
                    load_compatible_optimizer_state_dict(
                        self.optimizer, model_to_load, resume_checkpoint,
                        context="pretraining resume optimizer",
                    )
                if "scaler_state_dict" in resume_checkpoint:
                    self.scaler.load_state_dict(resume_checkpoint["scaler_state_dict"])
                opt_steps = int(resume_checkpoint.get("opt_steps", 0))
                cur_epoch = int(resume_checkpoint.get("cur_epoch", 0))

        self._init_teacher_model(checkpoint=resume_checkpoint)
        if not self.args.ddp or self.args.local_rank == 0:
            print(
                f"Starting BioSynergy pretraining from step {opt_steps}, "
                f"epoch {cur_epoch}; EMA decay={self.teacher_ema_decay:.4f}",
                flush=True,
            )

        max_steps = self.args.max_opt_steps if self.args.max_opt_steps > 0 else float("inf")
        train_loaders = (
            self.train_dataloader
            if isinstance(self.train_dataloader, list)
            else [self.train_dataloader]
        )

        while opt_steps < max_steps and cur_epoch < self.args.max_epoch:
            self.model.train()
            self._apply_frozen_encoders_eval()
            for dataloader in train_loaders:
                self._set_dataloader_epoch(dataloader, cur_epoch)
                for batch in tqdm(
                    dataloader,
                    total=len(dataloader),
                    desc=f"Epoch {cur_epoch + 1}/{self.args.max_epoch}",
                ):
                    self._process_single_batch(
                        batch,
                        opt_steps,
                        cur_epoch,
                        path,
                        custom_filename,
                    )
                    opt_steps += 1
                    if opt_steps >= max_steps:
                        break
                if opt_steps >= max_steps:
                    break
            cur_epoch += 1
            if not self.args.ddp or self.args.local_rank == 0:
                print(
                    f"[Epoch {cur_epoch}/{self.args.max_epoch}] "
                    f"opt_steps={opt_steps}/{max_steps}",
                    flush=True,
                )

        dist_module = None
        if self.args.ddp:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                dist_module = dist
                dist_module.barrier()

        if not self.args.ddp or self.args.local_rank == 0:
            self.save_model(
                self.model,
                path,
                opt_steps,
                self.optimizer,
                self.scaler,
                custom_filename=custom_filename,
                cur_epoch=cur_epoch,
            )
            src = os.path.join(path, f"{custom_filename}_checkpoint_{opt_steps}.pth")
            dst = os.path.join(path, f"{custom_filename}_final.pth")
            if os.path.exists(src):
                if os.path.exists(dst) or os.path.islink(dst):
                    os.remove(dst)
                try:
                    os.link(src, dst)
                except OSError:
                    import shutil

                    shutil.copy2(src, dst)
                print(f"[save_model] Final checkpoint linked: {dst}", flush=True)

        if dist_module is not None:
            dist_module.barrier()
            dist_module.destroy_process_group()
        print(f"Training completed: {cur_epoch} epochs, {opt_steps} steps", flush=True)
        return self.model

    def evaluate_model(self):
        if getattr(self.args, "skip_validation", True) or self.val_dataloader is None:
            return MetricsStore(val_loss=None)
        return MetricsStore(val_loss=self.validation(self.val_dataloader)["total"])

    def evaluate_and_log(self, cur_epoch: Optional[int] = None):
        if self.val_dataloader is None:
            return {}
        val_losses = self.validation(self.val_dataloader, cur_epoch=cur_epoch)
        log_dict = {
            "validation_loss": val_losses["total"],
            "val_L_MM": val_losses["L_MM"],
            "val_L_R": val_losses["L_R"],
            "val_L_U": val_losses["L_U"],
            "val_L_suff": val_losses["L_suff"],
        }
        self.logger.log(log_dict)
        return log_dict
