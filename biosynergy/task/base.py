import os
# ruff: noqa: E402  # Optional W&B fallback is defined before project imports.
from copy import deepcopy
from datetime import datetime
from typing import Any

import torch
import torch.nn as nn
from torch import optim

try:
    import wandb
    from wandb import AlertLevel
except ImportError:  # W&B is optional when use_wandb=false.
    wandb = None

    class AlertLevel:
        INFO = "INFO"


class _NullLogger:
    """Small W&B-compatible no-op logger for local/offline-free runs."""

    def __init__(self, name: str):
        self.name = name

    def log(self, *_args, **_kwargs) -> None:
        return None

    def alert(self, *_args, **_kwargs) -> None:
        return None

    def finish(self) -> None:
        return None

from biosynergy.utils.common import PATHS
from biosynergy.utils.optims import LinearWarmupCosineLRScheduler
from biosynergy.utils.train_utils import (
    MetricsStore,
    load_checkpoint,
    load_compatible_state_dict,
    optimizer_parameter_names,
)

from biosynergy.data.loader import get_timeseries_dataloader

class Tasks(nn.Module):
    def __init__(self, args, **kwargs):
        super(Tasks, self).__init__()
        self.args = args
        self._dataloader = {}

        self._build_model()
        self._acquire_device()

        self.train_dataloader = self._get_dataloader(data_split="train")
        if self.args.task_name == "multimodal_pretrain":
            self.test_dataloader = None
            self.val_dataloader = None
        else:
            # In DDP, defer eval dataloader creation to avoid rank0-only heavy init
            # before DDP wrapping (which can trigger other ranks' timeouts).
            if getattr(self.args, "ddp", False):
                self.test_dataloader = None
                self.val_dataloader = None
            else:
                self.test_dataloader = self._get_dataloader(data_split="test")
                self.val_dataloader = self._get_dataloader(data_split="valid")


    def _build_model(self):
        """Build the paper model.

        biosynergy intentionally exposes only the paper model family. Model
        size choices such as token count, hidden width, and transformer depth
        remain configurable through YAML; historical architecture branches are
        not part of this clean repository.
        """
        model_name = str(getattr(self.args, "model_name", "BioSynergy"))
        if model_name not in {"Biosynergy", "BioSynergy", "BiosynergyV9", "BioSynergyV9"}:
            raise NotImplementedError(
                "biosynergy only supports the paper BioSynergy model; "
                f"got model_name={model_name!r}."
            )
        from biosynergy.model import BioSynergy

        self.model = BioSynergy(configs=self.args)
        return self.model

    def _acquire_device(self):
        if torch.cuda.is_available():
            # Check if args.device is already a torch.device object
            if isinstance(self.args.device, torch.device):
                self.device = self.args.device
            else:
                self.device = torch.device("cuda:{}".format(self.args.device))
        else:
            self.device = torch.device("cpu")
        return self.device

    def _reset_dataloader(self):
        self._dataloader = {}

    def _get_dataloader(self, data_split: str = "train"):
        """Load multimodal biosignal datasets with session-aligned sampling."""
        if self._dataloader.get(data_split) is not None:
            return self._dataloader.get(data_split)
        else:
            if getattr(self.args, "task_name", None) in ["multimodal_pretrain", "classification"]:
                args_for_loader = deepcopy(self.args)
                args_for_loader.data_split = data_split

                if getattr(args_for_loader, "dataset_names", None) is None:
                    args_for_loader.dataset_names = "all"

                if getattr(args_for_loader, "data_dir", None) is None:
                    args_for_loader.data_dir = PATHS.DATA_DIR

                self._dataloader[data_split] = get_timeseries_dataloader(
                    args_for_loader, data_split=data_split
                )
                return self._dataloader.get(data_split)

            raise NotImplementedError(
                f"Unsupported task_name for Tasks._get_dataloader: {getattr(self.args, 'task_name', None)}"
            )

    def _build_optimizer_parameters(self):
        model = self.model.module if hasattr(self.model, "module") else self.model
        base_lr = float(getattr(self.args, "init_lr", 0.0))
        modality_encoder_lr = getattr(
            self.args,
            "modality_encoder_lr",
            getattr(self.args, "backbone_lr", None),  # backward compatibility
        )
        fusion_lr = getattr(self.args, "fusion_lr", None)

        use_grouped_lr = (
            hasattr(model, "modality_encoders")
            and (modality_encoder_lr is not None or fusion_lr is not None)
        )

        if not use_grouped_lr:
            if hasattr(model, "main_parameters"):
                params = [p for p in model.main_parameters() if p.requires_grad]
                if len(params) == 0:
                    raise ValueError("No trainable parameters found for optimizer.")
                return params
            params = [p for p in self.model.parameters() if p.requires_grad]
            if len(params) == 0:
                raise ValueError("No trainable parameters found for optimizer.")
            return params

        if base_lr <= 0:
            raise ValueError("init_lr must be > 0 when using grouped learning rates.")

        modality_encoder_lr = float(modality_encoder_lr) if modality_encoder_lr is not None else base_lr
        fusion_lr = float(fusion_lr) if fusion_lr is not None else base_lr

        modality_encoder_params = []
        modality_encoder_param_ids = set()
        for p in model.modality_encoders.parameters():
            if p.requires_grad:
                modality_encoder_params.append(p)
                modality_encoder_param_ids.add(id(p))

        fusion_params = []
        for p in model.parameters():
            if p.requires_grad and id(p) not in modality_encoder_param_ids:
                fusion_params.append(p)

        param_groups = []
        if len(modality_encoder_params) > 0:
            param_groups.append(
                {
                    "params": modality_encoder_params,
                    "lr": modality_encoder_lr,
                    "lr_scale": modality_encoder_lr / base_lr,
                    "group_name": "modality_encoder",
                }
            )
        if len(fusion_params) > 0:
            param_groups.append(
                {
                    "params": fusion_params,
                    "lr": fusion_lr,
                    "lr_scale": fusion_lr / base_lr,
                    "group_name": "fusion",
                }
            )

        if len(param_groups) == 0:
            raise ValueError("No trainable parameters found for optimizer groups.")

        if (not getattr(self.args, "ddp", False)) or getattr(self.args, "local_rank", 0) == 0:
            group_summaries = []
            for group in param_groups:
                group_params = group.get("params", [])
                n_params = sum(p.numel() for p in group_params)
                group_summaries.append(
                    f"{group['group_name']}: lr={group['lr']:.2e}, params={n_params:,}"
                )
            print("[Optimizer] Using grouped learning rates -> " + " | ".join(group_summaries))

        return param_groups

    def _select_optimizer(self):
        optimizer_params = self._build_optimizer_parameters()
        if self.args.optimizer_name == "AdamW":
            optimizer = optim.AdamW(
                optimizer_params,
                lr=self.args.init_lr,
                weight_decay=self.args.weight_decay,
            )
        elif self.args.optimizer_name == "Adam":
            optimizer = optim.Adam(
                optimizer_params,
                lr=self.args.init_lr,
                weight_decay=self.args.weight_decay,
            )
        elif self.args.optimizer_name == "SGD":
            optimizer = optim.SGD(
                optimizer_params,
                lr=self.args.init_lr,
                momentum=self.args.momentum,
                weight_decay=self.args.weight_decay,
            )
        else:
            raise NotImplementedError(
                f"Optimizer {self.args.optimizer_name} not implemented"
            )
        return optimizer

    def _init_lr_scheduler(self, type: str = "linearwarmupcosinelr"):
        decay_rate = self.args.lr_decay_rate
        warmup_start_lr = self.args.warmup_lr
        warmup_steps = self.args.warmup_steps

        if type == "linearwarmupcosinelr":
            self.lr_scheduler = LinearWarmupCosineLRScheduler(
                optimizer=self.optimizer,
                max_epoch=self.args.max_epoch,
                min_lr=self.args.min_lr,
                init_lr=self.args.init_lr,
                decay_rate=decay_rate,
                warmup_start_lr=warmup_start_lr,
                warmup_steps=warmup_steps,
            )
        elif type == "onecyclelr":
            self.lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(
                optimizer=self.optimizer,
                max_lr=self.args.init_lr,
                epochs=self.args.max_epoch,
                steps_per_epoch=len(self.train_dataloader),
                pct_start=self.args.pct_start,
            )
        elif type == "none":
            self.lr_scheduler = None

    def _select_criterion(
        self, loss_type: str = "mse", reduction: str = "none", **kwargs
    ):
        if loss_type == "mse":
            criterion = nn.MSELoss(reduction=reduction)
        elif loss_type == "mae":
            criterion = nn.L1Loss(reduction=reduction)
        elif loss_type == "huber":
            criterion = nn.HuberLoss(reduction=reduction, delta=kwargs["delta"])
        return criterion

    def save_results(self, results_df: Any, path: str, opt_steps: int):
        results_df.to_csv(
            os.path.join(path, f"results_{self.args.task_name}_{opt_steps}.csv")
        )

    def save_model(
        self,
        model: nn.Module,
        path: str,
        opt_steps: int,
        optimizer: torch.optim.Optimizer,
        scaler: torch.cuda.amp.GradScaler,
        custom_filename: str = None,
        cur_epoch: int = None,
    ):
        # Get model state dict (handle DDP)
        if hasattr(model, 'module'):
            model_state_dict = model.module.state_dict()
        else:
            model_state_dict = model.state_dict()

        checkpoint = {
            "model_state_dict": model_state_dict,
            "optimizer_state_dict": optimizer.state_dict(),
            "optimizer_param_names": optimizer_parameter_names(model, optimizer),
            "scaler_state_dict": scaler.state_dict(),
            "opt_steps": opt_steps,
            "cur_epoch": cur_epoch if cur_epoch is not None else 0,
            "config": vars(self.args) if hasattr(self.args, '__dict__') else dict(self.args),
        }
        ema_teacher = getattr(self, "teacher_model", None)
        if ema_teacher is not None:
            checkpoint["ema_teacher_state_dict"] = ema_teacher.state_dict()
        club_optimizer = getattr(self, "club_optimizer", None)
        if club_optimizer is not None:
            checkpoint["club_optimizer_state_dict"] = club_optimizer.state_dict()

        if custom_filename:
            filename = f"{custom_filename}_checkpoint_{opt_steps}.pth"
        else:
            filename = f"{self.args.model_name}_checkpoint_{opt_steps}.pth"

        with open(os.path.join(path, filename), "wb") as f:
            torch.save(checkpoint, f)

    def save_model_and_alert(self, opt_steps):
        self.save_model(
            self.model, self.checkpoint_path, opt_steps, self.optimizer, self.scaler
        )

    def load_pretrained_model(self, checkpoint_path):
        """Load pretrained model checkpoint."""
        checkpoint = load_checkpoint(checkpoint_path, map_location=self.device)
        load_compatible_state_dict(
            self.model,
            checkpoint,
            pretrain_transfer=True,
            context=str(checkpoint_path),
        )
        print(f"Loaded pretrained model from {checkpoint_path}")

        # Ensure model config has task_name set (for Biosynergy model)
        if hasattr(self.model, 'configs') and hasattr(self.args, 'task_name'):
            if not hasattr(self.model.configs, 'task_name'):
                self.model.configs.task_name = self.args.task_name

        # Apply freezing settings after loading pretrained model.
        if hasattr(self.args, 'freeze_modality_encoder') and self.args.freeze_modality_encoder is False:
            target_model = self.model.module if hasattr(self.model, "module") else self.model
            if hasattr(target_model, "modality_encoders"):
                for _, modality_encoder in target_model.modality_encoders.items():
                    for param in modality_encoder.parameters():
                        param.requires_grad = True
                print("BioSynergy modality encoders unfrozen")

    def _load_resume_checkpoint(self, resume_path, resume_dir=None, custom_filename=None):
        """
        Load checkpoint for resuming training.

        Args:
            resume_path: Direct path to checkpoint file (if None, searches in resume_dir)
            resume_dir: Directory to search for latest checkpoint
            custom_filename: Custom filename pattern to match.

        Returns:
            checkpoint dict or None
        """
        import glob
        import re

        # If resume_path is provided, use it directly
        if resume_path is not None:
            try:
                checkpoint = load_checkpoint(resume_path, map_location=self.device)

                if not self.args.ddp or self.args.local_rank == 0:
                    print(f"✓ Found resume checkpoint: {resume_path}")

                return checkpoint
            except Exception as e:
                if not self.args.ddp or self.args.local_rank == 0:
                    print(f"⚠ Warning: Could not load resume checkpoint from {resume_path}: {e}")
                return None

        # If resume_path is None, search in resume_dir for latest checkpoint
        if resume_dir is None:
            if not self.args.ddp or self.args.local_rank == 0:
                print("⚠ Warning: resume_path is None and resume_dir is None. Cannot resume.")
            return None

        if not os.path.exists(resume_dir):
            if not self.args.ddp or self.args.local_rank == 0:
                print(f"⚠ Warning: Resume directory does not exist: {resume_dir}")
            return None

        # Build filename pattern
        if custom_filename:
            # Pattern: {custom_filename}_checkpoint_{opt_steps}.pth
            pattern = os.path.join(resume_dir, f"{custom_filename}_checkpoint_*.pth")
        else:
            # Pattern: {model_name}_checkpoint_{opt_steps}.pth
            model_name = getattr(self.args, 'model_name', 'BioSynergy')
            pattern = os.path.join(resume_dir, f"{model_name}_checkpoint_*.pth")

        # Find all matching checkpoint files
        checkpoint_files = glob.glob(pattern)

        if not checkpoint_files:
            if not self.args.ddp or self.args.local_rank == 0:
                print(f"⚠ Warning: No checkpoint files found matching pattern: {pattern}")
            return None

        # Extract opt_steps from filenames and find the latest
        def extract_opt_steps(filename):
            # Extract number from filenames like "<name>_checkpoint_100000.pth".
            match = re.search(r'_checkpoint_(\d+)\.pth$', filename)
            return int(match.group(1)) if match else -1

        # Sort by opt_steps (descending) and get the latest
        checkpoint_files.sort(key=extract_opt_steps, reverse=True)
        latest_checkpoint_path = checkpoint_files[0]
        latest_opt_steps = extract_opt_steps(latest_checkpoint_path)

        try:
            checkpoint = load_checkpoint(
                latest_checkpoint_path,
                map_location=self.device,
            )

            if not self.args.ddp or self.args.local_rank == 0:
                print(f"✓ Found latest resume checkpoint: {latest_checkpoint_path} (step {latest_opt_steps})")

            return checkpoint
        except Exception as e:
            if not self.args.ddp or self.args.local_rank == 0:
                print(f"⚠ Warning: Could not load resume checkpoint from {latest_checkpoint_path}: {e}")
            return None

    def freeze_modality_encoder_parameters(self):
        """Freeze requested parts of the model (defensive; no-op if structure differs)."""
        model = self.model.module if hasattr(self.model, "module") else self.model

        if hasattr(self.args, 'freeze_modality_encoder') and self.args.freeze_modality_encoder:
            if hasattr(model, "modality_encoders"):
                for _, param in model.modality_encoders.named_parameters():
                    param.requires_grad = False
                print("BioSynergy modality encoders frozen")

        if hasattr(self.args, 'freeze_head') and self.args.freeze_head:
            if hasattr(model, "head"):
                for _, param in model.head.named_parameters():
                    param.requires_grad = False
                print("Head module frozen")

        print("====== Trainable parameter status ======")
        total_params = 0
        trainable_params = 0
        for name, param in self.model.named_parameters():
            total_params += param.numel()
            if param.requires_grad:
                trainable_params += param.numel()
                print(f"Trainable: {name} ({param.numel():,} params)")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Frozen parameters: {total_params - trainable_params:,}")
        print("========================================")

    def _create_results_dir(self, experiment_name="multimodal_pretrain"):
        """Create results directory for multimodal experiments."""
        modalities_str = "_".join(sorted(self.args.modalities))

        results_path = os.path.join(
            PATHS.RESULTS_DIR,
            experiment_name,
            self.args.model_name,
            modalities_str,
        )

        os.makedirs(results_path, exist_ok=True)
        return results_path

    def setup_logger(self, notes: str = None):
        """Setup Weights & Biases logger for multimodal experiments."""
        modalities_str = "+".join(sorted(getattr(self.args, 'modalities', [])))
        project_name = f"BioSynergy-{modalities_str}"

        # Check if wandb should be disabled
        use_wandb = getattr(self.args, 'use_wandb', True)
        run_name = self.args.run_name if hasattr(self.args, "run_name") else f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if not use_wandb:
            self.logger = _NullLogger(run_name)
            return self.logger
        if wandb is None:
            raise ImportError(
                "use_wandb=true requires the optional 'wandb' package. "
                "Install requirements.txt or set use_wandb=false."
            )

        wandb_mode = "disabled" if self.args.debug else "run"
        wandb_init_timeout = float(
            getattr(
                self.args,
                "wandb_init_timeout",
                os.getenv("WANDB_INIT_TIMEOUT", 300),
            )
        )

        # Force use of run_name by setting both name and id
        self.logger = wandb.init(
            project=project_name,
            dir=PATHS.WANDB_DIR,
            config=self.args,
            name=run_name,
            notes=self.args.notes if notes is None else notes,
            mode=wandb_mode,
            resume="allow",
            id=run_name,  # Use run_name as unique ID
            force=True,   # Force overwrite if exists
            settings=wandb.Settings(init_timeout=wandb_init_timeout),
        )
        if self.args.debug:
            print(f"Run name: {self.logger.name}\n")
        return self.logger

    def end_logger(self):
        self.logger.finish()

    def evaluate_model(self):
        return MetricsStore(
            train_loss=self.validation(self.train_dataloader),
            test_loss=self.validation(self.test_dataloader),
            val_loss=self.validation(self.val_dataloader),
        )

    def evaluate_and_log(self):
        eval_metrics = self.evaluate_model()
        self.logger.log(
            {
                "train_loss": eval_metrics.train_loss,
                "validation_loss": eval_metrics.val_loss,
                "test_loss": eval_metrics.test_loss,
            }
        )
        return eval_metrics

    def debug_model_outputs(self, loss, outputs, batch_x, **kwargs):
        """Debug model outputs for multimodal training."""
        # Check loss
        if (
            torch.any(torch.isnan(loss))
            or torch.any(torch.isinf(loss))
            or (loss < 1e-3)
        ):
            self.logger.alert(
                title="Loss is NaN or Inf or too small",
                text=f"Loss is {loss.item()}.",
                level=AlertLevel.INFO,
            )
            raise FloatingPointError(f"Invalid or unexpectedly small loss: {loss.item()}")

        # Check model outputs for NaN/Inf
        if isinstance(outputs, dict):
            for key, value in outputs.items():
                if isinstance(value, torch.Tensor):
                    if torch.any(torch.isnan(value)) or torch.any(torch.isinf(value)):
                        self.logger.alert(
                            title=f"Output {key} is NaN or Inf",
                            text=f"Output {key} contains NaN or Inf values.",
                            level=AlertLevel.INFO,
                        )
                        raise FloatingPointError(f"Output {key} contains NaN or Inf values")

        # Check model gradients (only trainable parts)
        illegal_grads = False

        # Check cross-modal module gradients
        if hasattr(self.model, 'model') and hasattr(self.model.model, 'cross_modal'):
            cross_modal_params = [p for p in self.model.model.cross_modal.parameters() if p.requires_grad]
            if cross_modal_params:
                illegal_cross_modal_grads = torch.stack(
                    [torch.isfinite(p.grad).all() if p.grad is not None else torch.tensor(True)
                     for p in cross_modal_params]
                ).all().item()
                illegal_grads = illegal_grads or not illegal_cross_modal_grads

        # Check head gradients
        if hasattr(self.model, 'head'):
            head_params = [p for p in self.model.head.parameters() if p.requires_grad]
            if head_params:
                illegal_head_grads = torch.stack(
                    [torch.isfinite(p.grad).all() if p.grad is not None else torch.tensor(True)
                     for p in head_params]
                ).all().item()
                illegal_grads = illegal_grads or not illegal_head_grads

        if illegal_grads:
            print("WARNING: Model gradients contain NaN or Inf values.")

        return
