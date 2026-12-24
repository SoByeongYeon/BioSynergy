import os
import sys
from typing import Any, Dict, List, Optional

import numpy as np
import random
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss
from tqdm import tqdm
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    cohen_kappa_score,
    roc_auc_score,
    precision_recall_curve,
    auc as sklearn_auc,
    confusion_matrix
)

from biosynergy.utils.train_utils import (
    MetricsStore,
    dtype_map,
    load_checkpoint,
    load_compatible_state_dict,
    make_dir_if_not_exists,
)


from .base import AlertLevel, Tasks, wandb

def _sanitize_task_token(value: Any) -> str:
    if value is None:
        return ""
    raw = str(value).strip().lower()
    return "".join(ch if ch.isalnum() else "_" for ch in raw).strip("_")


def _has_task_token(value: Any, task_token: str) -> bool:
    return not task_token or task_token in str(value).lower()


def _task_scope_name(name: Any, specific_task: Any) -> str:
    task_token = _sanitize_task_token(specific_task)
    name_str = str(name)
    if not task_token or _has_task_token(name_str, task_token):
        return name_str
    return f"{name_str}_{task_token}"


class Classification(Tasks):
    def __init__(self, args, **kwargs):
        self.args = args
        self._apply_task_suffix_to_args()
        super().__init__(args=args, **kwargs)
        self.args = args

        # Set random seeds for reproducibility
        if hasattr(args, 'seed'):
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.cuda.manual_seed(args.seed)
            torch.cuda.manual_seed_all(args.seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        # NOTE: `parse_config()` keeps YAML `device: 0` as an int.
        # Always normalize to a real torch.device here (Tasks._acquire_device already does this).
        self.device = getattr(self, "device", None)
        if self.device is None or not isinstance(self.device, torch.device):
            self.device = self._acquire_device()

        self.num_class = self.args.num_class
        self.finetune_sample_split = self.args.finetune_sample_split

        # Initialize criterion (original behavior)
        self.label_smoothing = float(getattr(self.args, "label_smoothing", 0.0))
        # num_class==2 uses a two-logit head + integer labels -> CrossEntropyLoss.
        # BCEWithLogitsLoss is only for a single-logit binary head (num_class==1).
        if self.num_class >= 2:
            if self.label_smoothing > 0:
                self.criterion = CrossEntropyLoss(label_smoothing=self.label_smoothing).to(self.device)
            else:
                self.criterion = CrossEntropyLoss().to(self.device)
        else:
            self.criterion = BCEWithLogitsLoss().to(self.device)

        # Load pretrained BioSynergy checkpoint if specified.
        if (not bool(getattr(args, "eval_only", False))) and hasattr(args, 'pretrained_model_path') and args.pretrained_model_path:
            print(f"Loading pretrained model from: {args.pretrained_model_path}")
            self.load_pretrained_model(args.pretrained_model_path)

        # Freeze components if specified (for multimodal models)
        if hasattr(args, 'freeze_modality_encoder') and args.freeze_modality_encoder:
            self._freeze_encoder()

        if hasattr(args, 'freeze_biosynergy_module') and args.freeze_biosynergy_module:
            self._freeze_biosynergy_module()
        self._apply_frozen_modules_eval()

        # Print trainable parameters summary
        if (
            hasattr(args, 'freeze_modality_encoder')
            or hasattr(args, 'freeze_biosynergy_module')
            or hasattr(args, 'freeze_encoder')
        ):
            self._print_trainable_params()

    def _apply_task_suffix_to_args(self) -> None:
        """Keep downstream checkpoints/results separate for alternate labels.

        DREAMT and MultiPhysio-HRC can reuse the same signals with different
        ``specific_task`` labels. Appending the task token to run-level names
        prevents sleep_stage/hypopnea or stai_class/nasa_class runs from
        overwriting each other while keeping pretraining paths unchanged.
        """
        if not bool(getattr(self.args, "auto_task_suffix_paths", True)):
            return
        specific_task = getattr(self.args, "specific_task", None)
        task_token = _sanitize_task_token(specific_task)
        if not task_token:
            return
        for attr in ("run_name", "custom_checkpoint_filename", "results_group_name"):
            if hasattr(self.args, attr):
                value = getattr(self.args, attr)
                if value is not None:
                    setattr(self.args, attr, _task_scope_name(value, task_token))

    def _ensure_val_dataloader(self):
        if self.val_dataloader is None:
            self.val_dataloader = self._get_dataloader(data_split="valid")

    def _ensure_test_dataloader(self):
        if self.test_dataloader is None:
            self.test_dataloader = self._get_dataloader(data_split="test")

    def _ensure_train_dataloader(self):
        if self.train_dataloader is None:
            self.train_dataloader = self._get_dataloader(data_split="train")

    def _resolve_eval_loader(self, split_name: str):
        split = str(split_name or "test").strip().lower()
        if split == "train":
            self._ensure_train_dataloader()
            return self.train_dataloader, "train"
        if split in {"valid", "val", "validation"}:
            self._ensure_val_dataloader()
            return self.val_dataloader, "valid"
        if split == "test":
            self._ensure_test_dataloader()
            return self.test_dataloader, "test"
        raise ValueError(
            f"Unsupported eval_split={split_name!r}. Expected one of: train, valid, test."
        )

    def _build_val_log_dict(self, val_results: Dict):
        log_dict = {
            "val_loss": val_results["loss"],
            "val_accuracy": val_results["accuracy"],
            "val_balanced_accuracy": val_results["balanced_accuracy"],
            "val_f1_weighted": val_results["f1_weighted"],
            "val_f1_macro": val_results["f1_macro"],
        }
        if self.num_class > 2:
            log_dict.update(
                {
                    "val_cohen_kappa": val_results["cohen_kappa"],
                    "val_roc_auc": val_results.get("roc_auc", 0.0),
                }
            )
        else:
            log_dict.update(
                {
                    "val_roc_auc": val_results["roc_auc"],
                    "val_pr_auc": val_results["pr_auc"],
                }
            )
        return log_dict

    def _available_best_metric_names(self) -> List[str]:
        metric_names = ["loss", "accuracy", "balanced_accuracy", "roc_auc", "f1_weighted", "f1_macro"]
        if self.num_class > 2:
            metric_names.append("cohen_kappa")
        else:
            metric_names.append("pr_auc")
        return metric_names

    def _get_best_metric_config(self):
        raw_metric_name = str(getattr(self.args, "best_metric_name", "roc_auc")).strip()
        metric_name = raw_metric_name[4:] if raw_metric_name.startswith("val_") else raw_metric_name

        available_metrics = self._available_best_metric_names()
        if metric_name not in available_metrics:
            raise ValueError(
                f"Unsupported best_metric_name='{raw_metric_name}'. "
                f"Available metrics: {available_metrics}"
            )

        higher_is_better = metric_name != "loss"
        initial_best_metric = float("-inf") if higher_is_better else float("inf")
        return metric_name, higher_is_better, initial_best_metric

    def _run_validation(self):
        self._ensure_val_dataloader()
        return self.validation(self.val_dataloader, return_preds=True)

    def _calculate_class_weights(self):
        """
        Calculate class weights from training data for imbalanced datasets.
        Uses inverse frequency weighting: weight[i] = n_samples / (n_classes * count[i])

        Returns:
            List of class weights or None if train_dataloader is not available
        """
        if not hasattr(self, 'train_dataloader') or self.train_dataloader is None:
            return None

        # Collect all labels from training data
        all_labels = []
        try:
            for batch in self.train_dataloader:
                if 'labels' in batch:
                    labels = batch['labels']
                    if isinstance(labels, torch.Tensor):
                        labels_iter = labels.cpu().numpy().tolist()
                    else:
                        labels_iter = labels
                    all_labels.extend(
                        int(label)
                        for label in labels_iter
                        if 0 <= int(label) < int(self.num_class)
                    )
        except Exception as e:
            print(f"[WARNING] Could not calculate class weights: {e}")
            return None

        if len(all_labels) == 0:
            return None

        # Count class frequencies
        from collections import Counter
        class_counts = Counter(all_labels)

        # Calculate inverse frequency weights
        total_samples = len(all_labels)
        n_classes = self.num_class
        class_weights = []

        for i in range(n_classes):
            count = class_counts.get(i, 1)  # Avoid division by zero
            # Inverse frequency: more samples = lower weight
            weight = total_samples / (n_classes * count)
            class_weights.append(weight)

        # Normalize weights to have mean=1.0 (optional, helps with stability)
        mean_weight = np.mean(class_weights)
        class_weights = [w / mean_weight for w in class_weights]

        print(f"[CLASS WEIGHT] Class distribution: {dict(class_counts)}")
        print(f"[CLASS WEIGHT] Calculated weights (normalized): {[f'{w:.3f}' for w in class_weights]}")

        return class_weights

    def _reshape_batch_for_model(self, batch: Dict) -> Dict:
        """
        Reshape batch from (sessions, windows, C, T) to (B, C, T) for model input.
        Preserves all original batch information.

        Args:
            batch: Dict with 'timeseries' (sessions, windows, C, T) or (B*W, C, T) and all other fields

        Returns:
            Reshaped batch with timeseries (B, C, T)
        """
        # 원본 배치를 복사하여 모든 정보 보존
        reshaped_batch = batch.copy()

        # finetune_sample_split=True: dataloader already returns flat per-window batches
        # (timeseries[mod]: [B,C,T], input_mask: [B,T]), so skip reshape.
        if self.finetune_sample_split:
            return reshaped_batch

        # For multimodal classification
        timeseries_reshaped = {}
        sessions = None
        windows = None

        for mod, data in batch["timeseries"].items():
            # data: [sessions_per_batch, windows_per_session, C, T]
            if data.ndim != 4:
                raise ValueError(f"Expected timeseries[{mod}] to be 4D [S,W,C,T], got shape={tuple(data.shape)}")
            s, w, C, T = data.shape
            if sessions is None:
                sessions, windows = int(s), int(w)
            elif sessions != int(s) or windows != int(w):
                raise ValueError(
                    f"Inconsistent session/window dims across modalities: expected S={sessions},W={windows}, got S={int(s)},W={int(w)} for {mod}"
                )
            # Reshape to [B, C, T] where B = sessions * windows
            timeseries_reshaped[mod] = data.reshape(sessions * windows, C, T)

        # Reshape input_mask: [sessions_per_batch, windows_per_session, T] -> [B, T]
        input_mask = batch.get("input_mask", None)
        input_mask_reshaped = None
        if isinstance(input_mask, dict):
            input_mask_reshaped = {}
            for mod, mask in input_mask.items():
                if mask.ndim == 3:
                    s, w, t = mask.shape
                    if sessions is not None and (int(s) != sessions or int(w) != windows):
                        raise ValueError(
                            f"Inconsistent input_mask[{mod}] shape: expected [S={sessions},W={windows},T], got {tuple(mask.shape)}"
                        )
                    input_mask_reshaped[mod] = mask.reshape(sessions * windows, t)
                elif mask.ndim == 2:
                    # Already [B,T]
                    input_mask_reshaped[mod] = mask
                else:
                    raise ValueError(f"Unsupported input_mask[{mod}] shape={tuple(mask.shape)}")
        elif input_mask is not None:
            if hasattr(input_mask, "ndim") and input_mask.ndim == 3:
                input_mask_reshaped = input_mask.reshape(sessions * windows, input_mask.shape[-1])
            else:
                # Already [B,T]
                input_mask_reshaped = input_mask

        # Expand session-level labels [S] to window-level labels [S*W]
        labels = batch.get("labels", None)
        labels_reshaped = labels
        if labels is not None and sessions is not None and windows is not None:
            if not isinstance(labels, torch.Tensor):
                labels = torch.as_tensor(labels)
            if labels.ndim != 1:
                raise ValueError(f"Expected labels to be 1D, got shape={tuple(labels.shape)}")
            if labels.shape[0] == sessions:
                labels_reshaped = labels.repeat_interleave(windows)
            elif labels.shape[0] == sessions * windows:
                labels_reshaped = labels
            else:
                raise ValueError(
                    f"Label size mismatch: labels={labels.shape[0]}, sessions={sessions}, windows={windows}"
                )

        # Update reshaped fields
        reshaped_batch["timeseries"] = timeseries_reshaped
        if input_mask_reshaped is not None:
            reshaped_batch["input_mask"] = input_mask_reshaped
        if labels is not None:
            reshaped_batch["labels"] = labels_reshaped
        return reshaped_batch

    def _apply_input_modality_drop(self, batch: Dict) -> Dict:
        """
        Input-level modality ablation for analysis:
        physically remove selected modalities from batch dict before forward.
        """
        drop_modalities = getattr(self.args, "input_drop_modalities", None)
        if not drop_modalities:
            return batch

        if "timeseries" not in batch or not isinstance(batch["timeseries"], dict):
            return batch

        drop_set = {str(m) for m in drop_modalities}
        for mod in list(batch["timeseries"].keys()):
            if mod in drop_set:
                batch["timeseries"].pop(mod, None)

        if "input_mask" in batch and isinstance(batch["input_mask"], dict):
            for mod in list(batch["input_mask"].keys()):
                if mod in drop_set:
                    batch["input_mask"].pop(mod, None)

        if len(batch["timeseries"]) == 0:
            raise ValueError(
                f"All modalities were dropped by input_drop_modalities={sorted(drop_set)}. "
                "At least one modality must remain."
            )

        return batch

    def _move_batch_to_device(self, batch: Dict) -> Dict:
        """Move a classification batch to the configured device."""
        batch = batch.copy()

        for mod in batch["timeseries"].keys():
            batch["timeseries"][mod] = batch["timeseries"][mod].float().to(self.device)

        if "input_mask" in batch:
            if isinstance(batch["input_mask"], dict):
                for mod in batch["input_mask"].keys():
                    batch["input_mask"][mod] = batch["input_mask"][mod].long().to(self.device)
            else:
                batch["input_mask"] = batch["input_mask"].long().to(self.device)

        if "labels" in batch and isinstance(batch["labels"], torch.Tensor):
            batch["labels"] = batch["labels"].long().to(self.device)

        return batch

    def _infer_results_filename_stem(self) -> str:
        if hasattr(self.args, "dataset_name"):
            return self.args.dataset_name
        if hasattr(self.args, "biosignal_datasets"):
            return (
                "_".join(self.args.biosignal_datasets)
                if isinstance(self.args.biosignal_datasets, list)
                else self.args.biosignal_datasets
            )
        return "unknown"

    def _resolve_results_dir(self, results_dir: str, results_group_name: Optional[str] = None) -> tuple[str, Optional[str]]:
        group_name = results_group_name
        if group_name is None:
            group_name = getattr(self.args, "results_group_name", None)
        if group_name:
            results_dir = os.path.join(results_dir, str(group_name))
        os.makedirs(results_dir, exist_ok=True)
        return results_dir, group_name

    def validation(self, data_loader, return_preds: bool = False):
        """Validation loop for classification with comprehensive metrics."""
        losses = []
        all_preds = []
        all_labels = []
        all_scores = []  # For AUC calculations

        self.model.eval()
        with torch.no_grad():
            data_len = len(data_loader)
            for batch_idx, batch in enumerate(
                tqdm(data_loader, total=data_len, desc="Validation", file=sys.stderr)
            ):

                # Reshape batch from (sessions, windows, C, T) to (B, C, T) for model input
                batch = self._reshape_batch_for_model(batch)
                batch = self._apply_input_modality_drop(batch)

                # Move batch to device
                batch = self._move_batch_to_device(batch)
                labels = batch["labels"]

                device_type = self.device.type if isinstance(self.device, torch.device) else "cpu"
                use_amp = bool(self.args.use_amp) and device_type == "cuda"
                with torch.autocast(
                    device_type=device_type,
                    dtype=dtype_map(self.args.torch_dtype),
                    enabled=use_amp,
                ):
                    # Forward pass
                    outputs = self.model(batch)
                    logits = outputs["logits"]  # [B, num_class]
                    valid_mask = (labels >= 0) & (labels < self.num_class)
                    if not bool(valid_mask.any()):
                        continue
                    if not bool(valid_mask.all()):
                        logits = logits[valid_mask]
                        labels = labels[valid_mask]

                    # Compute loss
                    if self.num_class >= 2:
                        loss = self.criterion(logits, labels)
                    else:
                        loss = self.criterion(logits.squeeze(-1), labels.float())

                losses.append(loss.item())

                if return_preds:
                    if self.num_class >= 2:
                        # Multi-class classification
                        preds = torch.argmax(logits, dim=-1)
                        scores = torch.softmax(logits, dim=-1)
                        all_scores.append(scores.float().cpu().numpy())  # Convert BFloat16 to Float32
                    else:
                        # Binary classification
                        scores = torch.sigmoid(logits.squeeze(-1))
                        preds = (scores > 0.5).long()
                        all_scores.append(scores.float().cpu().numpy())  # Convert BFloat16 to Float32

                    all_preds.append(preds.cpu())
                    all_labels.append(labels.cpu())

        if not losses:
            raise ValueError(
                "Validation dataloader produced zero batches. "
                "This usually means the validation split is smaller than batch_size while "
                "drop_last=True, or the validation dataset is empty."
            )

        # Compute average loss
        avg_loss = np.mean(losses)
        self.model.train()
        self._apply_frozen_modules_eval()

        if return_preds:
            if not all_preds or not all_labels:
                raise ValueError(
                    "Validation ran without collecting any predictions. "
                    "Check whether the validation dataloader is empty or all batches were skipped."
                )

            all_preds = torch.cat(all_preds, dim=0).numpy()
            all_labels = torch.cat(all_labels, dim=0).numpy()

            # Compute comprehensive metrics
            metrics = {"loss": avg_loss}

            if self.num_class > 2:
                # Multi-class metrics
                all_scores = np.concatenate(all_scores, axis=0)

                metrics["accuracy"] = (all_preds == all_labels).mean()
                metrics["balanced_accuracy"] = balanced_accuracy_score(all_labels, all_preds)
                metrics["f1_weighted"] = f1_score(all_labels, all_preds, average='weighted')
                metrics["f1_macro"] = f1_score(all_labels, all_preds, average='macro')
                metrics["cohen_kappa"] = cohen_kappa_score(all_labels, all_preds)
                metrics["confusion_matrix"] = confusion_matrix(all_labels, all_preds)

                # Compute ROC AUC for multi-class (one-vs-rest)
                try:
                    # Check if all classes are present in labels
                    unique_labels = np.unique(all_labels)
                    if len(unique_labels) >= 2:
                        # Normalize per-row to ensure probabilities sum to 1.0 (avoids sklearn check error)
                        row_sums = all_scores.sum(axis=1, keepdims=True)
                        row_sums = np.where(row_sums == 0, 1.0, row_sums)  # avoid div-by-zero
                        all_scores_norm = all_scores / row_sums

                        metrics["roc_auc"] = roc_auc_score(
                            all_labels,
                            all_scores_norm,
                            multi_class='ovr',
                            average='weighted',
                            labels=np.arange(self.num_class)
                        )
                    else:
                        metrics["roc_auc"] = 0.0
                except Exception:
                    metrics["roc_auc"] = 0.0
            else:
                # Binary metrics (num_class==2 softmax head -> scores [N,2]; single-logit -> [N])
                stacked_scores = np.concatenate(all_scores, axis=0)
                if stacked_scores.ndim == 2 and stacked_scores.shape[1] >= 2:
                    pos_scores = stacked_scores[:, 1]
                else:
                    pos_scores = stacked_scores.reshape(-1)

                metrics["accuracy"] = (all_preds == all_labels).mean()
                metrics["balanced_accuracy"] = balanced_accuracy_score(all_labels, all_preds)
                metrics["f1_weighted"] = f1_score(all_labels, all_preds, average='weighted')
                metrics["f1_macro"] = f1_score(all_labels, all_preds, average='macro')
                try:
                    unique_labels = np.unique(all_labels)
                    if len(unique_labels) >= 2:
                        metrics["roc_auc"] = roc_auc_score(all_labels, pos_scores)
                        # PR-AUC
                        precision, recall, _ = precision_recall_curve(all_labels, pos_scores)
                        metrics["pr_auc"] = sklearn_auc(recall, precision)
                    else:
                        metrics["roc_auc"] = 0.0
                        metrics["pr_auc"] = 0.0
                except Exception:
                    metrics["roc_auc"] = 0.0
                    metrics["pr_auc"] = 0.0
                metrics["confusion_matrix"] = confusion_matrix(all_labels, all_preds)

            metrics["predictions"] = all_preds
            metrics["labels"] = all_labels

            return metrics
        else:
            return {"loss": avg_loss}

    def train(self):
        """Training loop for classification."""
        # Apply class weights if configured (must happen before label_smoothing rebuild).
        if getattr(self.args, "use_class_weights", False) and self.num_class >= 2:
            cw = self._calculate_class_weights()
            if cw is not None:
                weight_tensor = torch.tensor(cw, dtype=torch.float32, device=self.device)
                self.criterion = CrossEntropyLoss(
                    weight=weight_tensor,
                    label_smoothing=self.label_smoothing,
                ).to(self.device)
                print(f"[CLASS WEIGHT] Applied to CrossEntropyLoss (label_smoothing={self.label_smoothing})")

        # Apply label smoothing if needed (only when class weights were NOT just set above).
        elif self.label_smoothing > 0 and self.num_class >= 2:
            if not isinstance(self.criterion, CrossEntropyLoss) or self.criterion.label_smoothing == 0:
                self.criterion = CrossEntropyLoss(label_smoothing=self.label_smoothing).to(self.device)
                print(f"[LABEL SMOOTHING] Applied label_smoothing={self.label_smoothing}")

        # ------------------------------------------------------------------
        # Eval-only mode:
        # Load an existing best checkpoint and run evaluation only (no training).
        # ------------------------------------------------------------------
        if bool(getattr(self.args, "eval_only", False)):
            if self.args.ddp and getattr(self.args, "local_rank", 0) != 0:
                return self.model

            self.run_name = self.args.run_name if hasattr(self.args, "run_name") else "run"
            path = os.path.join(self.args.checkpoint_path, self.run_name)

            # Generate custom filename same as training
            if getattr(self.args, "custom_checkpoint_filename", None):
                custom_filename = self.args.custom_checkpoint_filename
            else:
                modalities_str = "_".join(sorted(getattr(self.args, "modalities", [])))
                custom_filename = f"Classification_{modalities_str.upper()}"

            # Allow direct override if user provides a path
            override_path = getattr(self.args, "eval_checkpoint_path", None)
            # Best checkpoint is a SINGLE file (no step suffix):
            #   "{custom_filename}_best_checkpoint.pth"
            best_model_path = os.path.join(path, f"{custom_filename}_best_checkpoint.pth")
            # Supported forms:
            # - null/None/"auto"/"best": use {checkpoint_path}/{run_name}/{custom_filename}_best_checkpoint.pth
            # - "SomeRunName": treat as run_name and use {checkpoint_path}/SomeRunName/{custom_filename}_best_checkpoint.pth
            # - "/abs/path/to/file.pth" or "relative/path/to/file.pth": use as explicit file path
            if override_path is not None:
                s = str(override_path).strip()
                if s and s.lower() not in {"auto", "best", "none", "null"}:
                    if ("/" not in s) and (not s.endswith(".pth")) and (not os.path.isabs(s)):
                        # run_name shorthand
                        best_model_path = os.path.join(self.args.checkpoint_path, s, f"{custom_filename}_best_checkpoint.pth")
                    else:
                        best_model_path = s

            print("\n" + "=" * 60)
            print("EVAL-ONLY MODE: load checkpoint and evaluate")
            print(f"run_name: {self.run_name}")
            print(f"checkpoint: {best_model_path}")
            print("=" * 60)

            if not os.path.exists(best_model_path):
                raise FileNotFoundError(f"[EVAL-ONLY] checkpoint not found: {best_model_path}")

            self.model.to(self.device)
            checkpoint = load_checkpoint(best_model_path, map_location=self.device)
            load_compatible_state_dict(self.model, checkpoint, context=best_model_path)

            eval_loader, eval_split = self._resolve_eval_loader(
                getattr(self.args, "eval_split", "test")
            )
            eval_results = self.validation(eval_loader, return_preds=True)
            print(f"Final {eval_split.capitalize()} Results (eval-only):")
            print(f"  Loss: {eval_results['loss']:.6f}")
            print(f"  Accuracy: {eval_results['accuracy']:.4f}")
            print(f"  Balanced Accuracy: {eval_results['balanced_accuracy']:.4f}")
            if self.num_class > 2:
                print(f"  F1 (weighted): {eval_results['f1_weighted']:.4f}")
                print(f"  F1 (macro): {eval_results['f1_macro']:.4f}")
                print(f"  Cohen's Kappa: {eval_results['cohen_kappa']:.4f}")
                print(f"  ROC-AUC: {eval_results.get('roc_auc', 0.0):.4f}")
                print(f"  Confusion Matrix:\n{eval_results['confusion_matrix']}")
            else:
                print(f"  F1 (weighted): {eval_results['f1_weighted']:.4f}")
                print(f"  F1 (macro): {eval_results['f1_macro']:.4f}")
                print(f"  ROC-AUC: {eval_results['roc_auc']:.4f}")
                print(f"  PR-AUC: {eval_results['pr_auc']:.4f}")
                print(f"  Confusion Matrix:\n{eval_results['confusion_matrix']}")

            # Log to wandb/logger if available
            try:
                self.logger.log(
                    {f"eval_only_{eval_split}_roc_auc": float(eval_results.get("roc_auc", 0.0))}
                )
            except Exception:
                pass

            results_dir = os.path.join("results/evaluation", f"eval_only_{eval_split}")
            make_dir_if_not_exists(results_dir, verbose=True)
            self._save_test_results(eval_results, results_dir, split_name=eval_split)

            return self.model

        # Only initialize wandb and create run_name in main process (rank 0)
        if not self.args.ddp or self.args.local_rank == 0:
            self.run_name = self.args.run_name
        else:
            self.run_name = "ddp_worker"

        path = os.path.join(self.args.checkpoint_path, self.run_name)

        # Only create directory in main process
        if not self.args.ddp or self.args.local_rank == 0:
            make_dir_if_not_exists(path, verbose=True)

        # Create results directory for evaluation logs
        results_dir = "results/evaluation"
        if not self.args.ddp or self.args.local_rank == 0:
            make_dir_if_not_exists(results_dir, verbose=True)

        # Log train label distribution once (rank0 only)
        if (not self.args.ddp) or (self.args.local_rank == 0):
            try:
                # Use the actual train_dataloader with its collate function
                label_counts = np.zeros(self.num_class, dtype=np.int64)
                sample_count = 0
                max_samples = 1000  # Sample first 1000 batches to avoid long delay

                for b in self.train_dataloader:
                    lbl = b["labels"]
                    if hasattr(lbl, "cpu"):
                        lbl = lbl.cpu().numpy()
                    elif isinstance(lbl, torch.Tensor):
                        lbl = lbl.numpy()
                    label_counts += np.bincount(lbl.astype(int), minlength=self.num_class)
                    sample_count += len(lbl)
                    if sample_count >= max_samples:
                        break

                total = label_counts.sum()
                if total > 0:
                    ratios = (label_counts / total).round(4)
                    print(f"[INFO] Train label counts (sampled {sample_count} samples): {label_counts.tolist()}, total={int(total)}")
                    print(f"[INFO] Train label ratios: {ratios.tolist()}")
                else:
                    print("[WARN] Train label distribution: total count is zero")
            except Exception as e:
                import traceback
                print(f"[WARN] Failed to log train label distribution: {e}")
                traceback.print_exc()

        # Move model to device and wrap with DDP BEFORE optimizer initialization
        # This ensures optimizer registers all parameters including DDP-wrapped ones
        if self.args.ddp:
            self.model.to(self.device)
            current_device_index = torch.cuda.current_device()
            self.model = torch.nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[current_device_index],
                output_device=current_device_index,
                static_graph=False,
                find_unused_parameters=True,
                broadcast_buffers=False,
                gradient_as_bucket_view=True
            )
        else:
            self.model.to(self.device)

        # Initialize optimizer AFTER DDP wrapping to ensure all parameters are registered
        self.optimizer = self._select_optimizer()
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.args.use_amp)
        self._init_lr_scheduler()

        # Generate custom filename
        custom_ckpt_name = getattr(self.args, "custom_checkpoint_filename", None)
        if custom_ckpt_name:
            custom_filename = custom_ckpt_name
        else:
            modalities_str = "_".join(sorted(self.args.modalities))
            custom_filename = f"Classification_{modalities_str.upper()}"

        opt_steps = 0
        cur_epoch = 0

        best_metric_name, higher_is_better, best_val_metric = self._get_best_metric_config()
        early_stopping_patience = int(getattr(self.args, "early_stopping_patience", 0))
        early_stopping_min_delta = float(getattr(self.args, "early_stopping_min_delta", 0.0))
        use_early_stopping = (
            early_stopping_patience > 0
            and not bool(getattr(self.args, "skip_validation", False))
        )
        no_improve_epochs = 0
        if not self.args.ddp or self.args.local_rank == 0:
            print(
                f"[BEST METRIC] Tracking '{best_metric_name}' "
                f"(higher_is_better={higher_is_better})"
            )
            if use_early_stopping:
                print(
                    f"[EARLY STOP] Enabled on '{best_metric_name}' "
                    f"(patience={early_stopping_patience}, min_delta={early_stopping_min_delta})"
                )

        # Handle max_opt_steps being None (unlimited steps)
        max_steps = self.args.max_opt_steps if self.args.max_opt_steps > 0 else float('inf')

        while opt_steps < max_steps and cur_epoch < self.args.max_epoch:
            should_stop_early = False
            self.model.train()
            self._apply_frozen_modules_eval()

            if self.args.ddp and hasattr(self.train_dataloader.sampler, 'set_epoch'):
                self.train_dataloader.sampler.set_epoch(cur_epoch)

            # Create tqdm progress bar with postfix for loss/accuracy
            pbar = tqdm(
                self.train_dataloader,
                total=len(self.train_dataloader),
                desc=f"Epoch {cur_epoch}",
                file=sys.stderr
            )

            for batch_idx, batch in enumerate(pbar):
                did_step = self._process_single_batch(batch, opt_steps, cur_epoch, path, custom_filename, pbar)
                if not did_step:
                    continue
                opt_steps += 1

                # Check max_opt_steps - break from inner loop
                if opt_steps >= max_steps:
                    break

            # Close progress bar
            pbar.close()

            cur_epoch += 1


            # Validation at end of epoch (rank0 only for DDP)
            if not self.args.skip_validation and (not self.args.ddp or self.args.local_rank == 0):
                self._ensure_val_dataloader()
                val_results = self.validation(self.val_dataloader, return_preds=True)

                # Only rank 0 processes and logs results
                if not self.args.ddp or self.args.local_rank == 0:

                    # Prepare logging dict with all available metrics
                    log_dict = self._build_val_log_dict(val_results)
                    log_dict["epoch"] = cur_epoch

                    if self.num_class > 2:
                        # Multi-class metrics
                        print(f"\nEpoch {cur_epoch} Validation:")
                        print(f"  Loss: {val_results['loss']:.6f}")
                        print(f"  Accuracy: {val_results['accuracy']:.4f}")
                        print(f"  Balanced Accuracy: {val_results['balanced_accuracy']:.4f}")
                        print(f"  F1 (weighted): {val_results['f1_weighted']:.4f}")
                        print(f"  F1 (macro): {val_results['f1_macro']:.4f}")
                        print(f"  Cohen's Kappa: {val_results['cohen_kappa']:.4f}")
                        print(f"  ROC-AUC: {val_results.get('roc_auc', 0.0):.4f}")
                        print(f"  Confusion Matrix:\n{val_results['confusion_matrix']}")
                    else:
                        # Binary classification metrics
                        print(f"\nEpoch {cur_epoch} Validation:")
                        print(f"  Loss: {val_results['loss']:.6f}")
                        print(f"  Accuracy: {val_results['accuracy']:.4f}")
                        print(f"  Balanced Accuracy: {val_results['balanced_accuracy']:.4f}")
                        print(f"  F1 (weighted): {val_results['f1_weighted']:.4f}")
                        print(f"  F1 (macro): {val_results['f1_macro']:.4f}")
                        print(f"  ROC-AUC: {val_results['roc_auc']:.4f}")
                        print(f"  PR-AUC: {val_results['pr_auc']:.4f}")
                        print(f"  Confusion Matrix:\n{val_results['confusion_matrix']}")

                    if getattr(self, "logger", None) is not None:
                        self.logger.log(log_dict)

                    # Save best model based on the configured validation metric.
                    if best_metric_name not in val_results:
                        raise KeyError(
                            f"Configured best_metric_name='{best_metric_name}' is not present in "
                            f"validation results. Available keys: {sorted(val_results.keys())}"
                        )
                    current_metric = float(val_results[best_metric_name])
                    if higher_is_better:
                        is_best = current_metric > (best_val_metric + early_stopping_min_delta)
                    else:
                        is_best = current_metric < (best_val_metric - early_stopping_min_delta)

                    if is_best:
                        best_val_metric = current_metric
                        no_improve_epochs = 0
                        print(f"\n New best {best_metric_name}: {best_val_metric:.6f}")
                        self.save_model(
                            self.model, path, opt_steps, self.optimizer, self.scaler,
                            custom_filename=f"{custom_filename}_best"
                        )
                        # Keep exactly ONE best checkpoint file (no step suffix).
                        # Move the just-saved step checkpoint into a stable path.
                        try:
                            src = os.path.join(path, f"{custom_filename}_best_checkpoint_{opt_steps}.pth")
                            dst = os.path.join(path, f"{custom_filename}_best_checkpoint.pth")
                            if os.path.exists(src):
                                os.replace(src, dst)  # atomic rename on same filesystem
                        except Exception:
                            pass
                    elif use_early_stopping:
                        no_improve_epochs += 1
                        if no_improve_epochs >= early_stopping_patience:
                            should_stop_early = True
                            print(
                                f"[EARLY STOP] Triggered at epoch {cur_epoch} "
                                f"(best {best_metric_name}={best_val_metric:.6f})"
                            )

            # Synchronize all ranks after validation
            if self.args.ddp:
                if dist.is_available() and dist.is_initialized():
                    stop_tensor = torch.tensor(
                        int(should_stop_early),
                        device=self.device,
                        dtype=torch.int32,
                    )
                    dist.broadcast(stop_tensor, src=0)
                    should_stop_early = bool(stop_tensor.item())
                    dist.barrier()

            # Check if reached max steps - break from outer loop
            if opt_steps >= max_steps:
                print(f"\nReached max_opt_steps ({self.args.max_opt_steps}). Stopping training.")
                break
            if should_stop_early:
                print(f"\nEarly stopping triggered on {best_metric_name}. Stopping training.")
                break

        # Final evaluation on test set - only in main process
        if not self.args.ddp or self.args.local_rank == 0:
            print("\n" + "="*60)
            print(f"Final Test Evaluation (Loading Best Model based on {best_metric_name})")
            print("="*60)

            # Load best model checkpoint
            best_model_path = os.path.join(path, f"{custom_filename}_best_checkpoint.pth")
            if os.path.exists(best_model_path):
                print(f"Loading best model from: {best_model_path}")
                checkpoint = load_checkpoint(best_model_path, map_location=self.device)
                load_compatible_state_dict(self.model, checkpoint, context=best_model_path)
                print(f"Best model loaded (best {best_metric_name}: {best_val_metric:.6f})")
            else:
                print(f"Warning: Best model not found at {best_model_path}, using last model")

            # In DDP mode, eval dataloaders are initialized lazily (rank0 only).
            # Ensure test_dataloader exists before calling validation().
            self._ensure_test_dataloader()
            test_results = self.validation(self.test_dataloader, return_preds=True)

            # Log final test results
            print("Final Test Results:")
            print(f"  Loss: {test_results['loss']:.6f}")
            print(f"  Accuracy: {test_results['accuracy']:.4f}")
            print(f"  Balanced Accuracy: {test_results['balanced_accuracy']:.4f}")

            if self.num_class > 2:
                print(f"  F1 (weighted): {test_results['f1_weighted']:.4f}")
                print(f"  F1 (macro): {test_results['f1_macro']:.4f}")
                print(f"  Cohen's Kappa: {test_results['cohen_kappa']:.4f}")
                print(f"  ROC-AUC: {test_results.get('roc_auc', 0.0):.4f}")
                print(f"  Confusion Matrix:\n{test_results['confusion_matrix']}")
            else:
                print(f"  F1 (weighted): {test_results['f1_weighted']:.4f}")
                print(f"  F1 (macro): {test_results['f1_macro']:.4f}")
                print(f"  ROC-AUC: {test_results['roc_auc']:.4f}")
                print(f"  PR-AUC: {test_results['pr_auc']:.4f}")
                print(f"  Confusion Matrix:\n{test_results['confusion_matrix']}")

            # Save test results to file
            self._save_test_results(test_results, results_dir)
        # Note: no final barrier here. Rank 0 runs the test eval alone and
        # non-zero ranks exit immediately after the train loop; a barrier
        # would otherwise block non-zero ranks on Gloo until the Gloo TCP
        # timeout, which has hung runs with long test evals.
        print(f"\nTraining completed: {cur_epoch} epochs, {opt_steps} steps")

        # Cleanup - only in main process
        if not self.args.ddp or self.args.local_rank == 0:
            try:
                wandb.finish()
            except Exception:
                pass

        try:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        except Exception:
            pass

        # DDP cleanup - all ranks
        if self.args.ddp:
            keep_pg = bool(getattr(self.args, "keep_ddp_process_group", False))
            if not keep_pg:
                if dist.is_available() and dist.is_initialized():
                    try:
                        dist.destroy_process_group()
                    except Exception:
                        pass
                sys.exit(0)

        return self.model

    def _process_single_batch(self, batch, opt_steps, cur_epoch, path, custom_filename, pbar=None):
        """Process a single batch for classification."""
        self.optimizer.zero_grad(set_to_none=True)

        # Reshape batch from (sessions, windows, C, T) to (B, C, T) for model input
        batch = self._reshape_batch_for_model(batch)
        batch = self._apply_input_modality_drop(batch)

        batch = self._move_batch_to_device(batch)
        labels = batch["labels"]

        device_type = self.device.type if isinstance(self.device, torch.device) else "cpu"
        use_amp = bool(self.args.use_amp) and device_type == "cuda"
        with torch.autocast(
            device_type=device_type,
            dtype=dtype_map(self.args.torch_dtype),
            enabled=use_amp,
        ):
            # Forward pass
            outputs = self.model(batch)
            logits = outputs["logits"]  # [B, num_class]
            valid_mask = (labels >= 0) & (labels < self.num_class)
            if not bool(valid_mask.any()):
                return False
            if not bool(valid_mask.all()):
                logits = logits[valid_mask]
                labels = labels[valid_mask]

            # Debug: Check logits range and batch label distribution (first few steps only)
            # Only when args.debug=True to avoid noisy stdout.
            if getattr(self.args, "debug", False) and opt_steps < 3 and (not self.args.ddp or self.args.local_rank == 0):
                with torch.no_grad():
                    logits_min = logits.min().item()
                    logits_max = logits.max().item()
                    logits_mean = logits.mean().item()
                    logits_std = logits.std().item()
                    probs = torch.softmax(logits, dim=-1)
                    probs_max = probs.max(dim=-1)[0].mean().item()
                    preds = torch.argmax(logits, dim=-1)

                    # Check batch label distribution
                    labels_np = labels.cpu().numpy()
                    unique_labels, label_counts = np.unique(labels_np, return_counts=True)

                    print(f"[DEBUG] Step {opt_steps}: logits range=[{logits_min:.3f}, {logits_max:.3f}], mean={logits_mean:.3f}, std={logits_std:.3f}")
                    print(f"[DEBUG] Step {opt_steps}: max_prob={probs_max:.3f}, batch_size={len(labels)}")
                    print(f"[DEBUG] Step {opt_steps}: batch labels - unique={unique_labels.tolist()}, counts={label_counts.tolist()}")
                    print(f"[DEBUG] Step {opt_steps}: batch preds - unique={np.unique(preds.cpu().numpy(), return_counts=True)[0].tolist()}, counts={np.unique(preds.cpu().numpy(), return_counts=True)[1].tolist()}")
                    print(f"[DEBUG] Step {opt_steps}: accuracy={((preds == labels).float().mean().item()):.4f}")

            # Compute loss (keep inside autocast context for numerical stability)
            if self.num_class >= 2:
                loss = self.criterion(logits, labels)
            else:
                loss = self.criterion(logits.squeeze(-1), labels.float())

        # Only log in main process
        if not self.args.ddp or self.args.local_rank == 0:
            # Compute accuracy
            if self.num_class >= 2:
                preds = torch.argmax(logits, dim=-1)
            else:
                preds = (torch.sigmoid(logits.squeeze(-1)) > 0.5).long()

            accuracy = (preds == labels).float().mean().item()

            log_dict = {
                "step_train_loss": loss.item(),
                "step_train_accuracy": accuracy,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
            }

            # Log window logits if available
            if "window_logits" in outputs:
                log_dict["num_windows"] = outputs["window_logits"].shape[1]

            # Update tqdm postfix with loss and accuracy
            if pbar is not None:
                pbar.set_postfix({
                    'Loss': f"{loss.item():.6f}",
                    'Acc': f"{accuracy:.4f}"
                })

            if getattr(self, "logger", None) is not None:
                self.logger.log(log_dict)

        if self.args.debug and opt_steps >= 1:
            self.debug_model_outputs(loss, outputs, batch)

        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_norm)
        self.scaler.step(self.optimizer)
        self.scaler.update()

        if opt_steps % self.args.checkpoint_interval == 0:
            if not self.args.ddp or self.args.local_rank == 0:
                if getattr(self, "logger", None) is not None:
                    self.logger.alert(
                        title="Saving model",
                        text=f"Saving model after {opt_steps} steps",
                        level=AlertLevel.INFO,
                    )
                self.save_model(
                    self.model, path, opt_steps, self.optimizer, self.scaler,
                    custom_filename=custom_filename
                )

        self.lr_scheduler.step(cur_epoch=cur_epoch, cur_step=opt_steps)
        return True

    def evaluate_model(self):
        """Evaluate model on validation set with comprehensive metrics."""
        if self.args.skip_validation:
            return MetricsStore(val_loss=None)
        val_results = self._run_validation()
        return MetricsStore(val_loss=val_results["loss"])

    def evaluate_and_log(self):
        """Evaluate and log comprehensive metrics."""
        if self.args.skip_validation:
            return None
        val_results = self._run_validation()
        log_dict = self._build_val_log_dict(val_results)

        if self.logger is not None:
            self.logger.log(log_dict)
        return val_results

    def _freeze_encoder(self):
        """Freeze modality encoders."""
        target_model = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(target_model, 'modality_encoders'):
            for _, modality_encoder in target_model.modality_encoders.items():
                for param in modality_encoder.parameters():
                    param.requires_grad = False
        if hasattr(target_model, 'encoder'):
            for param in target_model.encoder.parameters():
                param.requires_grad = False

    def _freeze_biosynergy_module(self):
        """Freeze full BioSynergy fusion stack (token extractor + cross-modal)."""
        target_model = self.model.module if hasattr(self.model, "module") else self.model
        if hasattr(target_model, "biosynergy_module"):
            for param in target_model.biosynergy_module.parameters():
                param.requires_grad = False

    def _apply_frozen_modules_eval(self):
        """Keep frozen BioSynergy feature extractors deterministic after model.train()."""
        target_model = self.model.module if hasattr(self.model, "module") else self.model

        freeze_encoder = bool(getattr(self.args, "freeze_modality_encoder", False)) or bool(
            getattr(target_model, "freeze_modality_encoder", False)
        )
        if freeze_encoder:
            if hasattr(target_model, "modality_encoders"):
                for modality_encoder in target_model.modality_encoders.values():
                    modality_encoder.eval()
            if hasattr(target_model, "encoder"):
                target_model.encoder.eval()

        if bool(getattr(self.args, "freeze_biosynergy_module", False)):
            if hasattr(target_model, "biosynergy_module"):
                target_model.biosynergy_module.eval()

    def _print_trainable_params(self):
        """Print detailed trainable parameter status."""
        print("\n" + "="*60)
        print("Trainable Parameter Summary")
        print("="*60)

        total_params = 0
        trainable_params = 0
        frozen_params = 0

        # Count by component
        component_stats = {
            "Encoder (ModalityEncoders)": {"total": 0, "trainable": 0},
            "Cross-Modal": {"total": 0, "trainable": 0},
            "Head": {"total": 0, "trainable": 0},
        }

        for name, param in self.model.named_parameters():
            total_params += param.numel()

            if param.requires_grad:
                trainable_params += param.numel()
            else:
                frozen_params += param.numel()

            # Categorize by component
            if 'modality_encoders' in name or '.encoder.' in name or name.startswith('encoder.'):
                component_stats["Encoder (ModalityEncoders)"]["total"] += param.numel()
                if param.requires_grad:
                    component_stats["Encoder (ModalityEncoders)"]["trainable"] += param.numel()
            elif 'cross_modal' in name or 'couplers' in name or 'head_R' in name or 'head_S' in name or 'head_U' in name:
                component_stats["Cross-Modal"]["total"] += param.numel()
                if param.requires_grad:
                    component_stats["Cross-Modal"]["trainable"] += param.numel()
            elif 'head' in name or 'cls_head' in name:
                component_stats["Head"]["total"] += param.numel()
                if param.requires_grad:
                    component_stats["Head"]["trainable"] += param.numel()

        print(f"  Total:     {total_params:>12,} params")
        print(f"  Trainable: {trainable_params:>12,} params ({(trainable_params/total_params)*100:>5.1f}%)")
        print(f"  Frozen:    {frozen_params:>12,} params ({(frozen_params/total_params)*100:>5.1f}%)")
        print("="*60 + "\n")

    def _save_test_results(self, test_results, results_dir, split_name: str = "test"):
        """Save split evaluation results to file in results/evaluation directory."""
        seed = getattr(self.args, "seed", 42)
        results_group_name = getattr(self.args, "results_group_name", None)
        split_label = str(split_name or "test").strip().lower()

        results_dir, _ = self._resolve_results_dir(results_dir, results_group_name=results_group_name)
        filename_stem = self._infer_results_filename_stem()
        filepath = os.path.join(results_dir, f"{filename_stem}.txt")

        results_str = ", ".join(
            [f"{k}: {v:.4f}" for k, v in test_results.items() if isinstance(v, (int, float))]
        )

        with open(filepath, "a", encoding="utf-8") as f:
            f.write(f"seed: {seed} || {split_label} Results: {results_str}\n")

        print(f"{split_label.capitalize()} results saved to {filepath}")
