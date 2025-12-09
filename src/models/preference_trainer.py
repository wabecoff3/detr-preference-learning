"""
Self-Training Preference Trainer for DETR.

Uses binary Oracle feedback to train DETR:
- Good predictions: self-reinforce (use prediction as its own target)
- Bad predictions: push toward "empty" class (no localization loss)

The key insight: we only have binary feedback, no GT boxes.
For good predictions, the model's own output becomes the target.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torchvision.ops import generalized_box_iou, box_convert
import os
import sys
from tqdm.auto import tqdm
from typing import Optional, Dict, List
import numpy as np

from datasets.oracle import DetectionOracle, PerObjectFeedback, MultiSignalFeedback, SignalType
from evaluate import evaluate_model, DetectionMetrics, OracleMetrics


class PreferenceTrainer:
    """
    Trains DETR using binary preference feedback from an Oracle.

    Training strategy:
    1. For "good" predictions (Oracle says correct):
       - Classification: reinforce the predicted class
       - Localization: self-supervised loss to maintain current position
         (small L1 loss with target = detached prediction)

    2. For "bad" predictions (Oracle says incorrect):
       - Classification: push toward "empty" class
       - Localization: no loss (we don't know where it should be)

    Args:
        model: DETR model to train
        oracle: DetectionOracle for providing feedback
        train_loader: Training data loader
        val_loader: Validation data loader (optional)
        device: Training device
        epochs: Number of training epochs
        empty_class_id: Class ID for "no object"
        good_class_weight: Weight for classification loss on good predictions
        bad_class_weight: Weight for classification loss on bad predictions
        self_reinforce_weight: Weight for self-reinforcement localization loss
        confidence_threshold: Only train on predictions with confidence above this
    """

    def __init__(
        self,
        model: nn.Module,
        oracle: DetectionOracle,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader],
        device: torch.device,
        epochs: int = 100,
        empty_class_id: int = 0,
        good_class_weight: float = 1.0,
        bad_class_weight: float = 1.0,
        self_reinforce_weight: float = 0.1,
        confidence_threshold: float = 0.0,
        lr: float = 1e-4,
        backbone_lr: float = 1e-5,
        weight_decay: float = 1e-4,
        freeze_backbone: bool = True,
        log_freq: int = 5,
        save_freq: int = 20,
        checkpoint_dir: str = "ckpts",
    ):
        self.model = model.to(device)
        self.oracle = oracle
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.empty_class_id = empty_class_id
        self.good_class_weight = good_class_weight
        self.bad_class_weight = bad_class_weight
        self.self_reinforce_weight = self_reinforce_weight
        self.confidence_threshold = confidence_threshold
        self.log_freq = log_freq
        self.save_freq = save_freq
        self.checkpoint_dir = checkpoint_dir

        # History
        self.hist = {
            "total_loss": [],
            "good_class_loss": [],
            "bad_class_loss": [],
            "self_reinforce_loss": [],
            "num_good": [],
            "num_bad": [],
            "good_ratio": [],
        }

        # Setup optimizer
        backbone_params = [p for n, p in model.named_parameters() if "backbone." in n]
        transformer_params = [p for n, p in model.named_parameters() if "backbone." not in n]

        if freeze_backbone:
            print("Freezing CNN backbone...")
            for p in model.backbone.parameters():
                p.requires_grad = False

        self.optimizer = AdamW(
            [
                {"params": transformer_params, "lr": lr},
                {"params": backbone_params, "lr": backbone_lr},
            ],
            weight_decay=weight_decay,
        )

        # Log trainable parameters
        nparams = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
        print(f"DETR trainable parameters: {nparams:.1f}M")

        os.makedirs(checkpoint_dir, exist_ok=True)

    def compute_preference_loss(
        self,
        class_logits: torch.Tensor,  # (B, N, num_classes)
        bbox_preds: torch.Tensor,    # (B, N, 4) - already sigmoided
        gt_boxes: torch.Tensor,      # (B, M, 4)
        gt_classes: torch.Tensor,    # (B, M)
        gt_masks: torch.Tensor,      # (B, M)
    ) -> Dict[str, torch.Tensor]:
        """
        Compute preference-based loss for a batch.

        Note: We use gt_boxes/gt_classes ONLY for Oracle feedback,
        NOT as direct regression targets.
        """
        batch_size = class_logits.shape[0]
        num_queries = class_logits.shape[1]

        # Get predicted classes
        class_probs = F.softmax(class_logits, dim=-1)
        pred_classes = class_probs.argmax(dim=-1)  # (B, N)
        pred_confidence = class_probs.max(dim=-1).values  # (B, N)

        # Accumulators - use requires_grad=True so backward works even if no predictions
        total_good_class_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_bad_class_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_self_reinforce_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_good = 0
        total_bad = 0

        for i in range(batch_size):
            # Filter by confidence threshold
            confident_mask = pred_confidence[i] > self.confidence_threshold
            non_empty_mask = pred_classes[i] != self.empty_class_id
            active_mask = confident_mask & non_empty_mask

            if not active_mask.any():
                continue

            # Get Oracle feedback for active predictions
            active_boxes = bbox_preds[i][active_mask]
            active_classes = pred_classes[i][active_mask]

            feedback = self.oracle.get_per_object_feedback(
                active_boxes,
                active_classes,
                gt_boxes[i].to(self.device),
                gt_classes[i].to(self.device),
                gt_masks[i].to(self.device),
            )

            # Map back to full query indices
            active_indices = torch.where(active_mask)[0]
            good_query_indices = active_indices[feedback.is_good]
            bad_query_indices = active_indices[~feedback.is_good]

            num_good = len(good_query_indices)
            num_bad = len(bad_query_indices)
            total_good += num_good
            total_bad += num_bad

            # Loss for GOOD predictions
            if num_good > 0:
                # Classification: reinforce predicted class
                good_logits = class_logits[i, good_query_indices]  # (num_good, num_classes)
                good_pred_classes = pred_classes[i, good_query_indices]  # (num_good,)
                good_class_loss = F.cross_entropy(good_logits, good_pred_classes)
                total_good_class_loss = total_good_class_loss + good_class_loss

                # Localization: self-reinforcement
                # The prediction is "good", so we want to keep it stable
                # Use detached prediction as target
                good_boxes = bbox_preds[i, good_query_indices]  # (num_good, 4)
                good_boxes_target = good_boxes.detach()

                # Small L1 loss to maintain position (acts as regularization)
                self_reinforce_loss = F.l1_loss(good_boxes, good_boxes_target)
                total_self_reinforce_loss = total_self_reinforce_loss + self_reinforce_loss

            # Loss for BAD predictions
            if num_bad > 0:
                # Classification: push toward empty class
                bad_logits = class_logits[i, bad_query_indices]  # (num_bad, num_classes)
                bad_targets = torch.full(
                    (num_bad,), self.empty_class_id,
                    dtype=torch.long, device=self.device
                )
                bad_class_loss = F.cross_entropy(bad_logits, bad_targets)
                total_bad_class_loss = total_bad_class_loss + bad_class_loss

                # Localization: NO LOSS
                # We don't know where these boxes should be

        # Normalize by batch size
        if batch_size > 0:
            total_good_class_loss = total_good_class_loss / batch_size
            total_bad_class_loss = total_bad_class_loss / batch_size
            total_self_reinforce_loss = total_self_reinforce_loss / batch_size

        # Combine losses
        total_loss = (
            self.good_class_weight * total_good_class_loss +
            self.bad_class_weight * total_bad_class_loss +
            self.self_reinforce_weight * total_self_reinforce_loss
        )

        return {
            "total_loss": total_loss,
            "good_class_loss": total_good_class_loss,
            "bad_class_loss": total_bad_class_loss,
            "self_reinforce_loss": total_self_reinforce_loss,
            "num_good": total_good,
            "num_bad": total_bad,
        }

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()

        epoch_losses = {
            "total_loss": [],
            "good_class_loss": [],
            "bad_class_loss": [],
            "self_reinforce_loss": [],
            "num_good": [],
            "num_bad": [],
        }

        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.epochs}",
            leave=False,
            file=sys.stdout,
        )

        for batch_idx, (images, (gt_classes, gt_boxes, gt_masks, _)) in enumerate(pbar):
            images = images.to(self.device)

            # Forward pass
            class_logits, bbox_preds = self.model(images)

            # Use final decoder layer
            class_logits = class_logits[:, -1, :]  # (B, N, num_classes)
            bbox_preds = bbox_preds[:, -1, :].sigmoid()  # (B, N, 4)

            # Compute preference loss
            losses = self.compute_preference_loss(
                class_logits, bbox_preds, gt_boxes, gt_classes, gt_masks
            )

            # Backward pass
            self.optimizer.zero_grad()
            losses["total_loss"].backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
            self.optimizer.step()

            # Record losses
            for key in epoch_losses:
                if key in ["num_good", "num_bad"]:
                    epoch_losses[key].append(losses[key])
                else:
                    epoch_losses[key].append(losses[key].item())

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{losses['total_loss'].item():.4f}",
                "good": losses["num_good"],
                "bad": losses["num_bad"],
            })

        # Compute epoch averages
        avg_losses = {}
        for key in epoch_losses:
            avg_losses[key] = np.mean(epoch_losses[key])

        return avg_losses

    def train(self):
        """Main training loop."""
        print(f"Starting preference training for {self.epochs} epochs...")
        print(f"Oracle IoU threshold: {self.oracle.iou_threshold}")
        print(f"Weights - good_class: {self.good_class_weight}, bad_class: {self.bad_class_weight}, self_reinforce: {self.self_reinforce_weight}")

        for epoch in range(self.epochs):
            # Train
            avg_losses = self.train_epoch(epoch)

            # Log
            if (epoch + 1) % self.log_freq == 0:
                good_ratio = avg_losses["num_good"] / max(avg_losses["num_good"] + avg_losses["num_bad"], 1)

                print(f"Epoch {epoch+1}/{self.epochs}")
                print(f"  Total Loss: {avg_losses['total_loss']:.4f}")
                print(f"  Good Class Loss: {avg_losses['good_class_loss']:.4f}")
                print(f"  Bad Class Loss: {avg_losses['bad_class_loss']:.4f}")
                print(f"  Self-Reinforce Loss: {avg_losses['self_reinforce_loss']:.4f}")
                print(f"  Good/Bad ratio: {good_ratio:.2%} ({avg_losses['num_good']:.0f}/{avg_losses['num_bad']:.0f})")

                # Save to history
                self.hist["total_loss"].append(avg_losses["total_loss"])
                self.hist["good_class_loss"].append(avg_losses["good_class_loss"])
                self.hist["bad_class_loss"].append(avg_losses["bad_class_loss"])
                self.hist["self_reinforce_loss"].append(avg_losses["self_reinforce_loss"])
                self.hist["num_good"].append(avg_losses["num_good"])
                self.hist["num_bad"].append(avg_losses["num_bad"])
                self.hist["good_ratio"].append(good_ratio)

            # Save checkpoint
            if (epoch + 1) % self.save_freq == 0:
                self.save_checkpoint(epoch + 1)

        print("Training complete!")

    def save_checkpoint(self, epoch: int):
        """Save model checkpoint."""
        path = os.path.join(self.checkpoint_dir, f"preference_epoch{epoch}.pt")
        torch.save({
            "epoch": epoch,
            "state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "history": self.hist,
        }, path)
        print(f"  Saved checkpoint: {path}")


class PreferenceTrainerV2(PreferenceTrainer):
    """
    Enhanced preference trainer with additional strategies.

    Adds:
    - GIoU self-reinforcement for better localization stability
    - Entropy regularization to prevent collapse
    - Temperature scaling for exploration
    """

    def __init__(
        self,
        *args,
        use_giou_reinforce: bool = True,
        entropy_weight: float = 0.01,
        temperature: float = 1.0,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.use_giou_reinforce = use_giou_reinforce
        self.entropy_weight = entropy_weight
        self.temperature = temperature

    def compute_preference_loss(
        self,
        class_logits: torch.Tensor,
        bbox_preds: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_classes: torch.Tensor,
        gt_masks: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Enhanced preference loss with additional regularization."""

        # Get base losses
        losses = super().compute_preference_loss(
            class_logits, bbox_preds, gt_boxes, gt_classes, gt_masks
        )

        # Add entropy regularization (encourage exploration)
        class_probs = F.softmax(class_logits / self.temperature, dim=-1)
        entropy = -(class_probs * torch.log(class_probs + 1e-8)).sum(dim=-1).mean()
        entropy_loss = -self.entropy_weight * entropy  # Negative because we maximize entropy

        losses["entropy_loss"] = entropy_loss
        losses["total_loss"] = losses["total_loss"] + entropy_loss

        return losses


class MultiSignalPreferenceTrainer(PreferenceTrainer):
    """
    Preference trainer using multi-signal oracle feedback.

    Uses 4 signal types for richer gradient information:
    - WELL_LOCALIZED: Reinforce (class + maintain box) with POSITIVE REWARD
    - POORLY_LOCALIZED: Improve localization (box regression toward GT)
    - FALSE_POSITIVE: Suppress (push to background)
    - MISSED: Encourage coverage (assign query to missed GT)

    Additional stability mechanisms:
    - L2SP regularization: Penalize deviation from initial pretrained weights
    - Warmup epochs: Use supervised loss for first N epochs before switching
    - Positive reinforcement: Reward well-localized predictions to prevent collapse
    """

    def __init__(
        self,
        *args,
        well_localized_weight: float = 1.0,
        poorly_localized_weight: float = 2.0,
        false_positive_weight: float = 1.0,
        missed_weight: float = 1.0,
        poor_localization_threshold: float = 0.1,
        l2sp_weight: float = 0.0,
        kl_weight: float = 0.0,
        warmup_epochs: int = 0,
        num_classes: int = 3,
        eval_freq: int = 5,
        confidence_reward_weight: float = 0.0,
        **kwargs
    ):
        # Override the binary signal weights with multi-signal weights
        kwargs['good_class_weight'] = 0  # Disable binary good/bad
        kwargs['bad_class_weight'] = 0
        kwargs['self_reinforce_weight'] = 0

        super().__init__(*args, **kwargs)

        self.well_localized_weight = well_localized_weight
        self.poorly_localized_weight = poorly_localized_weight
        self.false_positive_weight = false_positive_weight
        self.missed_weight = missed_weight
        self.poor_localization_threshold = poor_localization_threshold
        self.l2sp_weight = l2sp_weight
        self.kl_weight = kl_weight
        self.warmup_epochs = warmup_epochs
        self.num_classes = num_classes
        self.eval_freq = eval_freq
        self.confidence_reward_weight = confidence_reward_weight

        if confidence_reward_weight > 0:
            print(f"Confidence reward enabled with weight={confidence_reward_weight}")

        # Store initial weights for L2SP regularization
        if l2sp_weight > 0:
            print(f"L2SP regularization enabled with weight={l2sp_weight}")
            self.initial_params = {
                name: param.detach().clone()
                for name, param in self.model.named_parameters()
                if param.requires_grad
            }
        else:
            self.initial_params = None

        # Create separate frozen reference model for KL penalty
        # (can't use deepcopy due to torchvision feature extraction backbone)
        self.kl_weight = kl_weight
        if kl_weight > 0:
            print(f"KL divergence penalty enabled with weight={kl_weight}")
            # Store state dict to load into reference model
            self.reference_state_dict = {
                name: param.detach().clone()
                for name, param in self.model.state_dict().items()
            }
            self.reference_model = None  # Will be lazily initialized
        else:
            self.reference_state_dict = None
            self.reference_model = None

        if warmup_epochs > 0:
            print(f"Warmup enabled: {warmup_epochs} epochs of supervised training")

        # Update history for new loss types
        self.hist = {
            "total_loss": [],
            "well_localized_loss": [],
            "poorly_localized_loss": [],
            "false_positive_loss": [],
            "missed_loss": [],
            "confidence_reward": [],
            "l2sp_loss": [],
            "kl_loss": [],
            "num_well_localized": [],
            "num_poorly_localized": [],
            "num_false_positives": [],
            "num_missed": [],
        }

        # Validation history (using evaluate.py metrics)
        self.val_hist = {
            "epoch": [],
            "ap50": [],
            "ap75": [],
            "map50_95": [],
            "precision": [],
            "recall": [],
            "f1": [],
            "good_ratio": [],
            "coverage": [],
            "oracle_f1": [],
        }

    def compute_l2sp_loss(self) -> torch.Tensor:
        """Compute L2-SP regularization loss.

        Penalizes deviation from initial pretrained weights.
        This helps prevent catastrophic forgetting during preference learning.
        """
        if self.initial_params is None:
            return torch.tensor(0.0, device=self.device)

        l2sp_loss = torch.tensor(0.0, device=self.device)
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.initial_params:
                l2sp_loss = l2sp_loss + torch.sum((param - self.initial_params[name]) ** 2)

        return l2sp_loss

    def _init_reference_model(self):
        """Lazily initialize reference model on first KL computation."""
        if self.reference_model is not None:
            return

        from models.detr import DETR

        # Infer model config from current model's architecture
        # Get dimensions from model components
        d_model = self.model.conv1x1.out_channels
        n_classes = self.model.linear_class.out_features
        n_tokens = self.model.pe_encoder.shape[1]
        n_layers = len(self.model.transformer_encoder.layers)
        n_heads = self.model.transformer_encoder.layers[0].self_attn.num_heads
        n_queries = self.model.queries.shape[1]

        print(f"Creating reference model: d_model={d_model}, n_classes={n_classes}, "
              f"n_queries={n_queries}, n_layers={n_layers}")

        # Create fresh reference model
        self.reference_model = DETR(
            d_model=d_model,
            n_classes=n_classes,
            n_tokens=n_tokens,
            n_layers=n_layers,
            n_heads=n_heads,
            n_queries=n_queries,
            use_frozen_bn=True,
        ).to(self.device)

        # Load reference weights
        self.reference_model.load_state_dict(self.reference_state_dict)
        self.reference_model.eval()

        # Freeze all parameters
        for param in self.reference_model.parameters():
            param.requires_grad = False

        print("Reference model initialized for KL divergence")

    def compute_kl_loss(
        self,
        images: torch.Tensor,
        current_logits: torch.Tensor,
    ) -> torch.Tensor:
        """Compute KL divergence loss between current and reference model.

        This penalizes the policy (current model) from diverging too far from
        the reference policy (pretrained model), similar to PPO's KL constraint.

        KL(current || reference) = sum(current * log(current / reference))

        Args:
            images: Input images for reference model forward pass
            current_logits: Class logits from current model (B, N, C)

        Returns:
            Mean KL divergence across all queries
        """
        if self.reference_state_dict is None:
            return torch.tensor(0.0, device=self.device)

        # Lazily initialize reference model
        self._init_reference_model()

        # Get reference model predictions
        with torch.no_grad():
            ref_class_logits, _ = self.reference_model(images)
            ref_class_logits = ref_class_logits[:, -1, :]  # Use final decoder layer

        # Convert to probabilities
        current_probs = F.softmax(current_logits, dim=-1)  # (B, N, C)
        ref_probs = F.softmax(ref_class_logits, dim=-1)    # (B, N, C)

        # KL divergence: sum over classes, mean over queries and batch
        # Add small epsilon to avoid log(0)
        eps = 1e-8
        kl_div = current_probs * (torch.log(current_probs + eps) - torch.log(ref_probs + eps))
        kl_div = kl_div.sum(dim=-1)  # Sum over classes -> (B, N)
        kl_loss = kl_div.mean()      # Mean over batch and queries

        return kl_loss

    def compute_warmup_loss(
        self,
        class_logits: torch.Tensor,  # (B, N, num_classes)
        bbox_preds: torch.Tensor,    # (B, N, 4)
        gt_boxes: torch.Tensor,      # (B, M, 4)
        gt_classes: torch.Tensor,    # (B, M)
        gt_masks: torch.Tensor,      # (B, M)
    ) -> Dict[str, torch.Tensor]:
        """Compute supervised loss for warmup epochs.

        Uses Hungarian matching like standard DETR training.
        This keeps the model stable during initial epochs.
        """
        from scipy.optimize import linear_sum_assignment

        batch_size = class_logits.shape[0]
        num_queries = class_logits.shape[1]

        total_cls_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_box_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        n_matches = 0

        for i in range(batch_size):
            valid_gt = gt_masks[i].bool()
            img_gt_boxes = gt_boxes[i][valid_gt].to(self.device)
            img_gt_classes = gt_classes[i][valid_gt].to(self.device)

            if len(img_gt_classes) == 0:
                continue

            # Compute cost matrix for Hungarian matching
            pred_probs = F.softmax(class_logits[i], dim=-1)  # (N, C)
            pred_boxes = bbox_preds[i]  # (N, 4)

            # Class cost: -log(prob of GT class)
            cls_cost = -pred_probs[:, img_gt_classes.long()]  # (N, M)

            # Box cost: L1 distance
            box_cost = torch.cdist(pred_boxes, img_gt_boxes, p=1)  # (N, M)

            # Combined cost
            cost_matrix = cls_cost + 5 * box_cost
            cost_np = cost_matrix.detach().cpu().numpy()

            # Hungarian matching
            row_ind, col_ind = linear_sum_assignment(cost_np)

            # Classification loss for matched pairs
            matched_logits = class_logits[i, row_ind]
            matched_targets = img_gt_classes[col_ind].long()
            total_cls_loss = total_cls_loss + F.cross_entropy(matched_logits, matched_targets)

            # Box loss for matched pairs
            matched_pred_boxes = pred_boxes[row_ind]
            matched_gt_boxes = img_gt_boxes[col_ind]
            total_box_loss = total_box_loss + F.l1_loss(matched_pred_boxes, matched_gt_boxes)

            n_matches += len(row_ind)

        if batch_size > 0:
            total_cls_loss = total_cls_loss / batch_size
            total_box_loss = total_box_loss / batch_size

        total_loss = total_cls_loss + 5 * total_box_loss

        return {
            "total_loss": total_loss,
            "well_localized_loss": total_cls_loss,  # Reuse keys for compatibility
            "poorly_localized_loss": total_box_loss,
            "false_positive_loss": torch.tensor(0.0, device=self.device),
            "missed_loss": torch.tensor(0.0, device=self.device),
            "num_well_localized": n_matches,
            "num_poorly_localized": 0,
            "num_false_positives": 0,
            "num_missed": 0,
        }

    def _compute_single_image_loss(
        self,
        class_logits: torch.Tensor,  # (N, num_classes)
        bbox_preds: torch.Tensor,    # (N, 4)
        pred_classes: torch.Tensor,  # (N,)
        pred_confidence: torch.Tensor,  # (N,)
        gt_boxes: torch.Tensor,      # (M, 4)
        gt_classes: torch.Tensor,    # (M,)
        gt_mask: torch.Tensor,       # (M,)
    ) -> Dict[str, torch.Tensor]:
        """Compute loss for a single image. Optimized inner function."""
        # Filter by confidence threshold
        confident_mask = pred_confidence > self.confidence_threshold
        non_empty_mask = pred_classes != self.empty_class_id
        active_mask = confident_mask & non_empty_mask

        # Get valid GT for this image
        valid_gt = gt_mask.bool()
        img_gt_boxes = gt_boxes[valid_gt].to(self.device)
        img_gt_classes = gt_classes[valid_gt].to(self.device)

        # Initialize losses
        zero = torch.tensor(0.0, device=self.device, requires_grad=True)
        losses = {
            "well_loc": zero, "poor_loc": zero, "fp": zero, "missed": zero,
            "conf_reward": zero,  # Positive reinforcement for well-localized
            "n_well": 0, "n_poor": 0, "n_fp": 0, "n_miss": 0
        }

        if len(img_gt_classes) == 0:
            return losses

        if not active_mask.any():
            losses["n_miss"] = len(img_gt_classes)
            return losses

        # Get active predictions
        active_boxes = bbox_preds[active_mask]
        active_classes = pred_classes[active_mask]
        active_logits = class_logits[active_mask]

        # Get multi-signal feedback
        feedback = self.oracle.get_multi_signal_feedback(
            active_boxes, active_classes,
            img_gt_boxes, img_gt_classes,
            poor_localization_threshold=self.poor_localization_threshold,
        )

        losses["n_well"] = feedback.num_well_localized
        losses["n_poor"] = feedback.num_poorly_localized
        losses["n_fp"] = feedback.num_false_positives
        losses["n_miss"] = feedback.num_missed

        # 1. WELL_LOCALIZED - with positive reinforcement
        if feedback.num_well_localized > 0:
            well_idx = feedback.well_localized_mask.nonzero(as_tuple=True)[0]
            well_gt_idx = feedback.pred_to_gt_idx[well_idx]
            target_classes = img_gt_classes[well_gt_idx].long()
            losses["well_loc"] = F.cross_entropy(active_logits[well_idx], target_classes)

            # POSITIVE REINFORCEMENT: Reward high confidence on correct class
            # This is a NEGATIVE loss term - minimizing it = maximizing confidence
            # conf_reward = -mean(log(prob_correct)) = mean(-log(prob_correct))
            # Since CE = -log(prob_correct), we can reuse but with NEGATIVE weight
            well_probs = F.softmax(active_logits[well_idx], dim=-1)
            correct_probs = well_probs.gather(1, target_classes.unsqueeze(1)).squeeze(1)
            # Reward = -log(prob) but we want to MAXIMIZE prob, so we return -(-log(p)) = log(p)
            # Actually: we return -mean(log(prob)) as a loss that, when minimized, maximizes prob
            # But we want this to be a REWARD (subtracted from total loss)
            # So we compute mean(log(prob)) which is negative, and we'll subtract it (adding positive)
            conf_reward = -torch.log(correct_probs + 1e-8).mean()  # This is CE, positive
            losses["conf_reward"] = conf_reward  # We'll SUBTRACT this with negative weight

        # 2. POORLY_LOCALIZED
        if feedback.num_poorly_localized > 0:
            poor_idx = feedback.poorly_localized_mask.nonzero(as_tuple=True)[0]
            poor_gt_idx = feedback.pred_to_gt_idx[poor_idx]
            pred_boxes_poor = active_boxes[poor_idx]
            gt_boxes_poor = img_gt_boxes[poor_gt_idx]
            target_classes = img_gt_classes[poor_gt_idx].long()
            poor_loc = F.l1_loss(pred_boxes_poor, gt_boxes_poor)
            poor_cls = F.cross_entropy(active_logits[poor_idx], target_classes)
            losses["poor_loc"] = poor_loc + 0.5 * poor_cls

        # 3. FALSE_POSITIVE
        if feedback.num_false_positives > 0:
            fp_idx = feedback.false_positive_mask.nonzero(as_tuple=True)[0]
            target_bg = torch.full((len(fp_idx),), self.empty_class_id, dtype=torch.long, device=self.device)
            losses["fp"] = F.cross_entropy(active_logits[fp_idx], target_bg)

        # 4. MISSED - only if there's overlap
        if feedback.num_missed > 0:
            missed_gt_idx = feedback.missed_gt_mask.nonzero(as_tuple=True)[0]
            pred_xyxy = box_convert(active_boxes, "cxcywh", "xyxy")
            missed_gt_xyxy = box_convert(img_gt_boxes[missed_gt_idx], "cxcywh", "xyxy")
            from torchvision.ops import box_iou
            iou_matrix = box_iou(pred_xyxy, missed_gt_xyxy)

            if iou_matrix.numel() > 0:
                best_iou, best_pred_idx = iou_matrix.max(dim=0)
                overlap_mask = best_iou > 0.01
                if overlap_mask.sum() > 0:
                    enc_pred_idx = best_pred_idx[overlap_mask]
                    enc_gt_idx = missed_gt_idx[overlap_mask]
                    target_classes = img_gt_classes[enc_gt_idx].long()
                    missed_cls = F.cross_entropy(active_logits[enc_pred_idx], target_classes)
                    missed_box = F.l1_loss(active_boxes[enc_pred_idx], img_gt_boxes[enc_gt_idx])
                    losses["missed"] = missed_cls + missed_box

        return losses

    def compute_preference_loss(
        self,
        class_logits: torch.Tensor,  # (B, N, num_classes)
        bbox_preds: torch.Tensor,    # (B, N, 4) - already sigmoided
        gt_boxes: torch.Tensor,      # (B, M, 4)
        gt_classes: torch.Tensor,    # (B, M)
        gt_masks: torch.Tensor,      # (B, M)
    ) -> Dict[str, torch.Tensor]:
        """Compute multi-signal preference loss."""
        batch_size = class_logits.shape[0]

        # Get predicted classes
        class_probs = F.softmax(class_logits, dim=-1)
        pred_classes = class_probs.argmax(dim=-1)  # (B, N)
        pred_confidence = class_probs.max(dim=-1).values  # (B, N)

        # Accumulators
        total_well_loc_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_poor_loc_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_fp_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_missed_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        total_conf_reward = torch.tensor(0.0, device=self.device, requires_grad=True)

        counts = {"well_localized": 0, "poorly_localized": 0, "false_positives": 0, "missed": 0}

        for i in range(batch_size):
            losses = self._compute_single_image_loss(
                class_logits[i], bbox_preds[i], pred_classes[i], pred_confidence[i],
                gt_boxes[i], gt_classes[i], gt_masks[i]
            )
            total_well_loc_loss = total_well_loc_loss + losses["well_loc"]
            total_poor_loc_loss = total_poor_loc_loss + losses["poor_loc"]
            total_fp_loss = total_fp_loss + losses["fp"]
            total_missed_loss = total_missed_loss + losses["missed"]
            total_conf_reward = total_conf_reward + losses["conf_reward"]
            counts["well_localized"] += losses["n_well"]
            counts["poorly_localized"] += losses["n_poor"]
            counts["false_positives"] += losses["n_fp"]
            counts["missed"] += losses["n_miss"]

        # Normalize by batch size
        if batch_size > 0:
            total_well_loc_loss = total_well_loc_loss / batch_size
            total_poor_loc_loss = total_poor_loc_loss / batch_size
            total_fp_loss = total_fp_loss / batch_size
            total_missed_loss = total_missed_loss / batch_size
            total_conf_reward = total_conf_reward / batch_size

        # Combine with weights
        # Note: conf_reward is SUBTRACTED (it's a reward, not a penalty)
        # conf_reward = -log(prob_correct), so subtracting it = adding log(prob) = maximizing prob
        total_loss = (
            self.well_localized_weight * total_well_loc_loss +
            self.poorly_localized_weight * total_poor_loc_loss +
            self.false_positive_weight * total_fp_loss +
            self.missed_weight * total_missed_loss -
            self.confidence_reward_weight * total_conf_reward  # SUBTRACT reward
        )

        return {
            "total_loss": total_loss,
            "well_localized_loss": total_well_loc_loss,
            "poorly_localized_loss": total_poor_loc_loss,
            "false_positive_loss": total_fp_loss,
            "missed_loss": total_missed_loss,
            "confidence_reward": total_conf_reward,
            "num_well_localized": counts["well_localized"],
            "num_poorly_localized": counts["poorly_localized"],
            "num_false_positives": counts["false_positives"],
            "num_missed": counts["missed"],
        }

    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """Train for one epoch with multi-signal loss, L2SP, and warmup support."""
        self.model.train()

        # Determine if we're in warmup phase
        is_warmup = epoch < self.warmup_epochs

        epoch_losses = {
            "total_loss": [],
            "well_localized_loss": [],
            "poorly_localized_loss": [],
            "false_positive_loss": [],
            "missed_loss": [],
            "confidence_reward": [],
            "l2sp_loss": [],
            "kl_loss": [],
            "num_well_localized": [],
            "num_poorly_localized": [],
            "num_false_positives": [],
            "num_missed": [],
        }

        mode_str = "[WARMUP]" if is_warmup else "[PREF]"
        pbar = tqdm(
            self.train_loader,
            desc=f"Epoch {epoch+1}/{self.epochs} {mode_str}",
            leave=False,
            file=sys.stdout,
        )

        for batch_idx, (images, (gt_classes, gt_boxes, gt_masks, _)) in enumerate(pbar):
            images = images.to(self.device)

            # Forward pass
            class_logits, bbox_preds = self.model(images)

            # Use final decoder layer
            class_logits = class_logits[:, -1, :]
            bbox_preds = bbox_preds[:, -1, :].sigmoid()

            # Compute loss based on phase
            if is_warmup:
                losses = self.compute_warmup_loss(
                    class_logits, bbox_preds, gt_boxes, gt_classes, gt_masks
                )
            else:
                losses = self.compute_preference_loss(
                    class_logits, bbox_preds, gt_boxes, gt_classes, gt_masks
                )

            # Add L2SP regularization
            l2sp_loss = self.compute_l2sp_loss()
            losses["l2sp_loss"] = l2sp_loss
            losses["total_loss"] = losses["total_loss"] + self.l2sp_weight * l2sp_loss

            # Add KL divergence penalty (only during preference phase)
            if not is_warmup:
                kl_loss = self.compute_kl_loss(images, class_logits)
                losses["kl_loss"] = kl_loss
                losses["total_loss"] = losses["total_loss"] + self.kl_weight * kl_loss
            else:
                losses["kl_loss"] = torch.tensor(0.0, device=self.device)

            # Backward pass
            self.optimizer.zero_grad()
            losses["total_loss"].backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
            self.optimizer.step()

            # Record losses
            for key in epoch_losses:
                if "num_" in key:
                    epoch_losses[key].append(losses[key])
                elif key == "l2sp_loss":
                    epoch_losses[key].append(l2sp_loss.item() if isinstance(l2sp_loss, torch.Tensor) else l2sp_loss)
                elif key == "kl_loss":
                    kl_val = losses.get("kl_loss", 0.0)
                    epoch_losses[key].append(kl_val.item() if isinstance(kl_val, torch.Tensor) else kl_val)
                elif key == "confidence_reward":
                    conf_val = losses.get("confidence_reward", 0.0)
                    epoch_losses[key].append(conf_val.item() if isinstance(conf_val, torch.Tensor) else conf_val)
                else:
                    epoch_losses[key].append(losses[key].item() if isinstance(losses[key], torch.Tensor) else losses[key])

            # Update progress bar
            pbar.set_postfix({
                "loss": f"{losses['total_loss'].item():.4f}",
                "well": losses["num_well_localized"],
                "poor": losses["num_poorly_localized"],
                "fp": losses["num_false_positives"],
                "miss": losses["num_missed"],
            })

        # Compute averages
        avg_losses = {k: np.mean(v) for k, v in epoch_losses.items()}
        return avg_losses

    def train(self):
        """Main training loop with multi-signal logging."""
        print(f"Starting multi-signal preference training for {self.epochs} epochs...")
        print(f"Oracle IoU threshold: {self.oracle.iou_threshold}")
        print(f"Weights - well:{self.well_localized_weight}, poor:{self.poorly_localized_weight}, "
              f"fp:{self.false_positive_weight}, miss:{self.missed_weight}")

        for epoch in range(self.epochs):
            avg_losses = self.train_epoch(epoch)

            if (epoch + 1) % self.log_freq == 0:
                print(f"\nEpoch {epoch+1}/{self.epochs}")
                print(f"  Loss: {avg_losses['total_loss']:.4f} "
                      f"(well={avg_losses['well_localized_loss']:.4f}, "
                      f"poor={avg_losses['poorly_localized_loss']:.4f}, "
                      f"fp={avg_losses['false_positive_loss']:.4f}, "
                      f"miss={avg_losses['missed_loss']:.4f})")
                print(f"  Signals: well={avg_losses['num_well_localized']:.0f}, "
                      f"poor={avg_losses['num_poorly_localized']:.0f}, "
                      f"fp={avg_losses['num_false_positives']:.0f}, "
                      f"miss={avg_losses['num_missed']:.0f}")

                # Save to history
                for key, val in avg_losses.items():
                    if key in self.hist:
                        self.hist[key].append(val)

            if (epoch + 1) % self.save_freq == 0:
                self.save_checkpoint(epoch + 1)

            # Run validation evaluation
            if self.val_loader is not None and (epoch + 1) % self.eval_freq == 0:
                self.validate(epoch + 1)

    def validate(self, epoch: int):
        """Run validation evaluation using evaluate.py harness."""
        print(f"\n  [VAL] Running evaluation at epoch {epoch}...")

        # Use the evaluate_model function from evaluate.py
        det_metrics, oracle_metrics = evaluate_model(
            model=self.model,
            dataloader=self.val_loader,
            oracle=self.oracle,
            device=self.device,
            empty_class_id=self.empty_class_id,
            confidence_threshold=0.5,
            num_classes=self.num_classes,
            verbose=False,
        )

        # Log results
        print(f"  [VAL] AP@50={det_metrics.ap50:.4f}, AP@75={det_metrics.ap75:.4f}, "
              f"mAP@50:95={det_metrics.map50_95:.4f}")
        print(f"  [VAL] F1={det_metrics.f1:.4f} (P={det_metrics.precision:.4f}, "
              f"R={det_metrics.recall:.4f})")
        print(f"  [VAL] Oracle: good_ratio={oracle_metrics.good_ratio:.4f}, "
              f"coverage={oracle_metrics.coverage:.4f}, oracle_f1={oracle_metrics.oracle_f1:.4f}")

        # Save to validation history
        self.val_hist["epoch"].append(epoch)
        self.val_hist["ap50"].append(det_metrics.ap50)
        self.val_hist["ap75"].append(det_metrics.ap75)
        self.val_hist["map50_95"].append(det_metrics.map50_95)
        self.val_hist["precision"].append(det_metrics.precision)
        self.val_hist["recall"].append(det_metrics.recall)
        self.val_hist["f1"].append(det_metrics.f1)
        self.val_hist["good_ratio"].append(oracle_metrics.good_ratio)
        self.val_hist["coverage"].append(oracle_metrics.coverage)
        self.val_hist["oracle_f1"].append(oracle_metrics.oracle_f1)

        # Set model back to train mode
        self.model.train()
