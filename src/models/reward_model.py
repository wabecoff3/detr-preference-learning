"""
Detection Reward Model for Preference Learning.

Learns to predict Oracle binary judgments from:
- Image features (DETR encoder output)
- Query embeddings (DETR decoder queries)
- Predicted boxes and class logits

Used as a differentiable proxy for the non-differentiable Oracle signal.

Training Pipeline:
1. Phase 1: Train reward model to predict Oracle labels using frozen DETR
2. Phase 2: Train DETR to maximize reward model output (frozen reward model)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from dataclasses import dataclass


@dataclass
class RewardModelOutput:
    """Output from the reward model."""
    well_localized_prob: torch.Tensor  # (B, N_queries) P(well localized)
    poorly_localized_prob: torch.Tensor  # (B, N_queries) P(poorly localized)
    false_positive_prob: torch.Tensor  # (B, N_queries) P(false positive)
    has_missed_prob: torch.Tensor  # (B,) P(image has missed detections)
    reward: torch.Tensor  # (B, N_queries) combined reward score


class DetectionRewardModel(nn.Module):
    """
    Predicts Oracle binary judgments for each DETR query/prediction.

    Trained on Oracle labels, then used to provide differentiable
    reward signal during DETR policy training.

    Key insight: The reward model sees the SAME inputs as DETR
    (image features, query embeddings) but learns to predict
    what the Oracle would say about each prediction.

    Architecture:
    1. Encode prediction (box coords + class logits) into embedding
    2. Cross-attend from predictions to image features
    3. Fuse query embedding + prediction encoding + attended features
    4. Predict probability of each Oracle signal type

    Args:
        d_model: DETR embedding dimension (default 256)
        n_classes: Number of classes including background (default 4)
        hidden_dim: Hidden dimension for fusion MLP (default 512)
        n_heads: Number of attention heads (default 8)
        dropout: Dropout rate (default 0.1)
        use_query_embeddings: If True (default), uses query embeddings from DETR decoder.
            If False, creates an "offline" reward model that only uses pred_boxes,
            pred_logits, and image_features. Offline mode enables reusing Oracle
            data across different DETR model versions.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_classes: int = 4,
        hidden_dim: int = 512,
        n_heads: int = 8,
        dropout: float = 0.1,
        use_query_embeddings: bool = True,
    ):
        super().__init__()

        self.d_model = d_model
        self.n_classes = n_classes
        self.use_query_embeddings = use_query_embeddings

        # Project box coordinates (4) + class logits (n_classes) to embedding
        self.pred_encoder = nn.Sequential(
            nn.Linear(4 + n_classes, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )

        # Cross-attention: let prediction attend to image features
        # "Where in the image does this prediction claim to be?"
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            batch_first=True,
            dropout=dropout,
        )

        # Layer norm for cross-attention
        self.cross_attn_norm = nn.LayerNorm(d_model)

        # Combine features for fusion
        # Online mode: query_embedding + pred_encoding + attended_features (3 * d_model)
        # Offline mode: pred_encoding + attended_features (2 * d_model)
        fusion_input_dim = d_model * 3 if use_query_embeddings else d_model * 2
        self.fusion = nn.Sequential(
            nn.Linear(fusion_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        # Output heads for each signal type (per-query)
        # Each predicts P(signal=True | image, query, prediction)
        self.well_localized_head = nn.Linear(hidden_dim, 1)
        self.poorly_localized_head = nn.Linear(hidden_dim, 1)
        self.false_positive_head = nn.Linear(hidden_dim, 1)

        # Image-level head for missed detections
        # Aggregates all query representations to predict if image has missed GTs
        self.missed_aggregator = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.missed_head = nn.Linear(hidden_dim, 1)

        # Initialize output heads with small weights for stable training
        for head in [self.well_localized_head, self.poorly_localized_head,
                     self.false_positive_head, self.missed_head]:
            nn.init.xavier_uniform_(head.weight, gain=0.1)
            nn.init.zeros_(head.bias)

    def forward(
        self,
        image_features: torch.Tensor,    # (B, N_tokens, d_model) from DETR encoder
        query_embeddings: Optional[torch.Tensor],  # (B, N_queries, d_model) from DETR decoder, or None for offline mode
        pred_boxes: torch.Tensor,        # (B, N_queries, 4) predicted boxes (sigmoid already applied)
        pred_logits: torch.Tensor,       # (B, N_queries, n_classes) class logits
    ) -> RewardModelOutput:
        """
        Forward pass through reward model.

        Args:
            image_features: DETR encoder output (B, N_tokens, d_model)
            query_embeddings: Final DETR decoder query states (B, N_queries, d_model).
                Can be None if use_query_embeddings=False (offline mode).
            pred_boxes: Predicted boxes in cxcywh format, normalized (B, N_queries, 4)
            pred_logits: Class logits before softmax (B, N_queries, n_classes)

        Returns:
            RewardModelOutput with per-query probabilities and reward
        """
        B, N_queries, _ = pred_boxes.shape

        # Encode the prediction itself (box + class logits)
        pred_input = torch.cat([pred_boxes, pred_logits], dim=-1)  # (B, N_queries, 4 + n_classes)
        pred_encoding = self.pred_encoder(pred_input)  # (B, N_queries, d_model)

        # Cross-attend from predictions to image features
        # Query: what does image look like where this box claims to be?
        attended_features, _ = self.cross_attn(
            query=pred_encoding,
            key=image_features,
            value=image_features,
        )  # (B, N_queries, d_model)

        attended_features = self.cross_attn_norm(attended_features + pred_encoding)

        # Fuse information sources
        if self.use_query_embeddings and query_embeddings is not None:
            # Online mode: include query embeddings from DETR decoder
            fused = torch.cat([
                query_embeddings,   # What DETR's decoder "thinks" about this query
                pred_encoding,      # The actual prediction (box + class)
                attended_features,  # Image evidence at predicted location
            ], dim=-1)  # (B, N_queries, 3 * d_model)
        else:
            # Offline mode: only use prediction and image features
            # This enables reusing Oracle data across different DETR versions
            fused = torch.cat([
                pred_encoding,      # The actual prediction (box + class)
                attended_features,  # Image evidence at predicted location
            ], dim=-1)  # (B, N_queries, 2 * d_model)

        hidden = self.fusion(fused)  # (B, N_queries, hidden_dim)

        # Predict per-query signal types
        well_loc_prob = self.well_localized_head(hidden).sigmoid().squeeze(-1)  # (B, N_queries)
        poor_loc_prob = self.poorly_localized_head(hidden).sigmoid().squeeze(-1)
        fp_prob = self.false_positive_head(hidden).sigmoid().squeeze(-1)

        # Predict per-image missed detection signal
        # Aggregate hidden representations across all queries (mean pooling)
        # Rationale: if any GT is missed, all queries "see" the same image features
        # but none of them are detecting that GT
        aggregated = self.missed_aggregator(hidden)  # (B, N_queries, hidden_dim)
        pooled = aggregated.mean(dim=1)  # (B, hidden_dim)
        has_missed_prob = self.missed_head(pooled).sigmoid().squeeze(-1)  # (B,)

        # Compute combined reward
        # High reward = likely well-localized, low reward = likely FP
        reward = self.compute_reward(well_loc_prob, poor_loc_prob, fp_prob)

        return RewardModelOutput(
            well_localized_prob=well_loc_prob,
            poorly_localized_prob=poor_loc_prob,
            false_positive_prob=fp_prob,
            has_missed_prob=has_missed_prob,
            reward=reward,
        )

    def compute_reward(
        self,
        well_loc_prob: torch.Tensor,
        poor_loc_prob: torch.Tensor,
        fp_prob: torch.Tensor,
    ) -> torch.Tensor:
        """
        Combine signal predictions into a single reward score.

        Higher reward = model predicts this is a good detection.

        Reward function:
        - P(well_localized) contributes positively (good detection)
        - P(false_positive) contributes negatively (bad detection)
        - P(poorly_localized) contributes slightly negatively (mediocre)

        Range roughly [-1, 1]
        """
        reward = (
            well_loc_prob
            - fp_prob
            - 0.3 * poor_loc_prob  # Smaller penalty for poor localization
        )
        return reward

    def compute_loss(
        self,
        output: RewardModelOutput,
        well_localized_targets: torch.Tensor,  # (B, N_queries) binary
        poorly_localized_targets: torch.Tensor,
        false_positive_targets: torch.Tensor,
        has_missed_targets: Optional[torch.Tensor] = None,  # (B,) binary per-image
        mask: Optional[torch.Tensor] = None,  # (B, N_queries) which queries to train on
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss for reward model.

        Binary cross-entropy for each signal head.

        Args:
            output: RewardModelOutput from forward pass
            well_localized_targets: Ground truth binary labels (B, N_queries)
            poorly_localized_targets: Ground truth binary labels
            false_positive_targets: Ground truth binary labels
            has_missed_targets: Per-image binary label (B,) - True if image has missed GTs
            mask: Optional mask for which predictions to include in loss

        Returns:
            Dict with 'loss', 'well_loss', 'poor_loss', 'fp_loss', 'missed_loss'
        """
        if mask is None:
            mask = torch.ones_like(well_localized_targets, dtype=torch.bool)

        # Binary cross-entropy for per-query signals
        well_loss = F.binary_cross_entropy(
            output.well_localized_prob[mask],
            well_localized_targets[mask].float(),
        )

        poor_loss = F.binary_cross_entropy(
            output.poorly_localized_prob[mask],
            poorly_localized_targets[mask].float(),
        )

        fp_loss = F.binary_cross_entropy(
            output.false_positive_prob[mask],
            false_positive_targets[mask].float(),
        )

        # Per-image missed detection loss
        if has_missed_targets is not None:
            missed_loss = F.binary_cross_entropy(
                output.has_missed_prob,
                has_missed_targets.float(),
            )
        else:
            missed_loss = torch.tensor(0.0, device=output.well_localized_prob.device)

        # Total loss (equal weighting)
        total_loss = well_loss + poor_loss + fp_loss + missed_loss

        return {
            'loss': total_loss,
            'well_loss': well_loss,
            'poor_loss': poor_loss,
            'fp_loss': fp_loss,
            'missed_loss': missed_loss,
        }


class RewardModelTrainer:
    """
    Trains the reward model to predict Oracle judgments.

    Phase 1 of the reward-based preference learning pipeline:
    1. Freeze pretrained DETR
    2. Generate predictions on training data
    3. Get Oracle labels for those predictions
    4. Train reward model to predict Oracle labels

    After training, the reward model can provide differentiable
    reward signals for DETR policy optimization.
    """

    def __init__(
        self,
        reward_model: DetectionRewardModel,
        frozen_detr: nn.Module,
        oracle,  # DetectionOracle
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader],
        device: torch.device,
        epochs: int = 20,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        empty_class_id: int = 0,
        confidence_threshold: float = 0.0,
        log_freq: int = 1,
        save_freq: int = 5,
        checkpoint_dir: str = "reward_model_ckpts",
    ):
        self.reward_model = reward_model.to(device)
        self.frozen_detr = frozen_detr.to(device)
        self.frozen_detr.eval()

        # Freeze DETR completely
        for p in self.frozen_detr.parameters():
            p.requires_grad = False

        self.oracle = oracle
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.empty_class_id = empty_class_id
        self.confidence_threshold = confidence_threshold
        self.log_freq = log_freq
        self.save_freq = save_freq
        self.checkpoint_dir = checkpoint_dir

        self.optimizer = torch.optim.AdamW(
            reward_model.parameters(),
            lr=lr,
            weight_decay=weight_decay,
        )

        # Training history
        self.hist = []
        self.val_hist = []

        import os
        os.makedirs(checkpoint_dir, exist_ok=True)

    def train_step(
        self,
        images: torch.Tensor,
        gt_classes: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_mask: torch.Tensor,
    ) -> Dict[str, float]:
        """
        Single training step.

        1. Run frozen DETR to get predictions + intermediate features
        2. Get Oracle labels for those predictions
        3. Train reward model to predict Oracle labels
        """
        images = images.to(self.device)
        gt_classes = gt_classes.to(self.device)
        gt_boxes = gt_boxes.to(self.device)
        gt_mask = gt_mask.to(self.device)

        B = images.shape[0]

        # Get DETR predictions and intermediate representations
        with torch.no_grad():
            class_preds, bbox_preds, encoder_features, query_embeds = \
                self.frozen_detr(images, return_intermediates=True)

            # Use final decoder layer
            pred_logits = class_preds[:, -1, :, :]  # (B, N_queries, n_classes)
            pred_boxes = bbox_preds[:, -1, :, :].sigmoid()  # (B, N_queries, 4)
            pred_classes = pred_logits.argmax(dim=-1)  # (B, N_queries)
            pred_probs = pred_logits.softmax(dim=-1).max(dim=-1).values  # (B, N_queries)

        # Get Oracle labels for each prediction
        well_targets = []
        poor_targets = []
        fp_targets = []
        has_missed_targets = []  # Per-image binary signal
        train_masks = []

        for b in range(B):
            # Get multi-signal feedback from Oracle
            feedback = self.oracle.get_multi_signal_feedback(
                pred_boxes=pred_boxes[b],
                pred_classes=pred_classes[b],
                gt_boxes=gt_boxes[b],
                gt_classes=gt_classes[b],
                gt_mask=gt_mask[b],
            )

            well_targets.append(feedback.well_localized_mask)
            poor_targets.append(feedback.poorly_localized_mask)
            fp_targets.append(feedback.false_positive_mask)

            # Per-image missed detection signal: True if any GT was not matched
            has_missed = feedback.num_missed > 0
            has_missed_targets.append(has_missed)

            # Only train on non-background predictions above confidence threshold
            train_mask = (pred_classes[b] != self.empty_class_id)
            if self.confidence_threshold > 0:
                train_mask = train_mask & (pred_probs[b] > self.confidence_threshold)
            train_masks.append(train_mask)

        well_targets = torch.stack(well_targets)  # (B, N_queries)
        poor_targets = torch.stack(poor_targets)
        fp_targets = torch.stack(fp_targets)
        has_missed_targets = torch.tensor(has_missed_targets, device=self.device)  # (B,)
        train_masks = torch.stack(train_masks)

        # Forward through reward model
        # In offline mode, pass None for query_embeddings
        query_embeds_for_model = query_embeds if self.reward_model.use_query_embeddings else None
        output = self.reward_model(
            image_features=encoder_features,
            query_embeddings=query_embeds_for_model,
            pred_boxes=pred_boxes,
            pred_logits=pred_logits,
        )

        # Compute loss
        losses = self.reward_model.compute_loss(
            output=output,
            well_localized_targets=well_targets,
            poorly_localized_targets=poor_targets,
            false_positive_targets=fp_targets,
            has_missed_targets=has_missed_targets,
            mask=train_masks,
        )

        # Backward pass
        self.optimizer.zero_grad()
        losses['loss'].backward()

        # Gradient clipping
        nn.utils.clip_grad_norm_(self.reward_model.parameters(), 1.0)

        self.optimizer.step()

        # Compute accuracy metrics
        with torch.no_grad():
            masked_well_pred = (output.well_localized_prob[train_masks] > 0.5)
            masked_well_true = well_targets[train_masks].bool()
            well_acc = (masked_well_pred == masked_well_true).float().mean().item()

            masked_fp_pred = (output.false_positive_prob[train_masks] > 0.5)
            masked_fp_true = fp_targets[train_masks].bool()
            fp_acc = (masked_fp_pred == masked_fp_true).float().mean().item()

            # Missed detection accuracy (per-image)
            missed_pred = (output.has_missed_prob > 0.5)
            missed_acc = (missed_pred == has_missed_targets.bool()).float().mean().item()

        return {
            'loss': losses['loss'].item(),
            'well_loss': losses['well_loss'].item(),
            'poor_loss': losses['poor_loss'].item(),
            'fp_loss': losses['fp_loss'].item(),
            'missed_loss': losses['missed_loss'].item(),
            'well_acc': well_acc,
            'fp_acc': fp_acc,
            'missed_acc': missed_acc,
            'num_samples': train_masks.sum().item(),
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation and return metrics."""
        if self.val_loader is None:
            return {}

        self.reward_model.eval()

        total_loss = 0
        total_well_correct = 0
        total_fp_correct = 0
        total_missed_correct = 0
        total_samples = 0
        total_images = 0

        for images, (gt_classes, gt_boxes, gt_mask, _) in self.val_loader:
            images = images.to(self.device)
            gt_classes = gt_classes.to(self.device)
            gt_boxes = gt_boxes.to(self.device)
            gt_mask = gt_mask.to(self.device)

            B = images.shape[0]

            # Get DETR predictions
            class_preds, bbox_preds, encoder_features, query_embeds = \
                self.frozen_detr(images, return_intermediates=True)

            pred_logits = class_preds[:, -1, :, :]
            pred_boxes = bbox_preds[:, -1, :, :].sigmoid()
            pred_classes = pred_logits.argmax(dim=-1)

            # Get Oracle labels
            well_targets = []
            poor_targets = []
            fp_targets = []
            has_missed_targets = []
            val_masks = []

            for b in range(B):
                feedback = self.oracle.get_multi_signal_feedback(
                    pred_boxes=pred_boxes[b],
                    pred_classes=pred_classes[b],
                    gt_boxes=gt_boxes[b],
                    gt_classes=gt_classes[b],
                    gt_mask=gt_mask[b],
                )
                well_targets.append(feedback.well_localized_mask)
                poor_targets.append(feedback.poorly_localized_mask)
                fp_targets.append(feedback.false_positive_mask)
                has_missed_targets.append(feedback.num_missed > 0)
                val_masks.append(pred_classes[b] != self.empty_class_id)

            well_targets = torch.stack(well_targets)
            poor_targets = torch.stack(poor_targets)
            fp_targets = torch.stack(fp_targets)
            has_missed_targets = torch.tensor(has_missed_targets, device=self.device)
            val_masks = torch.stack(val_masks)

            # Forward through reward model
            # In offline mode, pass None for query_embeddings
            query_embeds_for_model = query_embeds if self.reward_model.use_query_embeddings else None
            output = self.reward_model(
                image_features=encoder_features,
                query_embeddings=query_embeds_for_model,
                pred_boxes=pred_boxes,
                pred_logits=pred_logits,
            )

            # Compute metrics
            losses = self.reward_model.compute_loss(
                output=output,
                well_localized_targets=well_targets,
                poorly_localized_targets=poor_targets,
                false_positive_targets=fp_targets,
                has_missed_targets=has_missed_targets,
                mask=val_masks,
            )

            n = val_masks.sum().item()
            if n > 0:
                total_loss += losses['loss'].item() * n

                masked_well_pred = (output.well_localized_prob[val_masks] > 0.5)
                masked_well_true = well_targets[val_masks].bool()
                total_well_correct += (masked_well_pred == masked_well_true).sum().item()

                masked_fp_pred = (output.false_positive_prob[val_masks] > 0.5)
                masked_fp_true = fp_targets[val_masks].bool()
                total_fp_correct += (masked_fp_pred == masked_fp_true).sum().item()

                total_samples += n

            # Per-image missed detection accuracy
            missed_pred = (output.has_missed_prob > 0.5)
            total_missed_correct += (missed_pred == has_missed_targets.bool()).sum().item()
            total_images += B

        self.reward_model.train()

        if total_samples == 0:
            return {'val_loss': 0, 'val_well_acc': 0, 'val_fp_acc': 0, 'val_missed_acc': 0}

        return {
            'val_loss': total_loss / total_samples,
            'val_well_acc': total_well_correct / total_samples,
            'val_fp_acc': total_fp_correct / total_samples,
            'val_missed_acc': total_missed_correct / total_images,
        }

    def train(self):
        """Full training loop."""
        import sys
        from tqdm.auto import tqdm

        print(f"Training reward model for {self.epochs} epochs...")
        print(f"Using device: {self.device}")

        self.reward_model.train()

        for epoch in range(self.epochs):
            epoch_loss = 0
            epoch_well_acc = 0
            epoch_fp_acc = 0
            epoch_missed_acc = 0
            num_batches = 0

            pbar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch+1}/{self.epochs}",
                file=sys.stdout,
            )

            for images, (gt_classes, gt_boxes, gt_mask, _) in pbar:
                metrics = self.train_step(images, gt_classes, gt_boxes, gt_mask)

                epoch_loss += metrics['loss']
                epoch_well_acc += metrics['well_acc']
                epoch_fp_acc += metrics['fp_acc']
                epoch_missed_acc += metrics['missed_acc']
                num_batches += 1

                pbar.set_postfix({
                    'loss': f"{metrics['loss']:.4f}",
                    'well': f"{metrics['well_acc']:.3f}",
                    'fp': f"{metrics['fp_acc']:.3f}",
                    'miss': f"{metrics['missed_acc']:.3f}",
                })

            # Epoch averages
            epoch_loss /= num_batches
            epoch_well_acc /= num_batches
            epoch_fp_acc /= num_batches
            epoch_missed_acc /= num_batches

            self.hist.append({
                'epoch': epoch + 1,
                'loss': epoch_loss,
                'well_acc': epoch_well_acc,
                'fp_acc': epoch_fp_acc,
                'missed_acc': epoch_missed_acc,
            })

            # Validation
            if (epoch + 1) % self.log_freq == 0:
                val_metrics = self.validate()
                self.val_hist.append({
                    'epoch': epoch + 1,
                    **val_metrics,
                })

                print(f"\nEpoch {epoch+1}: train_loss={epoch_loss:.4f}, "
                      f"well_acc={epoch_well_acc:.3f}, fp_acc={epoch_fp_acc:.3f}, missed_acc={epoch_missed_acc:.3f}")
                if val_metrics:
                    print(f"  Val: loss={val_metrics['val_loss']:.4f}, "
                          f"well_acc={val_metrics['val_well_acc']:.3f}, "
                          f"fp_acc={val_metrics['val_fp_acc']:.3f}, "
                          f"missed_acc={val_metrics['val_missed_acc']:.3f}")

            # Save checkpoint
            if (epoch + 1) % self.save_freq == 0:
                self.save_checkpoint(epoch + 1)

        print("\nReward model training complete!")

    def save_checkpoint(self, epoch: int):
        """Save model checkpoint."""
        import os
        path = os.path.join(self.checkpoint_dir, f"reward_model_epoch{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.reward_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'hist': self.hist,
            'val_hist': self.val_hist,
        }, path)
        print(f"Saved checkpoint to {path}")


class RewardGuidedDETRTrainer:
    """
    Trains DETR using frozen reward model as differentiable proxy for Oracle.

    Phase 2 of the reward-based preference learning pipeline.

    Instead of: DETR predictions -> Oracle binary labels -> non-differentiable loss
    We have:    DETR predictions -> Reward Model -> differentiable reward -> policy gradient

    The key insight is that gradients flow from reward model output back through
    the predicted boxes and class logits to DETR's decoder parameters.
    """

    def __init__(
        self,
        detr_model: nn.Module,
        frozen_reward_model: DetectionRewardModel,
        train_loader: torch.utils.data.DataLoader,
        val_loader: Optional[torch.utils.data.DataLoader],
        device: torch.device,
        epochs: int = 50,
        lr: float = 1e-4,
        backbone_lr: float = 1e-5,
        freeze_backbone: bool = True,
        weight_decay: float = 1e-4,
        empty_class_id: int = 0,
        confidence_threshold: float = 0.1,
        l2sp_weight: float = 0.01,
        entropy_bonus: float = 0.01,
        missed_penalty_weight: float = 1.0,
        kl_weight: float = 0.1,
        detr_config: Optional[Dict] = None,
        log_freq: int = 1,
        save_freq: int = 10,
        checkpoint_dir: str = "reward_guided_ckpts",
    ):
        self.model = detr_model.to(device)
        self.reward_model = frozen_reward_model.to(device)
        self.reward_model.eval()

        # Freeze reward model
        for p in self.reward_model.parameters():
            p.requires_grad = False

        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.empty_class_id = empty_class_id
        self.confidence_threshold = confidence_threshold
        self.l2sp_weight = l2sp_weight
        self.entropy_bonus = entropy_bonus
        self.missed_penalty_weight = missed_penalty_weight
        self.kl_weight = kl_weight
        self.log_freq = log_freq
        self.save_freq = save_freq
        self.checkpoint_dir = checkpoint_dir

        # Store reference weights for L2-SP regularization
        self.reference_state_dict = {
            k: v.clone().detach()
            for k, v in detr_model.state_dict().items()
        }

        # Create frozen reference model for KL divergence computation
        # This avoids weight swapping overhead and deepcopy issues with GraphModule
        self.reference_model = None
        if kl_weight > 0 and detr_config is not None:
            from models.detr import DETR
            self.reference_model = DETR(
                d_model=detr_config.get('d_model', 256),
                n_classes=detr_config.get('n_classes', 4),
                n_tokens=detr_config.get('n_tokens', 225),
                n_layers=detr_config.get('n_layers', 6),
                n_heads=detr_config.get('n_heads', 8),
                n_queries=detr_config.get('n_queries', 50),
            ).to(device)
            self.reference_model.load_state_dict(self.reference_state_dict)
            self.reference_model.eval()
            for p in self.reference_model.parameters():
                p.requires_grad = False
            print(f"Created reference model for KL divergence (kl_weight={kl_weight})")

        # Setup optimizer with different LRs for backbone/transformer
        if freeze_backbone:
            for p in self.model.backbone.parameters():
                p.requires_grad = False
            backbone_params = []
        else:
            backbone_params = [p for n, p in self.model.named_parameters() if "backbone." in n]

        transformer_params = [p for n, p in self.model.named_parameters() if "backbone." not in n]

        param_groups = [{"params": transformer_params, "lr": lr}]
        if backbone_params:
            param_groups.append({"params": backbone_params, "lr": backbone_lr})

        self.optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)

        # Training history
        self.hist = []
        self.val_hist = []

        import os
        os.makedirs(checkpoint_dir, exist_ok=True)

    def compute_l2sp_loss(self) -> torch.Tensor:
        """L2-SP: penalize deviation from reference weights."""
        l2sp_loss = torch.tensor(0.0, device=self.device)
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self.reference_state_dict:
                ref = self.reference_state_dict[name].to(self.device)
                l2sp_loss += ((param - ref) ** 2).sum()
        return l2sp_loss

    def compute_kl_loss(
        self,
        images: torch.Tensor,
        current_logits: torch.Tensor,
        current_boxes: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute divergence between current and reference policy.

        Combines:
        1. KL divergence over class distributions
        2. L1 distance for box coordinates

        This prevents the policy from drifting too far from the pretrained model,
        avoiding degenerate solutions like "predict everything" or "predict nothing".

        Args:
            images: Input images (B, C, H, W)
            current_logits: Class logits from current model (B, N_queries, n_classes)
            current_boxes: Box predictions from current model (B, N_queries, 4)

        Returns:
            Combined divergence loss
        """
        if self.reference_model is None:
            return torch.tensor(0.0, device=self.device)

        with torch.no_grad():
            ref_class_preds, ref_bbox_preds = self.reference_model(images)
            ref_logits = ref_class_preds[:, -1, :, :]  # (B, N_queries, n_classes)
            ref_boxes = ref_bbox_preds[:, -1, :, :].sigmoid()  # (B, N_queries, 4)

        # 1. KL divergence over class distributions
        # KL(P || Q) = sum(P * log(P/Q)) = sum(P * (log P - log Q))
        current_probs = F.softmax(current_logits, dim=-1)
        ref_log_probs = F.log_softmax(ref_logits, dim=-1)
        current_log_probs = F.log_softmax(current_logits, dim=-1)

        # KL divergence per query
        kl_div = (current_probs * (current_log_probs - ref_log_probs)).sum(dim=-1)  # (B, N_queries)
        class_kl = kl_div.mean()

        # 2. Box divergence: L1 distance between current and reference boxes
        # Scale by 5 to match typical loss scale (similar to DETR loss weighting)
        box_l1 = F.l1_loss(current_boxes, ref_boxes) * 5.0

        # Combined divergence
        return class_kl + box_l1

    def train_step(self, images: torch.Tensor) -> Dict[str, float]:
        """
        Single training step - maximize reward.

        Key: Gradients flow from reward model output through pred_boxes/pred_logits
        back to DETR decoder parameters.
        """
        images = images.to(self.device)

        # Forward through DETR (trainable)
        class_preds, bbox_preds, encoder_features, query_embeds = \
            self.model(images, return_intermediates=True)

        # Use final decoder layer
        pred_logits = class_preds[:, -1, :, :]  # (B, N_queries, n_classes)
        pred_boxes = bbox_preds[:, -1, :, :].sigmoid()  # (B, N_queries, 4)

        # Get class predictions and confidence
        pred_probs = pred_logits.softmax(dim=-1)
        pred_classes = pred_probs.argmax(dim=-1)
        confidence = pred_probs.max(dim=-1).values

        # Forward through reward model
        # Note: encoder_features and query_embeds are detached to prevent
        # reward model from being "fooled" by learning to produce
        # features that look good to the reward model but don't
        # actually correspond to good detections
        # In offline mode, pass None for query_embeddings
        query_embeds_for_model = query_embeds.detach() if self.reward_model.use_query_embeddings else None
        reward_output = self.reward_model(
            image_features=encoder_features.detach(),
            query_embeddings=query_embeds_for_model,
            pred_boxes=pred_boxes,  # Gradients flow through here!
            pred_logits=pred_logits,  # And here!
        )

        # Create mask for which predictions to train on
        train_mask = (pred_classes != self.empty_class_id)
        if self.confidence_threshold > 0:
            train_mask = train_mask & (confidence > self.confidence_threshold)

        # Reward-based loss: negative reward (minimize = maximize reward)
        # Weight by confidence to focus on predictions the model is sure about
        if train_mask.any():
            masked_reward = reward_output.reward[train_mask]
            masked_confidence = confidence[train_mask]

            # Reward loss: -reward weighted by confidence
            reward_loss = -(masked_reward * masked_confidence).mean()

            # Track positive reward predictions
            positive_reward_frac = (masked_reward > 0).float().mean().item()
        else:
            # Use a tensor connected to DETR's computation graph to maintain gradients
            # This produces 0 loss but keeps the gradient flow intact
            reward_loss = pred_logits.sum() * 0.0
            positive_reward_frac = 0.0

        # Entropy bonus to encourage exploration
        # Prevents model from becoming too confident too quickly
        entropy = -(pred_probs * (pred_probs + 1e-8).log()).sum(dim=-1).mean()
        entropy_loss = -self.entropy_bonus * entropy

        # L2-SP regularization
        l2sp_loss = self.l2sp_weight * self.compute_l2sp_loss()

        # Missed detection penalty
        # Penalize high probability of missed detections (per-image signal)
        # This encourages DETR to make more predictions to cover GT objects
        missed_penalty = self.missed_penalty_weight * reward_output.has_missed_prob.mean()

        # KL divergence penalty - prevents policy from drifting too far from reference
        # This is the key mechanism to prevent reward hacking / degenerate solutions
        # Includes both class KL and box L1 divergence
        kl_loss = self.kl_weight * self.compute_kl_loss(images, pred_logits, pred_boxes)

        # Track prediction counts for logging
        num_preds_per_image = train_mask.sum(dim=-1).float()  # (B,)
        mean_fp_prob = reward_output.false_positive_prob[train_mask].mean() if train_mask.any() else torch.tensor(0.0)

        # Total loss
        total_loss = reward_loss + entropy_loss + l2sp_loss + missed_penalty + kl_loss

        # Backward pass
        self.optimizer.zero_grad()
        total_loss.backward()

        # Gradient clipping
        nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)

        self.optimizer.step()

        return {
            'loss': total_loss.item(),
            'reward_loss': reward_loss.item(),
            'entropy': entropy.item(),
            'l2sp_loss': l2sp_loss.item(),
            'missed_penalty': missed_penalty.item(),
            'kl_loss': kl_loss.item() if isinstance(kl_loss, torch.Tensor) else kl_loss,
            'mean_missed_prob': reward_output.has_missed_prob.mean().item(),
            'mean_fp_prob': mean_fp_prob.item() if isinstance(mean_fp_prob, torch.Tensor) else mean_fp_prob,
            'mean_reward': reward_output.reward[train_mask].mean().item() if train_mask.any() else 0,
            'positive_reward_frac': positive_reward_frac,
            'num_predictions': train_mask.sum().item(),
            'preds_per_image': num_preds_per_image.mean().item(),
        }

    @torch.no_grad()
    def validate(self, oracle) -> Dict[str, float]:
        """Validate using Oracle (ground truth comparison)."""
        if self.val_loader is None:
            return {}

        self.model.eval()

        total_well = 0
        total_poor = 0
        total_fp = 0
        total_missed = 0
        total_preds = 0

        for images, (gt_classes, gt_boxes, gt_mask, _) in self.val_loader:
            images = images.to(self.device)
            gt_classes = gt_classes.to(self.device)
            gt_boxes = gt_boxes.to(self.device)
            gt_mask = gt_mask.to(self.device)

            # Get DETR predictions
            class_preds, bbox_preds = self.model(images)
            pred_logits = class_preds[:, -1, :, :]
            pred_boxes = bbox_preds[:, -1, :, :].sigmoid()
            pred_classes = pred_logits.argmax(dim=-1)

            B = images.shape[0]
            for b in range(B):
                # Filter non-background
                mask = pred_classes[b] != self.empty_class_id

                feedback = oracle.get_multi_signal_feedback(
                    pred_boxes=pred_boxes[b][mask] if mask.any() else pred_boxes[b][:0],
                    pred_classes=pred_classes[b][mask] if mask.any() else pred_classes[b][:0],
                    gt_boxes=gt_boxes[b],
                    gt_classes=gt_classes[b],
                    gt_mask=gt_mask[b],
                )

                total_well += feedback.num_well_localized
                total_poor += feedback.num_poorly_localized
                total_fp += feedback.num_false_positives
                total_missed += feedback.num_missed
                total_preds += mask.sum().item()

        self.model.train()

        return {
            'val_well': total_well,
            'val_poor': total_poor,
            'val_fp': total_fp,
            'val_missed': total_missed,
            'val_preds': total_preds,
            'val_precision': total_well / max(total_preds, 1),
        }

    def train(self, oracle=None):
        """Full training loop."""
        import sys
        from tqdm.auto import tqdm

        print(f"Training DETR with reward guidance for {self.epochs} epochs...")
        print(f"Using device: {self.device}")

        self.model.train()

        for epoch in range(self.epochs):
            epoch_metrics = {
                'loss': 0, 'reward_loss': 0, 'mean_reward': 0,
                'positive_reward_frac': 0, 'num_predictions': 0,
                'preds_per_image': 0, 'kl_loss': 0, 'mean_fp_prob': 0,
            }
            num_batches = 0

            pbar = tqdm(
                self.train_loader,
                desc=f"Epoch {epoch+1}/{self.epochs}",
                file=sys.stdout,
            )

            for images, _ in pbar:
                metrics = self.train_step(images)

                for k in epoch_metrics:
                    epoch_metrics[k] += metrics.get(k, 0)
                num_batches += 1

                pbar.set_postfix({
                    'loss': f"{metrics['loss']:.4f}",
                    'reward': f"{metrics['mean_reward']:.3f}",
                    'preds': f"{metrics['preds_per_image']:.1f}",
                })

            # Epoch averages
            for k in epoch_metrics:
                if k != 'num_predictions':
                    epoch_metrics[k] /= num_batches

            self.hist.append({'epoch': epoch + 1, **epoch_metrics})

            # Validation
            if (epoch + 1) % self.log_freq == 0 and oracle is not None:
                val_metrics = self.validate(oracle)
                self.val_hist.append({'epoch': epoch + 1, **val_metrics})

                print(f"\nEpoch {epoch+1}: loss={epoch_metrics['loss']:.4f}, "
                      f"mean_reward={epoch_metrics['mean_reward']:.3f}, "
                      f"preds/img={epoch_metrics['preds_per_image']:.1f}")
                print(f"  Val: well={val_metrics['val_well']}, poor={val_metrics['val_poor']}, "
                      f"fp={val_metrics['val_fp']}, missed={val_metrics['val_missed']}, "
                      f"precision={val_metrics['val_precision']:.3f}, preds={val_metrics['val_preds']}")

            # Save checkpoint
            if (epoch + 1) % self.save_freq == 0:
                self.save_checkpoint(epoch + 1)

        print("\nReward-guided DETR training complete!")

    def save_checkpoint(self, epoch: int):
        """Save model checkpoint."""
        import os
        path = os.path.join(self.checkpoint_dir, f"reward_guided_epoch{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'hist': self.hist,
            'val_hist': self.val_hist,
        }, path)
        print(f"Saved checkpoint to {path}")


if __name__ == "__main__":
    # Quick test of reward model - both online and offline modes
    print("Testing DetectionRewardModel...")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Create dummy inputs
    B, N_tokens, N_queries, d_model = 2, 225, 50, 256
    n_classes = 4

    image_features = torch.randn(B, N_tokens, d_model, device=device)
    query_embeddings = torch.randn(B, N_queries, d_model, device=device)
    pred_boxes = torch.rand(B, N_queries, 4, device=device)
    pred_logits = torch.randn(B, N_queries, n_classes, device=device)

    # Test online mode (with query embeddings)
    print("\n=== Testing ONLINE mode (use_query_embeddings=True) ===")
    reward_model_online = DetectionRewardModel(
        d_model=256,
        n_classes=4,
        hidden_dim=512,
        use_query_embeddings=True,
    ).to(device)

    output_online = reward_model_online(
        image_features=image_features,
        query_embeddings=query_embeddings,
        pred_boxes=pred_boxes,
        pred_logits=pred_logits,
    )

    print(f"Output shapes:")
    print(f"  well_localized_prob: {output_online.well_localized_prob.shape}")
    print(f"  reward: {output_online.reward.shape}")
    print(f"Reward stats: min={output_online.reward.min():.3f}, max={output_online.reward.max():.3f}, mean={output_online.reward.mean():.3f}")

    # Test offline mode (without query embeddings)
    print("\n=== Testing OFFLINE mode (use_query_embeddings=False) ===")
    reward_model_offline = DetectionRewardModel(
        d_model=256,
        n_classes=4,
        hidden_dim=512,
        use_query_embeddings=False,
    ).to(device)

    output_offline = reward_model_offline(
        image_features=image_features,
        query_embeddings=None,  # Not needed in offline mode
        pred_boxes=pred_boxes,
        pred_logits=pred_logits,
    )

    print(f"Output shapes:")
    print(f"  well_localized_prob: {output_offline.well_localized_prob.shape}")
    print(f"  reward: {output_offline.reward.shape}")
    print(f"Reward stats: min={output_offline.reward.min():.3f}, max={output_offline.reward.max():.3f}, mean={output_offline.reward.mean():.3f}")

    # Test loss computation (same for both modes)
    print("\n=== Testing loss computation ===")
    well_targets = torch.zeros(B, N_queries, dtype=torch.bool, device=device)
    well_targets[:, :5] = True  # First 5 are well-localized

    poor_targets = torch.zeros(B, N_queries, dtype=torch.bool, device=device)
    poor_targets[:, 5:10] = True  # Next 5 are poorly localized

    fp_targets = torch.zeros(B, N_queries, dtype=torch.bool, device=device)
    fp_targets[:, 10:20] = True  # Next 10 are false positives

    has_missed_targets = torch.tensor([True, False], device=device)

    losses = reward_model_offline.compute_loss(
        output=output_offline,
        well_localized_targets=well_targets,
        poorly_localized_targets=poor_targets,
        false_positive_targets=fp_targets,
        has_missed_targets=has_missed_targets,
    )

    print(f"Loss values:")
    for k, v in losses.items():
        print(f"  {k}: {v.item():.4f}")

    # Compare parameter counts
    online_params = sum(p.numel() for p in reward_model_online.parameters()) / 1e6
    offline_params = sum(p.numel() for p in reward_model_offline.parameters()) / 1e6
    print(f"\nParameter counts:")
    print(f"  Online model:  {online_params:.3f}M")
    print(f"  Offline model: {offline_params:.3f}M")

    print("\nReward model test passed!")
