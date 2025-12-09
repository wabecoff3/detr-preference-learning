"""
Oracle class for providing preference feedback on DETR predictions.

Simulates a human annotator who can judge detection quality by comparing
against ground truth.

Supports multiple feedback modes:
1. Binary per-object: Each predicted box gets a good/bad label
2. Binary per-image: The entire detection output gets a single good/bad label
3. Multi-signal: Rich feedback with 4 signal types for gradient-based optimization
"""

import torch
import numpy as np
from torchvision.ops import box_iou, box_convert
from typing import Tuple, List, Optional, Dict, NamedTuple
from dataclasses import dataclass
from enum import IntEnum


class SignalType(IntEnum):
    """Types of oracle feedback signals."""
    WELL_LOCALIZED = 0    # IoU >= threshold, correct class (reward)
    POORLY_LOCALIZED = 1  # Low IoU but some overlap, correct class (weak penalty)
    FALSE_POSITIVE = 2    # Wrong class or no overlap (penalty)
    MISSED = 3            # GT object not detected (penalty for recall)


@dataclass
class PerObjectFeedback:
    """Feedback for each predicted object in an image."""
    is_good: torch.Tensor  # (num_predictions,) boolean
    matched_gt_idx: torch.Tensor  # (num_predictions,) index of matched GT or -1
    iou_scores: torch.Tensor  # (num_predictions,) IoU with matched GT


@dataclass
class PerImageFeedback:
    """Aggregate feedback for an entire image."""
    is_good: bool
    num_true_positives: int
    num_false_positives: int
    num_missed: int  # GT objects not detected
    mean_iou: float


@dataclass
class MultiSignalFeedback:
    """Rich multi-signal feedback for an image's predictions.

    Provides 4 types of signals:
    - well_localized: Predictions with IoU >= threshold and correct class
    - poorly_localized: Predictions with some overlap but IoU < threshold
    - false_positives: Predictions with wrong class or no overlap
    - missed_gt: GT objects that weren't detected by any prediction

    Each signal includes indices and relevant scores for gradient computation.
    """
    # Per-prediction signals (indices into prediction array)
    well_localized_mask: torch.Tensor      # (N,) bool - which preds are well-localized
    poorly_localized_mask: torch.Tensor    # (N,) bool - which preds are poorly localized
    false_positive_mask: torch.Tensor      # (N,) bool - which preds are false positives

    # Per-GT signals
    missed_gt_mask: torch.Tensor           # (M,) bool - which GT objects were missed

    # Matching info for computing losses
    pred_to_gt_idx: torch.Tensor           # (N,) index of matched GT or -1
    gt_to_pred_idx: torch.Tensor           # (M,) index of matched pred or -1
    iou_scores: torch.Tensor               # (N,) IoU with best-matching GT

    # Scalar counts for logging
    num_well_localized: int
    num_poorly_localized: int
    num_false_positives: int
    num_missed: int

    # For reward computation
    signal_type: torch.Tensor              # (N,) SignalType enum for each prediction


class DetectionOracle:
    """
    Oracle that provides binary feedback on object detection predictions.

    Given predicted boxes/classes and ground truth, determines which
    predictions are "good" (correct detections) vs "bad" (false positives
    or poor localizations).

    Args:
        iou_threshold: Minimum IoU for a prediction to be considered correct
        require_class_match: Whether class must match for positive feedback
        image_quality_threshold: Fraction of GT that must be detected for
            image-level positive feedback
    """

    def __init__(
        self,
        iou_threshold: float = 0.5,
        require_class_match: bool = True,
        image_quality_threshold: float = 0.5,
    ):
        self.iou_threshold = iou_threshold
        self.require_class_match = require_class_match
        self.image_quality_threshold = image_quality_threshold

    def get_per_object_feedback(
        self,
        pred_boxes: torch.Tensor,  # (N, 4) in cxcywh format, normalized
        pred_classes: torch.Tensor,  # (N,) predicted class indices
        gt_boxes: torch.Tensor,  # (M, 4) in cxcywh format, normalized
        gt_classes: torch.Tensor,  # (M,) ground truth class indices
        gt_mask: Optional[torch.Tensor] = None,  # (M,) boolean mask for valid GT
    ) -> PerObjectFeedback:
        """
        Get binary feedback for each predicted object.

        A prediction is "good" if:
        1. It has IoU >= threshold with some GT box
        2. (Optionally) The predicted class matches the GT class
        3. The GT box hasn't already been matched to a higher-confidence prediction

        Returns:
            PerObjectFeedback with is_good mask and matching details
        """
        device = pred_boxes.device
        num_preds = pred_boxes.shape[0]

        # Filter GT by mask if provided
        if gt_mask is not None:
            valid_gt = gt_mask.bool()
            gt_boxes = gt_boxes[valid_gt]
            gt_classes = gt_classes[valid_gt]

        num_gt = gt_boxes.shape[0]

        # Handle empty cases
        if num_preds == 0:
            return PerObjectFeedback(
                is_good=torch.zeros(0, dtype=torch.bool, device=device),
                matched_gt_idx=torch.full((0,), -1, dtype=torch.long, device=device),
                iou_scores=torch.zeros(0, dtype=torch.float, device=device),
            )

        if num_gt == 0:
            # No ground truth - all predictions are false positives
            return PerObjectFeedback(
                is_good=torch.zeros(num_preds, dtype=torch.bool, device=device),
                matched_gt_idx=torch.full((num_preds,), -1, dtype=torch.long, device=device),
                iou_scores=torch.zeros(num_preds, dtype=torch.float, device=device),
            )

        # Convert to xyxy for IoU computation
        pred_boxes_xyxy = box_convert(pred_boxes, in_fmt="cxcywh", out_fmt="xyxy")
        gt_boxes_xyxy = box_convert(gt_boxes, in_fmt="cxcywh", out_fmt="xyxy")

        # Compute IoU matrix (N x M)
        iou_matrix = box_iou(pred_boxes_xyxy, gt_boxes_xyxy)

        # Greedy matching: assign each prediction to best available GT
        is_good = torch.zeros(num_preds, dtype=torch.bool, device=device)
        matched_gt_idx = torch.full((num_preds,), -1, dtype=torch.long, device=device)
        iou_scores = torch.zeros(num_preds, dtype=torch.float, device=device)

        gt_matched = torch.zeros(num_gt, dtype=torch.bool, device=device)

        # Sort predictions by max IoU (higher confidence first conceptually)
        max_ious, best_gt = iou_matrix.max(dim=1)
        sorted_pred_idx = max_ious.argsort(descending=True)

        for pred_idx in sorted_pred_idx:
            best_iou = max_ious[pred_idx]
            best_gt_idx = best_gt[pred_idx]

            iou_scores[pred_idx] = best_iou

            if best_iou < self.iou_threshold:
                continue  # No good match

            if gt_matched[best_gt_idx]:
                # GT already matched - find next best unmatched GT
                for gt_idx in iou_matrix[pred_idx].argsort(descending=True):
                    if not gt_matched[gt_idx] and iou_matrix[pred_idx, gt_idx] >= self.iou_threshold:
                        best_gt_idx = gt_idx
                        best_iou = iou_matrix[pred_idx, gt_idx]
                        break
                else:
                    continue  # No unmatched GT with sufficient IoU

            # Check class match if required
            if self.require_class_match:
                if pred_classes[pred_idx] != gt_classes[best_gt_idx]:
                    continue

            # This prediction is good!
            is_good[pred_idx] = True
            matched_gt_idx[pred_idx] = best_gt_idx
            iou_scores[pred_idx] = best_iou
            gt_matched[best_gt_idx] = True

        return PerObjectFeedback(
            is_good=is_good,
            matched_gt_idx=matched_gt_idx,
            iou_scores=iou_scores,
        )

    def get_per_image_feedback(
        self,
        pred_boxes: torch.Tensor,
        pred_classes: torch.Tensor,
        gt_boxes: torch.Tensor,
        gt_classes: torch.Tensor,
        gt_mask: Optional[torch.Tensor] = None,
    ) -> PerImageFeedback:
        """
        Get aggregate binary feedback for an entire image.

        Image is "good" if:
        - At least `image_quality_threshold` fraction of GT objects are detected
        - AND false positive rate is reasonable

        Returns:
            PerImageFeedback with overall quality assessment
        """
        # Get per-object feedback first
        obj_feedback = self.get_per_object_feedback(
            pred_boxes, pred_classes, gt_boxes, gt_classes, gt_mask
        )

        # Filter GT by mask
        if gt_mask is not None:
            num_gt = gt_mask.bool().sum().item()
        else:
            num_gt = gt_boxes.shape[0]

        num_preds = pred_boxes.shape[0]
        num_tp = obj_feedback.is_good.sum().item()
        num_fp = num_preds - num_tp
        num_missed = num_gt - num_tp

        # Calculate mean IoU of true positives
        if num_tp > 0:
            mean_iou = obj_feedback.iou_scores[obj_feedback.is_good].mean().item()
        else:
            mean_iou = 0.0

        # Image is good if we detected enough GT objects
        if num_gt > 0:
            recall = num_tp / num_gt
            is_good = recall >= self.image_quality_threshold
        else:
            # No GT objects - image is good if no false positives
            is_good = num_fp == 0

        return PerImageFeedback(
            is_good=is_good,
            num_true_positives=num_tp,
            num_false_positives=num_fp,
            num_missed=num_missed,
            mean_iou=mean_iou,
        )

    def batch_per_object_feedback(
        self,
        pred_boxes: torch.Tensor,  # (B, N, 4)
        pred_classes: torch.Tensor,  # (B, N)
        gt_boxes: torch.Tensor,  # (B, M, 4)
        gt_classes: torch.Tensor,  # (B, M)
        gt_masks: Optional[torch.Tensor] = None,  # (B, M)
        pred_masks: Optional[torch.Tensor] = None,  # (B, N) - which preds to evaluate
    ) -> List[PerObjectFeedback]:
        """
        Get per-object feedback for a batch of images.

        Returns:
            List of PerObjectFeedback, one per image in batch
        """
        batch_size = pred_boxes.shape[0]
        results = []

        for i in range(batch_size):
            p_boxes = pred_boxes[i]
            p_classes = pred_classes[i]
            g_boxes = gt_boxes[i]
            g_classes = gt_classes[i]
            g_mask = gt_masks[i] if gt_masks is not None else None

            # Filter predictions if mask provided
            if pred_masks is not None:
                p_mask = pred_masks[i].bool()
                p_boxes = p_boxes[p_mask]
                p_classes = p_classes[p_mask]

            feedback = self.get_per_object_feedback(
                p_boxes, p_classes, g_boxes, g_classes, g_mask
            )
            results.append(feedback)

        return results

    def get_multi_signal_feedback(
        self,
        pred_boxes: torch.Tensor,  # (N, 4) in cxcywh format, normalized
        pred_classes: torch.Tensor,  # (N,) predicted class indices
        gt_boxes: torch.Tensor,  # (M, 4) in cxcywh format, normalized
        gt_classes: torch.Tensor,  # (M,) ground truth class indices
        gt_mask: Optional[torch.Tensor] = None,  # (M,) boolean mask for valid GT
        poor_localization_threshold: float = 0.1,  # Min IoU to be "poorly localized" vs "false positive"
    ) -> MultiSignalFeedback:
        """
        Get rich multi-signal feedback for gradient-based optimization.

        Uses fast vectorized matching - each prediction matches to its best GT
        without greedy deduplication (faster, and acceptable for training signal).
        """
        device = pred_boxes.device
        num_preds = pred_boxes.shape[0]

        # Filter GT by mask if provided
        if gt_mask is not None:
            valid_gt = gt_mask.bool()
            gt_boxes = gt_boxes[valid_gt]
            gt_classes = gt_classes[valid_gt]

        num_gt = gt_boxes.shape[0]

        # Initialize output tensors
        well_localized_mask = torch.zeros(num_preds, dtype=torch.bool, device=device)
        poorly_localized_mask = torch.zeros(num_preds, dtype=torch.bool, device=device)
        false_positive_mask = torch.zeros(num_preds, dtype=torch.bool, device=device)
        signal_type = torch.full((num_preds,), SignalType.FALSE_POSITIVE, dtype=torch.long, device=device)
        pred_to_gt_idx = torch.full((num_preds,), -1, dtype=torch.long, device=device)
        iou_scores = torch.zeros(num_preds, dtype=torch.float, device=device)

        # Handle empty predictions
        if num_preds == 0:
            missed_gt_mask = torch.ones(num_gt, dtype=torch.bool, device=device) if num_gt > 0 else torch.zeros(0, dtype=torch.bool, device=device)
            gt_to_pred_idx = torch.full((num_gt,), -1, dtype=torch.long, device=device)
            return MultiSignalFeedback(
                well_localized_mask=well_localized_mask,
                poorly_localized_mask=poorly_localized_mask,
                false_positive_mask=false_positive_mask,
                missed_gt_mask=missed_gt_mask,
                pred_to_gt_idx=pred_to_gt_idx,
                gt_to_pred_idx=gt_to_pred_idx,
                iou_scores=iou_scores,
                num_well_localized=0,
                num_poorly_localized=0,
                num_false_positives=0,
                num_missed=num_gt,
                signal_type=signal_type,
            )

        # Handle empty GT
        if num_gt == 0:
            false_positive_mask[:] = True
            return MultiSignalFeedback(
                well_localized_mask=well_localized_mask,
                poorly_localized_mask=poorly_localized_mask,
                false_positive_mask=false_positive_mask,
                missed_gt_mask=torch.zeros(0, dtype=torch.bool, device=device),
                pred_to_gt_idx=pred_to_gt_idx,
                gt_to_pred_idx=torch.zeros(0, dtype=torch.long, device=device),
                iou_scores=iou_scores,
                num_well_localized=0,
                num_poorly_localized=0,
                num_false_positives=num_preds,
                num_missed=0,
                signal_type=signal_type,
            )

        # Convert to xyxy for IoU computation
        pred_boxes_xyxy = box_convert(pred_boxes, in_fmt="cxcywh", out_fmt="xyxy")
        gt_boxes_xyxy = box_convert(gt_boxes, in_fmt="cxcywh", out_fmt="xyxy")

        # Compute IoU matrix (N x M)
        iou_matrix = box_iou(pred_boxes_xyxy, gt_boxes_xyxy)

        # Fast vectorized matching: each pred matches to best GT
        max_ious, best_gt_idx = iou_matrix.max(dim=1)  # (N,), (N,)
        iou_scores = max_ious
        pred_to_gt_idx = best_gt_idx

        # Check class match (vectorized)
        if self.require_class_match:
            pred_gt_classes = gt_classes[best_gt_idx]  # (N,)
            class_matches = (pred_classes == pred_gt_classes)  # (N,)
        else:
            class_matches = torch.ones(num_preds, dtype=torch.bool, device=device)

        # Classify predictions (vectorized)
        well_localized_mask = (max_ious >= self.iou_threshold) & class_matches
        poorly_localized_mask = (max_ious >= poor_localization_threshold) & (max_ious < self.iou_threshold) & class_matches
        false_positive_mask = ~well_localized_mask & ~poorly_localized_mask

        # Set signal types
        signal_type[well_localized_mask] = SignalType.WELL_LOCALIZED
        signal_type[poorly_localized_mask] = SignalType.POORLY_LOCALIZED
        signal_type[false_positive_mask] = SignalType.FALSE_POSITIVE

        # Clear pred_to_gt for false positives
        pred_to_gt_idx[false_positive_mask] = -1

        # Identify which GT objects were matched by well-localized predictions
        gt_matched = torch.zeros(num_gt, dtype=torch.bool, device=device)
        gt_to_pred_idx = torch.full((num_gt,), -1, dtype=torch.long, device=device)

        # For well-localized predictions, mark their GT as matched
        well_pred_indices = well_localized_mask.nonzero(as_tuple=True)[0]
        if len(well_pred_indices) > 0:
            matched_gt_indices = pred_to_gt_idx[well_pred_indices]
            gt_matched[matched_gt_indices] = True
            gt_to_pred_idx[matched_gt_indices] = well_pred_indices

        # Missed GT = not matched by any well-localized prediction
        missed_gt_mask = ~gt_matched

        return MultiSignalFeedback(
            well_localized_mask=well_localized_mask,
            poorly_localized_mask=poorly_localized_mask,
            false_positive_mask=false_positive_mask,
            missed_gt_mask=missed_gt_mask,
            pred_to_gt_idx=pred_to_gt_idx,
            gt_to_pred_idx=gt_to_pred_idx,
            iou_scores=iou_scores,
            num_well_localized=well_localized_mask.sum().item(),
            num_poorly_localized=poorly_localized_mask.sum().item(),
            num_false_positives=false_positive_mask.sum().item(),
            num_missed=missed_gt_mask.sum().item(),
            signal_type=signal_type,
        )

    def batch_multi_signal_feedback(
        self,
        pred_boxes: torch.Tensor,  # (B, N, 4)
        pred_classes: torch.Tensor,  # (B, N)
        gt_boxes: torch.Tensor,  # (B, M, 4)
        gt_classes: torch.Tensor,  # (B, M)
        gt_masks: Optional[torch.Tensor] = None,  # (B, M)
        pred_masks: Optional[torch.Tensor] = None,  # (B, N) - which preds to evaluate
        poor_localization_threshold: float = 0.1,
    ) -> List[MultiSignalFeedback]:
        """Get multi-signal feedback for a batch of images."""
        batch_size = pred_boxes.shape[0]
        results = []

        for i in range(batch_size):
            p_boxes = pred_boxes[i]
            p_classes = pred_classes[i]
            g_boxes = gt_boxes[i]
            g_classes = gt_classes[i]
            g_mask = gt_masks[i] if gt_masks is not None else None

            # Filter predictions if mask provided
            if pred_masks is not None:
                p_mask = pred_masks[i].bool()
                p_boxes = p_boxes[p_mask]
                p_classes = p_classes[p_mask]

            feedback = self.get_multi_signal_feedback(
                p_boxes, p_classes, g_boxes, g_classes, g_mask,
                poor_localization_threshold=poor_localization_threshold,
            )
            results.append(feedback)

        return results


class PreferenceDataCollector:
    """
    Collects preference data by running a model and getting Oracle feedback.

    Used to generate the binary preference dataset for training.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        oracle: DetectionOracle,
        device: torch.device,
        empty_class_id: int = 0,
    ):
        self.model = model
        self.oracle = oracle
        self.device = device
        self.empty_class_id = empty_class_id

    @torch.no_grad()
    def collect_feedback(
        self,
        dataloader: torch.utils.data.DataLoader,
        max_samples: Optional[int] = None,
    ) -> Dict[str, List]:
        """
        Run model on data and collect Oracle feedback.

        Returns dict with:
            - images: list of image tensors
            - pred_boxes: list of predicted boxes per image
            - pred_classes: list of predicted classes per image
            - gt_boxes: list of GT boxes per image
            - gt_classes: list of GT classes per image
            - per_object_feedback: list of PerObjectFeedback per image
            - per_image_feedback: list of PerImageFeedback per image
        """
        self.model.eval()

        collected = {
            "images": [],
            "pred_boxes": [],
            "pred_classes": [],
            "pred_probs": [],
            "gt_boxes": [],
            "gt_classes": [],
            "per_object_feedback": [],
            "per_image_feedback": [],
        }

        num_collected = 0

        for batch_idx, (images, (gt_classes, gt_boxes, gt_masks, image_ids)) in enumerate(dataloader):
            images = images.to(self.device)

            # Run model
            class_logits, bbox_preds = self.model(images)

            # Get final decoder layer outputs
            class_logits = class_logits[:, -1, :]  # (B, N, num_classes)
            bbox_preds = bbox_preds[:, -1, :].sigmoid()  # (B, N, 4)

            class_probs = class_logits.softmax(dim=-1)
            pred_classes = class_probs.argmax(dim=-1)  # (B, N)

            # Process each image in batch
            batch_size = images.shape[0]
            for i in range(batch_size):
                # Filter out background predictions
                non_empty = pred_classes[i] != self.empty_class_id

                p_boxes = bbox_preds[i]  # Keep all for training
                p_classes = pred_classes[i]
                p_probs = class_probs[i].max(dim=-1).values

                g_boxes = gt_boxes[i].to(self.device)
                g_classes = gt_classes[i].to(self.device)
                g_mask = gt_masks[i].to(self.device)

                # Get feedback
                obj_feedback = self.oracle.get_per_object_feedback(
                    p_boxes[non_empty], p_classes[non_empty],
                    g_boxes, g_classes, g_mask
                )

                img_feedback = self.oracle.get_per_image_feedback(
                    p_boxes[non_empty], p_classes[non_empty],
                    g_boxes, g_classes, g_mask
                )

                # Store
                collected["images"].append(images[i].cpu())
                collected["pred_boxes"].append(p_boxes.cpu())
                collected["pred_classes"].append(p_classes.cpu())
                collected["pred_probs"].append(p_probs.cpu())
                collected["gt_boxes"].append(g_boxes.cpu())
                collected["gt_classes"].append(g_classes.cpu())
                collected["per_object_feedback"].append(obj_feedback)
                collected["per_image_feedback"].append(img_feedback)

                num_collected += 1

                if max_samples and num_collected >= max_samples:
                    return collected

        return collected


if __name__ == "__main__":
    # Quick test
    oracle = DetectionOracle(iou_threshold=0.5)

    # Test case: 2 predictions, 2 GT
    pred_boxes = torch.tensor([
        [0.5, 0.5, 0.2, 0.2],  # Good match with GT 0
        [0.1, 0.1, 0.1, 0.1],  # False positive
    ])
    pred_classes = torch.tensor([1, 2])

    gt_boxes = torch.tensor([
        [0.5, 0.5, 0.2, 0.2],  # Should match pred 0
        [0.8, 0.8, 0.15, 0.15],  # Missed
    ])
    gt_classes = torch.tensor([1, 1])

    feedback = oracle.get_per_object_feedback(
        pred_boxes, pred_classes, gt_boxes, gt_classes
    )

    print("Per-object feedback test:")
    print(f"  Is good: {feedback.is_good}")
    print(f"  Matched GT: {feedback.matched_gt_idx}")
    print(f"  IoU scores: {feedback.iou_scores}")

    img_feedback = oracle.get_per_image_feedback(
        pred_boxes, pred_classes, gt_boxes, gt_classes
    )

    print("\nPer-image feedback test:")
    print(f"  Is good: {img_feedback.is_good}")
    print(f"  TPs: {img_feedback.num_true_positives}")
    print(f"  FPs: {img_feedback.num_false_positives}")
    print(f"  Missed: {img_feedback.num_missed}")

    # Test multi-signal feedback
    print("\n" + "="*50)
    print("Multi-signal feedback test:")
    print("="*50)

    # More complex test case
    pred_boxes_2 = torch.tensor([
        [0.5, 0.5, 0.2, 0.2],    # Well-localized (IoU=1.0 with GT 0)
        [0.52, 0.52, 0.18, 0.18], # Poorly localized (IoU~0.3 with GT 0, but GT 0 taken)
        [0.1, 0.1, 0.1, 0.1],    # False positive (no overlap)
        [0.8, 0.75, 0.15, 0.15], # Poorly localized with GT 1 (IoU~0.3)
    ])
    pred_classes_2 = torch.tensor([1, 1, 2, 1])

    gt_boxes_2 = torch.tensor([
        [0.5, 0.5, 0.2, 0.2],    # GT 0
        [0.8, 0.8, 0.15, 0.15],  # GT 1
        [0.3, 0.3, 0.1, 0.1],    # GT 2 - will be missed
    ])
    gt_classes_2 = torch.tensor([1, 1, 1])

    multi_feedback = oracle.get_multi_signal_feedback(
        pred_boxes_2, pred_classes_2, gt_boxes_2, gt_classes_2,
        poor_localization_threshold=0.1
    )

    print(f"\nPrediction signals:")
    print(f"  Well-localized: {multi_feedback.well_localized_mask.tolist()}")
    print(f"  Poorly localized: {multi_feedback.poorly_localized_mask.tolist()}")
    print(f"  False positive: {multi_feedback.false_positive_mask.tolist()}")
    print(f"  Signal types: {[SignalType(s).name for s in multi_feedback.signal_type.tolist()]}")
    print(f"  IoU scores: {multi_feedback.iou_scores.tolist()}")
    print(f"  Pred->GT matching: {multi_feedback.pred_to_gt_idx.tolist()}")

    print(f"\nGT signals:")
    print(f"  Missed GT: {multi_feedback.missed_gt_mask.tolist()}")
    print(f"  GT->Pred matching: {multi_feedback.gt_to_pred_idx.tolist()}")

    print(f"\nCounts:")
    print(f"  Well-localized: {multi_feedback.num_well_localized}")
    print(f"  Poorly localized: {multi_feedback.num_poorly_localized}")
    print(f"  False positives: {multi_feedback.num_false_positives}")
    print(f"  Missed GT: {multi_feedback.num_missed}")
