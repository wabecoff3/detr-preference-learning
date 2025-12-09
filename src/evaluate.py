"""
Evaluation harness for DETR models.

Computes:
- Detection metrics: precision, recall, F1, AP@50, AP@75, mAP@50:95
- Oracle metrics: good/bad ratio, coverage
- Per-class breakdown
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import box_iou, box_convert
import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from collections import defaultdict
import argparse
import json
import os

from models.detr import DETR
from datasets.synthetic_shapes import SyntheticShapesDataset, collate_fn
from datasets.oracle import DetectionOracle


@dataclass
class DetectionMetrics:
    """Detection evaluation metrics."""
    precision: float
    recall: float
    f1: float
    ap50: float
    ap75: float
    map50_95: float
    num_predictions: int
    num_gt: int
    num_true_positives: int
    num_false_positives: int
    num_false_negatives: int
    mean_iou: float
    per_class_precision: Dict[int, float]
    per_class_recall: Dict[int, float]
    per_class_ap50: Dict[int, float]


@dataclass
class OracleMetrics:
    """Oracle-based evaluation metrics."""
    good_ratio: float  # Precision: good / (good + bad) - how many predictions are correct
    bad_ratio: float   # 1 - good_ratio: how many predictions are wrong
    coverage: float    # Recall: matched_gt / total_gt - how many GT objects are detected
    oracle_f1: float   # F1 of good_ratio and coverage - balanced measure
    num_good: int
    num_bad: int
    num_empty_pred: int
    num_gt: int        # Total GT objects


def create_fixed_eval_sets(
    val_size: int = 500,
    test_size: int = 500,
    image_size: int = 480,
    num_classes: int = 3,
    min_objects: int = 2,
    max_objects: int = 8,
    max_boxes: int = 50,
    allow_rotations: bool = False,
    color_variation: bool = False,
) -> Tuple[SyntheticShapesDataset, SyntheticShapesDataset]:
    """Create fixed validation and test sets with deterministic seeds."""
    val_dataset = SyntheticShapesDataset(
        num_samples=val_size,
        image_size=image_size,
        num_classes=num_classes,
        min_objects=min_objects,
        max_objects=max_objects,
        min_size=0.05,
        max_size=0.3,
        allow_occlusion=True,
        background_noise=0.1,
        seed=9999,
        max_boxes=max_boxes,
        empty_class_id=0,
        allow_rotations=allow_rotations,
        color_variation=color_variation,
    )

    test_dataset = SyntheticShapesDataset(
        num_samples=test_size,
        image_size=image_size,
        num_classes=num_classes,
        min_objects=min_objects,
        max_objects=max_objects,
        min_size=0.05,
        max_size=0.3,
        allow_occlusion=True,
        background_noise=0.1,
        seed=8888,
        max_boxes=max_boxes,
        empty_class_id=0,
        allow_rotations=allow_rotations,
        color_variation=color_variation,
    )

    return val_dataset, test_dataset


def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute Average Precision using 11-point interpolation."""
    ap = 0.0
    for t in np.arange(0, 1.1, 0.1):
        if np.sum(recalls >= t) == 0:
            p = 0
        else:
            p = np.max(precisions[recalls >= t])
        ap += p / 11.0
    return ap


def compute_ap_at_iou(
    pred_boxes: List[torch.Tensor],
    pred_classes: List[torch.Tensor],
    pred_scores: List[torch.Tensor],
    gt_boxes: List[torch.Tensor],
    gt_classes: List[torch.Tensor],
    iou_threshold: float,
    num_classes: int,
) -> Tuple[float, Dict[int, float]]:
    """Compute AP at a given IoU threshold."""
    per_class_ap = {}

    for cls in range(1, num_classes + 1):
        all_scores = []
        all_tp = []
        total_gt = 0

        for img_idx in range(len(pred_boxes)):
            cls_mask = pred_classes[img_idx] == cls
            p_boxes = pred_boxes[img_idx][cls_mask]
            p_scores = pred_scores[img_idx][cls_mask]

            gt_cls_mask = gt_classes[img_idx] == cls
            g_boxes = gt_boxes[img_idx][gt_cls_mask]

            total_gt += len(g_boxes)

            if len(p_boxes) == 0:
                continue

            if len(g_boxes) == 0:
                all_scores.extend(p_scores.cpu().numpy().tolist())
                all_tp.extend([0] * len(p_scores))
                continue

            p_boxes_xyxy = box_convert(p_boxes, "cxcywh", "xyxy")
            g_boxes_xyxy = box_convert(g_boxes, "cxcywh", "xyxy")

            ious = box_iou(p_boxes_xyxy, g_boxes_xyxy)
            sorted_idx = p_scores.argsort(descending=True)

            gt_matched = torch.zeros(len(g_boxes), dtype=torch.bool, device=g_boxes.device)

            for pred_idx in sorted_idx:
                score = p_scores[pred_idx].item()
                all_scores.append(score)

                iou_row = ious[pred_idx]
                if len(iou_row) > 0:
                    best_iou, best_gt = iou_row.max(dim=0)
                    if best_iou >= iou_threshold and not gt_matched[best_gt]:
                        all_tp.append(1)
                        gt_matched[best_gt] = True
                    else:
                        all_tp.append(0)
                else:
                    all_tp.append(0)

        if total_gt == 0 or len(all_scores) == 0:
            per_class_ap[cls] = 0.0
            continue

        all_scores = np.array(all_scores)
        all_tp = np.array(all_tp)
        sorted_idx = np.argsort(-all_scores)
        all_tp = all_tp[sorted_idx]

        cum_tp = np.cumsum(all_tp)
        cum_fp = np.cumsum(1 - all_tp)

        precisions = cum_tp / (cum_tp + cum_fp)
        recalls = cum_tp / total_gt

        per_class_ap[cls] = compute_ap(recalls, precisions)

    overall_ap = np.mean(list(per_class_ap.values())) if per_class_ap else 0.0
    return overall_ap, per_class_ap


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader: DataLoader,
    oracle: DetectionOracle,
    device: torch.device,
    empty_class_id: int = 0,
    confidence_threshold: float = 0.5,
    num_classes: int = 3,
    verbose: bool = False,
) -> Tuple[DetectionMetrics, OracleMetrics]:
    """Evaluate a DETR model on a dataset."""
    model.eval()

    # Collect for mAP
    all_pred_boxes = []
    all_pred_classes = []
    all_pred_scores = []
    all_gt_boxes = []
    all_gt_classes = []

    # Accumulators for F1
    all_tp = 0
    all_fp = 0
    all_fn = 0
    all_gt = 0
    all_pred = 0
    all_good = 0
    all_bad = 0
    all_empty_pred = 0
    all_gt_matched = 0
    iou_sum = 0.0
    iou_count = 0

    per_class_tp = defaultdict(int)
    per_class_fp = defaultdict(int)
    per_class_gt = defaultdict(int)

    for batch_idx, (images, (gt_classes, gt_boxes, gt_masks, _)) in enumerate(dataloader):
        images = images.to(device)

        class_logits, bbox_preds = model(images)
        class_logits = class_logits[:, -1, :]
        bbox_preds = bbox_preds[:, -1, :].sigmoid()

        class_probs = F.softmax(class_logits, dim=-1)
        pred_classes_batch = class_probs.argmax(dim=-1)
        pred_confidence = class_probs.max(dim=-1).values

        batch_size = images.shape[0]

        for i in range(batch_size):
            gt_mask = gt_masks[i].bool()
            gt_b = gt_boxes[i][gt_mask].to(device)
            gt_c = gt_classes[i][gt_mask].to(device)

            non_empty_mask = pred_classes_batch[i] != empty_class_id
            p_boxes = bbox_preds[i][non_empty_mask]
            p_classes = pred_classes_batch[i][non_empty_mask]
            p_scores = pred_confidence[i][non_empty_mask]

            all_pred_boxes.append(p_boxes)
            all_pred_classes.append(p_classes)
            all_pred_scores.append(p_scores)
            all_gt_boxes.append(gt_b)
            all_gt_classes.append(gt_c)

            confident_mask = pred_confidence[i] > confidence_threshold
            valid_pred_mask = confident_mask & non_empty_mask

            empty_pred = (~non_empty_mask).sum().item()
            all_empty_pred += empty_pred

            valid_boxes = bbox_preds[i][valid_pred_mask]
            valid_classes = pred_classes_batch[i][valid_pred_mask]

            num_gt = len(gt_c)
            num_pred = len(valid_classes)

            all_gt += num_gt
            all_pred += num_pred

            for c in gt_c.tolist():
                per_class_gt[c] += 1

            if num_pred == 0:
                all_fn += num_gt
                continue

            if num_gt == 0:
                all_fp += num_pred
                for c in valid_classes.tolist():
                    per_class_fp[c] += 1
                all_bad += num_pred
                continue

            feedback = oracle.get_per_object_feedback(valid_boxes, valid_classes, gt_b, gt_c)

            num_good = feedback.is_good.sum().item()
            num_bad = len(feedback.is_good) - num_good
            all_good += num_good
            all_bad += num_bad

            all_tp += num_good
            all_fp += num_bad
            all_fn += num_gt - num_good

            for pred_cls, is_good in zip(valid_classes.tolist(), feedback.is_good.tolist()):
                if is_good:
                    per_class_tp[pred_cls] += 1
                else:
                    per_class_fp[pred_cls] += 1

            good_ious = feedback.iou_scores[feedback.is_good]
            if len(good_ious) > 0:
                iou_sum += good_ious.sum().item()
                iou_count += len(good_ious)

            matched_gt = feedback.matched_gt_idx[feedback.is_good]
            unique_matched = matched_gt.unique()
            all_gt_matched += len(unique_matched[unique_matched >= 0])

        if verbose and (batch_idx + 1) % 10 == 0:
            print(f"  Batch {batch_idx + 1}: TP={all_tp}, FP={all_fp}, FN={all_fn}")

    # Compute AP
    ap50, per_class_ap50 = compute_ap_at_iou(
        all_pred_boxes, all_pred_classes, all_pred_scores,
        all_gt_boxes, all_gt_classes, 0.5, num_classes
    )

    ap75, _ = compute_ap_at_iou(
        all_pred_boxes, all_pred_classes, all_pred_scores,
        all_gt_boxes, all_gt_classes, 0.75, num_classes
    )

    aps = []
    for iou_thresh in np.arange(0.5, 1.0, 0.05):
        ap, _ = compute_ap_at_iou(
            all_pred_boxes, all_pred_classes, all_pred_scores,
            all_gt_boxes, all_gt_classes, iou_thresh, num_classes
        )
        aps.append(ap)
    map50_95 = np.mean(aps)

    precision = all_tp / max(all_tp + all_fp, 1)
    recall = all_tp / max(all_tp + all_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    mean_iou = iou_sum / max(iou_count, 1)

    per_class_precision = {}
    per_class_recall = {}
    for c in set(list(per_class_gt.keys()) + list(per_class_tp.keys())):
        if c == 0:
            continue
        tp_c = per_class_tp.get(c, 0)
        fp_c = per_class_fp.get(c, 0)
        gt_c_count = per_class_gt.get(c, 0)
        per_class_precision[c] = tp_c / max(tp_c + fp_c, 1)
        per_class_recall[c] = tp_c / max(gt_c_count, 1)

    detection_metrics = DetectionMetrics(
        precision=precision,
        recall=recall,
        f1=f1,
        ap50=ap50,
        ap75=ap75,
        map50_95=map50_95,
        num_predictions=all_pred,
        num_gt=all_gt,
        num_true_positives=all_tp,
        num_false_positives=all_fp,
        num_false_negatives=all_fn,
        mean_iou=mean_iou,
        per_class_precision=per_class_precision,
        per_class_recall=per_class_recall,
        per_class_ap50=per_class_ap50,
    )

    total_non_empty = all_good + all_bad
    good_ratio = all_good / max(total_non_empty, 1)  # Precision
    bad_ratio = all_bad / max(total_non_empty, 1)    # 1 - Precision
    coverage = all_gt_matched / max(all_gt, 1)       # Recall

    # Oracle F1: balanced measure of precision (good_ratio) and recall (coverage)
    oracle_f1 = 2 * good_ratio * coverage / max(good_ratio + coverage, 1e-8)

    oracle_metrics = OracleMetrics(
        good_ratio=good_ratio,
        bad_ratio=bad_ratio,
        coverage=coverage,
        oracle_f1=oracle_f1,
        num_good=all_good,
        num_bad=all_bad,
        num_empty_pred=all_empty_pred,
        num_gt=all_gt,
    )

    return detection_metrics, oracle_metrics


def print_metrics(detection: DetectionMetrics, oracle: OracleMetrics, name: str = ""):
    """Pretty print evaluation metrics."""
    print(f"\n{'='*60}")
    print(f"Evaluation Results{' - ' + name if name else ''}")
    print(f"{'='*60}")

    print(f"\nDetection Metrics:")
    print(f"  AP@50:     {detection.ap50:.4f}")
    print(f"  AP@75:     {detection.ap75:.4f}")
    print(f"  mAP@50:95: {detection.map50_95:.4f}")
    print(f"  F1@0.5:    {detection.f1:.4f} (P={detection.precision:.4f}, R={detection.recall:.4f})")
    print(f"  Mean IoU:  {detection.mean_iou:.4f}")
    print(f"  TP/FP/FN:  {detection.num_true_positives}/{detection.num_false_positives}/{detection.num_false_negatives}")

    print(f"\nOracle Metrics:")
    print(f"  Good Ratio (precision): {oracle.good_ratio:.4f} ({oracle.num_good}/{oracle.num_good + oracle.num_bad} predictions correct)")
    print(f"  Bad Ratio:              {oracle.bad_ratio:.4f} ({oracle.num_bad}/{oracle.num_good + oracle.num_bad} predictions wrong)")
    print(f"  Coverage (recall):      {oracle.coverage:.4f} ({oracle.num_good}/{oracle.num_gt} GT objects detected)")
    print(f"  Oracle F1:              {oracle.oracle_f1:.4f} (balanced measure)")
    print(f"  Empty Preds: {oracle.num_empty_pred}")

    print(f"\nPer-Class AP@50:")
    class_names = {
        1: 'rect', 2: 'circle', 3: 'tri', 4: 'pentagon',
        5: 'hexagon', 6: 'star', 7: 'diamond', 8: 'cross'
    }
    for c in sorted(detection.per_class_ap50.keys()):
        cname = class_names.get(c, f'class_{c}')
        ap = detection.per_class_ap50.get(c, 0)
        p = detection.per_class_precision.get(c, 0)
        r = detection.per_class_recall.get(c, 0)
        print(f"  {cname}: AP={ap:.3f}, P={p:.3f}, R={r:.3f}")


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print(f"\nCreating evaluation sets...")
    val_dataset, test_dataset = create_fixed_eval_sets(
        val_size=args.val_size,
        test_size=args.test_size,
        image_size=args.image_size,
        num_classes=args.num_classes,
        allow_rotations=args.allow_rotations,
        color_variation=args.color_variation,
    )
    print(f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False,
        collate_fn=collate_fn, num_workers=args.num_workers,
    )

    print(f"\nLoading model from {args.model_path}...")
    model = DETR(
        d_model=args.d_model,
        n_classes=args.num_classes + 1,
        n_tokens=225,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_queries=args.max_boxes,
    )

    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=False)
    if "state_dict" in checkpoint:
        model.load_state_dict(checkpoint["state_dict"])
    elif "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
    model = model.to(device)
    print("Model loaded successfully")

    oracle = DetectionOracle(iou_threshold=args.iou_threshold, require_class_match=True)
    print(f"Oracle IoU threshold: {args.iou_threshold}")

    print(f"\nEvaluating on validation set...")
    val_det, val_oracle = evaluate_model(
        model, val_loader, oracle, device,
        confidence_threshold=args.confidence_threshold,
        num_classes=args.num_classes,
        verbose=args.verbose,
    )
    print_metrics(val_det, val_oracle, "Validation")

    if not args.val_only:
        print(f"\nEvaluating on test set...")
        test_det, test_oracle = evaluate_model(
            model, test_loader, oracle, device,
            confidence_threshold=args.confidence_threshold,
            num_classes=args.num_classes,
            verbose=args.verbose,
        )
        print_metrics(test_det, test_oracle, "Test")

    if args.output_path:
        results = {
            "model_path": args.model_path,
            "confidence_threshold": args.confidence_threshold,
            "iou_threshold": args.iou_threshold,
            "val": {
                "ap50": val_det.ap50,
                "ap75": val_det.ap75,
                "map50_95": val_det.map50_95,
                "f1": val_det.f1,
                "precision": val_det.precision,
                "recall": val_det.recall,
                "good_ratio": val_oracle.good_ratio,
                "coverage": val_oracle.coverage,
            },
        }
        if not args.val_only:
            results["test"] = {
                "ap50": test_det.ap50,
                "ap75": test_det.ap75,
                "map50_95": test_det.map50_95,
                "f1": test_det.f1,
                "precision": test_det.precision,
                "recall": test_det.recall,
                "good_ratio": test_oracle.good_ratio,
                "coverage": test_oracle.coverage,
            }

        with open(args.output_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DETR model")

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--max_boxes", type=int, default=50)

    parser.add_argument("--val_size", type=int, default=500)
    parser.add_argument("--test_size", type=int, default=500)
    parser.add_argument("--image_size", type=int, default=480)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--allow_rotations", action="store_true", help="Allow shape rotations")
    parser.add_argument("--color_variation", action="store_true", help="Allow color variation")

    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--confidence_threshold", type=float, default=0.5)
    parser.add_argument("--iou_threshold", type=float, default=0.5)
    parser.add_argument("--val_only", action="store_true")
    parser.add_argument("--verbose", action="store_true")

    parser.add_argument("--output_path", type=str, default=None)

    args = parser.parse_args()
    main(args)
