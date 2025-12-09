"""
Train baseline DETR on synthetic shapes dataset.

This establishes the supervised learning baseline to compare against
preference learning approaches.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import argparse
import os
import json
from datetime import datetime
from tqdm.auto import tqdm
import sys

from models.detr import DETR
from models.trainer import DETRTrainer
from datasets.synthetic_shapes import SyntheticShapesDataset, collate_fn
from datasets.oracle import DetectionOracle
from evaluate import evaluate_model, create_fixed_eval_sets, print_metrics


class DETRTrainerWithValidation(DETRTrainer):
    """Extended trainer with per-epoch validation."""

    def __init__(
        self,
        *args,
        val_dataset=None,
        num_classes=3,
        oracle_iou_threshold=0.5,
        confidence_threshold=0.5,
        **kwargs
    ):
        super().__init__(*args, **kwargs)
        self.val_dataset = val_dataset
        self.num_classes = num_classes
        self.oracle_iou_threshold = oracle_iou_threshold
        self.confidence_threshold = confidence_threshold

        # Create validation dataloader
        if val_dataset is not None:
            self.eval_val_loader = DataLoader(
                val_dataset,
                batch_size=kwargs.get('batch_size', 8),
                shuffle=False,
                collate_fn=collate_fn,
                num_workers=0,  # Use main process to avoid memory issues
            )
        else:
            self.eval_val_loader = None

        # Create oracle for evaluation
        self.oracle = DetectionOracle(
            iou_threshold=oracle_iou_threshold,
            require_class_match=True
        )

        # Track validation history
        self.val_hist = []  # (epoch, ap50, f1, loss)
        self.best_ap50 = 0.0
        self.best_epoch = 0

    def validate(self, epoch):
        """Run validation and return metrics."""
        if self.eval_val_loader is None:
            return None, None

        self.model.eval()

        det_metrics, oracle_metrics = evaluate_model(
            model=self.model,
            dataloader=self.eval_val_loader,
            oracle=self.oracle,
            device=self.device,
            empty_class_id=self.empty_class_id,
            confidence_threshold=self.confidence_threshold,
            num_classes=self.num_classes,
            verbose=False,
        )

        self.model.train()

        # Track history
        self.val_hist.append({
            'epoch': epoch + 1,
            'ap50': det_metrics.ap50,
            'ap75': det_metrics.ap75,
            'map50_95': det_metrics.map50_95,
            'f1': det_metrics.f1,
            'precision': det_metrics.precision,
            'recall': det_metrics.recall,
            'oracle_f1': oracle_metrics.oracle_f1,
            'good_ratio': oracle_metrics.good_ratio,
            'coverage': oracle_metrics.coverage,
        })

        # Check if best
        if det_metrics.ap50 > self.best_ap50:
            self.best_ap50 = det_metrics.ap50
            self.best_epoch = epoch + 1
            # Save best model
            torch.save(
                self.model.state_dict(),
                f"{self.checkpoint_dir}/best_model.pt",
            )
            print(f"  → New best model! AP@50={det_metrics.ap50:.4f}")

        return det_metrics, oracle_metrics

    def train(self):
        """Trains the DETR model with per-epoch validation."""
        torch.set_grad_enabled(True)
        self.model.train()
        print(
            f"Starting training for {self.epochs} epochs... Using device : {self.device}"
        )

        # Clear the training history from previous trainings..
        self.hist = []
        self.hist_detailed_losses = []
        self.val_hist = []
        self.best_ap50 = 0.0
        self.best_epoch = 0

        epoch_pbar = tqdm(
            range(self.epochs),
            desc="Training",
            unit="epoch",
            file=sys.stdout,
            mininterval=0.1,
            maxinterval=1.0,
            dynamic_ncols=True
        )
        for epoch in epoch_pbar:
            # Reset per-epoch loss accumulators (avoid memory leak!)
            epoch_losses = []
            epoch_class_losses = []
            epoch_box_losses = []
            epoch_giou_losses = []

            batch_pbar = tqdm(
                enumerate(self.train_loader),
                total=len(self.train_loader),
                desc=f"Epoch {epoch+1}/{self.epochs}",
                leave=False,
                unit="batch",
                file=sys.stdout,
                mininterval=0.1,
                maxinterval=1.0,
                dynamic_ncols=True,
            )
            for batch_idx, (input_, (tgt_cl, tgt_bbox, tgt_mask, _)) in batch_pbar:
                # Move data to device
                input_ = input_.to(self.device)
                tgt_cl = tgt_cl.to(self.device)
                tgt_bbox = tgt_bbox.to(self.device)
                tgt_mask = tgt_mask.bool().to(self.device)

                # Run inference
                class_preds, bbox_preds = self.model(input_)

                # Accumulate losses
                loss = torch.tensor(0.0, device=self.device)
                loss_class_batch = torch.tensor(0.0, device=self.device)
                loss_bbox_batch = torch.tensor(0.0, device=self.device)
                loss_giou_batch = torch.tensor(0.0, device=self.device)

                num_dec_layers = class_preds.shape[1]

                for i in range(num_dec_layers):
                    o_bbox = bbox_preds[:, i, :, :].sigmoid().to(self.device)
                    o_cl = class_preds[:, i, :, :].to(self.device)

                    for o_bbox_i, t_bbox, o_cl_i, t_cl, t_mask in zip(
                        o_bbox, tgt_bbox, o_cl, tgt_cl, tgt_mask
                    ):

                        loss_class, loss_bbox, loss_giou = self.compute_loss(
                            o_bbox_i, t_bbox, o_cl_i, t_cl, t_mask
                        )

                        sample_loss = 1 * loss_class + 5 * loss_bbox + 2 * loss_giou

                        loss += sample_loss / self.batch_size / num_dec_layers

                        # Track individual losses per batch
                        loss_class_batch += (
                            loss_class / self.batch_size / num_dec_layers
                        )
                        loss_bbox_batch += loss_bbox / self.batch_size / num_dec_layers
                        loss_giou_batch += loss_giou / self.batch_size / num_dec_layers

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()

                # Clip gradient norms
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.1)
                self.optimizer.step()

                # Gather batch-level losses (use .item() to avoid GPU memory accumulation)
                epoch_losses.append(loss.item())
                epoch_class_losses.append(loss_class_batch.item())
                epoch_box_losses.append(loss_bbox_batch.item())
                epoch_giou_losses.append(loss_giou_batch.item())

                # Update batch progress bar with current loss
                batch_pbar.set_postfix(
                    {
                        "loss": f"{loss.item():.4f}",
                        "cls": f"{loss_class_batch.item():.4f}",
                        "bbox": f"{loss_bbox_batch.item():.4f}",
                        "giou": f"{loss_giou_batch.item():.4f}",
                    }
                )
                batch_pbar.refresh()  # Force immediate update

            # Log training losses (convert to tensors for parent class method)
            losses_tensor = torch.tensor(epoch_losses, device=self.device)
            class_losses_tensor = torch.tensor(epoch_class_losses, device=self.device)
            box_losses_tensor = torch.tensor(epoch_box_losses, device=self.device)
            giou_losses_tensor = torch.tensor(epoch_giou_losses, device=self.device)

            self.log_epoch_losses(
                epoch=epoch,
                losses=losses_tensor,
                class_losses=class_losses_tensor,
                box_losses=box_losses_tensor,
                giou_losses=giou_losses_tensor,
            )

            # Save periodic checkpoint
            self.save_checkpoint(epoch=epoch)

            # Run validation after every epoch
            det_metrics, oracle_metrics = self.validate(epoch)

            # Calculate epoch average loss
            epoch_loss_avg = sum(epoch_losses) / len(epoch_losses) if epoch_losses else 0.0

            if det_metrics is not None:
                # Print validation metrics
                print(f"  Val: AP@50={det_metrics.ap50:.4f}, F1={det_metrics.f1:.4f}, "
                      f"P={det_metrics.precision:.3f}, R={det_metrics.recall:.3f} | "
                      f"Oracle: F1={oracle_metrics.oracle_f1:.3f} (prec={oracle_metrics.good_ratio:.3f}, cov={oracle_metrics.coverage:.3f})")

                # Update epoch progress bar with validation metrics
                epoch_pbar.set_postfix({
                    "loss": f"{epoch_loss_avg:.4f}",
                    "ap50": f"{det_metrics.ap50:.4f}",
                    "best": f"{self.best_ap50:.4f}",
                })

            # Update epoch progress bar with epoch-level metrics
            elif (epoch + 1) % self.log_freq == 0:
                epoch_pbar.set_postfix({"avg_loss": f"{epoch_loss_avg:.4f}"})

        print(f"\nBest model at epoch {self.best_epoch} with AP@50={self.best_ap50:.4f}")


def main(args):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"baseline_{args.num_samples}_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    config = vars(args)
    config["device"] = str(device)
    config["timestamp"] = timestamp
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"Output directory: {output_dir}")

    # Create training dataset
    print(f"\nCreating synthetic training dataset with {args.num_samples} samples...")
    train_dataset = SyntheticShapesDataset(
        num_samples=args.num_samples,
        image_size=args.image_size,
        num_classes=args.num_classes,
        min_objects=args.min_objects,
        max_objects=args.max_objects,
        min_size=0.05,
        max_size=0.3,
        allow_occlusion=True,
        background_noise=0.1,
        seed=args.seed,
        max_boxes=args.max_boxes,
        empty_class_id=0,
        allow_rotations=args.allow_rotations,
        color_variation=args.color_variation,
    )
    print(f"Classes: {train_dataset.get_class_names()}")
    print(f"Rotations: {args.allow_rotations}, Color variation: {args.color_variation}")
    print(f"Train samples: {len(train_dataset)}")

    # Create fixed validation set (separate from training)
    print(f"\nCreating fixed validation set with {args.val_size} samples (seed=9999)...")
    val_dataset, test_dataset = create_fixed_eval_sets(
        val_size=args.val_size,
        test_size=args.test_size,
        image_size=args.image_size,
        num_classes=args.num_classes,
        min_objects=args.min_objects,
        max_objects=args.max_objects,
        max_boxes=args.max_boxes,
        allow_rotations=args.allow_rotations,
        color_variation=args.color_variation,
    )
    print(f"Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Dummy val_loader for trainer (we use eval_val_loader for actual validation)
    dummy_val_loader = DataLoader(
        train_dataset,  # Not actually used
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # Create model
    print(f"\nCreating DETR model...")
    model = DETR(
        d_model=args.d_model,
        n_classes=args.num_classes + 1,  # +1 for background
        n_tokens=225,  # 15x15 for 480px input
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_queries=args.max_boxes,
    )

    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    num_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"Total parameters: {num_params:.1f}M")
    print(f"Trainable parameters: {num_trainable:.1f}M")

    # Create trainer with validation
    trainer = DETRTrainerWithValidation(
        model=model,
        train_loader=train_loader,
        val_loader=dummy_val_loader,  # Required by parent class
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        checkpoint_dir=os.path.join(output_dir, "checkpoints"),
        freeze_backbone=args.freeze_backbone,
        backbone_lr=args.backbone_lr,
        transformer_lr=args.lr,
        num_queries=args.max_boxes,
        empty_class_id=0,
        # Validation params
        val_dataset=val_dataset,
        num_classes=args.num_classes,
        oracle_iou_threshold=args.iou_threshold,
        confidence_threshold=args.confidence_threshold,
    )

    # Train
    print(f"\nStarting training for {args.epochs} epochs...")
    trainer.train()

    # Save final model
    final_path = os.path.join(output_dir, "final_model.pt")
    torch.save({
        "state_dict": model.state_dict(),
        "config": config,
        "train_history": trainer.hist,
        "detailed_losses": trainer.hist_detailed_losses,
        "val_history": trainer.val_hist,
        "best_epoch": trainer.best_epoch,
        "best_ap50": trainer.best_ap50,
    }, final_path)
    print(f"\nSaved final model to {final_path}")

    # Save validation history
    val_hist_path = os.path.join(output_dir, "val_history.json")
    with open(val_hist_path, "w") as f:
        json.dump(trainer.val_hist, f, indent=2)
    print(f"Saved validation history to {val_hist_path}")

    # Save loss plots
    trainer.visualize_losses(save_dir=output_dir)

    # Final evaluation on test set
    print("\n" + "="*60)
    print("Final Evaluation on Test Set")
    print("="*60)

    # Load best model
    best_model_path = os.path.join(output_dir, "checkpoints", "best_model.pt")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path, map_location=device, weights_only=True))
        print(f"Loaded best model from epoch {trainer.best_epoch}")

    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
    )

    oracle = DetectionOracle(iou_threshold=args.iou_threshold, require_class_match=True)
    test_det, test_oracle = evaluate_model(
        model=model,
        dataloader=test_loader,
        oracle=oracle,
        device=device,
        confidence_threshold=args.confidence_threshold,
        num_classes=args.num_classes,
    )
    print_metrics(test_det, test_oracle, "Test Set (Best Model)")

    print("\nTraining complete!")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train baseline DETR on synthetic shapes")

    # Dataset
    parser.add_argument("--num_samples", type=int, default=5000, help="Number of training samples")
    parser.add_argument("--num_classes", type=int, default=3, help="Number of shape classes")
    parser.add_argument("--min_objects", type=int, default=2, help="Min objects per image")
    parser.add_argument("--max_objects", type=int, default=8, help="Max objects per image")
    parser.add_argument("--image_size", type=int, default=480, help="Image size")
    parser.add_argument("--max_boxes", type=int, default=50, help="Max boxes for DETR queries")
    parser.add_argument("--val_size", type=int, default=500, help="Validation set size")
    parser.add_argument("--test_size", type=int, default=500, help="Test set size")
    parser.add_argument("--allow_rotations", action="store_true", help="Allow shape rotations")
    parser.add_argument("--color_variation", action="store_true", help="Allow color variation")

    # Model
    parser.add_argument("--d_model", type=int, default=256, help="Model dimension")
    parser.add_argument("--n_layers", type=int, default=6, help="Number of transformer layers")
    parser.add_argument("--n_heads", type=int, default=8, help="Number of attention heads")

    # Training
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for transformer")
    parser.add_argument("--backbone_lr", type=float, default=1e-5, help="Learning rate for backbone")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze backbone")
    parser.add_argument("--log_freq", type=int, default=1, help="Log frequency (epochs)")
    parser.add_argument("--save_freq", type=int, default=10, help="Checkpoint frequency (epochs)")

    # Evaluation
    parser.add_argument("--iou_threshold", type=float, default=0.5, help="IoU threshold for matching")
    parser.add_argument("--confidence_threshold", type=float, default=0.5, help="Confidence threshold")

    # Other
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--output_dir", type=str, default="experiments", help="Output directory")

    args = parser.parse_args()
    main(args)
