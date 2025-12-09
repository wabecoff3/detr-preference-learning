"""
Train DETR using self-training preference learning.

Takes a pre-trained baseline DETR and fine-tunes it using only
binary Oracle feedback (no GT boxes in the loss).
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import argparse
import os
import json
from datetime import datetime

from models.detr import DETR
from models.preference_trainer import PreferenceTrainer, MultiSignalPreferenceTrainer
from datasets.synthetic_shapes import SyntheticShapesDataset, collate_fn
from datasets.oracle import DetectionOracle


def main(args):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"preference_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # Save config
    config = vars(args)
    config["device"] = str(device)
    config["timestamp"] = timestamp
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    print(f"Output directory: {output_dir}")

    # Create dataset
    print(f"\nCreating synthetic dataset with {args.num_samples} samples...")
    dataset = SyntheticShapesDataset(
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
    )
    print(f"Classes: {dataset.get_class_names()}")

    # Split into train/val
    val_size = int(len(dataset) * args.val_split)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(args.seed)
    )
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    # Create or load model
    print(f"\nCreating DETR model...")
    model = DETR(
        d_model=args.d_model,
        n_classes=args.num_classes + 1,  # +1 for background
        n_tokens=225,  # 15x15 for 480px input
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_queries=args.max_boxes,
    )

    # Load pretrained weights if provided
    if args.pretrained_path:
        print(f"Loading pretrained weights from {args.pretrained_path}")
        checkpoint = torch.load(args.pretrained_path, map_location="cpu")
        if "state_dict" in checkpoint:
            model.load_state_dict(checkpoint["state_dict"])
        else:
            model.load_state_dict(checkpoint)
        print("Loaded pretrained weights successfully")

    num_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Total parameters: {num_params:.1f}M")

    # Create Oracle
    oracle = DetectionOracle(
        iou_threshold=args.oracle_iou_threshold,
        require_class_match=True,
        image_quality_threshold=0.5,
    )
    print(f"Oracle IoU threshold: {args.oracle_iou_threshold}")

    # Create preference trainer
    if args.use_multi_signal:
        print("Using MultiSignalPreferenceTrainer with 4 signal types")
        print(f"  L2SP weight: {args.l2sp_weight}, KL weight: {args.kl_weight}")
        if args.confidence_reward_weight > 0:
            print(f"  Confidence reward weight: {args.confidence_reward_weight}")
        trainer = MultiSignalPreferenceTrainer(
            model=model,
            oracle=oracle,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs,
            empty_class_id=0,
            confidence_threshold=args.confidence_threshold,
            well_localized_weight=args.well_localized_weight,
            poorly_localized_weight=args.poorly_localized_weight,
            false_positive_weight=args.false_positive_weight,
            missed_weight=args.missed_weight,
            poor_localization_threshold=args.poor_localization_threshold,
            l2sp_weight=args.l2sp_weight,
            kl_weight=args.kl_weight,
            warmup_epochs=args.warmup_epochs,
            num_classes=args.num_classes,
            eval_freq=args.eval_freq,
            confidence_reward_weight=args.confidence_reward_weight,
            lr=args.lr,
            backbone_lr=args.backbone_lr,
            freeze_backbone=args.freeze_backbone,
            log_freq=args.log_freq,
            save_freq=args.save_freq,
            checkpoint_dir=os.path.join(output_dir, "checkpoints"),
        )
    else:
        print("Using binary PreferenceTrainer")
        trainer = PreferenceTrainer(
            model=model,
            oracle=oracle,
            train_loader=train_loader,
            val_loader=val_loader,
            device=device,
            epochs=args.epochs,
            empty_class_id=0,
            good_class_weight=args.good_class_weight,
            bad_class_weight=args.bad_class_weight,
            self_reinforce_weight=args.self_reinforce_weight,
            confidence_threshold=args.confidence_threshold,
            lr=args.lr,
            backbone_lr=args.backbone_lr,
            freeze_backbone=args.freeze_backbone,
            log_freq=args.log_freq,
            save_freq=args.save_freq,
            checkpoint_dir=os.path.join(output_dir, "checkpoints"),
        )

    # Train
    print(f"\nStarting preference training for {args.epochs} epochs...")
    trainer.train()

    # Save final model
    final_path = os.path.join(output_dir, "final_model.pt")
    save_dict = {
        "state_dict": model.state_dict(),
        "config": config,
        "history": trainer.hist,
    }
    # Include validation history if available (MultiSignalPreferenceTrainer)
    if hasattr(trainer, 'val_hist'):
        save_dict["val_history"] = trainer.val_hist
    torch.save(save_dict, final_path)
    print(f"\nSaved final model to {final_path}")

    # Save history
    history_path = os.path.join(output_dir, "history.json")
    history_to_save = {"train": trainer.hist}
    if hasattr(trainer, 'val_hist'):
        history_to_save["val"] = trainer.val_hist
    with open(history_path, "w") as f:
        json.dump(history_to_save, f, indent=2)

    print("\nPreference training complete!")
    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DETR with preference learning")

    # Dataset
    parser.add_argument("--num_samples", type=int, default=10000, help="Number of training samples")
    parser.add_argument("--num_classes", type=int, default=3, help="Number of shape classes")
    parser.add_argument("--min_objects", type=int, default=2, help="Min objects per image")
    parser.add_argument("--max_objects", type=int, default=8, help="Max objects per image")
    parser.add_argument("--image_size", type=int, default=480, help="Image size")
    parser.add_argument("--max_boxes", type=int, default=50, help="Max boxes for DETR queries")
    parser.add_argument("--val_split", type=float, default=0.1, help="Validation split ratio")

    # Model
    parser.add_argument("--d_model", type=int, default=256, help="Model dimension")
    parser.add_argument("--n_layers", type=int, default=6, help="Number of transformer layers")
    parser.add_argument("--n_heads", type=int, default=8, help="Number of attention heads")
    parser.add_argument("--pretrained_path", type=str, default=None, help="Path to pretrained model")

    # Oracle
    parser.add_argument("--oracle_iou_threshold", type=float, default=0.5, help="Oracle IoU threshold")

    # Preference training (binary)
    parser.add_argument("--good_class_weight", type=float, default=1.0, help="Weight for good class loss")
    parser.add_argument("--bad_class_weight", type=float, default=1.0, help="Weight for bad class loss")
    parser.add_argument("--self_reinforce_weight", type=float, default=0.1, help="Weight for self-reinforcement loss")
    parser.add_argument("--confidence_threshold", type=float, default=0.0, help="Min confidence to train on")

    # Multi-signal preference training
    parser.add_argument("--use_multi_signal", action="store_true", help="Use multi-signal trainer (4 signal types)")
    parser.add_argument("--well_localized_weight", type=float, default=1.0, help="Weight for well-localized loss")
    parser.add_argument("--poorly_localized_weight", type=float, default=0.5, help="Weight for poorly-localized loss")
    parser.add_argument("--false_positive_weight", type=float, default=0.5, help="Weight for false positive loss")
    parser.add_argument("--missed_weight", type=float, default=5.0, help="Weight for missed detection loss")
    parser.add_argument("--poor_localization_threshold", type=float, default=0.1, help="IoU threshold for poor localization")

    # Stability mechanisms
    parser.add_argument("--l2sp_weight", type=float, default=0.01, help="L2-SP regularization weight (penalize deviation from pretrained)")
    parser.add_argument("--kl_weight", type=float, default=0.1, help="KL divergence penalty weight (penalize policy divergence from reference)")
    parser.add_argument("--warmup_epochs", type=int, default=0, help="Number of LR warmup epochs (default 0)")
    parser.add_argument("--confidence_reward_weight", type=float, default=0.0, help="Weight for confidence reward (positive reinforcement for well-localized)")

    # Training
    parser.add_argument("--epochs", type=int, default=50, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate for transformer")
    parser.add_argument("--backbone_lr", type=float, default=1e-5, help="Learning rate for backbone")
    parser.add_argument("--freeze_backbone", action="store_true", help="Freeze backbone")
    parser.add_argument("--log_freq", type=int, default=5, help="Log frequency (epochs)")
    parser.add_argument("--save_freq", type=int, default=20, help="Checkpoint frequency (epochs)")
    parser.add_argument("--eval_freq", type=int, default=5, help="Validation evaluation frequency (epochs)")

    # Other
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--num_workers", type=int, default=4, help="Dataloader workers")
    parser.add_argument("--output_dir", type=str, default="experiments", help="Output directory")

    args = parser.parse_args()
    main(args)
