"""
Train DETR using reward model-based preference learning.

Two-phase pipeline:
1. Phase 1: Train reward model to predict Oracle binary judgments
2. Phase 2: Train DETR to maximize reward model predictions

This approach provides differentiable training signals from binary preference
feedback, enabling gradient-based optimization of detection quality.
"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import argparse
import os
import json
from datetime import datetime

from models.detr import DETR
from models.reward_model import (
    DetectionRewardModel,
    RewardModelTrainer,
    RewardGuidedDETRTrainer,
)
from datasets.synthetic_shapes import SyntheticShapesDataset, collate_fn
from datasets.oracle import DetectionOracle


def train_reward_model_phase(
    args,
    frozen_detr: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    oracle: DetectionOracle,
    device: torch.device,
    output_dir: str,
) -> DetectionRewardModel:
    """
    Phase 1: Train reward model to predict Oracle judgments.

    Args:
        args: Command line arguments
        frozen_detr: Pretrained DETR model (will be frozen)
        train_loader: Training data loader
        val_loader: Validation data loader
        oracle: Oracle for generating training labels
        device: Device to train on
        output_dir: Directory for saving outputs

    Returns:
        Trained reward model
    """
    print("\n" + "="*60)
    print("PHASE 1: Training Reward Model")
    print("="*60)

    # Create reward model
    use_query_embeddings = not args.offline_reward_model
    reward_model = DetectionRewardModel(
        d_model=args.d_model,
        n_classes=args.num_classes + 1,  # +1 for background
        hidden_dim=args.reward_hidden_dim,
        n_heads=args.reward_n_heads,
        dropout=args.reward_dropout,
        use_query_embeddings=use_query_embeddings,
    )

    num_params = sum(p.numel() for p in reward_model.parameters()) / 1e6
    mode_str = "ONLINE (with query_embeddings)" if use_query_embeddings else "OFFLINE (no query_embeddings)"
    print(f"Reward model mode: {mode_str}")
    print(f"Reward model parameters: {num_params:.2f}M")

    # Create trainer
    trainer = RewardModelTrainer(
        reward_model=reward_model,
        frozen_detr=frozen_detr,
        oracle=oracle,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.reward_epochs,
        lr=args.reward_lr,
        weight_decay=args.reward_weight_decay,
        empty_class_id=0,
        confidence_threshold=args.confidence_threshold,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        checkpoint_dir=os.path.join(output_dir, "reward_model_ckpts"),
    )

    # Train
    trainer.train()

    # Save final reward model
    final_path = os.path.join(output_dir, "reward_model_final.pt")
    torch.save({
        'model_state_dict': reward_model.state_dict(),
        'config': {
            'd_model': args.d_model,
            'n_classes': args.num_classes + 1,
            'hidden_dim': args.reward_hidden_dim,
            'n_heads': args.reward_n_heads,
            'dropout': args.reward_dropout,
            'use_query_embeddings': use_query_embeddings,
        },
        'hist': trainer.hist,
        'val_hist': trainer.val_hist,
    }, final_path)
    print(f"Saved reward model to {final_path}")

    return reward_model


def train_detr_with_reward_phase(
    args,
    detr_model: nn.Module,
    frozen_reward_model: DetectionRewardModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    oracle: DetectionOracle,
    device: torch.device,
    output_dir: str,
) -> nn.Module:
    """
    Phase 2: Train DETR using frozen reward model as differentiable proxy.

    Args:
        args: Command line arguments
        detr_model: DETR model to train
        frozen_reward_model: Trained reward model (will be frozen)
        train_loader: Training data loader
        val_loader: Validation data loader
        oracle: Oracle for validation metrics
        device: Device to train on
        output_dir: Directory for saving outputs

    Returns:
        Trained DETR model
    """
    print("\n" + "="*60)
    print("PHASE 2: Training DETR with Reward Guidance")
    print("="*60)

    # DETR config for reference model creation
    detr_config = {
        'd_model': args.d_model,
        'n_classes': args.num_classes + 1,  # +1 for background
        'n_tokens': 225,  # 15x15 for 480px input
        'n_layers': args.n_layers,
        'n_heads': args.n_heads,
        'n_queries': args.max_boxes,
    }

    # Create trainer
    trainer = RewardGuidedDETRTrainer(
        detr_model=detr_model,
        frozen_reward_model=frozen_reward_model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        epochs=args.detr_epochs,
        lr=args.detr_lr,
        backbone_lr=args.backbone_lr,
        freeze_backbone=args.freeze_backbone,
        weight_decay=args.weight_decay,
        empty_class_id=0,
        confidence_threshold=args.confidence_threshold,
        l2sp_weight=args.l2sp_weight,
        entropy_bonus=args.entropy_bonus,
        missed_penalty_weight=args.missed_penalty_weight,
        kl_weight=args.kl_weight,
        detr_config=detr_config,
        log_freq=args.log_freq,
        save_freq=args.save_freq,
        checkpoint_dir=os.path.join(output_dir, "detr_ckpts"),
    )

    # Train
    trainer.train(oracle=oracle)

    # Save final model
    final_path = os.path.join(output_dir, "detr_final.pt")
    torch.save({
        'model_state_dict': detr_model.state_dict(),
        'hist': trainer.hist,
        'val_hist': trainer.val_hist,
    }, final_path)
    print(f"Saved DETR to {final_path}")

    return detr_model


def main(args):
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"reward_learning_{timestamp}")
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

    # Create DETR model
    print(f"\nCreating DETR model...")
    detr = DETR(
        d_model=args.d_model,
        n_classes=args.num_classes + 1,  # +1 for background
        n_tokens=225,  # 15x15 for 480px input
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_queries=args.max_boxes,
    )

    # Load pretrained weights
    if args.pretrained_path:
        print(f"Loading pretrained weights from {args.pretrained_path}")
        checkpoint = torch.load(args.pretrained_path, map_location="cpu")
        if "state_dict" in checkpoint:
            detr.load_state_dict(checkpoint["state_dict"])
        else:
            detr.load_state_dict(checkpoint)
        print("Loaded pretrained weights successfully")
    else:
        print("WARNING: No pretrained weights provided! Starting from random init.")

    num_params = sum(p.numel() for p in detr.parameters()) / 1e6
    print(f"DETR parameters: {num_params:.1f}M")

    # Create Oracle
    oracle = DetectionOracle(
        iou_threshold=args.oracle_iou_threshold,
        require_class_match=True,
        image_quality_threshold=0.5,
    )
    print(f"Oracle IoU threshold: {args.oracle_iou_threshold}")

    # Phase 1: Train reward model
    if args.reward_model_path:
        # Load existing reward model
        print(f"\nLoading reward model from {args.reward_model_path}")
        checkpoint = torch.load(args.reward_model_path, map_location="cpu")
        reward_config = checkpoint['config']
        # Handle backwards compatibility: older checkpoints don't have use_query_embeddings
        use_query_embeddings = reward_config.get('use_query_embeddings', True)
        reward_model = DetectionRewardModel(
            d_model=reward_config['d_model'],
            n_classes=reward_config['n_classes'],
            hidden_dim=reward_config['hidden_dim'],
            n_heads=reward_config['n_heads'],
            dropout=reward_config['dropout'],
            use_query_embeddings=use_query_embeddings,
        )
        reward_model.load_state_dict(checkpoint['model_state_dict'])
        mode_str = "ONLINE (with query_embeddings)" if use_query_embeddings else "OFFLINE (no query_embeddings)"
        print(f"Loaded reward model successfully - mode: {mode_str}")
    else:
        # Train new reward model
        reward_model = train_reward_model_phase(
            args=args,
            frozen_detr=detr,
            train_loader=train_loader,
            val_loader=val_loader,
            oracle=oracle,
            device=device,
            output_dir=output_dir,
        )

    # Phase 2: Train DETR with reward guidance
    if not args.reward_only:
        # Reload DETR from pretrained (reward model training may have moved weights to GPU)
        if args.pretrained_path:
            checkpoint = torch.load(args.pretrained_path, map_location="cpu")
            if "state_dict" in checkpoint:
                detr.load_state_dict(checkpoint["state_dict"])
            else:
                detr.load_state_dict(checkpoint)

        detr = train_detr_with_reward_phase(
            args=args,
            detr_model=detr,
            frozen_reward_model=reward_model,
            train_loader=train_loader,
            val_loader=val_loader,
            oracle=oracle,
            device=device,
            output_dir=output_dir,
        )

    print("\n" + "="*60)
    print("Training complete!")
    print(f"Results saved to: {output_dir}")
    print("="*60)

    return output_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train DETR with reward model-based preference learning"
    )

    # Dataset
    parser.add_argument("--num_samples", type=int, default=10000)
    parser.add_argument("--num_classes", type=int, default=3)
    parser.add_argument("--min_objects", type=int, default=2)
    parser.add_argument("--max_objects", type=int, default=8)
    parser.add_argument("--image_size", type=int, default=480)
    parser.add_argument("--max_boxes", type=int, default=50)
    parser.add_argument("--val_split", type=float, default=0.1)

    # DETR architecture
    parser.add_argument("--d_model", type=int, default=256)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--pretrained_path", type=str, default=None)

    # Reward model architecture
    parser.add_argument("--reward_hidden_dim", type=int, default=512)
    parser.add_argument("--reward_n_heads", type=int, default=8)
    parser.add_argument("--reward_dropout", type=float, default=0.1)
    parser.add_argument("--offline_reward_model", action="store_true",
                        help="Use offline reward model (no query_embeddings). "
                             "Enables reusing Oracle data across different DETR versions.")

    # Phase 1: Reward model training
    parser.add_argument("--reward_epochs", type=int, default=20)
    parser.add_argument("--reward_lr", type=float, default=1e-4)
    parser.add_argument("--reward_weight_decay", type=float, default=1e-4)
    parser.add_argument("--reward_model_path", type=str, default=None,
                        help="Path to pre-trained reward model (skip Phase 1)")
    parser.add_argument("--reward_only", action="store_true",
                        help="Only train reward model, skip Phase 2")

    # Phase 2: DETR training
    parser.add_argument("--detr_epochs", type=int, default=50)
    parser.add_argument("--detr_lr", type=float, default=1e-4)
    parser.add_argument("--backbone_lr", type=float, default=1e-5)
    parser.add_argument("--freeze_backbone", action="store_true")
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--l2sp_weight", type=float, default=0.01)
    parser.add_argument("--entropy_bonus", type=float, default=0.01)
    parser.add_argument("--missed_penalty_weight", type=float, default=1.0,
                        help="Weight for missed detection penalty in Phase 2")
    parser.add_argument("--kl_weight", type=float, default=0.1,
                        help="Weight for KL divergence penalty (prevents policy drift from reference)")

    # Oracle
    parser.add_argument("--oracle_iou_threshold", type=float, default=0.5)
    parser.add_argument("--confidence_threshold", type=float, default=0.0)

    # Training
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--log_freq", type=int, default=1)
    parser.add_argument("--save_freq", type=int, default=5)

    # Other
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_dir", type=str, default="experiments")

    args = parser.parse_args()
    main(args)
